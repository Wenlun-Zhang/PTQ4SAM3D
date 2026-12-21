from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

PKG_ROOT = Path(__file__).resolve().parents[1]  # the ptq4sam3d repository


# Benchmark datasets (built by ptq4sam3d/dataset/<name>/prepare_dataset.py, see
# ptq4sam3d/dataset/dataset.md). <data_root> is the directory that script
# created; the benchmark lives in a fixed sub-directory of it:
#   sa3dao: <data_root>/benchmark_public    (default data_root <ptq4sam3d>/dataset/sa3dao)
#   adt:    <data_root>/benchmark_layout40  (default data_root <ptq4sam3d>/dataset/adt)
# Both benchmarks ship a scene pointmap per sample (SA-3DAO: 93/100) and a
# manifests/calibration.json pool disjoint from the test split.
DATASET_CHOICES = ("sa3dao", "adt")
BENCHMARK_SUBDIR = {"sa3dao": "benchmark_public", "adt": "benchmark_layout40"}
DEFAULT_DATA_ROOT = {name: Path("dataset") / name for name in DATASET_CHOICES}
POINTMAP_CHOICES = ("dataset", "moge")


def cached_call_indices(max_calls: int | None, expected_calls: int) -> set[int] | None:
    """Which forward calls of a module (per sample) are kept by the IO cache and
    by the calibration captures: at most `max_calls` of the `expected_calls`
    calls of one sample (the diffusion trajectory), spread evenly over the whole
    trajectory with the first and last call always included, instead of the
    first few steps only. None = keep every call."""
    if max_calls is None or max_calls >= expected_calls:
        return None
    if max_calls == 1:
        return {0}
    return {int(round(i * (expected_calls - 1) / (max_calls - 1))) for i in range(max_calls)}


def resolve_benchmark_root(repo_root: Path, dataset: str, data_root: str | None) -> tuple[Path, Path]:
    """(data_root, benchmark_root) for a dataset: --data_root if given (absolute or
    relative to `repo_root`, the ptq4sam3d directory), else the default directory under <ptq4sam3d>/dataset."""
    root = resolve_cli_path(repo_root, data_root or str(DEFAULT_DATA_ROOT[dataset])).resolve()
    benchmark = root / BENCHMARK_SUBDIR[dataset]
    if not (benchmark / "manifests" / "manifest.json").exists():
        raise FileNotFoundError(
            f"{benchmark / 'manifests' / 'manifest.json'} not found; build the dataset with "
            f"ptq4sam3d/dataset/{dataset}/prepare_dataset.py and pass its output directory as --data_root"
        )
    return root, benchmark


class StopForwardException(Exception):
    pass


class DataSaverHook:
    def __init__(self, store_input: bool = False, store_output: bool = False, stop_forward: bool = False):
        self.store_input = store_input
        self.store_output = store_output
        self.stop_forward = stop_forward
        self.input_store = None
        self.output_store = None

    def __call__(self, module, inputs, output):
        if self.store_input:
            self.input_store = inputs
        if self.store_output:
            self.output_store = output
        if self.stop_forward:
            raise StopForwardException


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def resolve_cli_path(repo_root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else repo_root / path


def load_manifest(benchmark_root: Path, name: str = "manifest.json") -> dict[str, Any]:
    with open(benchmark_root / "manifests" / name, "r") as file:
        return json.load(file)


CALIBRATION_POOL = "manifests/calibration.json"


def load_calibration_samples(benchmark_root: Path, num_samples: int, seed: int = 0) -> list[dict]:
    """Draw `num_samples` calibration samples from the dataset's pool.

    The dataset side only separates the pool (<benchmark_root>/manifests/
    calibration.json, built by prepare_dataset.py from samples disjoint from
    the test split: SA-3DAO's folders without GT in folder order, ADT's two
    extra sequences); which samples a run uses is decided here: a random
    subset: the first `num_samples` entries of a `random.Random(seed)`
    permutation of the pool (the solver passes its run seed, 42), kept in pool
    order so the cache order does not depend on the draw. Same (pool, seed) ->
    nested draws: a smaller count is always a subset of a larger one, so the
    calibrate stage's samples are among the cache's. Pool samples without a
    pointmap are used like any other (MoGe fallback at inference)."""
    path = benchmark_root / CALIBRATION_POOL
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; the calibration pool is part of the dataset directory, rebuild it with "
            "ptq4sam3d/dataset/<dataset>/prepare_dataset.py (calibration never uses the test split)"
        )
    with open(path, "r") as file:
        pool = json.load(file)["samples"]
    if len(pool) < num_samples:
        raise ValueError(f"{path} has {len(pool)} samples, {num_samples} requested")
    permutation = random.Random(seed).sample(range(len(pool)), len(pool))
    chosen = sorted(permutation[:num_samples])
    samples = [pool[i] for i in chosen]
    print(
        f"[CALIB] {num_samples}/{len(pool)} calibration samples from {path} (seed {seed}): "
        + ", ".join(s.get("object_uid", s["sample_id"]) for s in samples),
        flush=True,
    )
    return samples


def write_calibration_record(path: Path, samples: list[dict], seed: int, **settings) -> None:
    """Record which pool samples a cache / calibrate stage used (plus that
    stage's settings), next to its outputs, so the stage can be reproduced
    from the record alone."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as file:
        json.dump(
            {
                "num_samples": len(samples),
                "seed": seed,
                "pool": CALIBRATION_POOL,
                **settings,
                "sample_ids": [s["sample_id"] for s in samples],
                "object_uids": [s.get("object_uid") for s in samples],
            },
            file,
            indent=2,
        )
    print(f"[CALIB] record written to {path}", flush=True)


def select_samples(samples: list[dict], num_shards: int = 1, shard_idx: int = 0):
    if num_shards < 1:
        raise ValueError("num_shards must be at least 1")
    if not 0 <= shard_idx < num_shards:
        raise ValueError("shard_idx must be in [0, num_shards)")
    selected = [sample for index, sample in enumerate(samples) if index % num_shards == shard_idx]
    return selected


def load_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 0


def load_pointmap(benchmark_root: Path, sample: dict):
    """Return the sample's scene pointmap as an HxWx3 float32 tensor in the
    PyTorch3D camera convention the pipeline expects for an external pointmap,
    or None when the manifest entry has no (existing) pointmap -- the pipeline
    then falls back to its own MoGe depth estimate.

    Supported files:
      * ``.npy``: HxWx3 array (ADT, written by ptq4sam3d/dataset/adt)
      * ``.ply``: SA-3DAO ``pointmap.ply`` (binary PLY, one vertex per pixel in
        row-major order at ``sample["pointmap_size"]`` = [H, W], i.e. half the
        image resolution; the pipeline nearest-resizes it to the image)

    Both sources store points in the OpenCV camera convention of their origin
    (x right, y down, z forward). The pipeline converts ONLY its own MoGe
    estimate to PyTorch3D convention (x left, y up, z forward; diag(-1,-1,1))
    and takes an external pointmap as already converted, so x and y are negated
    here. Non-finite points (+-inf in SA-3DAO pointmap.ply) become NaN, the
    pipeline's invalid marker (ADT npy files already store NaN). Predictions are then in the PyTorch3D
    camera frame; the layout evaluator flips them back before comparing with
    camera-frame GT (dataset/dataset.md, Section 3.2)."""
    pointmap_path = sample.get("pointmap_path")
    if not pointmap_path:
        return None
    path = resolve_path(benchmark_root, pointmap_path)
    if not path.exists():
        return None

    if path.suffix.lower() == ".npy":
        pointmap = np.load(path)
    elif path.suffix.lower() == ".ply":
        import trimesh

        points = np.asarray(trimesh.load(path, process=False).vertices, dtype=np.float32)
        size = sample.get("pointmap_size")
        if size is None:
            height, width = (int(sample["image_size"][0]) // 2, int(sample["image_size"][1]) // 2)
        else:
            height, width = int(size[0]), int(size[1])
        if len(points) != height * width:
            raise ValueError(f"Pointmap {path} has {len(points)} points, expected {height}x{width}")
        pointmap = points.reshape(height, width, 3)
    else:
        raise ValueError(f"Unsupported pointmap file type: {path}")

    if pointmap.ndim != 3 or pointmap.shape[-1] != 3:
        raise ValueError(f"Pointmap must have shape HxWx3, got {pointmap.shape}: {path}")
    pointmap = pointmap.astype(np.float32).copy()
    pointmap[~np.isfinite(pointmap).all(axis=-1)] = np.nan
    pointmap[..., :2] *= -1.0  # OpenCV -> PyTorch3D camera convention
    return torch.from_numpy(pointmap)


def _tensor_summary(value):
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        array = value.detach().cpu()
        result = {"_type": type(value).__name__, "shape": list(array.shape), "dtype": str(array.dtype)}
        if array.numel() <= 64:
            result["values"] = array.numpy().tolist()
        else:
            result.update(min=float(array.min()), max=float(array.max()), mean=float(array.float().mean()))
        return result
    if isinstance(value, np.ndarray):
        result = {"_type": "ndarray", "shape": list(value.shape), "dtype": str(value.dtype)}
        if value.size <= 64:
            result["values"] = value.tolist()
        else:
            result.update(min=float(np.nanmin(value)), max=float(np.nanmax(value)), mean=float(np.nanmean(value)))
        return result
    return {"_type": type(value).__name__, "_repr": repr(value)[:500]}


def summarize_output(output):
    """output_summary.json contract: pose fields (rotation quaternion wxyz,
    translation, scale, ...) are stored with their values so the layout
    evaluator can re-pose the exported mesh; everything else by type/repr."""
    if not isinstance(output, dict):
        return {"output": _tensor_summary(output)}
    numeric_keys = {
        "rotation", "translation", "scale", "translation_scale", "6drotation_normalized",
        "coords", "coords_original", "downsample_factor", "iou", "iou_before_optim", "optim_accepted",
    }
    summary = {}
    for key, value in output.items():
        if key in numeric_keys:
            summary[key] = _tensor_summary(value)
        else:
            summary[key] = {"_type": type(value).__name__, "_repr": repr(value)[:300]}
    return summary


def save_outputs(output, out_dir: Path):
    """Export prediction artifacts and the output_summary.json/DONE contract
    that evaluate_ptq4sam3d.py requires: shape scoring only needs the exported
    mesh; layout scoring additionally needs output_summary.json (rotation /
    translation / scale) and the DONE marker."""
    saved = {}
    if not isinstance(output, dict):
        return saved
    for key, filename in [("glb", "glb.glb"), ("mesh", "mesh.glb")]:
        if key not in output:
            continue
        try:
            value = output[key]
            path = out_dir / filename
            if hasattr(value, "export"):
                value.export(str(path))
            elif hasattr(value, "save"):
                value.save(str(path))
            else:
                raise TypeError(f"{key} does not support export or save")
            saved[filename] = True
        except Exception as error:
            saved[filename] = f"failed: {error!r}"
    if "gs" in output:
        try:
            output["gs"].save_ply(str(out_dir / "splat.ply"))
            saved["splat.ply"] = True
        except Exception as error:
            saved["splat.ply"] = f"failed: {error!r}"

    with open(out_dir / "output_summary.json", "w") as file:
        json.dump(summarize_output(output), file, indent=2)
    with open(out_dir / "saved_outputs.json", "w") as file:
        json.dump(saved, file, indent=2)
    (out_dir / "DONE").write_text("done\n")

    return saved


def load_yaml_config(path: Path) -> dict[str, Any]:
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(path)
    return OmegaConf.to_container(cfg, resolve=True)
