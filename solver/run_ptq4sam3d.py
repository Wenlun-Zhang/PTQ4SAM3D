"""PTQ4SAM3D runner: one stage per invocation.

    fp         floating-point SAM 3D inference on the test split (the baseline)
    cache      record the FP model's module inputs/outputs on calibration samples
    calibrate  build the quantized model and calibrate it on calibration samples
    recon      reconstruct (AdaRound-train) the quantized units from the IO cache
    infer      quantized inference on the test split with the calibrated +
               reconstructed weights

Typical quantized run:

    run_ptq4sam3d.py --stage cache     --dataset sa3dao --data_root D --q_config Q --io_cache_path C
    run_ptq4sam3d.py --stage calibrate --dataset sa3dao --data_root D --q_config Q --io_cache_path C --run_dir R
    run_ptq4sam3d.py --stage recon     --dataset sa3dao --data_root D --q_config Q --io_cache_path C --run_dir R \
                     --recon_module_shards 4 --recon_module_shard_idx k        # one process per GPU
    run_ptq4sam3d.py --stage infer     --dataset sa3dao --data_root D --q_config Q --run_dir R \
                     --out_dir O [--num_shards 2 --shard_idx k]
    evaluate_ptq4sam3d.py --dataset sa3dao --data_root D --exp_root O

Two directories: the FP IO cache (--io_cache_path, one per dataset, shared by
every quantization configuration) and the run directory of one configuration
(--run_dir):

    <io_cache_path>/cache_samples.json          which pool samples the cache used (cache)
    <io_cache_path>/metadata.json, modules/     the FP IO cache (cache)
    <io_cache_path>/boundary_masks.pt           the boundary token masks of the GPR loss (cache)
    <run_dir>/calibrated_state.pt               the calibrated ss_generator state (calibrate)
    <run_dir>/recon_weights/<unit>.pt           one checkpoint per reconstructed unit (recon)
"""
from __future__ import annotations

import os
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import torch


if str(Path(__file__).resolve().parents[2]) not in sys.path:  # the directory that contains the ptq4sam3d package
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ptq4sam3d.utils.paths import NOTEBOOK_DIR, PKG_ROOT, SAM3D_ROOT, check_sam3d_root, ensure_import_paths  # noqa: E402

REPO_ROOT = PKG_ROOT  # paths on the command line are relative to the ptq4sam3d directory

from ptq4sam3d.utils.common import (
    DATASET_CHOICES,
    POINTMAP_CHOICES,
    load_calibration_samples,
    load_manifest,
    load_mask,
    load_pointmap,
    load_yaml_config,
    resolve_benchmark_root,
    resolve_cli_path,
    resolve_path,
    save_outputs,
    select_samples,
    set_random_seed,
    write_calibration_record,
)


TAG = "hf"
SEED = 42
STAGES = ("fp", "cache", "calibrate", "recon", "infer")
ATTENTION_CHOICES = ("sdpa", "xformers", "naive")
STAGE_HELP = """
stages (one per invocation; later stages need the files of earlier ones):
  fp         Run the original floating-point SAM 3D on the test split and write predictions to
             --out_dir. No quantization; this is the baseline every quantized run is compared to.
  cache      Draw --sample_num samples from the dataset's calibration pool, run the FP model on them and
             store the inputs/outputs of every reconstruction unit (--sample_steps forward calls per
             sample, spread evenly over the sample's diffusion trajectory) under --io_cache_path, plus
             the boundary token masks the GPR loss uses (boundary_masks.pt; --skip_masks leaves them out).
  calibrate  Build the quantized model from --q_config and calibrate it on the cache's samples (same
             samples and kept calls as <io_cache_path>/cache_samples.json records): when enabled in the
             config, QK-balance / AdaLN / LN reparameterisation from full forward passes, then the
             weight-quantizer ranges. Saves <run_dir>/calibrated_state.pt.
  recon      Load calibrated_state.pt and reconstruct (AdaRound-train) every quantized unit from the IO
             cache, saving one checkpoint per unit under <run_dir>/recon_weights/. With
             --recon_module_shards N / --recon_module_shard_idx k only shard k's units are trained
             (run N processes, one per GPU). Units that already have a checkpoint are skipped, so an
             interrupted stage can simply be re-run. Never runs inference.
  infer      Load calibrated_state.pt and (with --weights recon, the default) every unit's checkpoint,
             then run the quantized model on the test split and write predictions to --out_dir. Every
             unit must have a checkpoint (an incomplete reconstruction is an error).
"""


# ----------------------------------------------------------------------------
# model helpers
# ----------------------------------------------------------------------------

def configure_attention(qconfig) -> None:
    """`ptq4sam3d.attention` (default sdpa) selects the attention kernel of the
    FP and quantized models alike -- set before sam3d_objects is imported, for
    the dense (ss_generator) and the sparse (slat_*) backends. `naive` (an
    explicit Q K^T / softmax / V, the speed baseline) exists only for the dense
    attention; the sparse branch then stays sdpa."""
    choice = str((qconfig or {}).get("ptq4sam3d", {}).get("attention", "sdpa"))
    if choice not in ATTENTION_CHOICES:
        raise SystemExit(f"ptq4sam3d.attention must be one of {ATTENTION_CHOICES}, got {choice!r}")
    os.environ["ATTN_BACKEND"] = choice
    os.environ["SPARSE_ATTN_BACKEND"] = "sdpa" if choice == "naive" else choice
    print(f"[INFO] attention={choice} (sparse: {os.environ['SPARSE_ATTN_BACKEND']})", flush=True)


def build_inference(sam3d_root: Path | None = None, tag: str = TAG):
    """The SAM 3D Objects `Inference` object from <SAM3D_ROOT>/checkpoints/<tag>/pipeline.yaml."""
    root = Path(sam3d_root) if sam3d_root is not None else check_sam3d_root()
    ensure_import_paths()
    if str(root / "notebook") not in sys.path:
        sys.path.insert(0, str(root / "notebook"))
    from inference import Inference

    return Inference(str(root / "checkpoints" / tag / "pipeline.yaml"), compile=False)


def run_one_sample(inference, benchmark_root: Path, sample: dict, use_pointmap: bool):
    """Run one benchmark sample. Returns (pipeline output, pointmap_source),
    where pointmap_source is 'dataset' when the benchmark pointmap was fed to
    the model and 'moge' when the pipeline estimated its own."""
    from inference import load_image

    rgb_path = resolve_path(benchmark_root, sample["rgb_path"])
    mask_path = resolve_path(benchmark_root, sample["mask_path"])
    pointmap = load_pointmap(benchmark_root, sample) if use_pointmap else None
    output = inference(
        load_image(str(rgb_path)),
        load_mask(mask_path),
        seed=SEED,
        pointmap=pointmap,
    )
    return output, ("dataset" if pointmap is not None else "moge")


def load_calibrated_state(inference, path: Path) -> None:
    """Restore ss_generator's calibrated state and every model's quantization
    parameters (weight scales, clip rhos; saved by --stage calibrate) into a
    freshly quantized model. Nothing is re-calibrated here."""
    from ptq4sam3d.quantization.calibration import QUANT_PARAMS_KEY, apply_quant_params, calibration_targets
    from ptq4sam3d.quantization.state import disable_all, enable_quantization

    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run --stage calibrate with this --run_dir first")
    print(f"[CALIBRATE] loading calibrated state from {path}", flush=True)
    targets = calibration_targets(inference)
    disable_all(targets)
    state = torch.load(path, map_location="cpu")
    quant_params = state.pop(QUANT_PARAMS_KEY)
    ss_generator = inference._pipeline.models["ss_generator"]
    # per-channel quantizer buffers only take their real shape once calibrated
    with torch.no_grad():
        for name, buf in ss_generator.named_buffers():
            if name in state and buf.shape != state[name].shape:
                buf.resize_(state[name].shape)
    ss_generator.load_state_dict(state, strict=True)
    applied = apply_quant_params(targets, quant_params)
    print(f"[CALIBRATE] restored the quantization parameters of {applied} quantizers", flush=True)
    disable_all(targets)
    enable_quantization(targets)


def load_boundary_masks(qconfig, io_cache_path: Path) -> dict | None:
    """GPR's boundary token masks (written by --stage cache), None when ptq4sam3d.gpr is off"""
    from ptq4sam3d.quantization.calibration import gpr_enabled

    if not gpr_enabled(qconfig):
        return None
    path = io_cache_path / "boundary_masks.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run --stage cache without --skip_masks first")
    return torch.load(path, map_location="cpu")["masks"]


def run_inference_on_split(inference, benchmark_root: Path, samples: list[dict], use_pointmap: bool, out_dir: Path) -> None:
    pred_root = out_dir / "predictions"
    pred_root.mkdir(parents=True, exist_ok=True)
    print("[INFO] samples:", len(samples), "| output:", pred_root, flush=True)
    failed = []
    for index, sample in enumerate(samples):
        sample_id = sample["sample_id"]
        sample_dir = pred_root / sample_id
        if (sample_dir / "DONE").exists():
            print(f"[SKIP] {index + 1}/{len(samples)} {sample_id} (already generated)", flush=True)
            continue
        sample_dir.mkdir(parents=True, exist_ok=True)
        try:
            output, pointmap_source = run_one_sample(inference, benchmark_root, sample, use_pointmap)
            save_outputs(output, sample_dir)
            with open(sample_dir / "run_info.json", "w") as file:
                json.dump({"sample_id": sample_id, "pointmap_source": pointmap_source, "seed": SEED}, file, indent=2)
        except Exception as exc:  # noqa: BLE001 - one degenerate sample must not lose the shard
            failed.append(sample_id)
            print(f"[FAIL] {index + 1}/{len(samples)} {sample_id}: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
            continue
        print(f"[OK] {index + 1}/{len(samples)} {sample_id}", flush=True)
    if failed:
        print(f"[SUMMARY] {len(failed)}/{len(samples)} samples failed: {failed}", flush=True)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PTQ4SAM3D runner. One stage per invocation: fp | cache | calibrate | recon | infer.",
        epilog=STAGE_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--stage", required=True, choices=list(STAGES), help="Which stage to run (see below).")

    data = parser.add_argument_group("dataset (all stages)")
    data.add_argument(
        "--dataset",
        required=True,
        choices=list(DATASET_CHOICES),
        help=(
            "sa3dao: SA-3DAO public-100 test split (<data_root>/benchmark_public). "
            "adt: ADT 40-frame layout benchmark (<data_root>/benchmark_layout40)."
        ),
    )
    data.add_argument(
        "--data_root",
        default=None,
        help=(
            "Dataset directory created by ptq4sam3d/dataset/<dataset>/prepare_dataset.py (its --out_dir). "
            "Default: ptq4sam3d/dataset/<dataset>."
        ),
    )
    data.add_argument(
        "--pointmap",
        choices=list(POINTMAP_CHOICES),
        default="dataset",
        help=(
            "Scene pointmap given to the model. dataset (default): the benchmark's own pointmap, paper "
            "setting; samples without one fall back to MoGe. moge: always the pipeline's MoGe estimate."
        ),
    )

    quant = parser.add_argument_group("quantization (cache / calibrate / recon / infer)")
    quant.add_argument("--q_config", default=None, help="Quantization configuration yaml (ptq4sam3d/exp/*.yaml). Required for every stage except fp.")
    quant.add_argument(
        "--io_cache_path",
        default=None,
        help="The FP IO cache directory: written by cache, read by calibrate and recon. One per dataset, shared by every quantization configuration.",
    )
    quant.add_argument(
        "--run_dir",
        default=None,
        help="Working directory of this quantization configuration: calibrated_state.pt (calibrate) and recon_weights/ (recon), read by infer.",
    )

    cache = parser.add_argument_group("cache")
    cache.add_argument(
        "--sample_num",
        type=int,
        default=8,
        help=(
            "Samples drawn from the dataset's calibration pool (<benchmark>/manifests/calibration.json, "
            "disjoint from the test split; seed %d, pool order kept) and run through the FP model. Default 8."
        ) % SEED,
    )
    cache.add_argument(
        "--skip_masks",
        action="store_true",
        default=False,
        help="cache: do not record the boundary token masks (boundary_masks.pt); they are only needed by recon when ptq4sam3d.gpr is on.",
    )
    cache.add_argument(
        "--sample_steps",
        type=int,
        default=16,
        help=(
            "Forward calls stored per sample per unit, spread evenly over all calls of the sample "
            "(ss_generator blocks: 44 = 25 diffusion steps, 19 of them doubled by CFG; slat blocks: 38). "
            "Cache entries per unit = sample_num x sample_steps. Default 16."
        ),
    )

    recon = parser.add_argument_group("reconstruction (recon / infer)")
    recon.add_argument(
        "--recon_module_shards",
        type=int,
        default=1,
        help="recon: split the per-unit reconstruction into this many shards (balanced by cached-IO size), one process each. Default 1 = all units.",
    )
    recon.add_argument("--recon_module_shard_idx", type=int, default=0, help="recon: which shard this process trains (0-based).")
    recon.add_argument(
        "--weights",
        choices=["recon", "calibrated"],
        default="recon",
        help="infer: recon (default) = calibrated state + reconstructed checkpoints; calibrated = calibrated state only (plain PTQ, no reconstruction).",
    )

    out = parser.add_argument_group("inference output (fp / infer)")
    out.add_argument("--out_dir", default=None, help="Run directory; predictions go to <out_dir>/predictions/ and evaluate_ptq4sam3d.py takes it as --exp_root. Required for fp and infer.")
    out.add_argument("--num_shards", type=int, default=1, help="Split the test split across this many processes (sample i goes to shard i mod num_shards).")
    out.add_argument("--shard_idx", type=int, default=0, help="Which shard this process runs (0-based).")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    def require(flag: str, value) -> None:
        if value is None:
            raise SystemExit(f"--stage {args.stage} requires {flag}")

    if args.stage != "fp":
        require("--q_config", args.q_config)
    if args.stage in ("cache", "calibrate", "recon"):
        require("--io_cache_path", args.io_cache_path)
    if args.stage in ("calibrate", "recon", "infer"):
        require("--run_dir", args.run_dir)
    if args.stage in ("fp", "infer"):
        require("--out_dir", args.out_dir)
    if args.stage == "recon" and not (0 <= args.recon_module_shard_idx < args.recon_module_shards):
        raise SystemExit("--recon_module_shard_idx must be in [0, --recon_module_shards)")
    if not (0 <= args.shard_idx < args.num_shards):
        raise SystemExit("--shard_idx must be in [0, --num_shards)")


# ----------------------------------------------------------------------------
# stages
# ----------------------------------------------------------------------------

def test_samples(benchmark_root: Path, args: argparse.Namespace) -> list[dict]:
    samples = select_samples(load_manifest(benchmark_root)["samples"], args.num_shards, args.shard_idx)
    print(f"[SAMPLES] shard {args.shard_idx + 1}/{args.num_shards}: {len(samples)} test sample(s)", flush=True)
    return samples


def stage_fp(args, benchmark_root: Path, use_pointmap: bool) -> None:
    inference = build_inference()
    print("[FP] original floating-point model, no quantization", flush=True)
    run_inference_on_split(inference, benchmark_root, test_samples(benchmark_root, args), use_pointmap, Path(args.out_dir))


def stage_cache(args, benchmark_root: Path, use_pointmap: bool, qconfig, io_cache_path: Path) -> None:
    from ptq4sam3d.quantization.quant_model import quantize_sam3d_inference
    from ptq4sam3d.solver.recon import build_fp_io_cache, iter_reconstruction_modules

    calibration_samples = load_calibration_samples(benchmark_root, args.sample_num, seed=SEED)
    module_names, fp_overrides = [], {}
    write_calibration_record(io_cache_path / "cache_samples.json", calibration_samples, SEED, sample_steps=args.sample_steps)
    # the quantized model defines which units are reconstruction targets and
    # how each maps onto the FP model; it is only needed for that enumeration
    target_inference = build_inference()
    quantize_sam3d_inference(target_inference, qconfig)
    for name, module in iter_reconstruction_modules(target_inference):
        module_names.append(name)
        fp_sources = getattr(module, "fp_sources", None)
        fp_path = getattr(module, "fp_path", None)
        if fp_sources is not None:
            fp_overrides[name] = {"kind": "joint_dict", "sources": fp_sources}
        elif fp_path is not None:
            fp_overrides[name] = {"kind": "rename", "fp_path": fp_path}
    del target_inference
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    build_fp_io_cache(
        fp_inference=build_inference(),
        module_names=module_names,
        io_cache_path=io_cache_path,
        benchmark_root=benchmark_root,
        samples=calibration_samples,
        use_pointmap=use_pointmap,
        max_calls=args.sample_steps,
        seed=SEED,
        fp_overrides=fp_overrides,
        masks=not args.skip_masks,
    )
    print("[CACHE] done", flush=True)


def stage_calibrate(args, benchmark_root: Path, use_pointmap: bool, qconfig, io_cache_path: Path, run_dir: Path) -> None:
    from ptq4sam3d.quantization.calibration import (
        QUANT_PARAMS_KEY,
        calibrate_quant_model,
        calibration_targets,
        collect_quant_params,
    )
    from ptq4sam3d.quantization.quant_model import quantize_sam3d_inference

    # the cache's samples and kept calls are the calibration data as well
    record_path = io_cache_path / "cache_samples.json"
    if not record_path.exists():
        raise FileNotFoundError(f"{record_path} not found; run --stage cache first")
    with open(record_path) as file:
        record = json.load(file)
    calibration_samples = load_calibration_samples(benchmark_root, record["num_samples"], seed=record["seed"])
    assert [s["sample_id"] for s in calibration_samples] == record["sample_ids"], "calibration pool changed since the cache was built"
    print(f"[CALIBRATE] {len(calibration_samples)} cache samples, {record['sample_steps']} calls per sample", flush=True)

    inference = build_inference()
    quantize_sam3d_inference(inference, qconfig)
    calib_info = calibrate_quant_model(
        inference, benchmark_root, calibration_samples, use_pointmap,
        act_sample_count=len(calibration_samples), qconfig=qconfig, run_sample_fn=run_one_sample,
        calib_steps=record["sample_steps"], io_cache_path=io_cache_path,
    )
    calibrated_state_path = run_dir / "calibrated_state.pt"
    run_dir.mkdir(parents=True, exist_ok=True)
    if calib_info["weight_scale_diagnostics"]:
        diag_path = calibrated_state_path.with_name(calibrated_state_path.stem + "_weight_scales.json")
        with open(diag_path, "w") as file:
            json.dump(calib_info["weight_scale_diagnostics"], file, indent=1)
        print(f"[CALIBRATE] data-driven weight-scale diagnostics -> {diag_path}", flush=True)
    if calib_info["clip_rho"]:
        rho_path = calibrated_state_path.with_name(calibrated_state_path.stem + "_clip_rho.json")
        with open(rho_path, "w") as file:
            json.dump(calib_info["clip_rho"], file, indent=1)
        print(f"[CALIBRATE] clip-ratio search results -> {rho_path}", flush=True)
    state = inference._pipeline.models["ss_generator"].state_dict()
    state[QUANT_PARAMS_KEY] = collect_quant_params(calibration_targets(inference))
    torch.save(state, calibrated_state_path)
    n_params = sum(len(v) for v in state[QUANT_PARAMS_KEY].values())
    print(f"[CALIBRATE] saved ss_generator's calibrated state + the parameters of {n_params} quantizers to {calibrated_state_path}", flush=True)


def stage_recon(args, qconfig, io_cache_path: Path, run_dir: Path) -> None:
    from ptq4sam3d.quantization.quant_model import quantize_sam3d_inference
    from ptq4sam3d.solver.recon import (
        estimate_module_cost,
        iter_reconstruction_module_names,
        partition_modules_by_cost,
        run_reconstruction,
    )

    recon_weights_path = run_dir / "recon_weights"
    inference = build_inference()
    quantize_sam3d_inference(inference, qconfig)
    load_calibrated_state(inference, run_dir / "calibrated_state.pt")

    every_name = iter_reconstruction_module_names(inference)
    module_subset = None  # every unit
    if args.recon_module_shards > 1:
        costs = {name: estimate_module_cost(io_cache_path, name) for name in every_name}
        module_subset = partition_modules_by_cost(every_name, costs, args.recon_module_shards)[args.recon_module_shard_idx]
        print(
            f"[RECON] module shard {args.recon_module_shard_idx + 1}/{args.recon_module_shards}: "
            f"{len(module_subset)}/{len(every_name)} units, cached IO {sum(costs[n] for n in module_subset) / 1e9:.2f} GB",
            flush=True,
        )
    run_reconstruction(
        quant_inference=inference,
        qconfig=qconfig,
        io_cache_path=io_cache_path,
        module_names=module_subset,
        recon_weights_path=recon_weights_path,
        train_missing=True,
        gpr_masks=load_boundary_masks(qconfig, io_cache_path),
    )
    print(f"[RECON] done; checkpoints under {recon_weights_path}", flush=True)


def stage_infer(args, benchmark_root: Path, use_pointmap: bool, qconfig, run_dir: Path) -> None:
    from ptq4sam3d.quantization.quant_model import quantize_sam3d_inference

    inference = build_inference()
    quantize_sam3d_inference(inference, qconfig)
    load_calibrated_state(inference, run_dir / "calibrated_state.pt")
    if args.weights == "recon":
        from ptq4sam3d.solver.recon import run_reconstruction

        run_reconstruction(  # a pure load: every unit must have a checkpoint, nothing is read from the IO cache
            quant_inference=inference,
            qconfig=qconfig,
            io_cache_path=run_dir,
            module_names=None,
            recon_weights_path=run_dir / "recon_weights",
            train_missing=False,
            gpr_masks=None,
        )
    else:
        print("[INFER] calibrated weights only (no reconstruction)", flush=True)
    run_inference_on_split(inference, benchmark_root, test_samples(benchmark_root, args), use_pointmap, Path(args.out_dir))


def main():
    args = build_parser().parse_args()
    validate_args(args)
    set_random_seed(SEED)
    started = time.time()

    data_root, benchmark_root = resolve_benchmark_root(REPO_ROOT, args.dataset, args.data_root)
    use_pointmap = args.pointmap == "dataset"
    print(f"[INFO] stage={args.stage} dataset={args.dataset} benchmark={benchmark_root} pointmap={args.pointmap}", flush=True)

    if args.stage == "fp":
        configure_attention(None)
        stage_fp(args, benchmark_root, use_pointmap)
    else:
        qconfig = load_yaml_config(Path(args.q_config).resolve())
        configure_attention(qconfig)
        io_cache_path = resolve_cli_path(REPO_ROOT, args.io_cache_path).resolve() if args.io_cache_path else None
        run_dir = resolve_cli_path(REPO_ROOT, args.run_dir).resolve() if args.run_dir else None
        if args.stage == "cache":
            stage_cache(args, benchmark_root, use_pointmap, qconfig, io_cache_path)
        elif args.stage == "calibrate":
            stage_calibrate(args, benchmark_root, use_pointmap, qconfig, io_cache_path, run_dir)
        elif args.stage == "recon":
            stage_recon(args, qconfig, io_cache_path, run_dir)
        elif args.stage == "infer":
            stage_infer(args, benchmark_root, use_pointmap, qconfig, run_dir)
    print(f"[DONE] stage={args.stage} in {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
