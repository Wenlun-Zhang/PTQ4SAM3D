"""Unit-level consistency and speed on REAL activations.

Builds the quantized pipeline exactly like `run_ptq4sam3d.py --stage infer`
(quantize -> load calibrated_state.pt -> optionally the reconstructed
checkpoints), then for each selected reconstruction unit (self_attn,
mlp_shared_cfc, cross_attn, c_proj, slat attention / FFN, decoder blocks ...)
compares the fake-quant unit against its deployed copy (every supported
QuantizedLayer swapped for IntLinearW4A4) on the inputs stored in the IO
cache by `--stage cache`:

  int|fq32    deployed vs fake-quant, both evaluated in float32   (should be ~1e-4)
  fq16|fq32   fake-quant under fp16 autocast vs itself in float32  (the fake
              simulation's own fp16 noise, for scale)
  int16|fq16  deployed vs fake-quant, both under fp16 autocast     (how the
              pipeline actually runs)

and times both on the same inputs under autocast.

Run:
  CUDA_VISIBLE_DEVICES=0 python ./deploy/tests/test_units_on_cache.py \
      --q_config ./exp/w4a4.yaml --io_cache_path <IO_CACHE> \
      --calibrated_state_path <WORK_ROOT>/calibrated_state.pt --recon_weights_path <WORK_ROOT>/recon_weights

--io_cache_path is the FP IO cache of the cache stage; --calibrated_state_path
defaults to <io_cache_path>/calibrated_state.pt.
"""

from __future__ import annotations

import argparse
import copy
import fnmatch
import glob
import sys
import time
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ptq4sam3d.deploy.convert import convert_quantized_layers, set_backend  # noqa: E402
from ptq4sam3d.solver import recon as R  # noqa: E402
from ptq4sam3d.solver.run_ptq4sam3d import REPO_ROOT, TAG, build_inference, load_calibrated_state  # noqa: E402

DEFAULT_UNITS = [
    "models.ss_generator.reverse_fn.backbone.blocks.0.self_attn",
    "models.ss_generator.reverse_fn.backbone.blocks.0.mlp_shared_cfc",
    "models.ss_generator.reverse_fn.backbone.blocks.0.mlp.shape.c_proj",
    "models.ss_generator.reverse_fn.backbone.blocks.0.cross_attn.shape",
    "models.ss_generator.reverse_fn.backbone.blocks.12.self_attn",
    "models.ss_generator.reverse_fn.backbone.blocks.23.self_attn",
    "models.ss_generator.reverse_fn.backbone.blocks.23.mlp_shared_cfc",
    "models.slat_generator.reverse_fn.backbone.blocks.0.self_attn",
    "models.slat_generator.reverse_fn.backbone.blocks.0.cross_attn",
    "models.slat_generator.reverse_fn.backbone.blocks.0.mlp",
    "models.slat_decoder_gs.blocks.0.attn",
    "models.slat_decoder_mesh.blocks.0.mlp",
]


def flatten_tensors(obj) -> list[torch.Tensor]:
    if torch.is_tensor(obj):
        return [obj]
    if hasattr(obj, "feats") and torch.is_tensor(getattr(obj, "feats")):
        return [obj.feats]
    if isinstance(obj, dict):
        return [t for v in obj.values() for t in flatten_tensors(v)]
    if isinstance(obj, (list, tuple)):
        return [t for v in obj for t in flatten_tensors(v)]
    return []


def compare(a, b) -> tuple[float, float, float]:
    """max abs, mean abs, and mean abs of the reference `b` (output scale)."""
    ta, tb = flatten_tensors(a), flatten_tensors(b)
    assert len(ta) == len(tb) and len(ta) > 0
    max_abs = 0.0
    sum_abs = sum_ref = 0.0
    n = 0
    for x, y in zip(ta, tb):
        d = (x.float() - y.float()).abs()
        max_abs = max(max_abs, d.max().item())
        sum_abs += d.sum().item()
        sum_ref += y.float().abs().sum().item()
        n += d.numel()
    return max_abs, sum_abs / n, sum_ref / n


def load_entries(io_cache_path: Path, name: str, max_entries: int, device) -> list[R.ReconEntry]:
    files = sorted(glob.glob(str(R._module_cache_dir(io_cache_path, name) / "*.pt")))
    if not files:
        return []
    step = max(1, len(files) // max_entries)
    out = []
    for f in files[::step][:max_entries]:
        rec = torch.load(f, map_location="cpu", weights_only=False)
        out.append(R._to_device(rec["entry"], device))
    return out


def run(module, entry, autocast: bool):
    with torch.no_grad():
        if autocast:
            with torch.autocast("cuda", dtype=torch.float16):
                return R._call_module(module, entry)
        return R._call_module(module, entry)


def _upcast(obj):
    """fp16 inputs -> fp32 (SparseTensor feats included), so the fake-quant
    unit can be evaluated with fp32 GEMMs as a cleaner reference."""
    if torch.is_tensor(obj):
        return obj.float() if obj.dtype == torch.float16 else obj
    if hasattr(obj, "feats") and hasattr(obj, "replace"):
        return obj.replace(obj.feats.float()) if obj.feats.dtype == torch.float16 else obj
    if isinstance(obj, dict):
        return {k: _upcast(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_upcast(v) for v in obj)
    return obj


def upcast_entry(entry):
    return R.ReconEntry(_upcast(entry.args), _upcast(entry.kwargs), entry.output)


def timed(module, entries, autocast: bool, iters: int) -> float:
    for e in entries[:1] * 3:
        run(module, e, autocast)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        for e in entries:
            run(module, e, autocast)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / (iters * len(entries)) * 1000.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--q_config", required=True, help="quantization yaml (./exp/*.yaml)")
    parser.add_argument("--io_cache_path", required=True, help="FP IO cache directory written by run_ptq4sam3d.py --stage cache")
    parser.add_argument("--calibrated_state_path", default=None, help="calibrated_state.pt of the run (default <io_cache_path>/calibrated_state.pt)")
    parser.add_argument("--recon_weights_path", default=None, help="apply reconstructed checkpoints (all must exist)")
    parser.add_argument("--units", default=None, help="comma list of unit names / glob patterns (default: a representative set)")
    parser.add_argument("--max_entries", type=int, default=4)
    parser.add_argument("--backend", default="triton")
    parser.add_argument("--iters", type=int, default=5)
    args = parser.parse_args()

    io_cache_path = Path(args.io_cache_path)
    with open(args.q_config) as f:
        qconfig = yaml.safe_load(f)
    from ptq4sam3d.quantization.quant_model import quantize_sam3d_inference

    inference = build_inference()
    quantize_sam3d_inference(inference, qconfig)
    load_calibrated_state(inference, Path(args.calibrated_state_path) if args.calibrated_state_path else io_cache_path / "calibrated_state.pt")
    if args.recon_weights_path:
        R.run_reconstruction(quant_inference=inference, qconfig=qconfig, io_cache_path=io_cache_path, module_names=None,
                             recon_weights_path=Path(args.recon_weights_path), train_missing=False)
    device = next(inference._pipeline.models["ss_generator"].parameters()).device

    all_units = dict(R.iter_reconstruction_modules(inference))
    patterns = args.units.split(",") if args.units else DEFAULT_UNITS
    selected = [n for n in all_units if any(fnmatch.fnmatch(n, p) for p in patterns)]
    print(f"{len(selected)} unit(s) selected; backend={args.backend}")
    print("errors are 'max abs / mean abs' of the difference; |y| = mean abs of the fp32 fake-quant output (scale);")
    print("fq32 = fake-quant unit, inputs upcast to fp32, no autocast (fp32 GEMMs: the cleanest reference);")
    print("fq16 = fake-quant unit as the pipeline runs it (fp16 autocast); int = deployed unit (fp16 autocast);")
    print("fp ms = the same unit with all quantizers disabled (the FP model's cost); all times under fp16 autocast")
    header = (
        f"{'unit':66s} {'|y|':>8s} | {'int|fq32':>19s} | {'fq16|fq32':>19s} | {'int|fq16':>19s} | "
        f"{'fp ms':>7s} {'fake ms':>7s} {'int ms':>7s} {'int/fp':>6s} {'int/fake':>8s} | conv/skip"
    )
    print(header)
    print("-" * len(header))
    from ptq4sam3d.quantization.state import disable_all

    for name in selected:
        unit = all_units[name]
        entries = load_entries(io_cache_path, name, args.max_entries, device)
        if not entries:
            print(f"{name:66s} no cache entries")
            continue
        summary = convert_quantized_layers(copy.deepcopy(unit), backend=args.backend, verbose=False)
        deployed = summary["root"]
        if not summary["converted"]:
            for n, reason in summary["skipped"][:2]:
                print(f"   [skip] {n}: {reason[:200]}")
        fp_unit = copy.deepcopy(unit)
        disable_all(fp_unit)
        stats = {"int32": [0.0, 0.0], "fq16": [0.0, 0.0], "int16": [0.0, 0.0]}
        scale = 0.0
        for e in entries:
            fq32 = run(unit, upcast_entry(e), autocast=False)
            fq16 = run(unit, e, autocast=True)
            int16 = run(deployed, e, autocast=True)
            for key, (a, b) in {"int32": (int16, fq32), "fq16": (fq16, fq32), "int16": (int16, fq16)}.items():
                ma, me, mref = compare(a, b)
                stats[key] = [max(stats[key][0], ma), stats[key][1] + me / len(entries)]
                if key == "int32":
                    scale += mref / len(entries)
        t_fp = timed(fp_unit, entries, True, args.iters)
        t_fake = timed(unit, entries, True, args.iters)
        t_int = timed(deployed, entries, True, args.iters)
        s = stats
        print(
            f"{name:66s} {scale:8.3f} | {s['int32'][0]:8.2e} / {s['int32'][1]:8.2e} | "
            f"{s['fq16'][0]:8.2e} / {s['fq16'][1]:8.2e} | {s['int16'][0]:8.2e} / {s['int16'][1]:8.2e} | "
            f"{t_fp:7.2f} {t_fake:7.2f} {t_int:7.2f} {t_fp / t_int:6.2f} {t_fake / t_int:8.2f} | "
            f"{len(summary['converted'])}/{len(summary['skipped'])}",
            flush=True,
        )
        del deployed, fp_unit
    return 0


if __name__ == "__main__":
    sys.exit(main())
