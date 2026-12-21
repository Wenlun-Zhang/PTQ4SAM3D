from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

_HERE = Path(__file__).resolve()
_PKG_PARENT = _HERE.parents[4]  # .../Project (contains the ptq4sam3d package directory)
if str(_PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(_PKG_PARENT))
if str(_HERE.parents[1] / "quantization") not in sys.path:  # baseline/smoothquant/quantization/
    sys.path.insert(0, str(_HERE.parents[1] / "quantization"))

from ptq4sam3d.solver.run_ptq4sam3d import (  # noqa: E402  (main pipeline, unmodified)
    REPO_ROOT,
    SEED,
    build_inference,
    configure_attention,
    load_calibrated_state,
    run_inference_on_split,
    run_one_sample,
    test_samples,
)
from ptq4sam3d.utils.common import (  # noqa: E402
    DATASET_CHOICES,
    POINTMAP_CHOICES,
    load_calibration_samples,
    load_yaml_config,
    resolve_benchmark_root,
    set_random_seed,
    write_calibration_record,
)

import smoothquant as sq  # noqa: E402  (baseline/smoothquant/quantization/smoothquant.py)

STAGES = ("smooth", "verify", "calibrate", "infer")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SmoothQuant baseline for SAM 3D Objects (see module docstring).")
    p.add_argument("--stage", required=True, choices=STAGES)
    p.add_argument("--dataset", required=True, choices=list(DATASET_CHOICES))
    p.add_argument("--data_root", default=None, help="Dataset directory (default: ptq4sam3d/dataset/<dataset>).")
    p.add_argument("--pointmap", choices=list(POINTMAP_CHOICES), default="dataset")
    p.add_argument("--q_config", required=True, help="Bit configuration yaml (baseline/smoothquant/exp/*.yaml): a_qconfig / w_qconfig for the main quantizers and the `smoothquant:` block (alpha / scope); nothing else (no recon, no ptq4sam3d: switches).")
    p.add_argument("--run_dir", required=True, help="Working directory of this run (factors, calibrated state).")
    p.add_argument("--factors", default=None, help="Smoothing-factor file to use / write. Default <run_dir>/smooth_factors.pt.")
    p.add_argument("--sample_num", type=int, default=8, help="Calibration samples (same pool / seed / draw as the main pipeline). Default 8.")
    p.add_argument("--calib_steps", type=int, default=16, help="Forward calls kept per sample per module, spread evenly over the sample's calls (the main pipeline's cache/calibrate rule; default 16): the smoothing statistics (smooth) and the main calibration pass (calibrate) both use it.")
    p.add_argument("--out_dir", default=None, help="infer: predictions go to <out_dir>/predictions/.")
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--shard_idx", type=int, default=0)
    return p


def smoothquant_settings(qconfig: dict) -> tuple[float, object]:
    block = (qconfig or {}).get("smoothquant", {}) or {}
    alpha = float(block.get("alpha", 0.5))
    scope = block.get("scope", "all")
    if isinstance(scope, str) and scope != "all":
        scope = [scope]
    return alpha, scope


def reject_foreign_keys(qconfig: dict, allowed: tuple, baseline: str) -> None:
    extra = sorted(k for k in (qconfig or {}) if k not in allowed)
    if extra:
        raise SystemExit(f"--q_config: unexpected top-level keys {extra}; a {baseline} yaml holds {list(allowed)} only "
                         "(no ptq4sam3d: block -- every PTQ4SAM3D switch is off in the baselines)")
    if "lr_rho" in ((qconfig or {}).get("recon", {}) or {}):
        raise SystemExit("--q_config: recon.lr_rho is a GPR (ptq4sam3d.gpr) parameter and has no effect in a baseline; remove it")


def load_factors(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run --stage smooth first (or pass --factors)")
    blob = torch.load(path, map_location="cpu")
    return blob


def calibration_samples(benchmark_root: Path, args) -> list[dict]:
    return load_calibration_samples(benchmark_root, args.sample_num, seed=SEED)


def smoothed_inference(args, qconfig, factors_path: Path):
    """A freshly built FP model with the saved factors applied."""
    blob = load_factors(factors_path)
    alpha, scope = smoothquant_settings(qconfig)
    if abs(float(blob["alpha"]) - alpha) > 1e-12:
        raise SystemExit(f"--q_config asks for alpha={alpha} but {factors_path} was built with alpha={blob['alpha']}")
    inference = build_inference()
    counts = sq.smooth_inference(inference, blob["factors"], scope)
    print(f"[SMOOTH] applied {len(blob['factors'])} factors from {factors_path}: {counts}", flush=True)
    return inference


# ----------------------------------------------------------------------------
# stages
# ----------------------------------------------------------------------------

def stage_smooth(args, benchmark_root: Path, use_pointmap: bool, qconfig, run_dir: Path, factors_path: Path) -> None:
    alpha, scope = smoothquant_settings(qconfig)
    samples = calibration_samples(benchmark_root, args)
    inference = build_inference()

    def run_samples(end_sample) -> None:
        for i, sample in enumerate(samples):
            st = time.time()
            run_one_sample(inference, benchmark_root, sample, use_pointmap)
            end_sample()
            print(f"[SMOOTH] sample {i + 1}/{len(samples)} {sample['sample_id']} ({time.time() - st:.0f}s)", flush=True)

    factors, record = sq.smooth_fp_model(inference, run_samples, alpha, scope, max_calls=args.calib_steps, log=lambda m: print(m, flush=True))
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"alpha": alpha, "scope": record["scope"], "factors": factors}, factors_path)
    write_calibration_record(run_dir / "smooth_samples.json", samples, SEED, alpha=alpha, scope=record["scope"], calib_steps=args.calib_steps)
    with open(run_dir / "smooth_record.json", "w") as f:
        json.dump(record, f, indent=1)
    s_all = torch.cat([v for v in factors.values()])
    print(f"[SMOOTH] {len(factors)} factors -> {factors_path} (s: min {s_all.min():.4g}, median {s_all.median():.4g}, max {s_all.max():.4g})", flush=True)


def _flatten_tensors(obj, out: list) -> None:
    if torch.is_tensor(obj):
        out.append(obj.detach().float().cpu())
    elif hasattr(obj, "feats") and torch.is_tensor(getattr(obj, "feats")):
        out.append(obj.feats.detach().float().cpu())
    elif isinstance(obj, dict):
        for k in sorted(obj):
            _flatten_tensors(obj[k], out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _flatten_tensors(v, out)


def _to_float(obj):
    if torch.is_tensor(obj):
        return obj.detach().float()
    if hasattr(obj, "feats") and hasattr(obj, "replace"):
        return obj.replace(obj.feats.detach().float())
    if isinstance(obj, dict):
        return {k: _to_float(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_float(v) for v in obj)
    return obj


# first block (exactness check on identical real inputs, fp32) / last block
# (end-to-end drift through the fp16 pipeline, informational) of each model
_VERIFY_BLOCKS = {
    "ss_generator": lambda m: m["ss_generator"].reverse_fn.backbone.blocks,
    "slat_generator": lambda m: m["slat_generator"].reverse_fn.backbone.blocks,
    "slat_decoder_gs": lambda m: m["slat_decoder_gs"].blocks,
    "slat_decoder_mesh": lambda m: m["slat_decoder_mesh"].blocks,
}


def _run_capturing(inference, benchmark_root: Path, sample: dict, use_pointmap: bool, first_inputs: dict | None):
    """Runs one sample; returns {model: [last-block output tensors, every call]}
    and, when `first_inputs` is a dict, fills it with {model: first call's
    (args, kwargs) of block 0}."""
    models = inference._pipeline.models
    outputs: dict[str, list] = {k: [] for k in _VERIFY_BLOCKS}
    handles = []
    for key, blocks in _VERIFY_BLOCKS.items():
        def out_hook(_m, _args, output, _key=key):
            _flatten_tensors(output, outputs[_key])
        handles.append(blocks(models)[-1].register_forward_hook(out_hook))
        if first_inputs is not None:
            def in_hook(_m, args, kwargs, _key=key):
                if _key not in first_inputs:
                    first_inputs[_key] = (args, kwargs)
            handles.append(blocks(models)[0].register_forward_pre_hook(in_hook, with_kwargs=True))
    try:
        with torch.no_grad():
            run_one_sample(inference, benchmark_root, sample, use_pointmap)
    finally:
        for h in handles:
            h.remove()
    return outputs


def _block0_fp32(inference, first_inputs: dict) -> dict[str, list[torch.Tensor]]:
    import copy

    models = inference._pipeline.models
    out = {}
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        for key, blocks in _VERIFY_BLOCKS.items():
            args, kwargs = first_inputs[key]
            block = copy.deepcopy(blocks(models)[0]).float()
            res = []
            _flatten_tensors(block(*_to_float(args), **_to_float(kwargs)), res)
            out[key] = res
            del block
    return out


def _compare(a: list[torch.Tensor], b: list[torch.Tensor]) -> dict:
    if len(a) != len(b) or any(x.shape != y.shape for x, y in zip(a, b)):
        return {"error": f"shape mismatch ({len(a)} vs {len(b)} tensors)"}
    if not a:
        return {"tensors": 0}
    max_abs = max(float((x - y).abs().max()) for x, y in zip(a, b))
    max_ref = max(float(x.abs().max()) for x in a)
    mean_abs = sum(float((x - y).abs().mean()) for x, y in zip(a, b)) / len(a)
    mean_ref = sum(float(x.abs().mean()) for x in a) / len(a)
    return {"tensors": len(a), "max_abs_diff": max_abs, "max_abs_ref": max_ref, "max_rel": max_abs / max(max_ref, 1e-12),
            "mean_abs_diff": mean_abs, "mean_rel": mean_abs / max(mean_ref, 1e-12)}


def stage_verify(args, benchmark_root: Path, use_pointmap: bool, qconfig, run_dir: Path, factors_path: Path) -> None:
    """Two checks on the first calibration sample. (1) Exactness: block 0 of
    every model, evaluated in fp32 on the same real inputs before and after
    the smoothing rewrite -- the rewrite is algebraically exact, so this
    must agree to fp32 rounding (~1e-7 for the fp32 ss_generator; the slat
    models store their weights in fp16, so W * s is rounded to fp16 and they
    agree to ~1e-4). (2) Drift: the last block's outputs over the whole
    sample; the pipeline runs under fp16 autocast and the diffusion
    trajectories amplify any rounding difference, so this is informational.
    Two references put it in scale: FP against its own rerun (the sparse
    stages are not bit-deterministic) and FP against a smooth-then-unsmooth
    round trip of itself (nothing but fp16 weight rounding changed)."""
    sample = calibration_samples(benchmark_root, args)[0]
    print(f"[VERIFY] sample {sample['sample_id']}", flush=True)
    blob = load_factors(factors_path)
    alpha, scope = smoothquant_settings(qconfig)
    inference = build_inference()
    first_inputs: dict = {}
    ref_last = _run_capturing(inference, benchmark_root, sample, use_pointmap, first_inputs)
    ref_last_again = _run_capturing(inference, benchmark_root, sample, use_pointmap, None)  # FP's own run-to-run drift
    ref_block0 = _block0_fp32(inference, first_inputs)
    counts = sq.smooth_inference(inference, blob["factors"], scope)
    print(f"[SMOOTH] applied {len(blob['factors'])} factors in place: {counts}", flush=True)
    new_block0 = _block0_fp32(inference, first_inputs)
    new_last = _run_capturing(inference, benchmark_root, sample, use_pointmap, None)
    # control: undo the smoothing (apply 1/s) -> algebraically the FP model again, carrying only the
    # fp16 rounding of the fp16-stored weights; its drift from FP is what any fp16-level change costs
    sq.smooth_inference(inference, {k: 1.0 / v for k, v in blob["factors"].items()}, scope)
    ctl_last = _run_capturing(inference, benchmark_root, sample, use_pointmap, None)
    report = {"sample_id": sample["sample_id"], "block0_fp32": {}, "last_block_e2e": {}, "last_block_fp_self": {}, "last_block_fp16_roundtrip": {}}
    fmt = lambda r, k: f"{r[k]:.2e}" if k in r else str(r.get("error", "n/a"))  # noqa: E731
    for key in _VERIFY_BLOCKS:
        r0 = report["block0_fp32"][key] = _compare(ref_block0[key], new_block0[key])
        r1 = report["last_block_e2e"][key] = _compare(ref_last[key], new_last[key])
        r2 = report["last_block_fp_self"][key] = _compare(ref_last[key], ref_last_again[key])
        r3 = report["last_block_fp16_roundtrip"][key] = _compare(ref_last[key], ctl_last[key])
        print(f"[VERIFY] {key}: block0 fp32 max rel {fmt(r0, 'max_rel')} | last block e2e ({r1.get('tensors')} tensors) "
              f"mean rel {fmt(r1, 'mean_rel')} (FP rerun: {fmt(r2, 'mean_rel')}, fp16 weight round-trip: {fmt(r3, 'mean_rel')})", flush=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "verify.json", "w") as f:
        json.dump(report, f, indent=1)


def stage_calibrate(args, benchmark_root: Path, use_pointmap: bool, qconfig, run_dir: Path, factors_path: Path) -> None:
    from ptq4sam3d.quantization.calibration import QUANT_PARAMS_KEY, calibrate_quant_model, calibration_targets, collect_quant_params
    from ptq4sam3d.quantization.quant_model import quantize_sam3d_inference

    samples = calibration_samples(benchmark_root, args)
    inference = smoothed_inference(args, qconfig, factors_path)
    quantize_sam3d_inference(inference, qconfig)
    calib_info = calibrate_quant_model(
        inference, benchmark_root, samples, use_pointmap,
        act_sample_count=len(samples), qconfig=qconfig, run_sample_fn=run_one_sample,
        calib_steps=args.calib_steps, io_cache_path=None,
    )
    assert not calib_info["clip_rho"] and not calib_info["weight_scale_diagnostics"], "no gpr state expected"
    run_dir.mkdir(parents=True, exist_ok=True)
    write_calibration_record(run_dir / "calibrate_samples.json", samples, SEED, calib_steps=args.calib_steps, factors=str(factors_path))
    state = inference._pipeline.models["ss_generator"].state_dict()
    state[QUANT_PARAMS_KEY] = collect_quant_params(calibration_targets(inference))
    path = run_dir / "calibrated_state.pt"
    torch.save(state, path)
    n = sum(len(v) for v in state[QUANT_PARAMS_KEY].values())
    print(f"[CALIBRATE] saved ss_generator's (smoothed) state + the parameters of {n} quantizers to {path}", flush=True)


def stage_infer(args, benchmark_root: Path, use_pointmap: bool, qconfig, run_dir: Path, factors_path: Path) -> None:
    from ptq4sam3d.quantization.quant_model import quantize_sam3d_inference

    inference = smoothed_inference(args, qconfig, factors_path)
    quantize_sam3d_inference(inference, qconfig)
    load_calibrated_state(inference, run_dir / "calibrated_state.pt")
    print("[INFER] SmoothQuant: calibrated weights only (no reconstruction)", flush=True)
    run_inference_on_split(inference, benchmark_root, test_samples(benchmark_root, args), use_pointmap, Path(args.out_dir))


def main() -> None:
    args = build_parser().parse_args()
    if args.stage == "infer" and not args.out_dir:
        raise SystemExit("--stage infer requires --out_dir")
    if not (0 <= args.shard_idx < args.num_shards):
        raise SystemExit("--shard_idx must be in [0, --num_shards)")
    set_random_seed(SEED)
    started = time.time()
    _, benchmark_root = resolve_benchmark_root(REPO_ROOT, args.dataset, args.data_root)
    use_pointmap = args.pointmap == "dataset"
    qconfig = load_yaml_config(Path(args.q_config).resolve())
    reject_foreign_keys(qconfig, ("a_qconfig", "w_qconfig", "smoothquant"), "SmoothQuant")
    configure_attention(qconfig)  # main code: dense attention backend, sdpa when the yaml names none; before any sam3d_objects import
    run_dir = Path(args.run_dir).resolve()
    factors_path = Path(args.factors).resolve() if args.factors else run_dir / "smooth_factors.pt"
    alpha, scope = smoothquant_settings(qconfig)
    print(f"[INFO] stage={args.stage} dataset={args.dataset} benchmark={benchmark_root} q_config={args.q_config} "
          f"alpha={alpha} scope={scope} run_dir={run_dir}", flush=True)
    fn = {"smooth": stage_smooth, "verify": stage_verify, "calibrate": stage_calibrate, "infer": stage_infer}[args.stage]
    fn(args, benchmark_root, use_pointmap, qconfig, run_dir, factors_path)
    print(f"[DONE] stage={args.stage} in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
