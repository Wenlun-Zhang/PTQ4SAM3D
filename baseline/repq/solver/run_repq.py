from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

_HERE = Path(__file__).resolve()
_PKG_PARENT = _HERE.parents[4]
for p in (_PKG_PARENT, _HERE.parents[1] / "quantization", _HERE.parents[2] / "smoothquant" / "solver"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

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

import repq  # noqa: E402  (baseline/repq/quantization/repq.py)
from run_smoothquant import _VERIFY_BLOCKS, _block0_fp32, _compare, _run_capturing, reject_foreign_keys  # noqa: E402

STAGES = ("factors", "verify", "calibrate", "infer")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="RepQ-ViT baseline for SAM 3D Objects (see module docstring).")
    p.add_argument("--stage", required=True, choices=STAGES)
    p.add_argument("--dataset", required=True, choices=list(DATASET_CHOICES))
    p.add_argument("--data_root", default=None)
    p.add_argument("--pointmap", choices=list(POINTMAP_CHOICES), default="dataset")
    p.add_argument("--q_config", required=True, help="Bit configuration yaml (baseline/repq/exp/*.yaml): a_qconfig / w_qconfig for the main quantizers and the `repq:` block; nothing else (no ptq4sam3d: switches).")
    p.add_argument("--run_dir", required=True, help="Working directory of this bit configuration (factors, calibrated state).")
    p.add_argument("--sample_num", type=int, default=8)
    p.add_argument("--calib_steps", type=int, default=16, help="Kept forward calls per sample per module (main pipeline rule).")
    p.add_argument("--out_dir", default=None)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--shard_idx", type=int, default=0)
    return p


def settings(qconfig: dict) -> dict:
    b = (qconfig or {}).get("repq", {}) or {}
    scope = b.get("scope", "all")
    if isinstance(scope, str) and scope != "all":
        scope = [scope]
    return {"scope": scope, "bit": int(qconfig["a_qconfig"]["bit"])}


def calibration_samples(benchmark_root: Path, args) -> list[dict]:
    return load_calibration_samples(benchmark_root, args.sample_num, seed=SEED)


def load_factors(run_dir: Path, cfg: dict) -> dict:
    path = run_dir / "repq_factors.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run --stage factors first")
    blob = torch.load(path, map_location="cpu")
    if blob["bit"] != cfg["bit"]:
        raise SystemExit(f"{path} was built for A{blob['bit']} but --q_config asks for A{cfg['bit']}")
    return blob


def reparam_inference(run_dir: Path, cfg: dict):
    blob = load_factors(run_dir, cfg)
    inference = build_inference()
    counts = repq.apply_saved(inference, blob)
    print(f"[REPQ] applied {len(blob['factors'])} groups from {run_dir / 'repq_factors.pt'}: {counts}", flush=True)
    return inference


# ----------------------------------------------------------------------------
# stages
# ----------------------------------------------------------------------------

def stage_factors(args, benchmark_root: Path, use_pointmap: bool, qconfig, cfg: dict, run_dir: Path) -> None:
    samples = calibration_samples(benchmark_root, args)
    inference = build_inference()

    def run_samples(end_sample) -> None:
        for i, sample in enumerate(samples):
            st = time.time()
            run_one_sample(inference, benchmark_root, sample, use_pointmap)
            end_sample()
            print(f"[REPQ] sample {i + 1}/{len(samples)} {sample['sample_id']} ({time.time() - st:.0f}s)", flush=True)

    factors, record = repq.reparam_fp_model(inference, run_samples, bit=cfg["bit"], scope=cfg["scope"], max_calls=args.calib_steps,
                                            log=lambda m: print(m, flush=True))
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"bit": cfg["bit"], "scope": record["scope"], "factors": factors}, run_dir / "repq_factors.pt")
    write_calibration_record(run_dir / "factors_samples.json", samples, SEED, calib_steps=args.calib_steps, bit=cfg["bit"])
    with open(run_dir / "repq_record.json", "w") as f:
        json.dump(record, f, indent=1)
    print(f"[REPQ] factors -> {run_dir / 'repq_factors.pt'}", flush=True)


def stage_verify(args, benchmark_root: Path, use_pointmap: bool, qconfig, cfg: dict, run_dir: Path) -> None:
    """Block 0 of every model in fp32 on identical real inputs, FP vs
    reparameterized FP (must agree to fp32 / fp16-weight rounding), plus the
    end-to-end drift references used for SmoothQuant."""
    sample = calibration_samples(benchmark_root, args)[0]
    print(f"[VERIFY] sample {sample['sample_id']}", flush=True)
    blob = load_factors(run_dir, cfg)
    inference = build_inference()
    first_inputs: dict = {}
    ref_last = _run_capturing(inference, benchmark_root, sample, use_pointmap, first_inputs)
    ref_again = _run_capturing(inference, benchmark_root, sample, use_pointmap, None)
    ref_block0 = _block0_fp32(inference, first_inputs)
    counts = repq.apply_saved(inference, blob)
    print(f"[REPQ] applied in place: {counts}", flush=True)
    new_block0 = _block0_fp32(inference, first_inputs)
    new_last = _run_capturing(inference, benchmark_root, sample, use_pointmap, None)
    report = {"sample_id": sample["sample_id"], "block0_fp32": {}, "last_block_e2e": {}, "last_block_fp_self": {}}
    fmt = lambda r, k: f"{r[k]:.2e}" if k in r else str(r.get("error", "n/a"))  # noqa: E731
    for key in _VERIFY_BLOCKS:
        r0 = report["block0_fp32"][key] = _compare(ref_block0[key], new_block0[key])
        r1 = report["last_block_e2e"][key] = _compare(ref_last[key], new_last[key])
        r2 = report["last_block_fp_self"][key] = _compare(ref_last[key], ref_again[key])
        print(f"[VERIFY] {key}: block0 fp32 max rel {fmt(r0, 'max_rel')} | last block e2e ({r1.get('tensors')} tensors) "
              f"mean rel {fmt(r1, 'mean_rel')} (FP rerun: {fmt(r2, 'mean_rel')})", flush=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "verify.json", "w") as f:
        json.dump(report, f, indent=1)


def stage_calibrate(args, benchmark_root: Path, use_pointmap: bool, qconfig, cfg: dict, run_dir: Path) -> None:
    from ptq4sam3d.quantization.calibration import QUANT_PARAMS_KEY, calibrate_quant_model, calibration_targets, collect_quant_params
    from ptq4sam3d.quantization.quant_model import quantize_sam3d_inference

    samples = calibration_samples(benchmark_root, args)
    inference = reparam_inference(run_dir, cfg)
    quantize_sam3d_inference(inference, qconfig)
    calib_info = calibrate_quant_model(
        inference, benchmark_root, samples, use_pointmap,
        act_sample_count=len(samples), qconfig=qconfig, run_sample_fn=run_one_sample,
        calib_steps=args.calib_steps, io_cache_path=None,
    )
    assert not calib_info["clip_rho"] and not calib_info["weight_scale_diagnostics"]
    write_calibration_record(run_dir / "calibrate_samples.json", samples, SEED, calib_steps=args.calib_steps)
    state = inference._pipeline.models["ss_generator"].state_dict()
    state[QUANT_PARAMS_KEY] = collect_quant_params(calibration_targets(inference))
    path = run_dir / "calibrated_state.pt"
    torch.save(state, path)
    n = sum(len(v) for v in state[QUANT_PARAMS_KEY].values())
    print(f"[CALIBRATE] saved ss_generator's (reparameterized) state + the parameters of {n} quantizers to {path}", flush=True)


def stage_infer(args, benchmark_root: Path, use_pointmap: bool, qconfig, cfg: dict, run_dir: Path) -> None:
    from ptq4sam3d.quantization.quant_model import quantize_sam3d_inference

    inference = reparam_inference(run_dir, cfg)
    quantize_sam3d_inference(inference, qconfig)
    load_calibrated_state(inference, run_dir / "calibrated_state.pt")
    print("[INFER] RepQ-ViT: calibrated weights only (no reconstruction)", flush=True)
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
    reject_foreign_keys(qconfig, ("a_qconfig", "w_qconfig", "repq"), "RepQ-ViT")
    configure_attention(qconfig)  # main code: dense attention backend, sdpa when the yaml names none
    cfg = settings(qconfig)
    run_dir = Path(args.run_dir).resolve()
    print(f"[INFO] stage={args.stage} dataset={args.dataset} q_config={args.q_config} repq={cfg} run_dir={run_dir}", flush=True)
    fn = {"factors": stage_factors, "verify": stage_verify, "calibrate": stage_calibrate, "infer": stage_infer}[args.stage]
    fn(args, benchmark_root, use_pointmap, qconfig, cfg, run_dir)
    print(f"[DONE] stage={args.stage} in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
