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

import gptq  # noqa: E402  (baseline/svdquant/quantization/gptq.py)
import svdquant as sv  # noqa: E402  (baseline/svdquant/quantization/svdquant.py)
from run_smoothquant import _VERIFY_BLOCKS, _block0_fp32, _compare, _run_capturing, reject_foreign_keys  # noqa: E402

STAGES = ("svd", "verify", "calibrate", "infer")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SVDQuant baseline for SAM 3D Objects (see module docstring).")
    p.add_argument("--stage", required=True, choices=STAGES)
    p.add_argument("--dataset", required=True, choices=list(DATASET_CHOICES))
    p.add_argument("--data_root", default=None)
    p.add_argument("--pointmap", choices=list(POINTMAP_CHOICES), default="dataset")
    p.add_argument("--q_config", required=True, help="Bit configuration yaml (baseline/svdquant/exp/*.yaml): a_qconfig / w_qconfig for the main quantizers and the `svdquant:` block (rank, alpha, residual, scope).")
    p.add_argument("--run_dir", required=True)
    p.add_argument("--factors", default=None, help="Factor file to use / write. Default <run_dir>/svd_factors.pt.")
    p.add_argument("--sample_num", type=int, default=8)
    p.add_argument("--calib_steps", type=int, default=16, help="Kept forward calls per sample per module (main pipeline rule).")
    p.add_argument("--out_dir", default=None)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--shard_idx", type=int, default=0)
    return p


def settings(qconfig: dict) -> dict:
    b = (qconfig or {}).get("svdquant", {}) or {}
    stale = [k for k in ("scope", "branch_scope", "branch_layers") if k in b]
    if stale:
        raise SystemExit(f"svdquant.{stale}: the coverage is fixed in the pipeline (smoothing: all models; low-rank branch: {list(sv.COSTLY_SCOPE)} at CSR's positions), remove the key(s)")
    scope = "all"  # smoothing folds + GPTQ: every quantized linear
    residual = str(b.get("residual", "gptq"))
    if residual not in ("rtn", "gptq"):
        raise SystemExit(f"svdquant.residual must be rtn or gptq, got {residual!r}")
    g = b.get("gptq", {}) or {}
    dt = str(b.get("lowrank_dtype", "fp16"))
    branch_scope, branch_layers = list(sv.COSTLY_SCOPE), sv.COSTLY_LAYERS  # the low-rank branch (inference cost): fixed rule, see svdquant.py
    return {"rank": int(b.get("rank", 32)), "alpha": float(b.get("alpha", 0.5)), "scope": scope, "branch_scope": branch_scope, "branch_layers": branch_layers, "residual": residual,
            "smooth_out": bool(b.get("smooth_out_proj", True)),
            "factor_dtype": {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dt],
            "gptq": {"block_size": int(g.get("block_size", 128)), "damp": float(g.get("damp", 0.01)), "act_order": bool(g.get("act_order", False))}}


def load_factors(path: Path, cfg: dict) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run --stage svd first (or pass --factors)")
    blob = torch.load(path, map_location="cpu")
    for k in ("rank", "alpha", "smooth_out"):
        if blob[k] != cfg[k]:
            raise SystemExit(f"--q_config asks for {k}={cfg[k]} but {path} was built with {k}={blob[k]}")
    want = sorted(sv.ALL_SCOPES) if cfg["branch_scope"] in ("all", None) else sorted(cfg["branch_scope"])
    if sorted(blob.get("branch_scope", blob["scope"])) != want:
        raise SystemExit(f"{path} was built with branch_scope={blob.get('branch_scope', blob['scope'])}, the pipeline's rule is {cfg['branch_scope']} (a factor file of the former full-coverage run?)")
    if blob.get("branch_layers", "all") != cfg["branch_layers"]:
        raise SystemExit(f"{path} was built with branch_layers={blob.get('branch_layers', 'all')}, the pipeline's rule is {cfg['branch_layers']} (a factor file of the former full-coverage run?)")
    return blob


def calibration_samples(benchmark_root: Path, args) -> list[dict]:
    return load_calibration_samples(benchmark_root, args.sample_num, seed=SEED)


def prepared_quantized_model(args, qconfig, cfg: dict, factors_path: Path):
    """FP model -> folds + residual weights -> main quantization -> low-rank
    branches attached -> forward override installed."""
    from ptq4sam3d.quantization.quant_model import quantize_sam3d_inference

    blob = load_factors(factors_path, cfg)
    inference = build_inference()
    info = sv.apply_factors_to_fp(inference, blob)
    linears = info.pop("linears")
    print(f"[SVD] FP model prepared from {factors_path}: {info}", flush=True)
    quantize_sam3d_inference(inference, qconfig)
    att = sv.attach_lowrank(inference, linears, blob["lowrank"], blob.get("branch_scope", blob["scope"]))
    hashes = sv.install_override(sv.KNOWN_HASHES)
    print(f"[SVD] low-rank branches attached: {att}; override installed (main-code hashes {hashes})", flush=True)
    return inference


# ----------------------------------------------------------------------------
# stages
# ----------------------------------------------------------------------------

def stage_svd(args, benchmark_root: Path, use_pointmap: bool, qconfig, cfg: dict, run_dir: Path, factors_path: Path) -> None:
    samples = calibration_samples(benchmark_root, args)
    inference = build_inference()

    def run_samples(end_sample) -> None:
        for i, sample in enumerate(samples):
            st = time.time()
            run_one_sample(inference, benchmark_root, sample, use_pointmap)
            end_sample()
            print(f"[SVD] sample {i + 1}/{len(samples)} {sample['sample_id']} ({time.time() - st:.0f}s)", flush=True)

    blob = sv.build_factors(inference, run_samples, alpha=cfg["alpha"], rank=cfg["rank"], scope=cfg["scope"],
                            smooth_out=cfg["smooth_out"], max_calls=args.calib_steps, factor_dtype=cfg["factor_dtype"],
                            branch_scope=cfg["branch_scope"], branch_layers=cfg["branch_layers"], log=lambda m: print(m, flush=True))
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(blob, factors_path)
    write_calibration_record(run_dir / "svd_samples.json", samples, SEED, calib_steps=args.calib_steps, **{k: str(v) for k, v in cfg.items()})
    with open(run_dir / "svd_record.json", "w") as f:
        json.dump({k: blob[k] for k in ("alpha", "rank", "scope", "branch_scope", "branch_layers", "smooth_out", "max_calls", "factor_dtype", "stats", "calls")}, f, indent=1)
    n_par = sum(v["L1"].numel() + v["L2"].numel() for v in blob["lowrank"].values())
    n_w = 0  # effective-bits bookkeeping needs the residual sizes: L1 rows x L2 cols
    for v in blob["lowrank"].values():
        n_w += v["L1"].shape[0] * v["L2"].shape[1]
    print(f"[SVD] {len(blob['lowrank'])} linears decomposed -> {factors_path}; low-rank params {n_par / 1e6:.2f} M "
          f"= {100 * n_par / n_w:.2f} % of the decomposed weights (16-bit: +{16 * n_par / n_w:.3f} bits/weight on average)", flush=True)
    print(f"[SVD] main-code hashes for KNOWN_HASHES: {sv.install_override()}", flush=True)


def stage_verify(args, benchmark_root: Path, use_pointmap: bool, qconfig, cfg: dict, run_dir: Path, factors_path: Path) -> None:
    """(1) block 0 of every model in fp32 on identical real inputs, FP vs the
    prepared quantized model with every quantizer disabled (smoothing folds +
    residual + low-rank branch must reproduce Ŵ); (2) the whole sample, last
    block, with FP-rerun and fp16 round-trip references as in SmoothQuant;
    (3) every low-rank branch fired."""
    from ptq4sam3d.quantization.calibration import calibration_targets
    from ptq4sam3d.quantization.state import disable_all

    sample = calibration_samples(benchmark_root, args)[0]
    print(f"[VERIFY] sample {sample['sample_id']}", flush=True)
    fp = build_inference()
    first_inputs: dict = {}
    ref_last = _run_capturing(fp, benchmark_root, sample, use_pointmap, first_inputs)
    ref_again = _run_capturing(fp, benchmark_root, sample, use_pointmap, None)
    ref_block0 = _block0_fp32(fp, first_inputs)
    del fp
    torch.cuda.empty_cache()
    q = prepared_quantized_model(args, qconfig, cfg, factors_path)
    disable_all(calibration_targets(q))
    new_block0 = _block0_fp32(q, first_inputs)
    for lr in sv.lowrank_modules(q):
        lr.calls = 0
    new_last = _run_capturing(q, benchmark_root, sample, use_pointmap, None)
    branches = sv.lowrank_modules(q)
    silent = sum(1 for b in branches if b.calls == 0)
    report = {"sample_id": sample["sample_id"], "branches": len(branches), "branches_never_called": silent,
              "block0_fp32": {}, "last_block_e2e": {}, "last_block_fp_self": {}}
    fmt = lambda r, k: f"{r[k]:.2e}" if k in r else str(r.get("error", "n/a"))  # noqa: E731
    for key in _VERIFY_BLOCKS:
        r0 = report["block0_fp32"][key] = _compare(ref_block0[key], new_block0[key])
        r1 = report["last_block_e2e"][key] = _compare(ref_last[key], new_last[key])
        r2 = report["last_block_fp_self"][key] = _compare(ref_last[key], ref_again[key])
        print(f"[VERIFY] {key}: block0 fp32 max rel {fmt(r0, 'max_rel')} | last block e2e ({r1.get('tensors')} tensors) "
              f"mean rel {fmt(r1, 'mean_rel')} (FP rerun: {fmt(r2, 'mean_rel')})", flush=True)
    print(f"[VERIFY] low-rank branches: {len(branches)}, never called: {silent}", flush=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "verify.json", "w") as f:
        json.dump(report, f, indent=1)


def stage_calibrate(args, benchmark_root: Path, use_pointmap: bool, qconfig, cfg: dict, run_dir: Path, factors_path: Path) -> None:
    from ptq4sam3d.quantization.calibration import QUANT_PARAMS_KEY, calibrate_quant_model, calibration_targets, collect_quant_params

    samples = calibration_samples(benchmark_root, args)
    inference = prepared_quantized_model(args, qconfig, cfg, factors_path)
    calib_info = calibrate_quant_model(
        inference, benchmark_root, samples, use_pointmap,
        act_sample_count=len(samples), qconfig=qconfig, run_sample_fn=run_one_sample,
        calib_steps=args.calib_steps, io_cache_path=None,
    )
    assert not calib_info["clip_rho"] and not calib_info["weight_scale_diagnostics"]
    run_dir.mkdir(parents=True, exist_ok=True)
    if cfg["residual"] == "gptq":
        from ptq4sam3d.quantization.state import disable_all, enable_quantization

        targets = calibration_targets(inference)
        disable_all(targets)  # Hessians on the unquantized smoothed inputs
        calls = gptq.count_calls(inference, lambda: run_one_sample(inference, benchmark_root, samples[0], use_pointmap))

        def run_samples(end_sample) -> None:
            for i, sample in enumerate(samples):
                st = time.time()
                run_one_sample(inference, benchmark_root, sample, use_pointmap)
                end_sample()
                print(f"[GPTQ] sample {i + 1}/{len(samples)} {sample['sample_id']} ({time.time() - st:.0f}s)", flush=True)

        hessians = gptq.collect_hessians(inference, run_samples, calls, max_calls=args.calib_steps, log=lambda m: print(m, flush=True))
        diag = gptq.run_gptq(inference, hessians, **cfg["gptq"], log=lambda m: print(m, flush=True))
        del hessians
        torch.cuda.empty_cache()
        with open(run_dir / "gptq_diagnostics.json", "w") as f:
            json.dump(diag, f, indent=1)
        torch.save(gptq.nonss_weights(inference), run_dir / "gptq_weights_nonss.pt")
        disable_all(targets)
        enable_quantization(targets)
    write_calibration_record(run_dir / "calibrate_samples.json", samples, SEED, calib_steps=args.calib_steps, factors=str(factors_path),
                             residual=cfg["residual"], **({"gptq": cfg["gptq"]} if cfg["residual"] == "gptq" else {}))
    state = inference._pipeline.models["ss_generator"].state_dict()
    state[QUANT_PARAMS_KEY] = collect_quant_params(calibration_targets(inference))
    path = run_dir / "calibrated_state.pt"
    torch.save(state, path)
    n = sum(len(v) for v in state[QUANT_PARAMS_KEY].values())
    print(f"[CALIBRATE] saved ss_generator's state (residual weights + low-rank buffers) + the parameters of {n} quantizers to {path}", flush=True)


def stage_infer(args, benchmark_root: Path, use_pointmap: bool, qconfig, cfg: dict, run_dir: Path, factors_path: Path) -> None:
    inference = prepared_quantized_model(args, qconfig, cfg, factors_path)
    load_calibrated_state(inference, run_dir / "calibrated_state.pt")
    if cfg["residual"] == "gptq":
        n = gptq.load_nonss_weights(inference, torch.load(run_dir / "gptq_weights_nonss.pt", map_location="cpu"))
        print(f"[INFER] GPTQ residual weights restored for {n} non-ss layers (ss_generator's came with the calibrated state)", flush=True)
    print(f"[INFER] SVDQuant: calibrated residual weights ({cfg['residual']}, no reconstruction) + 16-bit low-rank branches", flush=True)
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
    reject_foreign_keys(qconfig, ("a_qconfig", "w_qconfig", "svdquant"), "SVDQuant")
    configure_attention(qconfig)  # main code: dense attention backend, sdpa when the yaml names none
    cfg = settings(qconfig)
    run_dir = Path(args.run_dir).resolve()
    factors_path = Path(args.factors).resolve() if args.factors else run_dir / "svd_factors.pt"
    print(f"[INFO] stage={args.stage} dataset={args.dataset} q_config={args.q_config} svdquant={ {k: str(v) for k, v in cfg.items()} } run_dir={run_dir}", flush=True)
    fn = {"svd": stage_svd, "verify": stage_verify, "calibrate": stage_calibrate, "infer": stage_infer}[args.stage]
    fn(args, benchmark_root, use_pointmap, qconfig, cfg, run_dir, factors_path)
    print(f"[DONE] stage={args.stage} in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
