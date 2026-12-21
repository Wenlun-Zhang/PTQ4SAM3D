"""PTQ4DiT baseline runner (baseline/ptq4dit/README.md).

Stages, in order (every one takes --dataset D --data_root ... --q_config Q --run_dir R):
    balance    CSB + SSC balancing scales from the calibration pool -> <run_dir>/ptq4dit_factors.pt (bit-independent)
    verify     the balanced FP model reproduces the original on one sample (optional)
    calibrate  quantize the balanced model, calibrate the quantizer ranges -> <run_dir>/calibrated_state.pt
    recon      AdaRound reconstruction from the main pipeline's FP IO cache (--io_cache_path) -> <run_dir>/recon_weights/
    infer      run the reconstructed model on the test split -> <out_dir>/predictions/

The main ptq4sam3d code is used unmodified; the balancing is applied to a freshly built FP model.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

_HERE = Path(__file__).resolve()
_PKG_PARENT = _HERE.parents[4]
for p in (_PKG_PARENT, _HERE.parents[1] / "quantization", _HERE.parents[2] / "svdquant" / "quantization",
          _HERE.parents[2] / "veta" / "quantization", _HERE.parents[2] / "smoothquant" / "solver"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ptq4sam3d.solver.run_ptq4sam3d import (  # noqa: E402  (main pipeline, unmodified)
    REPO_ROOT,
    SEED,
    build_inference,
    configure_attention,
    load_boundary_masks,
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

import ptq4dit as pd4  # noqa: E402  (baseline/ptq4dit/quantization/ptq4dit.py)
from run_smoothquant import _VERIFY_BLOCKS, _block0_fp32, _compare, _run_capturing, reject_foreign_keys  # noqa: E402

STAGES = ("balance", "verify", "calibrate", "recon", "infer")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PTQ4DiT baseline for SAM 3D Objects (see module docstring).")
    p.add_argument("--stage", required=True, choices=STAGES)
    p.add_argument("--dataset", required=True, choices=list(DATASET_CHOICES))
    p.add_argument("--data_root", default=None)
    p.add_argument("--pointmap", choices=list(POINTMAP_CHOICES), default="dataset")
    p.add_argument("--q_config", required=True, help="Bit configuration yaml (baseline/ptq4dit/exp/*.yaml): a_qconfig / w_qconfig / recon for the main pipeline and the `ptq4dit:` block; nothing else (no ptq4sam3d: switches).")
    p.add_argument("--run_dir", required=True)
    p.add_argument("--factors", default=None, help="Scale file to use / write. Default <run_dir>/ptq4dit_factors.pt.")
    p.add_argument("--io_cache_path", default=None, help="recon / infer: the FP IO cache written by the main pipeline's cache stage (run_ptq4sam3d.py --stage cache; bit-independent, reused as is). Default <run_dir>.")
    p.add_argument("--sample_num", type=int, default=8)
    p.add_argument("--calib_steps", type=int, default=16, help="Kept forward calls per sample per module (main pipeline rule).")
    p.add_argument("--out_dir", default=None)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--shard_idx", type=int, default=0)
    p.add_argument("--recon_module_shards", type=int, default=1, help="recon: split the units into this many shards (balanced by cached-IO size), one process each.")
    p.add_argument("--recon_module_shard_idx", type=int, default=0)
    p.add_argument("--weights", choices=["recon", "calibrated"], default="recon", help="infer: recon = calibrated state + reconstructed checkpoints (the method); calibrated = calibrated state only (no reconstruction).")
    return p


def settings(qconfig: dict) -> dict:
    b = (qconfig or {}).get("ptq4dit", {}) or {}
    for k in ("scope", "stream", "branch_scope"):
        if k in b:
            raise SystemExit(f"ptq4dit.{k} is not a yaml setting: the coverage is hard-wired to scope={list(pd4.SCOPE)} "
                             f"stream={pd4.STREAM!r} (baseline/ptq4dit/quantization/ptq4dit.py)")
    roles = b.get("roles", list(pd4.DEFAULT_ROLES))
    if isinstance(roles, str):
        roles = [roles]
    bad = [r for r in roles if r not in pd4.ROLES]
    if bad:
        raise SystemExit(f"ptq4dit.roles: unknown {bad}; choose from {pd4.ROLES}")
    return {"roles": [str(r) for r in roles], "ssc": bool(b.get("ssc", True))}


def load_factors(path: Path, cfg: dict) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run --stage balance first (or pass --factors)")
    blob = torch.load(path, map_location="cpu")
    if sorted(blob["roles"]) != sorted(cfg["roles"]) or bool(blob["ssc"]) != cfg["ssc"]:
        raise SystemExit(f"--q_config asks for roles={cfg['roles']} ssc={cfg['ssc']} but {path} was built with roles={blob['roles']} ssc={blob['ssc']}")
    try:
        pd4.check_coverage(blob)
    except RuntimeError as e:
        raise SystemExit(str(e))
    return blob


def calibration_samples(benchmark_root: Path, args) -> list[dict]:
    return load_calibration_samples(benchmark_root, args.sample_num, seed=SEED)


def prepared_quantized_model(args, qconfig, cfg: dict, factors_path: Path):
    """FP model -> scaled weights -> main quantization -> input scales attached
    -> forward override installed."""
    from ptq4sam3d.quantization.quant_model import quantize_sam3d_inference

    blob = load_factors(factors_path, cfg)
    inference = build_inference()
    info = pd4.apply_factors_to_fp(inference, blob)
    linears = info.pop("linears")
    print(f"[PTQ4DiT] FP model prepared from {factors_path}: {info}", flush=True)
    quantize_sam3d_inference(inference, qconfig)
    att = pd4.attach_scales(inference, linears, blob)
    hashes = pd4.install_override(pd4.KNOWN_HASHES)
    print(f"[PTQ4DiT] input scales attached: {att}; override installed (main-code hashes {hashes})", flush=True)
    return inference


# ----------------------------------------------------------------------------
# stages
# ----------------------------------------------------------------------------

def stage_balance(args, benchmark_root: Path, use_pointmap: bool, qconfig, cfg: dict, run_dir: Path, factors_path: Path) -> None:
    samples = calibration_samples(benchmark_root, args)
    inference = build_inference()

    def run_samples(end_sample) -> None:
        for i, sample in enumerate(samples):
            st = time.time()
            run_one_sample(inference, benchmark_root, sample, use_pointmap)
            end_sample()
            print(f"[PTQ4DiT] sample {i + 1}/{len(samples)} {sample['sample_id']} ({time.time() - st:.0f}s)", flush=True)

    blob = pd4.build_factors(inference, run_samples, roles=cfg["roles"], ssc=cfg["ssc"],
                             max_calls=args.calib_steps, log=lambda m: print(m, flush=True))
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(blob, factors_path)
    write_calibration_record(run_dir / "balance_samples.json", samples, SEED, calib_steps=args.calib_steps,
                             **{k: str(v) for k, v in cfg.items()})
    with open(run_dir / "ptq4dit_record.json", "w") as f:
        json.dump({k: blob[k] for k in ("method", "roles", "scope", "stream", "ssc", "max_calls", "layers_by_role", "diagnostics")}, f, indent=1)
    s_all = torch.cat(list(blob["scales"].values()))
    print(f"[PTQ4DiT] {len(blob['scales'])} linears balanced ({blob['layers_by_role']}) -> {factors_path} "
          f"(s: min {s_all.min():.4g}, median {s_all.median():.4g}, max {s_all.max():.4g})", flush=True)
    print(f"[PTQ4DiT] main-code hashes for KNOWN_HASHES: {pd4.install_override()}", flush=True)


def stage_verify(args, benchmark_root: Path, use_pointmap: bool, qconfig, cfg: dict, run_dir: Path, factors_path: Path) -> None:
    """(1) block 0 of every model in fp32 on identical real inputs, FP vs the
    prepared quantized model with every quantizer disabled (scaled weights +
    runtime division must reproduce the FP block to rounding); (2) the whole
    sample, last block, with the FP-rerun reference; (3) every scale fired."""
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
    for t in pd4.scale_modules(q):
        t.calls = 0
    new_last = _run_capturing(q, benchmark_root, sample, use_pointmap, None)
    scales = pd4.scale_modules(q)
    silent = sum(1 for t in scales if t.calls == 0)
    report = {"sample_id": sample["sample_id"], "scales": len(scales), "scales_never_called": silent,
              "block0_fp32": {}, "last_block_e2e": {}, "last_block_fp_self": {}}
    fmt = lambda r, k: f"{r[k]:.2e}" if k in r else str(r.get("error", "n/a"))  # noqa: E731
    for key in _VERIFY_BLOCKS:
        if key not in new_block0:
            continue
        r0 = report["block0_fp32"][key] = _compare(ref_block0[key], new_block0[key])
        r1 = report["last_block_e2e"][key] = _compare(ref_last[key], new_last[key])
        r2 = report["last_block_fp_self"][key] = _compare(ref_last[key], ref_again[key])
        print(f"[VERIFY] {key}: block0 fp32 max rel {fmt(r0, 'max_rel')} | last block e2e ({r1.get('tensors')} tensors) "
              f"mean rel {fmt(r1, 'mean_rel')} (FP rerun: {fmt(r2, 'mean_rel')})", flush=True)
    print(f"[VERIFY] input scales: {len(scales)}, never called: {silent}", flush=True)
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
    assert not calib_info["clip_rho"] and not calib_info["weight_scale_diagnostics"], "no gpr state expected"
    run_dir.mkdir(parents=True, exist_ok=True)
    write_calibration_record(run_dir / "calibrate_samples.json", samples, SEED, calib_steps=args.calib_steps, factors=str(factors_path))
    state = inference._pipeline.models["ss_generator"].state_dict()
    state[QUANT_PARAMS_KEY] = collect_quant_params(calibration_targets(inference))
    path = run_dir / "calibrated_state.pt"
    torch.save(state, path)
    n = sum(len(v) for v in state[QUANT_PARAMS_KEY].values())
    print(f"[CALIBRATE] saved ss_generator's state (scaled weights) + the parameters of {n} quantizers to {path}", flush=True)


def io_cache_dir(args, run_dir: Path) -> Path:
    """The FP IO cache the reconstruction reads: `--io_cache_path` (the main
    pipeline's cache directory, `run_ptq4sam3d.py --stage cache`) or, when
    not given, the run directory itself."""
    path = Path(args.io_cache_path).resolve() if args.io_cache_path else run_dir
    if not (path / "modules").is_dir() or not (path / "metadata.json").exists():
        raise SystemExit(f"{path}: no FP IO cache here (expected modules/ and metadata.json); "
                         "pass the main pipeline's cache directory with --io_cache_path")
    return path


def stage_recon(args, benchmark_root: Path, use_pointmap: bool, qconfig, cfg: dict, run_dir: Path, factors_path: Path) -> None:
    """The main pipeline's stage_recon body on the prepared (balanced) model."""
    from ptq4sam3d.solver.recon import (
        estimate_module_cost,
        iter_reconstruction_module_names,
        partition_modules_by_cost,
        run_reconstruction,
    )

    io_cache_path = io_cache_dir(args, run_dir)
    inference = prepared_quantized_model(args, qconfig, cfg, factors_path)
    load_calibrated_state(inference, run_dir / "calibrated_state.pt")
    every_name = iter_reconstruction_module_names(inference)
    module_subset = None  # every unit
    if args.recon_module_shards > 1:
        costs = {name: estimate_module_cost(io_cache_path, name) for name in every_name}
        module_subset = partition_modules_by_cost(every_name, costs, args.recon_module_shards)[args.recon_module_shard_idx]
        print(f"[RECON] module shard {args.recon_module_shard_idx + 1}/{args.recon_module_shards}: {len(module_subset)}/{len(every_name)} units, "
              f"cached IO {sum(costs[n] for n in module_subset) / 1e9:.2f} GB", flush=True)
    print("[RECON] PTQ4DiT: AdaRound reconstruction of the balanced quantized units (teacher: the FP IO cache; the division x / s sits inside every balanced layer)", flush=True)
    run_reconstruction(
        quant_inference=inference,
        qconfig=qconfig,
        io_cache_path=io_cache_path,
        module_names=module_subset,
        recon_weights_path=run_dir / "recon_weights",
        train_missing=True,
        gpr_masks=load_boundary_masks(qconfig, io_cache_path),
    )
    print(f"[RECON] done; checkpoints under {run_dir / 'recon_weights'}", flush=True)


def stage_infer(args, benchmark_root: Path, use_pointmap: bool, qconfig, cfg: dict, run_dir: Path, factors_path: Path) -> None:
    inference = prepared_quantized_model(args, qconfig, cfg, factors_path)
    load_calibrated_state(inference, run_dir / "calibrated_state.pt")
    if args.weights == "recon":
        from ptq4sam3d.solver.recon import run_reconstruction

        run_reconstruction(  # every unit must have a checkpoint (the main stage_infer's call)
            quant_inference=inference,
            qconfig=qconfig,
            io_cache_path=io_cache_dir(args, run_dir),
            module_names=None,
            recon_weights_path=run_dir / "recon_weights",
            train_missing=False,
            gpr_masks=None,
        )
        print("[INFER] PTQ4DiT: CSB + SSC scaled linears, calibrated + reconstructed (AdaRound) weights", flush=True)
    else:
        print("[INFER] PTQ4DiT: CSB + SSC scaled linears, calibrated weights only (no reconstruction)", flush=True)
    run_inference_on_split(inference, benchmark_root, test_samples(benchmark_root, args), use_pointmap, Path(args.out_dir))


def main() -> None:
    args = build_parser().parse_args()
    if args.stage == "infer" and not args.out_dir:
        raise SystemExit("--stage infer requires --out_dir")
    if not (0 <= args.shard_idx < args.num_shards):
        raise SystemExit("--shard_idx must be in [0, --num_shards)")
    if not (0 <= args.recon_module_shard_idx < args.recon_module_shards):
        raise SystemExit("--recon_module_shard_idx must be in [0, --recon_module_shards)")
    set_random_seed(SEED)
    started = time.time()
    _, benchmark_root = resolve_benchmark_root(REPO_ROOT, args.dataset, args.data_root)
    use_pointmap = args.pointmap == "dataset"
    qconfig = load_yaml_config(Path(args.q_config).resolve())
    reject_foreign_keys(qconfig, ("a_qconfig", "w_qconfig", "recon", "ptq4dit"), "PTQ4DiT")
    configure_attention(qconfig)  # main code: dense attention backend; sdpa when the yaml names none
    cfg = settings(qconfig)
    run_dir = Path(args.run_dir).resolve()
    factors_path = Path(args.factors).resolve() if args.factors else run_dir / "ptq4dit_factors.pt"
    print(f"[INFO] stage={args.stage} dataset={args.dataset} q_config={args.q_config} ptq4dit={cfg} run_dir={run_dir}", flush=True)
    fn = {"balance": stage_balance, "verify": stage_verify, "calibrate": stage_calibrate, "recon": stage_recon, "infer": stage_infer}[args.stage]
    fn(args, benchmark_root, use_pointmap, qconfig, cfg, run_dir, factors_path)
    print(f"[DONE] stage={args.stage} in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
