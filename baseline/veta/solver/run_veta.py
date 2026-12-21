"""VETA-DiT baseline runner (see ../quantization/veta.py and ../README.md):
the main pipeline's stages on an FP model whose quantized linears carry a
per-linear scaling + KLT-Hadamard rotation (weights rotated offline, inputs
rotated at runtime before the activation quantizer). Main code imported,
never edited; the two forward paths of the main quantized layers are
overridden in this process only (as the SVDQuant baseline does).

    run_veta.py --stage transform --dataset D --q_config Q --run_dir R   # m + T per linear (bit-independent)
    run_veta.py --stage verify    --dataset D --q_config Q --run_dir R   # exactness + transform coverage on one sample
    run_veta.py --stage calibrate --dataset D --q_config Q --run_dir R   # weight ranges (+ GPTQ) on the rotated weights
    run_veta.py --stage infer     --dataset D --q_config Q --run_dir R --out_dir O [--num_shards N --shard_idx k]

Files under --run_dir:
    veta_factors.pt       m / T per quantized linear, incoherence records, settings   (transform)
    veta_record.json      settings, per-linear diagnostics, incoherence weights        (transform)
    verify.json           (verify)
    calibrated_state.pt   ss_generator state (rotated weights) + quantizer params      (calibrate)
    gptq_weights_nonss.pt GPTQ weights of the other models                             (calibrate, weights: gptq)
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
          _HERE.parents[2] / "smoothquant" / "solver"):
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
import veta as vt  # noqa: E402  (baseline/veta/quantization/veta.py)
from run_smoothquant import _VERIFY_BLOCKS, _block0_fp32, _compare, _run_capturing, reject_foreign_keys  # noqa: E402

STAGES = ("transform", "verify", "calibrate", "infer")
_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="VETA-DiT baseline for SAM 3D Objects (see module docstring).")
    p.add_argument("--stage", required=True, choices=STAGES)
    p.add_argument("--dataset", required=True, choices=list(DATASET_CHOICES))
    p.add_argument("--data_root", default=None)
    p.add_argument("--pointmap", choices=list(POINTMAP_CHOICES), default="dataset")
    p.add_argument("--q_config", required=True, help="Bit configuration yaml (baseline/veta/exp/*.yaml): a_qconfig / w_qconfig for the main quantizers and the `veta:` block.")
    p.add_argument("--run_dir", required=True)
    p.add_argument("--factors", default=None, help="Factor file to use / write. Default <run_dir>/veta_factors.pt.")
    p.add_argument("--sample_num", type=int, default=8)
    p.add_argument("--calib_steps", type=int, default=16, help="Kept forward calls per sample per module (main pipeline rule).")
    p.add_argument("--buffer_gb", type=float, default=None, help="transform: GPU budget for the pass-2 buffers (default veta.buffer_gb or 12).")
    p.add_argument("--out_dir", default=None)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--shard_idx", type=int, default=0)
    return p


def settings(qconfig: dict) -> dict:
    b = (qconfig or {}).get("veta", {}) or {}
    stale = [k for k in ("scope", "layers") if k in b]
    if stale:
        raise SystemExit(f"veta.{stale}: the coverage is fixed in the pipeline (scaling + rotation: {list(vt.COSTLY_SCOPE)} at CSR's positions; GPTQ: every quantized linear), remove the key(s)")
    scope, layers = list(vt.COSTLY_SCOPE), vt.COSTLY_LAYERS  # fixed rule, see svdquant.py
    weights = str(b.get("weights", "gptq"))
    if weights not in ("rtn", "gptq"):
        raise SystemExit(f"veta.weights must be rtn or gptq, got {weights!r}")
    g = b.get("gptq", {}) or {}
    return {"alpha": float(b.get("alpha", 0.5)), "kappa": float(b.get("kappa", 1.0)), "scope": scope, "layers": layers, "weights": weights,
            "hadamard_seed": int(b.get("hadamard_seed", 0)), "factor_dtype": _DTYPES[str(b.get("factor_dtype", "fp16"))],
            "buffer_gb": float(b.get("buffer_gb", 12.0)),
            "gptq": {"block_size": int(g.get("block_size", 128)), "damp": float(g.get("damp", 0.01)), "act_order": bool(g.get("act_order", False))}}


def load_factors(path: Path, cfg: dict) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run --stage transform first (or pass --factors)")
    blob = torch.load(path, map_location="cpu")
    for k in ("alpha", "kappa", "hadamard_seed"):
        if blob[k] != cfg[k]:
            raise SystemExit(f"--q_config asks for {k}={cfg[k]} but {path} was built with {k}={blob[k]}")
    if blob["factor_dtype"] != str(cfg["factor_dtype"]):
        raise SystemExit(f"--q_config asks for factor_dtype={cfg['factor_dtype']} but {path} holds {blob['factor_dtype']}")
    if blob.get("layers", "all") != cfg["layers"] or sorted(blob["scope"]) != sorted(vt.ALL_SCOPES if cfg["scope"] in ("all", None) else cfg["scope"]):
        raise SystemExit(f"{path} was built with scope={blob['scope']} layers={blob.get('layers', 'all')}, the pipeline's rule is scope={cfg['scope']} layers={cfg['layers']} (a factor file of the former full-coverage run?)")
    return blob


def calibration_samples(benchmark_root: Path, args) -> list[dict]:
    return load_calibration_samples(benchmark_root, args.sample_num, seed=SEED)


def prepared_quantized_model(args, qconfig, cfg: dict, factors_path: Path):
    """FP model -> rotated weights -> main quantization -> input transforms
    attached -> forward override installed."""
    from ptq4sam3d.quantization.quant_model import quantize_sam3d_inference

    blob = load_factors(factors_path, cfg)
    inference = build_inference()
    info = vt.apply_factors_to_fp(inference, blob)
    linears = info.pop("linears")
    print(f"[VETA] FP model prepared from {factors_path}: {info}", flush=True)
    quantize_sam3d_inference(inference, qconfig)
    att = vt.attach_transforms(inference, linears, blob)
    hashes = vt.install_override(vt.KNOWN_HASHES)
    print(f"[VETA] input transforms attached: {att}; override installed (main-code hashes {hashes})", flush=True)
    return inference


# ----------------------------------------------------------------------------
# stages
# ----------------------------------------------------------------------------

def stage_transform(args, benchmark_root: Path, use_pointmap: bool, qconfig, cfg: dict, run_dir: Path, factors_path: Path) -> None:
    samples = calibration_samples(benchmark_root, args)
    inference = build_inference()
    budget = (args.buffer_gb if args.buffer_gb is not None else cfg["buffer_gb"]) * 2**30

    def run_samples(end_sample) -> None:
        for i, sample in enumerate(samples):
            st = time.time()
            run_one_sample(inference, benchmark_root, sample, use_pointmap)
            end_sample()
            print(f"[VETA] sample {i + 1}/{len(samples)} {sample['sample_id']} ({time.time() - st:.0f}s)", flush=True)

    blob = vt.build_factors(inference, run_samples, alpha=cfg["alpha"], kappa=cfg["kappa"], scope=cfg["scope"],
                            max_calls=args.calib_steps, hadamard_seed=cfg["hadamard_seed"], budget_bytes=budget,
                            factor_dtype=cfg["factor_dtype"], layers=cfg["layers"], log=lambda m: print(m, flush=True))
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(blob, factors_path)
    write_calibration_record(run_dir / "transform_samples.json", samples, SEED, calib_steps=args.calib_steps,
                             **{k: str(v) for k, v in cfg.items()})
    with open(run_dir / "veta_record.json", "w") as f:
        json.dump({k: blob[k] for k in ("alpha", "kappa", "max_calls", "hadamard_seed", "scope", "layers", "factor_dtype", "diagnostics", "incoherence")}, f, indent=1)
    n_t = sum(t.numel() for t in blob["rotations"].values())
    print(f"[VETA] {len(blob['rotations'])} linears transformed -> {factors_path}; rotation matrices {n_t / 1e6:.0f} M entries "
          f"({str(cfg['factor_dtype'])}, {n_t * torch.tensor([], dtype=cfg['factor_dtype']).element_size() / 2**30:.2f} GiB)", flush=True)
    print(f"[VETA] main-code hashes for KNOWN_HASHES: {vt.install_override()}", flush=True)


def stage_verify(args, benchmark_root: Path, use_pointmap: bool, qconfig, cfg: dict, run_dir: Path, factors_path: Path) -> None:
    """(1) block 0 of every model in fp32 on identical real inputs, FP vs the
    prepared quantized model with every quantizer disabled (rotated weights +
    input transforms must reproduce the FP block up to the factors' rounding);
    (2) the whole sample, last block, with the FP-rerun reference as in
    SmoothQuant; (3) every transform fired."""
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
    for t in vt.transform_modules(q):
        t.calls = 0
    new_last = _run_capturing(q, benchmark_root, sample, use_pointmap, None)
    transforms = vt.transform_modules(q)
    silent = sum(1 for t in transforms if t.calls == 0)
    report = {"sample_id": sample["sample_id"], "transforms": len(transforms), "transforms_never_called": silent,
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
    print(f"[VERIFY] input transforms: {len(transforms)}, never called: {silent}", flush=True)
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
    if cfg["weights"] == "gptq":
        from ptq4sam3d.quantization.state import disable_all, enable_quantization

        targets = calibration_targets(inference)
        disable_all(targets)  # Hessians on the unquantized transformed inputs X·A (the transform sits before the quantizer hook)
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
                             weights=cfg["weights"], **({"gptq": cfg["gptq"]} if cfg["weights"] == "gptq" else {}))
    state = inference._pipeline.models["ss_generator"].state_dict()
    state[QUANT_PARAMS_KEY] = collect_quant_params(calibration_targets(inference))
    path = run_dir / "calibrated_state.pt"
    torch.save(state, path)
    n = sum(len(v) for v in state[QUANT_PARAMS_KEY].values())
    print(f"[CALIBRATE] saved ss_generator's state (rotated weights + transform buffers) + the parameters of {n} quantizers to {path}", flush=True)


def stage_infer(args, benchmark_root: Path, use_pointmap: bool, qconfig, cfg: dict, run_dir: Path, factors_path: Path) -> None:
    inference = prepared_quantized_model(args, qconfig, cfg, factors_path)
    load_calibrated_state(inference, run_dir / "calibrated_state.pt")
    if cfg["weights"] == "gptq":
        n = gptq.load_nonss_weights(inference, torch.load(run_dir / "gptq_weights_nonss.pt", map_location="cpu"))
        print(f"[INFER] GPTQ weights restored for {n} non-ss layers (ss_generator's came with the calibrated state)", flush=True)
    print(f"[INFER] VETA-DiT: scaled + KLT-Hadamard-rotated linears, calibrated weights ({cfg['weights']}, no reconstruction)", flush=True)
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
    reject_foreign_keys(qconfig, ("a_qconfig", "w_qconfig", "veta"), "VETA-DiT")
    configure_attention(qconfig)  # main code: dense attention backend, sdpa when the yaml names none
    cfg = settings(qconfig)
    run_dir = Path(args.run_dir).resolve()
    factors_path = Path(args.factors).resolve() if args.factors else run_dir / "veta_factors.pt"
    print(f"[INFO] stage={args.stage} dataset={args.dataset} q_config={args.q_config} veta={ {k: str(v) for k, v in cfg.items()} } run_dir={run_dir}", flush=True)
    fn = {"transform": stage_transform, "verify": stage_verify, "calibrate": stage_calibrate, "infer": stage_infer}[args.stage]
    fn(args, benchmark_root, use_pointmap, qconfig, cfg, run_dir, factors_path)
    print(f"[DONE] stage={args.stage} in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
