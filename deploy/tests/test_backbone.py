"""Whole-backbone consistency and speed, one denoising call at a time.

A full pipeline run is a poor consistency test: 25 diffusion steps amplify any
perturbation into a different trajectory (the fake-quant model itself lands
on a different voxel set than FP). This test instead captures the inputs of
ss_generator's backbone during a fake-quant stage-1 run (the (x_t, t, cond)
of several denoising calls), then feeds the SAME inputs to

  fp        the original FP backbone (a second, un-quantized pipeline)
  fakequant the fake-quant backbone as the pipeline runs it (fp16 autocast)
  deployed  the backbone with every supported QuantizedLayer swapped for IntLinearW4A4

and reports output agreement and the time of one backbone call for each,
plus a kernel-level profile of the deployed call (where the time goes).

Run:
  CUDA_VISIBLE_DEVICES=0 python ./deploy/tests/test_backbone.py \
      --q_config ./exp/w4a4.yaml --io_cache_path <WORK_ROOT> \
      [--recon_weights_path <WORK_ROOT>/recon_weights]

--io_cache_path is the run directory holding calibrated_state.pt; --data_root
defaults to ./dataset/<dataset>.
"""

from __future__ import annotations

import os
import sys

# Sparse attention backend for every run started from here: the sdpa fallback builds a dense block-diagonal mask over all tokens; xformers'
# BlockDiagonalMask path is the varlen attention this code was written for and
# is used for FP, fake-quant and deployed alike. Override with the env var.
os.environ.setdefault("SPARSE_ATTN_BACKEND", "xformers")
# Dense (ss_generator) attention kernel of the FP / fake-quant / simulated models:
# `--fp_attention sdpa` (torch flash, default) or `naive` (explicit Q K^T, softmax,
# P V -- the 2017 form) for the speed baseline. Must be set before sam3d_objects
# is imported, hence this early argv peek. The deployed model's int8 kernel is unaffected.
if "--fp_attention" in sys.argv:
    os.environ["ATTN_BACKEND"] = sys.argv[sys.argv.index("--fp_attention") + 1]

import argparse
import time
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ptq4sam3d.deploy.convert import convert_quantized_layers  # noqa: E402
from ptq4sam3d.deploy.tests.test_units_on_cache import compare, flatten_tensors  # noqa: E402
from ptq4sam3d.solver import recon as R  # noqa: E402
from ptq4sam3d.solver.run_ptq4sam3d import REPO_ROOT, TAG, build_inference, load_calibrated_state  # noqa: E402
from ptq4sam3d.utils.common import load_calibration_samples, load_mask, load_pointmap, resolve_benchmark_root, resolve_path  # noqa: E402

BACKBONE = "models.ss_generator.reverse_fn.backbone"


def capture_backbone_calls(inference, benchmark_root, sample, keep: list[int]):
    from inference import load_image

    backbone = R.get_module_by_path(inference, BACKBONE)
    calls = []
    counter = {"i": 0}

    def hook(module, args, kwargs, output):
        i = counter["i"]
        counter["i"] += 1
        if i in keep:
            calls.append((i, R._move_to_cpu(R._detach_tree(args)), R._move_to_cpu(R._detach_tree(kwargs)), R._move_to_cpu(R._detach_tree(output))))

    h = backbone.register_forward_hook(hook, with_kwargs=True)
    image = inference.merge_mask_to_rgba(load_image(str(resolve_path(benchmark_root, sample["rgb_path"]))), load_mask(resolve_path(benchmark_root, sample["mask_path"])))
    pointmap = load_pointmap(benchmark_root, sample)
    with torch.no_grad():
        inference._pipeline.run(image, None, 42, stage1_only=True, with_mesh_postprocess=False, with_texture_baking=False,
                                with_layout_postprocess=False, use_vertex_color=True, pointmap=pointmap)
    h.remove()
    print(f"captured {len(calls)} of {counter['i']} backbone calls: {[c[0] for c in calls]}")
    return calls


def run_calls(backbone, calls, device, autocast=True):
    outs = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=autocast):
        for _, args, kwargs, _ in calls:
            outs.append(backbone(*R._to_device(args, device), **R._to_device(kwargs, device)))
    return outs


def time_calls(backbone, calls, device, iters=3):
    run_calls(backbone, calls[:1], device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        run_calls(backbone, calls, device)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / (iters * len(calls)) * 1000.0


def profile_call(backbone, call, device, top=12):
    top = int(os.environ.get("PROFILE_TOP", top))
    from torch.profiler import ProfilerActivity, profile

    run_calls(backbone, [call], device)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        run_calls(backbone, [call], device)
        torch.cuda.synchronize()
    rows = sorted(((e.self_device_time_total, e.key) for e in prof.key_averages() if e.self_device_time_total > 0), reverse=True)
    total = sum(t for t, _ in rows)
    print(f"   device time of one call: {total / 1000:.1f} ms; top kernels:")
    for t, k in rows[:top]:
        print(f"      {t / 1000:7.2f} ms  {100 * t / total:5.1f}%  {k[:110]}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--q_config", required=True, help="quantization yaml (./exp/*.yaml)")
    parser.add_argument("--io_cache_path", required=True, help="run directory holding calibrated_state.pt")
    parser.add_argument("--recon_weights_path", default=None)
    parser.add_argument("--dataset", default="sa3dao")
    parser.add_argument("--data_root", default=None, help="dataset directory (default ./dataset/<dataset>)")
    parser.add_argument("--backend", default="cutlass")
    parser.add_argument("--attention", default="int8", choices=["int8", "simulated", "fp", "none"], help="deployed attention: integer QK^T kernel (default), fused fake-quant + FP flash (simulated), or Q/K quantizers switched off (fp: speed ablation, not the quantized model)")
    parser.add_argument("--fusion", default="on", choices=["on", "off"], help="quantize-in-producer fusion of the MOT blocks (default on)")
    parser.add_argument("--fp_attention", default="sdpa", choices=["sdpa", "naive"], help="dense attention kernel of the FP / fake-quant backbone (speed baseline); see top of file")
    parser.add_argument("--graph", default="on", choices=["on", "off"], help="deployed backbone replayed as a CUDA graph (graph.py; default on)")
    parser.add_argument("--calls", default="0,10,21,32,43", help="which of the 44 backbone calls to keep")
    args = parser.parse_args()
    print(f"[INFO] FP / fake-quant dense attention: {os.environ.get('ATTN_BACKEND', 'sdpa')}; sparse: {os.environ['SPARSE_ATTN_BACKEND']}", flush=True)
    with open(args.q_config) as f:
        qconfig = yaml.safe_load(f)
    _, benchmark_root = resolve_benchmark_root(REPO_ROOT, args.dataset, args.data_root)
    sample = load_calibration_samples(benchmark_root, 1, seed=42)[0]
    keep = [int(c) for c in args.calls.split(",")]

    from ptq4sam3d.quantization.quant_model import quantize_sam3d_inference

    fq = build_inference()
    quantize_sam3d_inference(fq, qconfig)
    load_calibrated_state(fq, Path(args.io_cache_path) / "calibrated_state.pt")
    if args.recon_weights_path:
        R.run_reconstruction(quant_inference=fq, qconfig=qconfig, io_cache_path=Path(args.io_cache_path), module_names=None,
                             recon_weights_path=Path(args.recon_weights_path), train_missing=False)
    device = next(fq._pipeline.models["ss_generator"].parameters()).device
    calls = capture_backbone_calls(fq, benchmark_root, sample, keep)
    fq_backbone = R.get_module_by_path(fq, BACKBONE)

    fp = build_inference()
    fp_backbone = R.get_module_by_path(fp, BACKBONE)

    out_fp = run_calls(fp_backbone, calls, device)
    out_fq16 = run_calls(fq_backbone, calls, device)
    out_fq32 = run_calls(fq_backbone, calls, device, autocast=False)
    t_fp = time_calls(fp_backbone, calls, device)
    t_fq = time_calls(fq_backbone, calls, device)

    summary = convert_quantized_layers(fq._pipeline.models["ss_generator"], backend=args.backend, verbose=True, attention=args.attention, fuse_producers=args.fusion == "on")
    dp_backbone = R.get_module_by_path(fq, BACKBONE)
    out_eager = run_calls(dp_backbone, calls, device)
    t_eager = time_calls(dp_backbone, calls, device)
    if args.graph == "on":
        from ptq4sam3d.deploy.graph import graph_backbone

        graph_backbone(fq._pipeline.models["ss_generator"])  # dp_backbone's forward is now the graphed callable
    out_dp = run_calls(dp_backbone, calls, device)
    t_dp = time_calls(dp_backbone, calls, device)

    print("\n=== one backbone call: output agreement (max abs / mean abs; |y| = mean |output|) ===")
    for j, (i, *_rest) in enumerate(calls):
        _, _, yscale = compare(out_fq32[j], out_fq32[j])
        a1, m1, _ = compare(out_dp[j], out_fq32[j])
        a2, m2, _ = compare(out_fq16[j], out_fq32[j])
        a3, m3, _ = compare(out_dp[j], out_fq16[j])
        a4, m4, _ = compare(out_fq32[j], out_fp[j])
        a5, m5, _ = compare(out_dp[j], out_eager[j])
        print(f"call {i:2d}  |y|={yscale:.3f}   deployed|fq32 {a1:.2e}/{m1:.2e}   fq16|fq32 {a2:.2e}/{m2:.2e}   deployed|fq16 {a3:.2e}/{m3:.2e}   fq32|fp {a4:.2e}/{m4:.2e}   graph|eager {a5:.2e}/{m5:.2e}")
    print("\n=== one backbone call: wall time (ms, fp16 autocast) ===")
    print(f"fp {t_fp:8.1f}   fakequant {t_fq:8.1f}   deployed eager {t_eager:8.1f}   deployed ({'graph' if args.graph == 'on' else 'eager'}) {t_dp:8.1f}   "
          f"(deployed/fp {t_dp / t_fp:.2f}x, fakequant/deployed {t_fq / t_dp:.2f}x)")
    print("\n=== kernel profile, deployed backbone, one call ===")
    profile_call(dp_backbone, calls[len(calls) // 2], device)
    print("\n=== kernel profile, fp backbone, one call ===")
    profile_call(fp_backbone, calls[len(calls) // 2], device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
