"""End-to-end: one benchmark sample through the whole SAM-3D-Objects pipeline
with (1) the FP model, (2) the fake-quant W4A4 model, (3) the deployed
integer model, reporting wall time per stage and output agreement.

Agreement is measured where the pipeline exposes it: the sparse-structure
stage's voxel set (IoU of occupied voxels, fake-quant vs deployed), the
pose/scale/translation vectors, and the number of Gaussians / mesh vertices
of the final decode. All three runs use the same seed.

Run (FP, fake-quant and deployed converted from a finished run):
  CUDA_VISIBLE_DEVICES=0 python ./deploy/tests/test_pipeline_e2e.py \
      --q_config ./exp/w4a4.yaml --io_cache_path <WORK_ROOT> --recon_weights_path <WORK_ROOT>/recon_weights

Run (FP and / or a deployed file; no quantization run needed):
  CUDA_VISIBLE_DEVICES=0 python ./deploy/tests/test_pipeline_e2e.py \
      --model ./deploy/checkpoints/sam3d_object_ptq4sam3d_w4a4.safetensors --models fp,deployed

--data_root defaults to ./dataset/<dataset>.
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
# P V) for the speed baseline; set before sam3d_objects is imported. The deployed
# model's int8 attention kernel is unaffected.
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
from ptq4sam3d.solver.run_ptq4sam3d import REPO_ROOT, TAG, build_inference, load_calibrated_state, run_one_sample  # noqa: E402
from ptq4sam3d.utils.common import load_calibration_samples, resolve_benchmark_root  # noqa: E402


def timed_run(inference, benchmark_root, sample, use_pointmap, stage1_only: bool):
    from inference import load_image

    from ptq4sam3d.utils.common import load_mask, load_pointmap, resolve_path

    rgb = load_image(str(resolve_path(benchmark_root, sample["rgb_path"])))
    mask = load_mask(resolve_path(benchmark_root, sample["mask_path"]))
    pointmap = load_pointmap(benchmark_root, sample) if use_pointmap else None
    image = inference.merge_mask_to_rgba(rgb, mask)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    # same call notebook.Inference.__call__ makes, plus stage1_only
    out = inference._pipeline.run(
        image, None, 42,
        stage1_only=stage1_only, with_mesh_postprocess=False, with_texture_baking=False,
        with_layout_postprocess=False, use_vertex_color=True, pointmap=pointmap,
    )
    torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def voxel_iou(a: torch.Tensor, b: torch.Tensor) -> float:
    sa = {tuple(r) for r in a[:, 1:].tolist()}
    sb = {tuple(r) for r in b[:, 1:].tolist()}
    return len(sa & sb) / max(1, len(sa | sb))


def describe(out: dict) -> dict:
    d = {}
    if "coords" in out:
        d["voxels"] = int(out["coords"].shape[0])
    for k in ("scale", "translation", "6drotation_normalized", "rotation"):
        if k in out and torch.is_tensor(out[k]):
            d[k] = out[k].detach().float().cpu().flatten()
    gs = out.get("gaussian")
    if gs is not None:
        g = gs[0] if isinstance(gs, (list, tuple)) else gs
        xyz = getattr(g, "get_xyz", None)
        if xyz is not None:
            d["gaussians"] = int(xyz.shape[0])
    mesh = out.get("mesh")
    if mesh is not None:
        m = mesh[0] if isinstance(mesh, (list, tuple)) else mesh
        v = getattr(m, "vertices", None)
        if v is not None:
            d["mesh_vertices"] = int(v.shape[0])
    return d


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--q_config", default=None, help="quantization yaml (./exp/*.yaml); needed for the fakequant model and for a deployed model converted from a run (no --model)")
    parser.add_argument("--io_cache_path", default=None, help="run directory holding calibrated_state.pt; needed together with --q_config")
    parser.add_argument("--dataset", default="sa3dao", choices=["sa3dao", "adt"])
    parser.add_argument("--data_root", default=None, help="dataset directory (default ./dataset/<dataset>)")
    parser.add_argument("--sample_index", type=int, default=0, help="index into the (seeded) calibration draw")
    parser.add_argument("--backend", default="cutlass")
    parser.add_argument("--attention", default="int8", choices=["int8", "simulated", "fp", "none"], help="deployed attention: integer QK^T kernel (default), fused fake-quant + FP flash (simulated), or Q/K quantizers switched off (fp: speed ablation, not the quantized model)")
    parser.add_argument("--fusion", default="on", choices=["on", "off"], help="quantize-in-producer fusion of the MOT blocks (default on)")
    parser.add_argument("--graph", default="on", choices=["on", "off"], help="deployed ss_generator backbone and slat_generator block loop replayed as CUDA graphs (default on)")
    parser.add_argument("--repeats", type=int, default=2, help="timed repeats per model (first is warm-up)")
    parser.add_argument("--recon_weights_path", default=None, help="apply the reconstructed (AdaRound) checkpoints before the fake-quant / deployed runs")
    parser.add_argument("--fp_attention", default="sdpa", choices=["sdpa", "naive"], help="dense attention kernel of the FP / fake-quant models (speed baseline); see top of file")
    parser.add_argument("--models", default="fp,fakequant,deployed", help="comma list of the models to run (fp, fakequant, deployed); the agreement section needs all three")
    parser.add_argument("--model", default=None, help="deployed checkpoint file (deploy/infer/pack.py): the deployed model is loaded from it instead of being converted from --io_cache_path / --recon_weights_path (fakequant is then unavailable)")
    args = parser.parse_args()
    models = args.models.split(",")
    # the fake-quant model, and a deployed model without --model, are built from a quantization run
    from_run = "fakequant" in models or ("deployed" in models and not args.model)
    if args.model and "fakequant" in models:
        parser.error("--model loads the deployed model from the packed file; the fakequant model needs --q_config / --io_cache_path instead")
    if from_run and (args.q_config is None or args.io_cache_path is None):
        parser.error("the fakequant model, and a deployed model without --model, need --q_config and --io_cache_path")
    print(f"[INFO] FP / fake-quant dense attention: {os.environ.get('ATTN_BACKEND', 'sdpa')}; sparse: {os.environ['SPARSE_ATTN_BACKEND']}", flush=True)

    _, benchmark_root = resolve_benchmark_root(REPO_ROOT, args.dataset, args.data_root)
    sample = load_calibration_samples(benchmark_root, args.sample_index + 1, seed=42)[args.sample_index]
    print(f"sample: {sample['sample_id']}")

    # the FP pipeline is needed for the fp model and as the base of a model built from a run
    inference = build_inference() if ("fp" in models or from_run) else None
    results = {}

    def print_times():
        print("\n=== wall time (s) ===")
        for tag in models:
            r = results[tag]
            print(f"{tag:10s} stage1 {r['stage1_s']:6.2f}   full {r['total_s']:6.2f}")

    def run_model(tag):
        # best of `repeats` (the first run warms kernels / autotuning up; the minimum is the least noisy wall time)
        t1s, ts = [], []
        for _ in range(args.repeats):
            out1, t1 = timed_run(inference, benchmark_root, sample, True, stage1_only=True)
            t1s.append(t1)
        for _ in range(args.repeats):
            out, t = timed_run(inference, benchmark_root, sample, True, stage1_only=False)
            ts.append(t)
        results[tag] = {"stage1_s": min(t1s), "total_s": min(ts), "stage1": out1, "desc": describe(out1) | describe(out)}
        print(f"[{tag:8s}] stage1 {min(t1s):6.2f} s   full {min(ts):6.2f} s   (best of {args.repeats}; all: "
              f"{' '.join(f'{v:.2f}' for v in t1s)} | {' '.join(f'{v:.2f}' for v in ts)})   {results[tag]['desc'].get('voxels')} voxels", flush=True)

    if "fp" in models:
        run_model("fp")
    if not from_run:
        if "deployed" in models:
            from ptq4sam3d.deploy.infer.load import load_packed

            inference, _ = load_packed(args.model, backend=args.backend, attention=args.attention, fusion=args.fusion == "on", graph=args.graph == "on")
            run_model("deployed")
        print_times()
        return 0
    from ptq4sam3d.quantization.quant_model import quantize_sam3d_inference

    with open(args.q_config) as f:
        qconfig = yaml.safe_load(f)

    quantize_sam3d_inference(inference, qconfig)
    load_calibrated_state(inference, Path(args.io_cache_path) / "calibrated_state.pt")
    if args.recon_weights_path:
        from ptq4sam3d.solver import recon as R

        R.run_reconstruction(quant_inference=inference, qconfig=qconfig, io_cache_path=Path(args.io_cache_path), module_names=None,
                             recon_weights_path=Path(args.recon_weights_path), train_missing=False)
    if "fakequant" in models:
        run_model("fakequant")
    for name in ("ss_generator", "slat_generator", "slat_decoder_gs", "slat_decoder_mesh", "ss_decoder"):
        if name in inference._pipeline.models:
            print(f"[DEPLOY] {name}:", end=" ")
            convert_quantized_layers(inference._pipeline.models[name], backend=args.backend, verbose=True, attention=args.attention, fuse_producers=args.fusion == "on")
    if args.graph == "on":
        from ptq4sam3d.deploy.graph import graph_pipeline

        print(f"[DEPLOY] CUDA graph replay: {', '.join(graph_pipeline(inference))}", flush=True)
    if "deployed" in models:
        run_model("deployed")

    print_times()
    if not all(m in results for m in ("fp", "fakequant", "deployed")):
        return 0
    print("\n=== agreement (same seed) ===")
    fq, dp, fp = results["fakequant"], results["deployed"], results["fp"]
    print(f"voxel IoU  deployed vs fakequant: {voxel_iou(dp['stage1']['coords'], fq['stage1']['coords']):.4f}")
    print(f"voxel IoU  fakequant vs fp      : {voxel_iou(fq['stage1']['coords'], fp['stage1']['coords']):.4f}")
    for k in ("scale", "translation", "6drotation_normalized"):
        if k in fq["desc"] and k in dp["desc"]:
            print(f"{k:24s} max|deployed-fakequant| {(dp['desc'][k] - fq['desc'][k]).abs().max():.2e}   max|fakequant-fp| {(fq['desc'][k] - fp['desc'][k]).abs().max():.2e}")
    for k in ("voxels", "gaussians", "mesh_vertices"):
        print(f"{k:14s} fp {fp['desc'].get(k)}  fakequant {fq['desc'].get(k)}  deployed {dp['desc'].get(k)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
