"""Benchmark one model on a dataset: mean inference time per sample and GPU memory.

    # the floating-point model
    CUDA_VISIBLE_DEVICES=0 python ./deploy/infer/benchmark.py --model fp \
        --dataset sa3dao --data_root ./dataset/sa3dao

    # a deployed quantized model
    CUDA_VISIBLE_DEVICES=0 python ./deploy/infer/benchmark.py \
        --model ./deploy/checkpoints/sam3d_object_ptq4sam3d_w4a4.safetensors \
        --dataset sa3dao --data_root ./dataset/sa3dao

Runs the test split of the dataset (or its first --num_samples samples)
through the model exactly as the solver / run.py do (same inputs, seed and
pointmap setting), after --warmup untimed samples (kernel JIT, CUDA-graph
capture). --attention picks the dense attention kernel of the floating-point
model: sdpa (default) or naive (an explicit Q K^T / softmax / V, the speed
baseline); the deployed models run their own INT8 attention kernel. Reports the
mean / std of the wall time per sample, the model's resident GPU memory after
loading, and the mean / max over samples of the peak GPU memory allocated
during a sample (plus the peak reserved by PyTorch's allocator, which is what
nvidia-smi shows). One process, one GPU. --out writes the numbers as json.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ptq4sam3d.solver.run_ptq4sam3d import REPO_ROOT, build_inference, configure_attention, run_one_sample  # noqa: E402
from ptq4sam3d.utils.common import DATASET_CHOICES, POINTMAP_CHOICES, load_manifest, resolve_benchmark_root  # noqa: E402

GiB = float(1 << 30)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="'fp' (the floating-point model) or a deployed checkpoint file (deploy/checkpoints/*.safetensors)")
    parser.add_argument("--dataset", default="sa3dao", choices=list(DATASET_CHOICES))
    parser.add_argument("--data_root", default=None, help="dataset directory (default ./dataset/<dataset>)")
    parser.add_argument("--num_samples", type=int, default=None, help="time only the first N test samples (default: the whole test split)")
    parser.add_argument("--warmup", type=int, default=1, help="untimed samples before the measurement (default 1)")
    parser.add_argument("--pointmap", default="dataset", choices=list(POINTMAP_CHOICES), help="feed the dataset pointmap (default) or let the pipeline estimate it")
    parser.add_argument("--attention", default="sdpa", choices=["sdpa", "naive"], help="dense attention kernel of the floating-point model (the deployed models use their INT8 kernel)")
    parser.add_argument("--out", default=None, help="write the results to this json file")
    return parser


def load_model(spec: str):
    if spec == "fp":
        return build_inference(), "fp"
    from ptq4sam3d.deploy.infer.load import load_packed

    inference, meta = load_packed(spec, verbose=False)
    return inference, Path(spec).name


def main() -> int:
    args = build_parser().parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("a CUDA GPU is required")
    _, benchmark_root = resolve_benchmark_root(REPO_ROOT, args.dataset, args.data_root)
    samples = load_manifest(benchmark_root)["samples"]
    if args.num_samples is not None:
        samples = samples[: args.num_samples]
    if not samples or args.warmup > len(samples):
        raise SystemExit(f"{benchmark_root}: {len(samples)} sample(s) selected, {args.warmup} warmup requested")
    use_pointmap = args.pointmap == "dataset"
    configure_attention({"ptq4sam3d": {"attention": args.attention}})  # before sam3d_objects is imported

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    inference, name = load_model(args.model)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    resident = torch.cuda.memory_allocated()
    print(f"[BENCH] model={name} dataset={args.dataset} samples={len(samples)} (+{args.warmup} warmup) pointmap={args.pointmap} attention={args.attention}", flush=True)
    print(f"[BENCH] loaded in {load_s:.1f} s, resident GPU memory {resident / GiB:.2f} GiB", flush=True)

    def run(sample):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with torch.no_grad():
            output, _ = run_one_sample(inference, benchmark_root, sample, use_pointmap)
        torch.cuda.synchronize()
        del output
        return time.perf_counter() - start, torch.cuda.max_memory_allocated()

    for index, sample in enumerate(samples[: args.warmup]):
        elapsed, peak = run(sample)
        print(f"[BENCH] warmup {index + 1}/{args.warmup} {sample['sample_id']}: {elapsed:.2f} s", flush=True)
    times, peaks, reserved = [], [], []
    for index, sample in enumerate(samples):
        elapsed, peak = run(sample)
        times.append(elapsed)
        peaks.append(peak)
        reserved.append(torch.cuda.max_memory_reserved())
        print(f"[BENCH] {index + 1}/{len(samples)} {sample['sample_id']}: {elapsed:.2f} s, peak allocated {peak / GiB:.2f} GiB", flush=True)

    result = {
        "model": name,
        "dataset": args.dataset,
        "pointmap": args.pointmap,
        "attention": args.attention,
        "num_samples": len(times),
        "warmup": args.warmup,
        "gpu": torch.cuda.get_device_name(0),
        "load_s": load_s,
        "time_s_mean": statistics.mean(times),
        "time_s_std": statistics.pstdev(times) if len(times) > 1 else 0.0,
        "resident_gib": resident / GiB,
        "peak_allocated_gib_mean": statistics.mean(peaks) / GiB,
        "peak_allocated_gib_max": max(peaks) / GiB,
        "peak_reserved_gib_max": max(reserved) / GiB,
    }
    print(
        f"\n[RESULT] {name} on {args.dataset} ({len(times)} samples, {result['gpu']})\n"
        f"  time per sample      {result['time_s_mean']:.2f} ± {result['time_s_std']:.2f} s\n"
        f"  resident after load  {result['resident_gib']:.2f} GiB\n"
        f"  peak allocated       {result['peak_allocated_gib_mean']:.2f} GiB mean, {result['peak_allocated_gib_max']:.2f} GiB max\n"
        f"  peak reserved        {result['peak_reserved_gib_max']:.2f} GiB (allocator cache, the nvidia-smi view)",
        flush=True,
    )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as file:
            json.dump(result, file, indent=2)
        print(f"[BENCH] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
