"""Run the deployed model on a benchmark split.

  CUDA_VISIBLE_DEVICES=0 python ./deploy/infer/run.py \
      --model ./deploy/checkpoints/sam3d_object_ptq4sam3d_w4a4.safetensors \
      --dataset sa3dao --data_root <DATA_ROOT> \
      --out_dir <OUTPUT_ROOT> [--num_shards 4 --shard_idx k]

writes <out_dir>/predictions/ exactly as `run_ptq4sam3d.py --stage fp|infer`
does, so `evaluate_ptq4sam3d.py --exp_root <out_dir>` scores it.

Attention switches: `--attention int8|simulated|fp` (the deployed integer
Q K^T kernel, the fused fake quantizers on the FP kernel, or no Q/K
quantization) and `--fp_attention sdpa|naive` for the FP attention kernel
used wherever the model runs float attention (`naive` = explicit Q K^T,
softmax, P V; the speed baseline). `--sparse_attention sdpa|xformers` picks
the sparse (slat / decoder) attention backend.
"""

from __future__ import annotations

import os
import sys

# the attention backends are read from the environment when sam3d_objects is imported
if "--fp_attention" in sys.argv:
    os.environ["ATTN_BACKEND"] = sys.argv[sys.argv.index("--fp_attention") + 1]
if "--sparse_attention" in sys.argv:
    os.environ["SPARSE_ATTN_BACKEND"] = sys.argv[sys.argv.index("--sparse_attention") + 1]

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ptq4sam3d.deploy.infer.load import load_packed  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="deployed checkpoint file (deploy/infer/pack.py: deploy/checkpoints/sam3d_object_ptq4sam3d_<bits>.safetensors)")
    parser.add_argument("--dataset", default="sa3dao", choices=["sa3dao", "adt"])
    parser.add_argument("--data_root", default=None, help="dataset directory (default ptq4sam3d/dataset/<dataset>)")
    parser.add_argument("--out_dir", required=True, help="predictions go to <out_dir>/predictions/")
    parser.add_argument("--num_shards", type=int, default=1, help="split the test split across this many processes")
    parser.add_argument("--shard_idx", type=int, default=0)
    parser.add_argument("--pointmap", default="dataset", choices=["dataset", "moge"], help="feed the dataset pointmap (default) or let the pipeline estimate it")
    parser.add_argument("--backend", default="cutlass", choices=["cutlass", "triton", "int8", "reference"], help="integer GEMM backend")
    parser.add_argument("--attention", default="int8", choices=["int8", "simulated", "fp"], help="deployed attention (see top of file)")
    parser.add_argument("--fp_attention", default="sdpa", choices=["sdpa", "naive"], help="FP attention kernel (dense attention of ss_generator)")
    parser.add_argument("--sparse_attention", default=None, choices=["sdpa", "xformers"], help="sparse attention backend (default: the project's, sdpa)")
    parser.add_argument("--fusion", default="on", choices=["on", "off"], help="quantize-in-producer fused blocks")
    parser.add_argument("--graph", default="on", choices=["on", "off"], help="CUDA graph replay of the generators")
    parser.add_argument("--keep_reference_weights", action="store_true",
                        help="keep IntLinear's int8 reference copy of the 4-bit weights on the GPU (default: released after packing, W4A4 -1.3 GiB)")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    from ptq4sam3d.solver.run_ptq4sam3d import REPO_ROOT, run_inference_on_split, test_samples
    from ptq4sam3d.utils.common import resolve_benchmark_root

    _, benchmark_root = resolve_benchmark_root(REPO_ROOT, args.dataset, args.data_root)
    print(f"[INFO] model={args.model} dataset={args.dataset} benchmark={benchmark_root} pointmap={args.pointmap} "
          f"backend={args.backend} attention={args.attention} fp_attention={os.environ.get('ATTN_BACKEND', 'sdpa')} "
          f"sparse_attention={os.environ.get('SPARSE_ATTN_BACKEND', 'sdpa')} fusion={args.fusion} graph={args.graph}", flush=True)
    inference, meta = load_packed(args.model, backend=args.backend, attention=args.attention, fusion=args.fusion == "on", graph=args.graph == "on", release_reference_weights=not args.keep_reference_weights)
    print(f"[INFO] package: {meta['source']} ({meta['created']})", flush=True)
    run_inference_on_split(inference, benchmark_root, test_samples(benchmark_root, args), args.pointmap == "dataset", Path(args.out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
