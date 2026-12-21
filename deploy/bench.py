"""Layer-level speed benchmark: what one linear layer costs under

  fp16        plain F.linear in fp16 (the FP model under the pipeline's autocast)
  fakequant   the fake-quant QuantizedLayer path: per-token activation
              fake-quant + per-channel weight fake-quant + fp16 F.linear
  int8        IntLinearW4A4 with torch._int_mm (INT8 tensor cores)
  triton      IntLinearW4A4 with the Triton W4A4 kernel (4-bit weights,
              INT8 tensor-core datapath, fused epilogue)
  cutlass     IntLinearW4A4 with CUTLASS INT4 x INT4 tensor cores (if built)

at the (M, K, N) shapes of SAM-3D-Objects' linear layers, plus the time of
the activation quantizer alone. Numbers are CUDA-event medians.

Run:  CUDA_VISIBLE_DEVICES=3 python ptq4sam3d/deploy/bench.py [--iters 50] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ptq4sam3d.deploy.int_linear import IntLinearW4A4, available_backends  # noqa: E402
from ptq4sam3d.deploy.tests.test_numerics import A_QCONFIG, W_QCONFIG  # noqa: E402
from ptq4sam3d.quantization.quantized_module import QuantizedLayer  # noqa: E402
from ptq4sam3d.quantization.state import enable_quantization  # noqa: E402

# (label, M, K, N, how many times per ss/slat block)
SHAPES = [
    ("ss shape-stream q/k/v/out  ", 4096, 1024, 1024),
    ("ss shape-stream c_fc       ", 4096, 1024, 4096),
    ("ss shape-stream c_proj     ", 4096, 4096, 1024),
    ("ss cross-attn k/v (context)", 7528, 1024, 1024),
    ("ss pose-stream (4 tokens)  ", 4, 1024, 1024),
    ("slat q/k/v/out  (~2.3k vox)", 2341, 1024, 1024),
    ("slat c_fc                  ", 2341, 1024, 4096),
    ("slat c_proj                ", 2341, 4096, 1024),
    ("decoder c_fc (~10k vox)    ", 10165, 768, 3072),
    ("decoder c_proj             ", 10165, 3072, 768),
]


def timeit(fn, iters: int, warmup: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return times[len(times) // 2] * 1000.0  # us


def make_fakequant_layer(K: int, N: int, device, w_bit: int = 4, a_bit: int = 4) -> QuantizedLayer:
    lin = nn.Linear(K, N, bias=True)
    with torch.no_grad():
        lin.weight.mul_(0.02)
    layer = QuantizedLayer(lin, None, {**W_QCONFIG, "bit": w_bit}, {**A_QCONFIG, "bit": a_bit}).to(device)
    wq = layer.module.weight_fake_quant
    from ptq4sam3d.quantization.calibration import _recalibrate_weight_range

    _recalibrate_weight_range(wq, layer.module.weight.detach())  # the calibrate stage's weight-range calibration
    wq.init(layer.module.weight.detach())
    with torch.no_grad():
        layer.module.weight.copy_(wq.get_hard_value(layer.module.weight.detach()))
    wq.adaround = False
    wq.alpha = None
    enable_quantization(layer)
    return layer


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--backends", default=None)
    parser.add_argument("--json", default=None)
    parser.add_argument("--input_dtype", default="fp32", choices=["fp32", "fp16"], help="activation dtype fed to the layer (ss_generator feeds fp32 under autocast, slat fp16)")
    parser.add_argument("--bits", default="4,4", help="w_bit,a_bit (4,4 / 8,8 / 4,8)")
    args = parser.parse_args()
    w_bit, a_bit = (int(v) for v in args.bits.split(","))
    device = torch.device("cuda")
    in_dtype = torch.float32 if args.input_dtype == "fp32" else torch.float16
    int_backends = args.backends.split(",") if args.backends else [b for b in available_backends() if b not in ("reference", "fakequant")]
    print(f"device: {torch.cuda.get_device_name(0)}  W{w_bit}A{a_bit}  integer backends: {int_backends}  input dtype: {args.input_dtype}")
    header = f"{'layer':28s} {'M':>6s} {'K':>5s} {'N':>5s} | {'fp16':>8s} {'fakequant':>10s} | " + " ".join(f"{b:>9s}" for b in int_backends) + f" | {'quant-only':>10s} | speedup vs fp16 / vs fakequant"
    print(header)
    print("-" * len(header))
    results = []
    for label, M, K, N in SHAPES:
        x = (torch.randn(M, K, device=device) * 1.5).to(in_dtype)
        layer = make_fakequant_layer(K, N, device, w_bit, a_bit)
        w16 = layer.module.weight.detach().half()
        b16 = layer.module.bias.detach().half()
        x16 = x.half()
        row = {"layer": label.strip(), "M": M, "K": K, "N": N}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            row["fp16"] = timeit(lambda: F.linear(x16, w16, b16), args.iters)
            row["fakequant"] = timeit(lambda: layer(x), args.iters)
            for b in int_backends:
                mod = IntLinearW4A4.from_quantized_layer(layer, backend=b).to(device)
                row[b] = timeit(lambda: mod(x), args.iters)
            if "triton" in int_backends or "int8" in int_backends:
                from ptq4sam3d.deploy.kernels.triton_w4a4 import quantize_per_token

                from ptq4sam3d.quantization.utils_quant import quant_bounds

                qmin, qmax = quant_bounds(a_bit, False)
                row["quant_only"] = timeit(lambda: quantize_per_token(x, qmin, qmax, False, store_offset=0 if qmax <= 127 else 128), args.iters)
        cells = [f"{label:28s} {M:6d} {K:5d} {N:5d} | {row['fp16']:8.1f} {row['fakequant']:10.1f} | "]
        cells.append(" ".join(f"{row[b]:9.1f}" for b in int_backends))
        cells.append(f" | {row.get('quant_only', float('nan')):10.1f} | ")
        cells.append("  ".join(f"{b}: {row['fp16'] / row[b]:.2f}x/{row['fakequant'] / row[b]:.2f}x" for b in int_backends))
        print("".join(cells), flush=True)
        results.append(row)
    print("\n(all times in microseconds, median of %d runs; quant-only = per-token activation quantization kernel alone)" % args.iters)
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
