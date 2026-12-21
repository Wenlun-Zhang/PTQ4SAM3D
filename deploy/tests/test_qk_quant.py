"""The fused Triton Q/K fake quantizer must be bit-identical to
DynamicPerTokenFakeQuantize (asymmetric and symmetric, fp16 / bf16 / fp32
inputs, the attention's [B, L, H, C] layout), and faster.

Run:  CUDA_VISIBLE_DEVICES=2 python ptq4sam3d/deploy/tests/test_qk_quant.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ptq4sam3d.deploy.qk_quant import TritonPerTokenFakeQuant  # noqa: E402
from ptq4sam3d.quantization.fake_quant import DynamicClipPerTokenFakeQuantize, DynamicPerTokenFakeQuantize  # noqa: E402
from ptq4sam3d.quantization.observer import MinMaxObserver  # noqa: E402


def make_fake_quantizer(bit: int, symmetric: bool, rho: float = 1.0) -> DynamicPerTokenFakeQuantize:
    """rho != 1: GPR's clip quantizer (DynamicClipPerTokenFakeQuantize)"""
    if rho == 1.0:
        fq = DynamicPerTokenFakeQuantize(MinMaxObserver, bit=bit, symmetric=symmetric, ch_axis=-1)
    else:
        fq = DynamicClipPerTokenFakeQuantize(MinMaxObserver, bit=bit, symmetric=symmetric, ch_axis=-1)
        fq.rho.data.fill_(rho)
    fq.enable_fake_quant()
    fq.disable_observer()
    return fq


def timeit(fn, iters=50):
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def main() -> int:
    torch.manual_seed(0)
    dev = "cuda"
    failures = 0
    shapes = [(1, 4096, 16, 64), (1, 4, 16, 64), (2, 1374, 16, 64), (1, 4096, 1, 1024), (3, 7, 5, 33)]
    for bit, symmetric in [(4, False), (4, True), (8, False), (8, True)]:
        for rho in (1.0, 0.62, 1.3):  # 1 = the plain dynamic quantizer; the others GPR's clip quantizer
            fq = make_fake_quantizer(bit, symmetric, rho).to(dev)
            tq = TritonPerTokenFakeQuant.from_fake_quantizer(fq)
            assert tq.rho == float(torch.tensor(rho, dtype=torch.float32)), (tq.rho, rho)  # rho lives as an fp32 parameter
            for dtype in (torch.float16, torch.bfloat16, torch.float32):
                for shape in shapes:
                    x = torch.randn(shape, device=dev, dtype=dtype) * 3
                    # heavy tails, exact zeros, all-positive rows and a constant row
                    rows = x.view(-1, shape[-1])
                    rows[0] *= 40
                    rows[1, :5] = 0
                    rows[2] = rows[2].abs()
                    rows[3] = 0.75
                    with torch.no_grad():
                        ref = fq(x)
                        out = tq(x)
                    same = torch.equal(ref, out)
                    if not same:
                        failures += 1
                        diff = (ref.float() - out.float()).abs()
                        print(f"MISMATCH bit={bit} sym={symmetric} rho={rho} {dtype} {shape}: {int((diff > 0).sum())} elems, max {diff.max():.3e}")
        print(f"bit={bit} sym={symmetric} (rho 1 / 0.62 / 1.3): {'OK' if failures == 0 else 'see above'}")

    x = torch.randn(1, 4096, 16, 64, device=dev, dtype=torch.float16)
    fq = make_fake_quantizer(4, False).to(dev)
    tq = TritonPerTokenFakeQuant.from_fake_quantizer(fq)
    with torch.no_grad():
        t_fq = timeit(lambda: fq(x))
        t_tq = timeit(lambda: tq(x))
    print(f"[1,4096,16,64] fp16: fake quantizer {t_fq * 1e3:.0f} us, fused Triton {t_tq * 1e3:.0f} us ({t_fq / t_tq:.1f}x)")
    print("ALL BIT-EXACT" if failures == 0 else f"{failures} FAILURES")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
