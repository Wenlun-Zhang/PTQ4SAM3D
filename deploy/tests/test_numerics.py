"""Layer-level numerical consistency: IntLinearW4A4 (every backend) against
the fake-quant QuantizedLayer it replaces.

Checks, per shape / input dtype / reparam setting:
  1. activation codes from the Triton quantizer == torch reference codes (exact)
  2. integer accumulators of all integer backends == float64 oracle (exact)
  3. every backend's float output vs the fake-quant layer evaluated in float32
     (differences are float32 summation order only; reported as max abs /
     max rel error)
  4. the same vs the fake-quant layer under fp16 autocast, which is what the
     model actually runs -- shows how much error the fake-quant simulation's
     own fp16 GEMM carries relative to the exact integer path

Run:  CUDA_VISIBLE_DEVICES=3 python ptq4sam3d/deploy/tests/test_numerics.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ptq4sam3d.deploy import qparams as qp  # noqa: E402
from ptq4sam3d.deploy.int_linear import IntLinearW4A4, available_backends  # noqa: E402
from ptq4sam3d.quantization.calibration import _recalibrate_weight_range  # noqa: E402
from ptq4sam3d.quantization.quant_model import _apply_linear_with_shared_d  # noqa: E402
from ptq4sam3d.quantization.quantized_module import QuantizedLayer  # noqa: E402
from ptq4sam3d.quantization.state import enable_quantization  # noqa: E402

W_QCONFIG = {"quantizer": "AdaRoundFakeQuantize", "observer": "MSEObserver", "bit": 4, "symmetric": True, "ch_axis": 0}
A_QCONFIG = {"quantizer": "DynamicPerTokenFakeQuantize", "observer": "AvgMinMaxObserver", "bit": 4, "symmetric": False, "ch_axis": -1}
A_QCONFIG_CLIP = {**A_QCONFIG, "quantizer": "DynamicClipPerTokenFakeQuantize"}  # GPR's activation quantizer (clip ratio rho)

SHAPES = [  # (M, K, N) as they occur in SAM-3D-Objects
    (4096, 1024, 1024),   # ss_generator q/k/v/out on the shape stream
    (4, 1024, 1024),      # ss_generator pose stream (4 tokens)
    (4096, 1024, 4096),   # ss_generator c_fc
    (4096, 4096, 1024),   # ss_generator c_proj
    (7528, 1024, 1024),   # ss_generator cross-attn k/v on the condition tokens
    (2341, 1024, 1024),   # slat_generator (sparse voxels) q/k/v/out
    (10165, 768, 3072),   # slat decoders c_fc
    (10165, 3072, 768),   # slat decoders c_proj
    (33, 1024, 1024),     # odd M (tile masking)
]


def make_layer(K: int, N: int, device, adaround_live: bool, seed: int, rho: float = 1.0, w_bit: int = 4, a_bit: int = 4) -> QuantizedLayer:
    g = torch.Generator().manual_seed(seed)
    lin = nn.Linear(K, N, bias=True)
    with torch.no_grad():
        lin.weight.copy_(torch.randn(N, K, generator=g) * 0.02)
        lin.weight[:, : K // 8] *= 4.0  # some channels much larger: exercise per-channel scales
        lin.bias.copy_(torch.randn(N, generator=g) * 0.1)
    w_cfg = {**W_QCONFIG, "bit": w_bit}
    a_cfg = {**(A_QCONFIG if rho == 1.0 else A_QCONFIG_CLIP), "bit": a_bit}
    layer = QuantizedLayer(lin, None, w_cfg, a_cfg).to(device)
    if rho != 1.0:
        layer.layer_pre_act_fake_quantize.rho.data.fill_(rho)
    wq = layer.module.weight_fake_quant
    _recalibrate_weight_range(wq, layer.module.weight.detach())  # the calibrate stage's weight-range calibration
    wq.init(layer.module.weight.detach(), round_mode="learned_hard_sigmoid")
    if adaround_live:
        with torch.no_grad():  # pretend reconstruction moved some roundings
            wq.alpha.add_(torch.randn_like(wq.alpha) * 2.0)
    else:  # hardened, as after run_reconstruction: weight on the grid, nearest rounding
        with torch.no_grad():
            layer.module.weight.copy_(wq.get_hard_value(layer.module.weight.detach()))
        wq.adaround = False
        wq.alpha = None
    enable_quantization(layer)
    return layer


def fake_quant_forward(layer: QuantizedLayer, x: torch.Tensor, D: torch.Tensor | None) -> torch.Tensor:
    if D is None:
        return layer(x)
    return _apply_linear_with_shared_d(layer, x, D)


def err_stats(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    diff = (out.float() - ref.float()).abs()
    rel = diff / ref.float().abs().clamp_min(1e-2)
    return diff.max().item(), rel.max().item()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backends", default=None, help="comma list; default: all available")
    parser.add_argument("--quick", action="store_true", help="first three shapes only")
    parser.add_argument("--bits", default="4,4;8,8;4,8", help="semicolon list of w_bit,a_bit pairs (default W4A4, W8A8, W4A8)")
    args = parser.parse_args()
    device = torch.device("cuda")
    backends = args.backends.split(",") if args.backends else [b for b in available_backends() if b != "fakequant"]
    shapes = SHAPES[:3] if args.quick else SHAPES
    bit_pairs = [tuple(int(v) for v in pair.split(",")) for pair in args.bits.split(";")]
    print(f"backends under test: {backends}; bit pairs: {bit_pairs}")
    failures = 0
    rows = []
    from ptq4sam3d.deploy.kernels.triton_w4a4 import quantize_per_token
    from ptq4sam3d.quantization.utils_quant import quant_bounds

    # Only hardened weights are deployable: a live AdaRound quantizer's forward
    # uses the SOFT rectified sigmoid (not on the integer grid), which only
    # exists during reconstruction; conversion always takes the hard rounding
    # (= what harden_adaround_weights writes back).
    for w_bit, a_bit in bit_pairs:
      a_qmin, a_qmax = quant_bounds(a_bit, False)
      store = qp.store_offset_for(a_bit, False)
      pack_offset = 8 if a_bit == 4 else None  # the CUTLASS int4 path's packed operand
      for M, K, N in shapes:
        for adaround_live in (False,):
            for use_D, rho in ((False, 1.0), (True, 1.0), (False, 0.7), (True, 0.55)):
                layer = make_layer(K, N, device, adaround_live, seed=K * 7 + N, rho=rho, w_bit=w_bit, a_bit=a_bit)
                D = (torch.rand(K, device=device) * 3 + 0.2) if use_D else None
                x32 = torch.randn(M, K, device=device) * 1.5
                x32[:, : K // 16] *= 6.0  # outlier channels, typical post-AdaLN
                with torch.no_grad():
                    ref32 = fake_quant_forward(layer, x32, D).float()
                    with torch.autocast("cuda", dtype=torch.float16):
                        ref16 = fake_quant_forward(layer, x32, D).float()
                    oracle = IntLinearW4A4.from_quantized_layer(layer, input_scale=D, backend="reference").to(device)
                    # 1. activation codes: triton quantizer vs torch reference (both store code - offset)
                    xq_in = x32 * D.to(x32.dtype) if D is not None else x32
                    q_ref, s_ref, z_ref = qp.quantize_per_token(xq_in, a_bit, False, rho, store)
                    q_tr, s_tr, z_tr, packed, zp_shift = quantize_per_token(xq_in, a_qmin, a_qmax, False, pack_signed_offset=pack_offset, rho=rho, store_offset=store)
                    codes_ok = bool((q_tr == q_ref).all()) and bool((z_tr == z_ref).all()) and bool((s_tr == s_ref).all())
                    if pack_offset is not None:
                        packed_ref = qp.pack_int4_interleaved(q_ref.to(torch.int16) + store - pack_offset)
                        codes_ok = codes_ok and bool((packed == packed_ref).all()) and bool((zp_shift == pack_offset - z_ref).all())
                    else:
                        codes_ok = codes_ok and packed is None and bool((zp_shift == store - z_ref).all())
                    # same with an fp16 input: the fake quantizer rounds its scale through fp16 there
                    x16 = xq_in.half()
                    q_ref16, s_ref16, z_ref16 = qp.quantize_per_token(x16, a_bit, False, rho, store)
                    q_tr16, s_tr16, z_tr16, _, _ = quantize_per_token(x16, a_qmin, a_qmax, False, rho=rho, store_offset=store)
                    fq16 = layer.layer_pre_act_fake_quantize  # the layer's own (clip) quantizer, as the model runs it
                    deq_fq = fq16(x16)
                    deq_tr = (qp.dequantize_per_token(q_tr16, s_tr16, z_tr16, store)).half()
                    codes_ok = codes_ok and bool((q_tr16 == q_ref16).all()) and bool((s_tr16 == s_ref16).all()) and bool((z_tr16 == z_ref16).all())
                    codes_ok = codes_ok and torch.equal(deq_fq, deq_tr)
                    # 2/3. backends vs float32 fake-quant
                    out_oracle = oracle(x32)
                    tag = f"W{w_bit}A{a_bit} M={M:5d} K={K:4d} N={N:4d} {'adaround' if adaround_live else 'hardened'} {'D' if use_D else '-'} rho={rho}"
                    line = [tag, "codes=" + ("ok" if codes_ok else "MISMATCH")]
                    if not codes_ok:
                        failures += 1
                    a_or, r_or = err_stats(out_oracle, ref32)
                    a16, r16 = err_stats(ref16, ref32)
                    line.append(f"oracle|fq32 {a_or:.2e}/{r_or:.2e}")
                    line.append(f"fq16|fq32 {a16:.2e}/{r16:.2e}")
                    for b in backends:
                        if b == "reference":
                            continue
                        mod = IntLinearW4A4.from_quantized_layer(layer, input_scale=D, backend=b).to(device)
                        try:
                            out_b = mod(x32)
                        except Exception as exc:
                            line.append(f"{b}: ERROR {type(exc).__name__}: {str(exc)[:80]}")
                            failures += 1
                            continue
                        a_b, r_b = err_stats(out_b, out_oracle)
                        # integer-exactness: backend vs oracle must agree to fp32 epilogue rounding (~1e-6 rel)
                        ok = r_b < 1e-4
                        if not ok:
                            failures += 1
                        line.append(f"{b}|oracle {a_b:.1e}/{r_b:.1e}{'' if ok else ' FAIL'}")
                        # fp16 input, as slat / decoders feed
                        out_b16 = mod(x32.half())
                        ref_b16 = oracle(x32.half())
                        a_h, r_h = err_stats(out_b16, ref_b16)
                        if r_h > 1e-2:  # fp16 output rounding only
                            failures += 1
                            line.append(f"{b}(fp16 in) FAIL {a_h:.1e}/{r_h:.1e}")
                    print(" | ".join(line), flush=True)
                    rows.append(line)
    print(f"\n{'ALL CHECKS PASSED' if failures == 0 else f'{failures} FAILURE(S)'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
