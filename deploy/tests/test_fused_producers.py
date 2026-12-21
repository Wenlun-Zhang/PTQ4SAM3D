"""Quantize-in-producer kernels (kernels/triton_fused.py) vs the unfused torch
path: LayerNorm32 (+ affine) (+ adaLN modulate) -> quantize_per_token, and
GELU(tanh) -> quantize_per_token, at ss_generator's shapes.

Reports, per case, the fraction of codes that differ, whether the per-row
scales / zero-points agree, and the packed-int4 agreement; GELU is expected
bit-exact, the LayerNorm fusion differs only at rounding boundaries (its
statistics are not computed with torch's Welford kernel). Then latency of
the fused kernel vs the separate torch ops + quantizer.

Run:  CUDA_VISIBLE_DEVICES=0 python ptq4sam3d/deploy/tests/test_fused_producers.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ptq4sam3d.deploy.kernels.triton_fused import gelu_quantize, ln_modulate_quantize  # noqa: E402
from ptq4sam3d.deploy.kernels.triton_w4a4 import quantize_per_token  # noqa: E402
from ptq4sam3d.deploy.qparams import store_offset_for  # noqa: E402
from ptq4sam3d.deploy.tests.test_qk_quant import timeit  # noqa: E402
from ptq4sam3d.quantization.utils_quant import quant_bounds  # noqa: E402

LN_CODE_TOL = 1e-3  # fraction of codes allowed to differ for the LayerNorm fusion (rounding-boundary flips, see triton_fused.py)
GELU_CODE_TOL = 0.0


def compare(name, fused, ref, tol, scale_tol=1e-6) -> bool:
    """scale_tol: 1e-6 for fp32 producers (fp32 LayerNorm rounding); for fp16
    streams the per-row scale is an fp16 value and a row whose extreme
    element sits on an fp16 rounding boundary of the LayerNorm output can
    differ by one fp16 ulp (6e-4), on a small fraction of rows."""
    q, s, z, p, zs = fused
    rq, rs, rz, rp, rzs = ref
    code_rate = (q != rq).float().mean().item()
    scale_rel_rows = (s - rs).abs() / rs.abs().clamp_min(1e-30)
    scale_rel = scale_rel_rows.max().item()
    scale_rows = (scale_rel_rows > 1e-6).float().mean().item()
    zp_rate = (z != rz).float().mean().item()
    packed_rate = (p != rp).float().mean().item() if p is not None else 0.0
    zps_rate = (zs != rzs).float().mean().item() if zs is not None else 0.0
    ok = code_rate <= tol and scale_rel <= scale_tol and scale_rows <= tol and zp_rate <= tol and packed_rate <= tol and zps_rate <= tol
    print(
        f"[{'OK  ' if ok else 'FAIL'}] {name}: codes differ {code_rate:.2e}, scale max rel diff {scale_rel:.1e} on {scale_rows:.1e} of rows, "
        f"zero-points differ {zp_rate:.2e}, packed differ {packed_rate:.2e}",
        flush=True,
    )
    return ok


def ln_case(B, L, K, bit, symmetric, affine, modulate, mod_dtype=torch.float16, seed=0, rho=1.0):
    """`rho`: one clip ratio, or a sequence (one code set per entry from a single pass, as the deployed block's q / k / v)"""
    g = torch.Generator(device="cuda").manual_seed(seed)
    qmin, qmax = quant_bounds(bit, symmetric)
    x = torch.randn((B, L, K), device="cuda", generator=g) * 3.0 + 0.5
    x[..., ::13] *= 8.0  # heavy channels, as in a residual stream
    weight = bias = mod_scale = mod_shift = None
    h = F.layer_norm(x.float(), (K,), eps=1e-6)
    if affine:
        weight = torch.randn((K,), device="cuda", generator=g) * 0.5 + 1.0
        bias = torch.randn((K,), device="cuda", generator=g) * 0.1
        h = h * weight + bias
    if modulate:
        mod_scale = (torch.randn((B, K), device="cuda", generator=g) * 0.5).to(mod_dtype)
        mod_shift = (torch.randn((B, K), device="cuda", generator=g) * 0.5).to(mod_dtype)
        h = h * (1 + mod_scale.unsqueeze(1)) + mod_shift.unsqueeze(1)  # torch promotion: fp32 result
    offset = (8 if not symmetric else 0) if bit == 4 else None
    store = store_offset_for(bit, symmetric)
    rhos = list(rho) if isinstance(rho, (list, tuple)) else [rho]
    fused = ln_modulate_quantize(x, 1e-6, qmin, qmax, symmetric, offset, weight=weight, bias=bias, mod_scale=mod_scale, mod_shift=mod_shift, rho=rho, store_offset=store)
    fused = fused if isinstance(rho, (list, tuple)) else [fused]
    ok = True
    for r, f in zip(rhos, fused):
        ref = quantize_per_token(h.reshape(-1, K), qmin, qmax, symmetric, offset, rho=r, store_offset=store)
        name = f"LN B={B} L={L} K={K} bit={bit} {'sym' if symmetric else 'asym'}{' affine' if affine else ''}{' modulate(' + str(mod_dtype)[6:] + ')' if modulate else ''}{'' if r == 1.0 and len(rhos) == 1 else f' rho={r} ({len(rhos)} sets)'}"
        ok &= compare(name, f, ref, LN_CODE_TOL)
    return ok


def residual_case(B, L, K, bit, symmetric, gated, affine, modulate, seed=0):
    """x_new = x + h * gate (h, gate fp16) then LayerNorm (+affine/+modulate)
    + quantize, vs torch; and gated_residual alone (bit-exact expected)."""
    from ptq4sam3d.deploy.kernels.triton_fused import gated_residual, residual_ln_modulate_quantize

    g = torch.Generator(device="cuda").manual_seed(seed)
    qmin, qmax = quant_bounds(bit, symmetric)
    x = torch.randn((B, L, K), device="cuda", generator=g) * 3.0
    h = (torch.randn((B, L, K), device="cuda", generator=g) * 2.0).half()
    gate = (torch.randn((B, K), device="cuda", generator=g)).half() if gated else None
    x_ref = x + h * gate.unsqueeze(1) if gated else x + h
    weight = bias = mod_scale = mod_shift = None
    hn = F.layer_norm(x_ref, (K,), eps=1e-6)
    if affine:
        weight = torch.randn((K,), device="cuda", generator=g) * 0.5 + 1.0
        bias = torch.randn((K,), device="cuda", generator=g) * 0.1
        hn = hn * weight + bias
    if modulate:
        mod_scale = (torch.randn((B, K), device="cuda", generator=g) * 0.5).half()
        mod_shift = (torch.randn((B, K), device="cuda", generator=g) * 0.5).half()
        hn = hn * (1 + mod_scale.unsqueeze(1)) + mod_shift.unsqueeze(1)
    offset = (8 if not symmetric else 0) if bit == 4 else None
    store = store_offset_for(bit, symmetric)
    ref = quantize_per_token(hn.reshape(-1, K), qmin, qmax, symmetric, offset, store_offset=store)
    x_new, fused = residual_ln_modulate_quantize(x, h, gate, 1e-6, qmin, qmax, symmetric, offset, weight=weight, bias=bias, mod_scale=mod_scale, mod_shift=mod_shift, store_offset=store)
    x_exact = torch.equal(x_new, x_ref)
    x_alone = torch.equal(gated_residual(x, h, gate), x_ref)
    name = f"RESIDUAL{'+gate' if gated else ''} B={B} L={L} K={K} bit={bit} {'sym' if symmetric else 'asym'}{' affine' if affine else ''}{' modulate' if modulate else ''}: x_new {'exact' if x_exact else 'MISMATCH'}, gated_residual {'exact' if x_alone else 'MISMATCH'};"
    return compare(name, fused, ref, LN_CODE_TOL) and x_exact and x_alone


def sparse_case(M, B, K, bit, symmetric, affine, modulate, gated, seed=0):
    """fp16 sparse stream (slat_generator / decoders): feats [M, K] with a
    per-row batch index; LayerNorm32 (fp32 -> fp16), fp16 modulation and
    fp16 residual as torch computes them, vs the fused kernels."""
    from ptq4sam3d.deploy.kernels.triton_fused import gated_residual, residual_ln_modulate_quantize

    g = torch.Generator(device="cuda").manual_seed(seed)
    qmin, qmax = quant_bounds(bit, symmetric)
    x = (torch.randn((M, K), device="cuda", generator=g) * 3.0).half()
    bidx = torch.sort(torch.randint(0, B, (M,), device="cuda", generator=g)).values.int()
    h = (torch.randn((M, K), device="cuda", generator=g) * 2.0).half()
    gate = (torch.randn((B, K), device="cuda", generator=g)).half() if gated else None
    x_ref = x + h * gate[bidx.long()] if gated else x + h
    weight = bias = mod_scale = mod_shift = None
    if affine:
        weight = torch.randn((K,), device="cuda", generator=g) * 0.5 + 1.0
        bias = torch.randn((K,), device="cuda", generator=g) * 0.1
    hn = F.layer_norm(x_ref.float(), (K,), weight, bias, eps=1e-6).half()  # LayerNorm32
    if modulate:
        mod_scale = (torch.randn((B, K), device="cuda", generator=g) * 0.5).half()
        mod_shift = (torch.randn((B, K), device="cuda", generator=g) * 0.5).half()
        hn = hn * (1 + mod_scale)[bidx.long()] + mod_shift[bidx.long()]  # fp16 ops, as SparseTensor.__mul__/__add__
    offset = (8 if not symmetric else 0) if bit == 4 else None
    store = store_offset_for(bit, symmetric)
    ref = quantize_per_token(hn, qmin, qmax, symmetric, offset, store_offset=store)
    x_new, fused = residual_ln_modulate_quantize(x, h, gate, 1e-6, qmin, qmax, symmetric, offset, weight=weight, bias=bias, mod_scale=mod_scale, mod_shift=mod_shift, batch_index=bidx, store_offset=store)
    x_exact = torch.equal(x_new, x_ref)
    x_alone = torch.equal(gated_residual(x, h, gate, batch_index=bidx), x_ref)
    name = f"SPARSE fp16 M={M} B={B} K={K} bit={bit} {'sym' if symmetric else 'asym'}{' affine' if affine else ''}{' modulate' if modulate else ''}{' gate' if gated else ''}: x_new {'exact' if x_exact else 'MISMATCH'}, gated_residual {'exact' if x_alone else 'MISMATCH'};"
    return compare(name, fused, ref, LN_CODE_TOL, scale_tol=6.5e-4) and x_exact and x_alone


def gelu_case(M, K, bit, symmetric, dtype=torch.float16, seed=0, rho=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    qmin, qmax = quant_bounds(bit, symmetric)
    x = (torch.randn((M, K), device="cuda", generator=g) * 2.0).to(dtype)
    y = F.gelu(x, approximate="tanh")
    offset = (8 if not symmetric else 0) if bit == 4 else None
    store = store_offset_for(bit, symmetric)
    ref = quantize_per_token(y, qmin, qmax, symmetric, offset, rho=rho, store_offset=store)
    fused = gelu_quantize(x, qmin, qmax, symmetric, offset, rho=rho, store_offset=store)
    return compare(f"GELU M={M} K={K} bit={bit} {'sym' if symmetric else 'asym'} {str(dtype)[6:]}{'' if rho == 1.0 else f' rho={rho}'}", fused, ref, GELU_CODE_TOL)


def bench():
    B, L, K = 2, 4096, 1024
    x = torch.randn((B, L, K), device="cuda") * 3.0
    sc = (torch.randn((B, K), device="cuda") * 0.5).half()
    sh = (torch.randn((B, K), device="cuda") * 0.5).half()

    def unfused():
        h = F.layer_norm(x, (K,), eps=1e-6)
        h = h * (1 + sc.unsqueeze(1)) + sh.unsqueeze(1)
        return quantize_per_token(h.reshape(-1, K), 0, 15, False, 8)

    t_u = timeit(unfused)
    t_f = timeit(lambda: ln_modulate_quantize(x, 1e-6, 0, 15, False, 8, mod_scale=sc, mod_shift=sh))
    print(f"[TIME] LN+modulate+quantize [{B}x{L}x{K}] fp32: unfused {t_u * 1e3:.0f} us | fused {t_f * 1e3:.0f} us", flush=True)

    M, Kf = B * L, 4 * K
    y = (torch.randn((M, Kf), device="cuda") * 2.0).half()

    def unfused_gelu():
        return quantize_per_token(F.gelu(y, approximate="tanh"), 0, 15, False, 8)

    t_u = timeit(unfused_gelu)
    t_f = timeit(lambda: gelu_quantize(y, 0, 15, False, 8))
    print(f"[TIME] GELU+quantize [{M}x{Kf}] fp16: unfused {t_u * 1e3:.0f} us | fused {t_f * 1e3:.0f} us", flush=True)


def main() -> int:
    ok = True
    for bit, sym in ((4, False), (4, True), (8, False), (8, True)):
        ok &= ln_case(2, 4096, 1024, bit, sym, affine=False, modulate=True)
        ok &= ln_case(2, 4, 1024, bit, sym, affine=False, modulate=True)  # pose stream
        ok &= ln_case(2, 4096, 1024, bit, sym, affine=True, modulate=False)
        ok &= ln_case(1, 300, 1024, bit, sym, affine=False, modulate=True, mod_dtype=torch.float32)
        ok &= ln_case(3, 77, 96, bit, sym, affine=True, modulate=True)  # K not a power of two
        ok &= ln_case(2, 4096, 1024, bit, sym, affine=False, modulate=True, rho=0.66)  # GPR clip ratio
        ok &= ln_case(2, 4096, 1024, bit, sym, affine=False, modulate=True, rho=[0.5, 0.8, 1.0])  # q / k / v code sets from one pass
        ok &= ln_case(3, 77, 96, bit, sym, affine=True, modulate=True, rho=[0.9, 0.7])
        ok &= gelu_case(8192, 4096, bit, sym, rho=0.75)
        ok &= gelu_case(8192, 4096, bit, sym)
        ok &= gelu_case(8, 4096, bit, sym)
        ok &= gelu_case(513, 4096, bit, sym, dtype=torch.float32)
        ok &= residual_case(2, 4096, 1024, bit, sym, gated=True, affine=True, modulate=False)
        ok &= residual_case(2, 4096, 1024, bit, sym, gated=False, affine=False, modulate=True)
        ok &= residual_case(2, 4, 1024, bit, sym, gated=True, affine=True, modulate=False)
        ok &= residual_case(3, 77, 96, bit, sym, gated=True, affine=False, modulate=True)
        ok &= sparse_case(13000, 2, 1024, bit, sym, affine=False, modulate=True, gated=True)  # slat_generator norm1/norm3
        ok &= sparse_case(13000, 2, 1024, bit, sym, affine=True, modulate=False, gated=True)  # slat_generator norm2
        ok &= sparse_case(9000, 1, 768, bit, sym, affine=False, modulate=False, gated=False)  # decoders
        ok &= sparse_case(37, 3, 96, bit, sym, affine=True, modulate=True, gated=False)
    print()
    bench()
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
