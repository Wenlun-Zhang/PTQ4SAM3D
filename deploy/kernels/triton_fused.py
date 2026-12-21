"""Quantize-in-producer kernels: the activation that feeds an IntLinear is
quantized by the kernel that produces it, so the float tensor is never
written to memory and read back.

In ss_generator's MOT transformer block every quantized linear reads one of
four tensors (per stream):

    norm1(x) * (1 + scale_msa) + shift_msa   -> self_attn.to_q / to_k / to_v
    norm2(x)                 (affine LN)     -> cross_attn.to_q
    norm3(x) * (1 + scale_mlp) + shift_mlp   -> mlp.c_fc
    gelu_tanh(c_fc(...))                     -> mlp.c_proj

Unfused, each of those is LayerNorm (read + write), modulate (read + write)
and the per-token quantizer (read + write codes): ~5 passes over a
[tokens, C] fp32 tensor and three launches. Fused: one pass, one launch,
codes out. The kernels end with the same quantization body as
triton_w4a4._quantize_per_token_kernel (same `_row_qparams`, IEEE division,
round-half-even, optional CUTLASS int4 packing), so the codes are those of
DynamicPerTokenFakeQuantize applied to the producer's output.

Numerics vs the unfused torch path:
  * ln_modulate_quantize: LayerNorm statistics are computed here as a
    two-pass fp32 mean / variance with libdevice rsqrt; torch's kernel uses a
    Welford reduction. Both are fp32-accurate but not bit-identical, so an
    occasional activation that sits exactly on a rounding boundary can take
    the neighbouring code (tests/test_fused_producers.py reports the rate;
    it is ~1e-5 of the codes, with identical per-row scales). The modulation
    is applied exactly as torch does it: `1 + scale` is formed in the
    modulation tensor's dtype (fp16 under autocast) before the fp32
    multiply.
  * gelu_quantize: torch's tanh-GELU formula and constants, evaluated in
    fp32 and rounded to the input dtype (fp16) before quantization -- the
    fake quantizer sees exactly that fp16 tensor -- and `_row_qparams` is
    given the fp16 values so the scale arithmetic has the fp16 roundings.

Streams: ss_generator keeps its residual stream in fp32; slat_generator and
the decoders in fp16 (sparse feats). The kernels take either: LayerNorm32's
cast of its fp32 result to the input dtype, the modulation ops and the
residual update in that dtype are reproduced with explicit round trips
(no-ops for fp32). Sparse feats pass `batch_index` (coords[:, 0]) instead
of the [B, L, K] layout.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .triton_w4a4 import _row_qparams


@triton.jit
def _quantize_even_odd_store(
    h_even, h_odd, like, rho, row, mask, mask_odd, offs, K,
    q_ptr, scale_ptr, zp_ptr, packed_ptr, zp_shift_ptr, stride_qm, stride_pm,
    QMIN: tl.constexpr, QMAX: tl.constexpr, SYMMETRIC: tl.constexpr,
    PACK_SIGNED: tl.constexpr, PACK_OFFSET: tl.constexpr, STORE_OFFSET: tl.constexpr,
):
    """The tail of triton_w4a4._quantize_per_token_kernel: per-row
    (scale, zero_point), codes (stored as code - STORE_OFFSET), stores.
    h_even / h_odd are the row's even / odd columns in fp32 with masked lanes
    already zeroed; `like` carries the dtype the fake quantizer would have
    seen; `rho` the consumer's clip ratio."""
    row_min = tl.minimum(tl.min(h_even, axis=0), tl.min(h_odd, axis=0))
    row_max = tl.maximum(tl.max(h_even, axis=0), tl.max(h_odd, axis=0))
    row_min = tl.minimum(row_min, 0.0)
    row_max = tl.maximum(row_max, 0.0)
    scale, zp = _row_qparams(row_min, row_max, like, rho, QMIN, QMAX, SYMMETRIC)
    q_even = libdevice.rint(libdevice.div_rn(h_even, scale)) + zp
    q_odd = libdevice.rint(libdevice.div_rn(h_odd, scale)) + zp
    q_even = tl.minimum(tl.maximum(q_even, QMIN * 1.0), QMAX * 1.0)
    q_odd = tl.minimum(tl.maximum(q_odd, QMIN * 1.0), QMAX * 1.0)
    qe = q_even.to(tl.int32)
    qo = q_odd.to(tl.int32)
    # codes stored as contiguous (even, odd) pairs: one coalesced int8 store
    q_pair = tl.join((qe - STORE_OFFSET).to(tl.int8), (qo - STORE_OFFSET).to(tl.int8))
    pair_cols = 2 * offs[:, None] + tl.arange(0, 2)[None, :]
    tl.store(q_ptr + row * stride_qm + pair_cols, q_pair, mask=pair_cols < K)
    tl.store(scale_ptr + row, scale)
    tl.store(zp_ptr + row, zp.to(tl.int32))
    if PACK_SIGNED:
        se = (qe - PACK_OFFSET) & 0xF
        so = (qo - PACK_OFFSET) & 0xF
        packed = (se | (so << 4)).to(tl.uint8)
        tl.store(packed_ptr + row * stride_pm + offs, packed, mask=mask)
        tl.store(zp_shift_ptr + row, (PACK_OFFSET - zp).to(tl.int32))
    else:
        tl.store(zp_shift_ptr + row, (STORE_OFFSET - zp).to(tl.int32))


# --------------------------------------------------------------------------- #
# LayerNorm (+ affine) (+ adaLN modulation) -> codes
# --------------------------------------------------------------------------- #
@triton.jit
def _ln_modulate_quantize_kernel(
    x_ptr, res_ptr, gate_ptr, xout_ptr, w_ptr, b_ptr, mod_scale_ptr, mod_shift_ptr, bidx_ptr,
    q_ptr, scale_ptr, zp_ptr, packed_ptr, zp_shift_ptr,
    q2_ptr, scale2_ptr, zp2_ptr, packed2_ptr, zp_shift2_ptr,
    q3_ptr, scale3_ptr, zp3_ptr, packed3_ptr, zp_shift3_ptr,
    K, L, eps, rho, rho2, rho3,
    stride_xm, stride_rm, stride_gb, stride_om, stride_modb, stride_qm, stride_pm,
    HAS_RESIDUAL: tl.constexpr, HAS_GATE: tl.constexpr,
    HAS_AFFINE: tl.constexpr, HAS_MOD: tl.constexpr, BATCH_FROM_PTR: tl.constexpr,
    QMIN: tl.constexpr, QMAX: tl.constexpr, SYMMETRIC: tl.constexpr,
    PACK_SIGNED: tl.constexpr, PACK_OFFSET: tl.constexpr, STORE_OFFSET: tl.constexpr,
    HAS_OUT2: tl.constexpr, HAS_OUT3: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """One producer pass, up to three code sets: consumers that read the same
    producer output but clip with different rho (GPR's q / k / v) get
    their codes from the same loaded row and the same LayerNorm statistics;
    only the final divide / round / store runs once per rho."""
    row = tl.program_id(0)
    if BATCH_FROM_PTR:
        batch = tl.load(bidx_ptr + row)  # sparse tensors: coords[:, 0] of the row
    else:
        batch = row // L
    half: tl.constexpr = BLOCK_K // 2
    offs = tl.arange(0, half)
    ce = 2 * offs
    co = 2 * offs + 1
    mask = ce < K
    mask_odd = co < K
    # the row is read as contiguous (even, odd) pairs -- one coalesced load --
    # and split, so the packed int4 output (byte j = columns 2j, 2j+1) needs no shuffle
    pair_cols = 2 * offs[:, None] + tl.arange(0, 2)[None, :]
    pair_mask = pair_cols < K
    x_pair = tl.load(x_ptr + row * stride_xm + pair_cols, mask=pair_mask, other=0.0)
    x_even_raw, x_odd_raw = tl.split(x_pair)
    xe = x_even_raw.to(tl.float32)
    xo = x_odd_raw.to(tl.float32)
    if HAS_RESIDUAL:
        # x_new = x + (h * gate): torch forms `h * gate` in h's dtype (fp16 under
        # autocast, gate has the same dtype) and adds it to the fp32 residual
        h_pair = tl.load(res_ptr + row * stride_rm + pair_cols, mask=pair_mask, other=0.0)
        h_e, h_o = tl.split(h_pair)
        if HAS_GATE:
            g_pair = tl.load(gate_ptr + batch * stride_gb + pair_cols, mask=pair_mask, other=0.0)
            g_e, g_o = tl.split(g_pair)
            h_e = (h_e.to(tl.float32) * g_e.to(tl.float32)).to(h_e.dtype)
            h_o = (h_o.to(tl.float32) * g_o.to(tl.float32)).to(h_o.dtype)
        xe = (xe + h_e.to(tl.float32)).to(x_even_raw.dtype).to(tl.float32)  # rounds for fp16 streams, no-op for fp32
        xo = (xo + h_o.to(tl.float32)).to(x_even_raw.dtype).to(tl.float32)
        x_out_pair = tl.join(xe.to(x_even_raw.dtype), xo.to(x_even_raw.dtype))
        tl.store(xout_ptr + row * stride_om + pair_cols, x_out_pair, mask=pair_mask)
    inv_k = 1.0 / K
    mean = (tl.sum(xe, axis=0) + tl.sum(xo, axis=0)) * inv_k
    de = tl.where(mask, xe - mean, 0.0)
    do = tl.where(mask_odd, xo - mean, 0.0)
    var = (tl.sum(de * de, axis=0) + tl.sum(do * do, axis=0)) * inv_k
    rstd = libdevice.rsqrt(var + eps)
    he = de * rstd
    ho = do * rstd
    if HAS_AFFINE:
        he = he * tl.load(w_ptr + ce, mask=mask, other=0.0).to(tl.float32) + tl.load(b_ptr + ce, mask=mask, other=0.0).to(tl.float32)
        ho = ho * tl.load(w_ptr + co, mask=mask_odd, other=0.0).to(tl.float32) + tl.load(b_ptr + co, mask=mask_odd, other=0.0).to(tl.float32)
    # LayerNorm32 returns its fp32 result cast to the input dtype: round here
    # (no-op for fp32 streams); every later op then runs in that dtype
    he = he.to(x_even_raw.dtype).to(tl.float32)
    ho = ho.to(x_even_raw.dtype).to(tl.float32)
    if HAS_MOD:
        # torch: h * (1 + scale) + shift; `1 + scale` is an op on the modulation
        # tensor (fp16 under autocast), rounded to its dtype; for an fp16 stream
        # the multiply and the add each round to fp16 as well
        sc_e = tl.load(mod_scale_ptr + batch * stride_modb + ce, mask=mask, other=0.0)
        sc_o = tl.load(mod_scale_ptr + batch * stride_modb + co, mask=mask_odd, other=0.0)
        one_plus_e = (1.0 + sc_e.to(tl.float32)).to(sc_e.dtype).to(tl.float32)
        one_plus_o = (1.0 + sc_o.to(tl.float32)).to(sc_o.dtype).to(tl.float32)
        sh_e = tl.load(mod_shift_ptr + batch * stride_modb + ce, mask=mask, other=0.0).to(tl.float32)
        sh_o = tl.load(mod_shift_ptr + batch * stride_modb + co, mask=mask_odd, other=0.0).to(tl.float32)
        he = (he * one_plus_e).to(x_even_raw.dtype).to(tl.float32)
        ho = (ho * one_plus_o).to(x_even_raw.dtype).to(tl.float32)
        he = (he + sh_e).to(x_even_raw.dtype).to(tl.float32)
        ho = (ho + sh_o).to(x_even_raw.dtype).to(tl.float32)
    he = tl.where(mask, he, 0.0)
    ho = tl.where(mask_odd, ho, 0.0)
    _quantize_even_odd_store(
        he, ho, x_even_raw, rho, row, mask, mask_odd, offs, K,
        q_ptr, scale_ptr, zp_ptr, packed_ptr, zp_shift_ptr, stride_qm, stride_pm,
        QMIN, QMAX, SYMMETRIC, PACK_SIGNED, PACK_OFFSET, STORE_OFFSET,
    )
    if HAS_OUT2:
        _quantize_even_odd_store(
            he, ho, x_even_raw, rho2, row, mask, mask_odd, offs, K,
            q2_ptr, scale2_ptr, zp2_ptr, packed2_ptr, zp_shift2_ptr, stride_qm, stride_pm,
            QMIN, QMAX, SYMMETRIC, PACK_SIGNED, PACK_OFFSET, STORE_OFFSET,
        )
    if HAS_OUT3:
        _quantize_even_odd_store(
            he, ho, x_even_raw, rho3, row, mask, mask_odd, offs, K,
            q3_ptr, scale3_ptr, zp3_ptr, packed3_ptr, zp_shift3_ptr, stride_qm, stride_pm,
            QMIN, QMAX, SYMMETRIC, PACK_SIGNED, PACK_OFFSET, STORE_OFFSET,
        )


def _alloc_codes(M: int, K: int, device, pack: bool):
    q = torch.empty((M, K), dtype=torch.int8, device=device)
    scale = torch.empty((M,), dtype=torch.float32, device=device)
    zp = torch.empty((M,), dtype=torch.int32, device=device)
    zp_shift = torch.empty((M,), dtype=torch.int32, device=device)
    if pack:
        assert K % 2 == 0
        packed = torch.empty((M, K // 2), dtype=torch.uint8, device=device)
    else:
        packed = q  # dummy pointer, never written
    return q, scale, zp, packed, zp_shift


def _as_rhos(rho) -> tuple[list[float], bool]:
    """(list of clip ratios, whether the caller passed a sequence); at most three"""
    if isinstance(rho, (list, tuple)):
        rhos = [float(r) for r in rho]
        assert 1 <= len(rhos) <= 3, "the producer kernels emit at most three code sets"
        return rhos, True
    return [float(rho)], False


def _ln_modulate_quantize_impl(x, eps, quant_min, quant_max, symmetric, pack_signed_offset, weight, bias, mod_scale, mod_shift, residual, gate, batch_index=None, rhos=(1.0,), store_offset=0):
    """Returns (list of code tuples, one per rho in `rhos`; x_new or None)."""
    assert x.is_cuda and x.dtype in (torch.float32, torch.float16, torch.bfloat16), x.dtype
    if batch_index is not None:
        # sparse feats [M, K] with the batch of every row given explicitly
        assert x.ndim == 2 and batch_index.shape == (x.shape[0],), (x.shape, batch_index.shape)
        M, K = x.shape
        B = int(mod_scale.shape[0]) if mod_scale is not None else (int(gate.shape[0]) if gate is not None else 1)
        L = 1
        batch_index = batch_index.contiguous()
        x2d = x
    else:
        assert x.ndim == 3, x.shape
        B, L, K = x.shape
        M = B * L
        x2d = x.reshape(M, K)
    if x2d.stride(1) != 1:
        x2d = x2d.contiguous()
    pack = pack_signed_offset is not None
    outs = [_alloc_codes(M, K, x.device, pack) for _ in rhos]
    q, scale, zp, packed, zp_shift = outs[0]
    has_res = residual is not None
    has_gate = gate is not None
    x_out = None
    if has_res:
        assert residual.shape == x.shape, (residual.shape, x.shape)
        residual = residual.reshape(M, K)
        if residual.stride(1) != 1:
            residual = residual.contiguous()
        x_out = torch.empty_like(x2d) if batch_index is not None else torch.empty_like(x)
        if has_gate:
            assert gate.shape == (B, K) and gate.dtype == residual.dtype, (gate.shape, gate.dtype, residual.dtype)
            gate = gate.contiguous()
    codes = [(o[0], o[1], o[2], (o[3] if pack else None), o[4]) for o in outs]
    if M == 0:
        return codes, x_out
    has_affine = weight is not None
    has_mod = mod_scale is not None
    if has_mod:
        assert mod_scale.shape == (B, K) and mod_shift.shape == (B, K), (mod_scale.shape, mod_shift.shape, B, K)
        mod_scale = mod_scale.contiguous()
        mod_shift = mod_shift.contiguous()
        assert mod_shift.dtype == mod_scale.dtype
    out2 = outs[1] if len(outs) > 1 else outs[0]  # dummy pointers, never written
    out3 = outs[2] if len(outs) > 2 else outs[0]
    rho_pad = rhos + [1.0] * (3 - len(rhos))
    BLOCK_K = max(32, triton.next_power_of_2(K))
    _ln_modulate_quantize_kernel[(M,)](
        x2d, residual if has_res else x2d, gate if has_gate else x2d, x_out if has_res else x2d,
        weight if has_affine else x2d, bias if has_affine else x2d,
        mod_scale if has_mod else x2d, mod_shift if has_mod else x2d,
        batch_index if batch_index is not None else q,
        q, scale, zp, packed, zp_shift,
        *out2, *out3,
        K, L, float(eps), rho_pad[0], rho_pad[1], rho_pad[2],
        x2d.stride(0), residual.stride(0) if has_res else 0, gate.stride(0) if has_gate else 0, K if has_res else 0,
        mod_scale.stride(0) if has_mod else 0, q.stride(0), packed.stride(0),
        HAS_RESIDUAL=has_res, HAS_GATE=has_gate,
        HAS_AFFINE=has_affine, HAS_MOD=has_mod, BATCH_FROM_PTR=batch_index is not None,
        QMIN=quant_min, QMAX=quant_max, SYMMETRIC=symmetric,
        PACK_SIGNED=pack, PACK_OFFSET=(pack_signed_offset or 0), STORE_OFFSET=int(store_offset),
        HAS_OUT2=len(outs) > 1, HAS_OUT3=len(outs) > 2,
        BLOCK_K=BLOCK_K, num_warps=4 if BLOCK_K <= 1024 else 8,
        # torch applies `h * gate`, `+ x`, `h * (1 + scale)`, `+ shift` as separate
        # ops, each rounded; Triton's default fma contraction would merge a
        # multiply and the following add into one rounding (for fp16 streams the
        # explicit round trips are narrowed to fp16 ops first, then contracted)
        enable_fp_fusion=False,
    )
    return codes, x_out


def ln_modulate_quantize(
    x: torch.Tensor,
    eps: float,
    quant_min: int,
    quant_max: int,
    symmetric: bool,
    pack_signed_offset: int | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    mod_scale: torch.Tensor | None = None,
    mod_shift: torch.Tensor | None = None,
    batch_index: torch.Tensor | None = None,
    rho=1.0,
    store_offset: int = 0,
):
    """x [B, L, K] (or sparse feats [M, K] with `batch_index` [M], the batch
    of every row) -> codes of DynamicPerTokenFakeQuantize applied to
    `LayerNorm32(x) [* weight + bias] [* (1 + mod_scale[b]) + mod_shift[b]]`,
    with torch's roundings for fp16 streams (LayerNorm32 casts its fp32
    result to the input dtype, the modulation ops then run in that dtype).
    mod_scale / mod_shift are [B, K] (any float dtype). Returns the tuple
    (q int8 (M, K), scale fp32 (M,), zero_point int32 (M,), packed, zp_shift)
    of triton_w4a4.quantize_per_token with M = B * L (`store_offset` as
    there). `rho`: the consumer's clip ratio, or a sequence of up to three
    (one code set per entry, as a list, from a single pass over x)."""
    rhos, many = _as_rhos(rho)
    codes, _ = _ln_modulate_quantize_impl(x, eps, quant_min, quant_max, symmetric, pack_signed_offset, weight, bias, mod_scale, mod_shift, None, None, batch_index, rhos, store_offset)
    return codes if many else codes[0]


def residual_ln_modulate_quantize(
    x: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor | None,
    eps: float,
    quant_min: int,
    quant_max: int,
    symmetric: bool,
    pack_signed_offset: int | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    mod_scale: torch.Tensor | None = None,
    mod_shift: torch.Tensor | None = None,
    batch_index: torch.Tensor | None = None,
    rho=1.0,
    store_offset: int = 0,
):
    """The transformer block's residual update fused with the next producer:
    `x_new = x + residual * gate[b]` (gate [B, K] in residual's dtype; plain
    `x + residual` when gate is None), then the codes of
    `layer_norm(x_new) [...]` as in ln_modulate_quantize (`rho`, `store_offset`
    as there). Returns (x_new, codes)."""
    rhos, many = _as_rhos(rho)
    codes, x_out = _ln_modulate_quantize_impl(x, eps, quant_min, quant_max, symmetric, pack_signed_offset, weight, bias, mod_scale, mod_shift, residual, gate, batch_index, rhos, store_offset)
    return x_out, (codes if many else codes[0])


@triton.jit
def _gated_residual_kernel(x_ptr, res_ptr, gate_ptr, out_ptr, bidx_ptr, K, L, stride_xm, stride_rm, stride_gb, stride_om, HAS_GATE: tl.constexpr, BATCH_FROM_PTR: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    if BATCH_FROM_PTR:
        batch = tl.load(bidx_ptr + row)
    else:
        batch = row // L
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0)
    h = tl.load(res_ptr + row * stride_rm + offs, mask=mask, other=0.0)
    if HAS_GATE:
        g = tl.load(gate_ptr + batch * stride_gb + offs, mask=mask, other=0.0)
        h = (h.to(tl.float32) * g.to(tl.float32)).to(h.dtype)
    out = (x.to(tl.float32) + h.to(tl.float32)).to(x.dtype)
    tl.store(out_ptr + row * stride_om + offs, out, mask=mask)


def gated_residual(x: torch.Tensor, residual: torch.Tensor, gate: torch.Tensor | None, batch_index: torch.Tensor | None = None) -> torch.Tensor:
    """`x + residual * gate[b]` ([B, L, K], or sparse feats [M, K] with
    `batch_index` [M]; gate [B, K] in residual's dtype) with torch's
    roundings, in one kernel instead of two."""
    assert residual.shape == x.shape, (x.shape, residual.shape)
    if batch_index is not None:
        assert x.ndim == 2 and batch_index.shape == (x.shape[0],)
        M, K = x.shape
        B, L = (int(gate.shape[0]) if gate is not None else 1), 1
        batch_index = batch_index.contiguous()
    else:
        B, L, K = x.shape
        M = B * L
    x2d = x.reshape(M, K)
    r2d = residual.reshape(M, K)
    if x2d.stride(1) != 1:
        x2d = x2d.contiguous()
    if r2d.stride(1) != 1:
        r2d = r2d.contiguous()
    out = torch.empty_like(x)
    if M == 0:
        return out
    has_gate = gate is not None
    if has_gate:
        assert gate.shape == (B, K) and gate.dtype == residual.dtype, (gate.shape, gate.dtype, residual.dtype)
        gate = gate.contiguous()
    BLOCK_K = max(32, triton.next_power_of_2(K))
    _gated_residual_kernel[(M,)](
        x2d, r2d, gate if has_gate else x2d, out, batch_index if batch_index is not None else x2d, K, L,
        x2d.stride(0), r2d.stride(0), gate.stride(0) if has_gate else 0, K,
        HAS_GATE=has_gate, BATCH_FROM_PTR=batch_index is not None, BLOCK_K=BLOCK_K, num_warps=4 if BLOCK_K <= 1024 else 8,
        enable_fp_fusion=False,  # see _ln_modulate_quantize_impl
    )
    return out


# --------------------------------------------------------------------------- #
# tanh-GELU -> codes
# --------------------------------------------------------------------------- #
@triton.jit
def _gelu_tanh(x):
    # torch ActivationGeluKernel.cu (approximate="tanh"), opmath = fp32:
    # inner = kBeta * (x + kKappa * x^3); 0.5 * x * (1 + tanh(inner))
    k_beta: tl.constexpr = 0.7978845608028654  # sqrt(2 / pi)
    k_kappa: tl.constexpr = 0.044715
    x_cube = x * x * x
    inner = k_beta * (x + k_kappa * x_cube)
    return 0.5 * x * (1.0 + libdevice.tanh(inner))


@triton.jit
def _gelu_quantize_kernel(
    x_ptr, q_ptr, scale_ptr, zp_ptr, packed_ptr, zp_shift_ptr,
    K, rho, stride_xm, stride_qm, stride_pm,
    QMIN: tl.constexpr, QMAX: tl.constexpr, SYMMETRIC: tl.constexpr,
    PACK_SIGNED: tl.constexpr, PACK_OFFSET: tl.constexpr, STORE_OFFSET: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    half: tl.constexpr = BLOCK_K // 2
    offs = tl.arange(0, half)
    ce = 2 * offs
    co = 2 * offs + 1
    mask = ce < K
    mask_odd = co < K
    pair_cols = 2 * offs[:, None] + tl.arange(0, 2)[None, :]
    x_pair = tl.load(x_ptr + row * stride_xm + pair_cols, mask=pair_cols < K, other=0.0)
    x_even_raw, x_odd_raw = tl.split(x_pair)
    # GELU in fp32, rounded to the input dtype: that rounded tensor is what
    # the fake quantizer receives, so quantize its values with its dtype
    y_even = _gelu_tanh(x_even_raw.to(tl.float32)).to(x_even_raw.dtype)
    y_odd = _gelu_tanh(x_odd_raw.to(tl.float32)).to(x_odd_raw.dtype)
    he = tl.where(mask, y_even.to(tl.float32), 0.0)
    ho = tl.where(mask_odd, y_odd.to(tl.float32), 0.0)
    _quantize_even_odd_store(
        he, ho, y_even, rho, row, mask, mask_odd, offs, K,
        q_ptr, scale_ptr, zp_ptr, packed_ptr, zp_shift_ptr, stride_qm, stride_pm,
        QMIN, QMAX, SYMMETRIC, PACK_SIGNED, PACK_OFFSET, STORE_OFFSET,
    )


def gelu_quantize(x2d: torch.Tensor, quant_min: int, quant_max: int, symmetric: bool, pack_signed_offset: int | None = None, rho: float = 1.0, store_offset: int = 0):
    """x2d (M, K) float -> codes of DynamicPerTokenFakeQuantize (clip ratio
    `rho`) applied to nn.GELU(approximate="tanh")(x2d) (same return tuple as
    quantize_per_token, `store_offset` as there)."""
    assert x2d.ndim == 2 and x2d.is_cuda
    M, K = x2d.shape
    if x2d.stride(1) != 1:
        x2d = x2d.contiguous()
    pack = pack_signed_offset is not None
    q, scale, zp, packed, zp_shift = _alloc_codes(M, K, x2d.device, pack)
    if M == 0:
        return q, scale, zp, (packed if pack else None), zp_shift
    BLOCK_K = max(32, triton.next_power_of_2(K))
    _gelu_quantize_kernel[(M,)](
        x2d, q, scale, zp, packed, zp_shift,
        K, float(rho), x2d.stride(0), q.stride(0), packed.stride(0),
        QMIN=quant_min, QMAX=quant_max, SYMMETRIC=symmetric,
        PACK_SIGNED=pack, PACK_OFFSET=(pack_signed_offset or 0), STORE_OFFSET=int(store_offset),
        BLOCK_K=BLOCK_K, num_warps=4 if BLOCK_K <= 1024 else 8,
    )
    return q, scale, zp, (packed if pack else None), zp_shift
