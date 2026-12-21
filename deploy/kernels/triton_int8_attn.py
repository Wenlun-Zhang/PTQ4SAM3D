"""Flash attention with an integer Q K^T on INT8 tensor cores (Triton).

Step 3 of the plan in ../README.md ("Plan: the quantized attention operator").
The quantization scheme quantizes Q and K per (batch, token, head) row of
head_dim (DynamicPerTokenFakeQuantize, asymmetric or symmetric, 4 or 8 bit)
and leaves softmax, P and V in floating point. Both per-row scales sit
outside the contraction over head_dim, so

    S[m, n] = sq[m] * sk[n] * ( (cq[m] + oq[m]) . (ck[n] + ok[n]) )

where cq / ck are the stored int8 codes and oq / ok the per-row integer
offsets (CODE_OFFSET - zero_point; 0 for symmetric quantizers). Expanding,

    (cq + oq) . (ck + ok) = cq . ck + oq * (sum(ck) + D * ok) + sum(cq) * ok

so one int8 x int8 -> int32 tensor-core dot per (query block, key block) plus
two rank-1 corrections give the exact integer score. The dot result is
converted to fp32 with the magic-number trick (int add + bitcast + fp sub
instead of the quarter-rate I2F instruction; exact below 2^22, and
|cq . ck| <= D * 128 * 128 = 2^21 for D = 128) and the two corrections are
fp32 FMAs on exactly representable integers (< 2^24), so the score is still
exact. Then the usual FlashAttention-2 online softmax in float32 and P @ V in
V's dtype (fp16 / bf16 tensor cores, ieee fp32 for fp32 V), exactly like the
fp16 flash kernel the FP model uses.

Q is quantized inside the attention kernel (each query block is loaded once,
so its row min / max / scale / codes cost nothing extra); K is quantized by
the separate `quantize_rows` pass because every query block would otherwise
recompute it. Both use triton_w4a4._row_qparams, i.e. the fake quantizer's
exact (scale, zero_point) including its input-dtype rounding, so
`(code + offset) * scale` reproduces the fake-quantized tensor bit for bit
(tests/test_int8_attn.py).

Optional, for ss_generator's self-attention:

  * the MultiHeadRMSNorm that precedes the Q/K quantizers
    (`(F.normalize(x, dim=-1) * gamma * scale).to(x.dtype)`) is applied
    inside the same kernels, with torch's roundings: the fp16 norm, the fp16
    quotient, the fp32 gamma / scale products, the fp16 result -- so the
    tensor the quantizer sees is the one the fake-quant model builds (up to
    the reduction order of the sum of squares, see the test);
  * K and V may come as two segments (the stream's own tokens and the 4
    protected pose tokens) instead of a concatenation: the kernel attends
    over segment 1 then segment 2 with one online-softmax state, so the
    torch.cat copies of K / V disappear.

Codes are stored as int8 `code - CODE_OFFSET` (CODE_OFFSET = 128 for 8-bit
asymmetric so 0..255 fits int8, 0 otherwise). 4-bit codes travel in int8
(Triton has no int4 dot), so the same kernel serves W4A4, W4A8 and W8A8;
they differ only in (quant_min, quant_max, symmetric).

Layout: [B, L, H, D] (what full_attn.scaled_dot_product_attention takes),
D in {16, 32, 64, 128}, arbitrary Lq / Lk, scale 1/sqrt(D) by default.

Speed (A6000, see README): slower than torch's fp16 flash kernel because at
D = 64 attention is bound by the softmax / elementwise work, not by the dot;
kept as the real integer path of the deployed model (every quantized operator
runs on integer hardware) and as the RTX 5090 path, where INT8 is 4x fp16.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .triton_w4a4 import _row_qparams

_LOG2E = 1.4426950408889634


# --------------------------------------------------------------------------- #
# MultiHeadRMSNorm with torch's roundings (fp16 in, fp16 out)
# --------------------------------------------------------------------------- #
@triton.jit
def _rms_norm_rows(x_raw, gamma, rms_scale):
    """x_raw [.., D] in its dtype (fp16 in the model), gamma [.., D] fp32 ->
    `(F.normalize(x) * gamma * scale).to(x.dtype)` with torch's intermediate
    roundings: norm in fp32 rounded to x's dtype, quotient computed in fp32
    (IEEE division) rounded to x's dtype, then fp32 products, final cast."""
    x = x_raw.to(tl.float32)
    norm = libdevice.sqrt(tl.sum(x * x, axis=1))
    norm = norm.to(x_raw.dtype)
    # F.normalize clamps the norm at eps = 1e-12, which is 0 in fp16 / bf16
    # and only matters for an all-zero row; mirror it in the input dtype
    norm = tl.maximum(norm, (norm * 0.0 + 1e-12).to(norm.dtype)).to(tl.float32)
    y = libdevice.div_rn(x, norm[:, None]).to(x_raw.dtype).to(tl.float32)
    z = (y * gamma) * rms_scale
    return z.to(x_raw.dtype)


# --------------------------------------------------------------------------- #
# per-row quantization (used for K; Q is quantized inside the attention kernel)
# --------------------------------------------------------------------------- #
@triton.jit
def _quantize_rows_kernel(
    x_ptr,
    gamma_ptr,
    code_ptr,
    scale_ptr,
    off_ptr,
    sum_ptr,
    R,
    D,
    H,
    rms_scale,
    rho,
    stride_xr,
    stride_cr,
    QMIN: tl.constexpr,
    QMAX: tl.constexpr,
    SYMMETRIC: tl.constexpr,
    CODE_OFFSET: tl.constexpr,
    HAS_RMSNORM: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """BLOCK_R rows per program (rows are (b, l, h) flattened; the head of a
    row is row % H, which selects gamma's row for the rms-norm)."""
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    offs = tl.arange(0, BLOCK_D)
    mask_r = rows < R
    mask = mask_r[:, None] & (offs[None, :] < D)
    x_raw = tl.load(x_ptr + rows[:, None] * stride_xr + offs[None, :], mask=mask, other=0.0)
    if HAS_RMSNORM:
        heads = rows % H
        gamma = tl.load(gamma_ptr + heads[:, None] * D + offs[None, :], mask=mask, other=0.0).to(tl.float32)
        x_raw = _rms_norm_rows(x_raw, gamma, rms_scale)
        x_raw = tl.where(mask, x_raw, tl.zeros_like(x_raw))  # padding rows: 0/0 would be nan
    x = x_raw.to(tl.float32)
    # 0 is included in the range, as the fake quantizer does
    row_min = tl.minimum(tl.min(x, axis=1), 0.0)
    row_max = tl.maximum(tl.max(x, axis=1), 0.0)
    scale, zp = _row_qparams(row_min, row_max, x_raw, rho, QMIN, QMAX, SYMMETRIC)
    q = libdevice.rint(libdevice.div_rn(x, scale[:, None])) + zp[:, None]
    q = tl.minimum(tl.maximum(q, QMIN * 1.0), QMAX * 1.0)
    code = q.to(tl.int32) - CODE_OFFSET
    tl.store(code_ptr + rows[:, None] * stride_cr + offs[None, :], code.to(tl.int8), mask=mask)
    tl.store(scale_ptr + rows, scale, mask=mask_r)
    tl.store(off_ptr + rows, (CODE_OFFSET * 1.0 - zp).to(tl.int32), mask=mask_r)
    tl.store(sum_ptr + rows, tl.sum(tl.where(mask, code, 0), axis=1), mask=mask_r)


def code_offset_for(quant_min: int, quant_max: int) -> int:
    """Shift that makes the code range fit int8 (128 for 8-bit asymmetric)."""
    off = 0 if quant_max <= 127 else 128
    if not (-128 <= quant_min - off and quant_max - off <= 127):
        raise ValueError(f"code range [{quant_min}, {quant_max}] does not fit int8")
    return off


def quantize_rows(
    x: torch.Tensor,
    quant_min: int,
    quant_max: int,
    symmetric: bool,
    rms_gamma: torch.Tensor | None = None,
    rms_scale: float | None = None,
    rho: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize every row of the last dim of `x` (any leading shape).

    With `rms_gamma` ([H, D], x's second-to-last dim being H) the rows are
    first passed through MultiHeadRMSNorm(gamma, scale) as the model does.
    `rho` is the quantizer's clip ratio (triton_w4a4._row_qparams).
    Returns (code int8 [..., D], scale fp32 [...], offset int32 [...],
    rowsum int32 [...]) with `(code + offset) * scale` == the fake-quantized
    tensor; `offset` = CODE_OFFSET - zero_point and `rowsum` = sum of the
    stored codes."""
    assert x.is_cuda and x.ndim >= 2
    D = x.shape[-1]
    lead = x.shape[:-1]
    x2d = x.reshape(-1, D)
    if x2d.stride(1) != 1:
        x2d = x2d.contiguous()
    R = x2d.shape[0]
    code = torch.empty((R, D), dtype=torch.int8, device=x.device)
    scale = torch.empty((R,), dtype=torch.float32, device=x.device)
    off = torch.empty((R,), dtype=torch.int32, device=x.device)
    rsum = torch.empty((R,), dtype=torch.int32, device=x.device)
    has_rms = rms_gamma is not None
    if has_rms:
        assert x.ndim >= 3 and rms_gamma.shape == (x.shape[-2], D), (rms_gamma.shape, x.shape)
        rms_gamma = rms_gamma.contiguous().float()
        H = x.shape[-2]
    else:
        H = 1
    if R > 0:
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_R = 8 if BLOCK_D <= 64 else (4 if BLOCK_D <= 128 else 1)
        _quantize_rows_kernel[(triton.cdiv(R, BLOCK_R),)](
            x2d, rms_gamma if has_rms else x2d, code, scale, off, rsum,
            R, D, H, float(rms_scale or 1.0), float(rho), x2d.stride(0), code.stride(0),
            QMIN=int(quant_min), QMAX=int(quant_max), SYMMETRIC=bool(symmetric),
            CODE_OFFSET=code_offset_for(quant_min, quant_max), HAS_RMSNORM=has_rms,
            BLOCK_R=BLOCK_R, BLOCK_D=BLOCK_D, num_warps=4,
        )
    return code.view(*lead, D), scale.view(*lead), off.view(*lead), rsum.view(*lead)


# --------------------------------------------------------------------------- #
# flash attention with integer QK^T
# --------------------------------------------------------------------------- #
def _attn_configs():
    cfgs = []
    # measured on A6000 (sm_86), D = 64: (128, 64, 4, 3-4) and (128, 32, 4, 4)
    # are the best; the rest are kept for other shapes
    for bm, bn, warps, stages in (
        (128, 64, 4, 3), (128, 64, 4, 4), (128, 32, 4, 4), (64, 64, 4, 3), (128, 128, 8, 3), (64, 128, 4, 2),
        (128, 128, 4, 3), (128, 128, 8, 4), (128, 64, 8, 3), (256, 64, 8, 3), (64, 64, 4, 4), (64, 128, 4, 3),
        # few queries (the 4-token pose stream): small BLOCK_M, long key tiles -> fewer serial iterations
        (16, 128, 4, 3), (16, 256, 4, 3), (16, 256, 8, 3), (32, 128, 4, 3), (32, 256, 8, 3),
    ):
        cfgs.append(triton.Config({"BLOCK_M": bm, "BLOCK_N": bn}, num_warps=warps, num_stages=stages))
    return cfgs


@triton.jit
def _int32_to_f32_exact(s):
    """int32 -> fp32 for |s| < 2^22 without the (quarter-rate) I2F instruction:
    adding 0x4B400000 (= 1.5 * 2^23 as a float bit pattern) makes the integer
    the low mantissa bits of a float in [2^23, 2^24), where the spacing is 1."""
    return (s + 0x4B400000).to(tl.float32, bitcast=True) - 12582912.0


@triton.jit
def _attend_tile(
    q, q_scale, q_off, q_sum, m_i, l_i, acc,
    k_base, v_base, ks_ptr, ko_ptr, ksum_ptr, kp_base,
    offs_n, Lk,
    stride_kl, stride_vl, stride_kpl,
    offs_d,
    D: tl.constexpr, ASYMMETRIC: tl.constexpr, MASKED: tl.constexpr,
):
    """One key tile; MASKED only for the partial tile at the end of a
    segment (the full tiles skip the bounds masks and the -inf fill)."""
    if MASKED:
        mask_n = offs_n < Lk
        k = tl.load(k_base + offs_n[:, None] * stride_kl + offs_d[None, :], mask=mask_n[:, None], other=0)
    else:
        k = tl.load(k_base + offs_n[:, None] * stride_kl + offs_d[None, :])
    s = tl.dot(q, tl.trans(k), out_dtype=tl.int32)  # exact integer scores
    s_f = _int32_to_f32_exact(s)
    kp = kp_base + offs_n * stride_kpl
    if ASYMMETRIC:
        if MASKED:
            k_off = tl.load(ko_ptr + kp, mask=mask_n, other=0)
            k_sum = tl.load(ksum_ptr + kp, mask=mask_n, other=0)
        else:
            k_off = tl.load(ko_ptr + kp)
            k_sum = tl.load(ksum_ptr + kp)
        k_a = (k_sum + k_off * D).to(tl.float32)
        k_b = k_off.to(tl.float32)
        s_f = s_f + q_off[:, None] * k_a[None, :] + q_sum[:, None] * k_b[None, :]  # exact: all terms < 2^24
    if MASKED:
        k_scale = tl.load(ks_ptr + kp, mask=mask_n, other=0.0)
    else:
        k_scale = tl.load(ks_ptr + kp)
    s_f = s_f * (q_scale[:, None] * k_scale[None, :])
    if MASKED:
        s_f = tl.where(mask_n[None, :], s_f, -1.0e30)
    m_new = tl.maximum(m_i, tl.max(s_f, axis=1))
    alpha = tl.math.exp2(m_i - m_new)
    p = tl.math.exp2(s_f - m_new[:, None])
    l_i = l_i * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None]
    if MASKED:
        v = tl.load(v_base + offs_n[:, None] * stride_vl + offs_d[None, :], mask=mask_n[:, None], other=0.0)
    else:
        v = tl.load(v_base + offs_n[:, None] * stride_vl + offs_d[None, :])
    if v.dtype == tl.float32:
        acc += tl.dot(p, v, input_precision="ieee")
    else:
        acc += tl.dot(p.to(v.dtype), v)
    return m_new, l_i, acc


@triton.jit
def _attend_segment(
    q, q_scale, q_off, q_sum, m_i, l_i, acc,
    kc_ptr, ks_ptr, ko_ptr, ksum_ptr, v_ptr,
    b, h, Lk,
    stride_kb, stride_kl, stride_kh,
    stride_vb, stride_vl, stride_vh,
    stride_kpb, stride_kpl, stride_kph,
    offs_d,
    D: tl.constexpr, ASYMMETRIC: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """One K/V segment: all key tiles, online-softmax state in / out. The
    full tiles run unmasked; at most one masked tail tile."""
    k_base = kc_ptr + b * stride_kb + h * stride_kh
    v_base = v_ptr + b * stride_vb + h * stride_vh
    kp_base = b * stride_kpb + h * stride_kph
    n_full = (Lk // BLOCK_N) * BLOCK_N
    for start_n in range(0, n_full, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        m_i, l_i, acc = _attend_tile(
            q, q_scale, q_off, q_sum, m_i, l_i, acc, k_base, v_base, ks_ptr, ko_ptr, ksum_ptr, kp_base,
            offs_n, Lk, stride_kl, stride_vl, stride_kpl, offs_d, D, ASYMMETRIC, False,
        )
    if n_full < Lk:
        offs_n = n_full + tl.arange(0, BLOCK_N)
        m_i, l_i, acc = _attend_tile(
            q, q_scale, q_off, q_sum, m_i, l_i, acc, k_base, v_base, ks_ptr, ko_ptr, ksum_ptr, kp_base,
            offs_n, Lk, stride_kl, stride_vl, stride_kpl, offs_d, D, ASYMMETRIC, True,
        )
    return m_i, l_i, acc


@triton.autotune(configs=_attn_configs(), key=["D", "LQ_BUCKET", "LK_BUCKET", "ASYMMETRIC", "HAS_SEG2", "HAS_RMSNORM"])
@triton.jit
def _int8_qk_attn_kernel(
    q_ptr, q_gamma_ptr,
    kc_ptr, ks_ptr, ko_ptr, ksum_ptr, v_ptr,
    kc2_ptr, ks2_ptr, ko2_ptr, ksum2_ptr, v2_ptr,
    o_ptr,
    H, Lq, Lk, Lk2, qk_scale, rms_scale, q_rho,
    stride_qb, stride_ql, stride_qh,
    stride_kb, stride_kl, stride_kh,
    stride_vb, stride_vl, stride_vh,
    stride_kpb, stride_kpl, stride_kph,
    stride_kb2, stride_kl2, stride_kh2,
    stride_vb2, stride_vl2, stride_vh2,
    stride_kpb2, stride_kpl2, stride_kph2,
    stride_ob, stride_ol, stride_oh,
    LQ_BUCKET, LK_BUCKET,
    D: tl.constexpr,
    QMIN: tl.constexpr,
    QMAX: tl.constexpr,
    ASYMMETRIC: tl.constexpr,
    CODE_OFFSET: tl.constexpr,
    HAS_SEG2: tl.constexpr,
    HAS_RMSNORM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    mask_m = offs_m < Lq

    # ---- Q block: load the float rows, (rms-norm,) quantize in registers ----
    q_base = q_ptr + b * stride_qb + h * stride_qh
    q_raw = tl.load(q_base + offs_m[:, None] * stride_ql + offs_d[None, :], mask=mask_m[:, None], other=0.0)
    if HAS_RMSNORM:
        gamma = tl.load(q_gamma_ptr + h * D + offs_d).to(tl.float32)
        q_raw = _rms_norm_rows(q_raw, gamma[None, :], rms_scale)
        q_raw = tl.where(mask_m[:, None], q_raw, tl.zeros_like(q_raw))  # padding rows: 0/0 would be nan
    q_f = q_raw.to(tl.float32)
    row_min = tl.minimum(tl.min(q_f, axis=1), 0.0)
    row_max = tl.maximum(tl.max(q_f, axis=1), 0.0)
    q_scale, q_zp = _row_qparams(row_min, row_max, q_raw, q_rho, QMIN, QMAX, not ASYMMETRIC)
    q_codes = libdevice.rint(libdevice.div_rn(q_f, q_scale[:, None])) + q_zp[:, None]
    q_codes = tl.minimum(tl.maximum(q_codes, QMIN * 1.0), QMAX * 1.0)
    q_int = q_codes.to(tl.int32) - CODE_OFFSET
    q = q_int.to(tl.int8)
    # softmax scale and log2(e) folded into the per-query scale (exp2 below)
    q_scale = q_scale * qk_scale
    if ASYMMETRIC:
        q_off = CODE_OFFSET * 1.0 - q_zp  # exact small integers in fp32
        q_sum = tl.sum(q_int, axis=1).to(tl.float32)
    else:
        q_off = q_scale * 0.0
        q_sum = q_scale * 0.0

    m_i = tl.full([BLOCK_M], -1.0e30, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)

    m_i, l_i, acc = _attend_segment(
        q, q_scale, q_off, q_sum, m_i, l_i, acc,
        kc_ptr, ks_ptr, ko_ptr, ksum_ptr, v_ptr, b, h, Lk,
        stride_kb, stride_kl, stride_kh, stride_vb, stride_vl, stride_vh, stride_kpb, stride_kpl, stride_kph,
        offs_d, D, ASYMMETRIC, BLOCK_N,
    )
    if HAS_SEG2:
        m_i, l_i, acc = _attend_segment(
            q, q_scale, q_off, q_sum, m_i, l_i, acc,
            kc2_ptr, ks2_ptr, ko2_ptr, ksum2_ptr, v2_ptr, b, h, Lk2,
            stride_kb2, stride_kl2, stride_kh2, stride_vb2, stride_vl2, stride_vh2, stride_kpb2, stride_kpl2, stride_kph2,
            offs_d, D, ASYMMETRIC, BLOCK_N,
        )

    out = acc / l_i[:, None]
    o_base = o_ptr + b * stride_ob + h * stride_oh
    tl.store(o_base + offs_m[:, None] * stride_ol + offs_d[None, :], out.to(o_ptr.dtype.element_ty), mask=mask_m[:, None])


def _check_kv(kc, v, B, H, D):
    assert kc.dtype == torch.int8 and kc.ndim == 4 and kc.stride(3) == 1, kc.shape
    assert kc.shape[0] == B and kc.shape[2] == H and kc.shape[3] == D, (kc.shape, B, H, D)
    assert v.shape == kc.shape, (v.shape, kc.shape)
    return v if v.stride(3) == 1 else v.contiguous()


def int8_qk_attention_from_codes(
    q: torch.Tensor,
    kc: torch.Tensor, ks: torch.Tensor, ko: torch.Tensor, ksum: torch.Tensor,
    v: torch.Tensor,
    quant_min: int, quant_max: int, symmetric: bool,
    sm_scale: float | None = None,
    q_rms_gamma: torch.Tensor | None = None,
    rms_scale: float | None = None,
    segment2: tuple | None = None,
    q_rho: float = 1.0,
) -> torch.Tensor:
    """Attention from float Q [B, Lq, H, D] (quantized inside the kernel with
    clip ratio `q_rho`, after MultiHeadRMSNorm(q_rms_gamma [H, D], rms_scale)
    if given), already-quantized K (outputs of quantize_rows on
    [B, Lk, H, D]) and float V [B, Lk, H, D]; `segment2` =
    (kc2, ks2, ko2, ksum2, v2) appends a second K/V segment. Returns
    [B, Lq, H, D] in V's dtype."""
    B, Lq, H, D = q.shape
    assert D in (16, 32, 64, 128), f"head_dim {D} not supported"
    v = _check_kv(kc, v, B, H, D)
    Lk = kc.shape[1]
    if q.stride(3) != 1:
        q = q.contiguous()
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(D)
    has_rms = q_rms_gamma is not None
    if has_rms:
        assert q_rms_gamma.shape == (H, D), (q_rms_gamma.shape, H, D)
        q_rms_gamma = q_rms_gamma.contiguous().float()
    if segment2 is not None:
        kc2, ks2, ko2, ksum2, v2 = segment2
        v2 = _check_kv(kc2, v2, B, H, D)
        Lk2 = kc2.shape[1]
    else:
        kc2, ks2, ko2, ksum2, v2, Lk2 = kc, ks, ko, ksum, v, 0
    out = torch.empty((B, Lq, H, D), dtype=v.dtype, device=v.device)
    if B * H == 0 or Lq == 0:
        return out
    if Lk + Lk2 == 0:
        raise ValueError("attention over zero keys")
    grid = lambda meta: (triton.cdiv(Lq, meta["BLOCK_M"]), B * H)
    _int8_qk_attn_kernel[grid](
        q, q_rms_gamma if has_rms else q,
        kc, ks, ko, ksum, v,
        kc2, ks2, ko2, ksum2, v2,
        out,
        H, Lq, Lk, Lk2, float(sm_scale) * _LOG2E, float(rms_scale or 1.0), float(q_rho),
        q.stride(0), q.stride(1), q.stride(2),
        kc.stride(0), kc.stride(1), kc.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        ks.stride(0), ks.stride(1), ks.stride(2),
        kc2.stride(0), kc2.stride(1), kc2.stride(2),
        v2.stride(0), v2.stride(1), v2.stride(2),
        ks2.stride(0), ks2.stride(1), ks2.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        triton.next_power_of_2(Lq), triton.next_power_of_2(Lk + Lk2),
        D=D, QMIN=int(quant_min), QMAX=int(quant_max), ASYMMETRIC=not symmetric,
        CODE_OFFSET=code_offset_for(quant_min, quant_max),
        HAS_SEG2=segment2 is not None, HAS_RMSNORM=has_rms,
    )
    return out


def int8_qk_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    quant_min: int, quant_max: int, symmetric: bool, sm_scale: float | None = None,
    q_rho: float = 1.0, k_rho: float = 1.0,
) -> torch.Tensor:
    """q [B, Lq, H, D], k / v [B, Lk, H, D] float -> [B, Lq, H, D] in v's dtype.
    Q and K are quantized per (batch, token, head) row exactly as
    DynamicPerTokenFakeQuantize(quant_min, quant_max, symmetric) would (K by
    the quantize_rows pass, Q inside the kernel; clip ratios q_rho / k_rho),
    then attention runs with the integer Q K^T kernel."""
    assert q.ndim == 4 and k.ndim == 4 and v.ndim == 4
    kc, ks, ko, ksum = quantize_rows(k, quant_min, quant_max, symmetric, rho=k_rho)
    return int8_qk_attention_from_codes(q, kc, ks, ko, ksum, v, quant_min, quant_max, symmetric, sm_scale, q_rho=q_rho)


def int8_qk_attention_rms(
    q: torch.Tensor, q_gamma: torch.Tensor,
    k_segments: list[tuple[torch.Tensor, torch.Tensor]],
    v_segments: list[torch.Tensor],
    rms_scale: float,
    quant_min: int, quant_max: int, symmetric: bool, sm_scale: float | None = None,
    q_rho: float = 1.0, k_rhos: list[float] | None = None,
) -> torch.Tensor:
    """ss_generator self-attention form: Q and every K segment pass through
    MultiHeadRMSNorm (their own gamma [H, D], common scale) and are quantized
    (clip ratios q_rho, k_rhos per segment); attention runs over the
    concatenation of the (one or two) K/V segments without materializing it."""
    assert 1 <= len(k_segments) <= 2 and len(v_segments) == len(k_segments)
    k_rhos = list(k_rhos) if k_rhos is not None else [1.0] * len(k_segments)
    codes = [quantize_rows(k, quant_min, quant_max, symmetric, rms_gamma=g, rms_scale=rms_scale, rho=r) for (k, g), r in zip(k_segments, k_rhos)]
    seg2 = (*codes[1], v_segments[1]) if len(codes) == 2 else None
    return int8_qk_attention_from_codes(
        q, *codes[0], v_segments[0], quant_min, quant_max, symmetric, sm_scale,
        q_rms_gamma=q_gamma, rms_scale=rms_scale, segment2=seg2, q_rho=q_rho,
    )
