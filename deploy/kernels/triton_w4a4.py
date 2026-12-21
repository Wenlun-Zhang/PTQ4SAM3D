"""Triton kernels for the deployed W4A4 linear layer.

Two kernels:

quantize_per_token
    One program per activation row: min/max over the row (0 included, as the
    fake quantizer does), scale / zero-point in float32 with IEEE
    round-to-nearest division (libdevice div_rn, so the codes are bit-identical
    to torch's), codes stored as int8 (0..15) and, optionally, additionally as
    CUTLASS-style interleaved packed signed int4 (code - 8).

w4a4_gemm
    C[M, N] = epilogue( A[M, K] (int8 codes) @ W[N, K]^T (4-bit codes) )
    W is stored packed as uint8 [N, K/2] in the "two halves" layout
    (pack_int4_halves): byte j = W[:, j] (low nibble) | W[:, K/2 + j] << 4.
    Per K-tile the kernel loads one packed tile, sign-extends both nibbles and
    issues two int8 tensor-core dots -- against A[:, j-range] and
    A[:, K/2 + j-range] -- so no in-register interleave is needed. The int32
    accumulator is exact; the fused epilogue applies the per-token activation
    (scale, zero_point), the per-output-channel weight scale and the bias.

The arithmetic datapath is INT8 tensor cores (sm80+ IMMA); weights are 4-bit
in memory. A genuine INT4 x INT4 tensor-core path is in cutlass_int4.py.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


# --------------------------------------------------------------------------- #
# per-token activation quantization
# --------------------------------------------------------------------------- #
@triton.jit
def _row_qparams(row_min, row_max, like, rho, QMIN: tl.constexpr, QMAX: tl.constexpr, SYMMETRIC: tl.constexpr):
    """(scale, zero_point) of one row exactly as DynamicPerTokenFakeQuantize
    computes them on a tensor of `like`'s dtype. The fake quantizer does its
    scale arithmetic in the INPUT dtype: for fp16 / bf16 inputs the range
    (max - min), the scale and min / scale are each rounded to that dtype
    (torch computes a half op in float32 and rounds the result); a tensor
    divided by a python scalar is a multiply by the float32 reciprocal. The
    `.to(like.dtype).to(tl.float32)` round trips reproduce those roundings
    and are no-ops for float32 inputs.

    `rho` (fp32 scalar) is DynamicClipPerTokenFakeQuantize's clip ratio: the
    zero point is derived from the unclipped scale, then the scale is
    multiplied by rho in fp32 (`scale.float() * rho`, clamped like the
    fake-quant op does); rho = 1 leaves everything bit-identical."""
    eps: tl.constexpr = 1.1920928955078125e-07
    if SYMMETRIC:
        max_abs = tl.maximum(-row_min, row_max)
        inv_range: tl.constexpr = 1.0 / ((QMAX - QMIN) / 2.0)
        scale = (max_abs * inv_range).to(like.dtype).to(tl.float32)
        scale = tl.maximum(scale, eps)
        zp = 0.0
    else:
        inv_range: tl.constexpr = 1.0 / ((QMAX - QMIN) * 1.0)
        rng = (row_max - row_min).to(like.dtype).to(tl.float32)
        scale = (rng * inv_range).to(like.dtype).to(tl.float32)
        scale = tl.maximum(scale, eps)
        ratio = libdevice.div_rn(row_min, scale).to(like.dtype).to(tl.float32)
        zp = QMIN - libdevice.rint(ratio)
        zp = tl.minimum(tl.maximum(zp, QMIN * 1.0), QMAX * 1.0)
    scale = tl.maximum(scale * rho, eps)
    return scale, zp


@triton.jit
def _quantize_per_token_kernel(
    x_ptr,
    q_ptr,
    scale_ptr,
    zp_ptr,
    packed_ptr,
    zp_shift_ptr,
    K,
    rho,
    stride_xm,
    stride_qm,
    stride_pm,
    QMIN: tl.constexpr,
    QMAX: tl.constexpr,
    SYMMETRIC: tl.constexpr,
    PACK_SIGNED: tl.constexpr,
    PACK_OFFSET: tl.constexpr,
    STORE_OFFSET: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Codes are stored as int8 `code - STORE_OFFSET` (128 for the 8-bit
    asymmetric range, 0 otherwise); zp_shift = offset - zero_point is always
    written, with the offset of the tensor a GEMM reads (PACK_OFFSET for the
    packed int4 output, STORE_OFFSET for the int8 codes)."""
    row = tl.program_id(0)
    half: tl.constexpr = BLOCK_K // 2
    offs = tl.arange(0, half)
    # even / odd columns loaded separately so the packed output (byte j holds
    # columns 2j and 2j+1) needs no shuffle; min/max are taken over both.
    mask = (2 * offs) < K
    mask_odd = (2 * offs + 1) < K
    # read as contiguous (even, odd) pairs -- one coalesced load -- then split
    pair_cols = 2 * offs[:, None] + tl.arange(0, 2)[None, :]
    x_pair = tl.load(x_ptr + row * stride_xm + pair_cols, mask=pair_cols < K, other=0.0)
    x_even_raw, x_odd_raw = tl.split(x_pair)
    x_even = x_even_raw.to(tl.float32)
    x_odd = x_odd_raw.to(tl.float32)
    row_min = tl.minimum(tl.min(x_even, axis=0), tl.min(x_odd, axis=0))
    row_max = tl.maximum(tl.max(x_even, axis=0), tl.max(x_odd, axis=0))
    row_min = tl.minimum(row_min, 0.0)
    row_max = tl.maximum(row_max, 0.0)
    # scale / zero-point with the fake quantizer's own (input-dtype) rounding;
    # the quantization itself is float32 with IEEE division, as in
    # utils_quant.fake_quantize_per_channel_affine.
    scale, zp = _row_qparams(row_min, row_max, x_even_raw, rho, QMIN, QMAX, SYMMETRIC)
    q_even = libdevice.rint(libdevice.div_rn(x_even, scale)) + zp
    q_odd = libdevice.rint(libdevice.div_rn(x_odd, scale)) + zp
    q_even = tl.minimum(tl.maximum(q_even, QMIN * 1.0), QMAX * 1.0)
    q_odd = tl.minimum(tl.maximum(q_odd, QMIN * 1.0), QMAX * 1.0)
    qe = q_even.to(tl.int32)
    qo = q_odd.to(tl.int32)
    q_pair = tl.join((qe - STORE_OFFSET).to(tl.int8), (qo - STORE_OFFSET).to(tl.int8))  # one coalesced int8 store
    tl.store(q_ptr + row * stride_qm + pair_cols, q_pair, mask=pair_cols < K)
    tl.store(scale_ptr + row, scale)
    tl.store(zp_ptr + row, zp.to(tl.int32))
    if PACK_SIGNED:
        se = (qe - PACK_OFFSET) & 0xF
        so = (qo - PACK_OFFSET) & 0xF
        packed = (se | (so << 4)).to(tl.uint8)
        tl.store(packed_ptr + row * stride_pm + offs, packed, mask=mask)
        # the fused CUTLASS epilogue consumes (PACK_OFFSET - zp) directly
        tl.store(zp_shift_ptr + row, (PACK_OFFSET - zp).to(tl.int32))
    else:
        tl.store(zp_shift_ptr + row, (STORE_OFFSET - zp).to(tl.int32))


def quantize_per_token(
    x2d: torch.Tensor,
    quant_min: int,
    quant_max: int,
    symmetric: bool,
    pack_signed_offset: int | None = None,
    rho: float = 1.0,
    store_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Returns (q int8 (M, K), scale fp32 (M,), zero_point int32 (M,), packed, zp_shift).
    `q` holds code - store_offset (qparams.store_offset_for: 128 for 8-bit
    asymmetric codes, 0 otherwise); `zero_point` is the true zero point.
    `packed` is None unless `pack_signed_offset` is given, in which case it is
    the (M, K/2) uint8 interleaved packing of (q - offset) as signed 4-bit.
    `zp_shift` = offset - zero_point (int32), the per-row correction the fused
    epilogues consume, with offset = pack_signed_offset for the packed tensor
    and store_offset for the int8 codes. `rho`: the clip ratio (_row_qparams)."""
    assert x2d.ndim == 2 and x2d.is_cuda
    M, K = x2d.shape
    if x2d.stride(1) != 1:
        x2d = x2d.contiguous()
    q = torch.empty((M, K), dtype=torch.int8, device=x2d.device)
    scale = torch.empty((M,), dtype=torch.float32, device=x2d.device)
    zp = torch.empty((M,), dtype=torch.int32, device=x2d.device)
    zp_shift = torch.empty((M,), dtype=torch.int32, device=x2d.device)
    pack = pack_signed_offset is not None
    if pack:
        assert K % 2 == 0
        packed = torch.empty((M, K // 2), dtype=torch.uint8, device=x2d.device)
    else:
        packed = q  # dummy pointer, never written
    BLOCK_K = max(32, triton.next_power_of_2(K))
    if M == 0:
        return q, scale, zp, (packed if pack else None), zp_shift
    _quantize_per_token_kernel[(M,)](
        x2d, q, scale, zp, packed, zp_shift,
        K, float(rho), x2d.stride(0), q.stride(0), packed.stride(0),
        QMIN=quant_min, QMAX=quant_max, SYMMETRIC=symmetric,
        PACK_SIGNED=pack, PACK_OFFSET=(pack_signed_offset or 0), STORE_OFFSET=int(store_offset),
        BLOCK_K=BLOCK_K,
        num_warps=4 if BLOCK_K <= 1024 else 8,
    )
    return q, scale, zp, (packed if pack else None), zp_shift


# --------------------------------------------------------------------------- #
# per-token fake quantization (quantize + dequantize in one pass)
# --------------------------------------------------------------------------- #
@triton.jit
def _fake_quantize_per_token_kernel(
    x_ptr,
    y_ptr,
    K,
    rho,
    stride_xm,
    stride_ym,
    QMIN: tl.constexpr,
    QMAX: tl.constexpr,
    SYMMETRIC: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """y[row] = dequant(quant(x[row])) with the per-row (scale, zero_point) of
    DynamicPerTokenFakeQuantize, same arithmetic as utils_quant.
    fake_quantize_per_channel_affine: float32 IEEE division by the scale,
    round-half-even, clamp, (q - zp) * scale, cast to the input dtype."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0)
    xf = x.to(tl.float32)
    row_min = tl.minimum(tl.min(xf, axis=0), 0.0)
    row_max = tl.maximum(tl.max(xf, axis=0), 0.0)
    scale, zp = _row_qparams(row_min, row_max, x, rho, QMIN, QMAX, SYMMETRIC)
    q = libdevice.rint(libdevice.div_rn(xf, scale)) + zp
    q = tl.minimum(tl.maximum(q, QMIN * 1.0), QMAX * 1.0)
    y = (q - zp) * scale
    tl.store(y_ptr + row * stride_ym + offs, y.to(x.dtype), mask=mask)


def fake_quantize_per_token(x2d: torch.Tensor, quant_min: int, quant_max: int, symmetric: bool, rho: float = 1.0) -> torch.Tensor:
    """Fused equivalent of DynamicPerTokenFakeQuantize.forward on a (M, K)
    tensor (DynamicClipPerTokenFakeQuantize with `rho`): one kernel instead of
    ~12 elementwise / reduction launches. Returns a new tensor of x2d's dtype."""
    assert x2d.ndim == 2 and x2d.is_cuda
    M, K = x2d.shape
    if x2d.stride(1) != 1:
        x2d = x2d.contiguous()
    y = torch.empty((M, K), dtype=x2d.dtype, device=x2d.device)
    if M == 0:
        return y
    BLOCK_K = max(32, triton.next_power_of_2(K))
    _fake_quantize_per_token_kernel[(M,)](
        x2d, y, K, float(rho), x2d.stride(0), y.stride(0),
        QMIN=quant_min, QMAX=quant_max, SYMMETRIC=symmetric, BLOCK_K=BLOCK_K,
        num_warps=1 if BLOCK_K <= 128 else (4 if BLOCK_K <= 1024 else 8),
    )
    return y


# --------------------------------------------------------------------------- #
# W4A4 GEMM with fused dequantization epilogue
# --------------------------------------------------------------------------- #
def _gemm_configs():
    cfgs = []
    for bm, bn, bk, stages, warps in [
        (64, 64, 128, 4, 4),
        (64, 128, 128, 4, 4),
        (128, 64, 128, 4, 4),
        (128, 128, 128, 3, 8),
        (128, 128, 256, 3, 8),
        (64, 256, 128, 3, 8),
        (128, 256, 128, 3, 8),
        (64, 128, 256, 3, 4),
        (32, 128, 128, 4, 4),
        (32, 64, 128, 4, 4),
        (16, 128, 128, 4, 4),
        (16, 64, 256, 4, 4),
    ]:
        cfgs.append(triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": 8}, num_stages=stages, num_warps=warps))
    return cfgs


@triton.autotune(configs=_gemm_configs(), key=["N", "K", "M_BUCKET"])
@triton.jit
def _w4a4_gemm_kernel(
    a_ptr, w_ptr, c_ptr,
    a_scale_ptr, a_zp_ptr, w_scale_ptr, w_colsum_ptr, bias_ptr,
    M, N, K, M_BUCKET,
    stride_am, stride_ak,
    stride_wn, stride_wk,
    stride_cm, stride_cn,
    HAS_BIAS: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    A_OFFSET: tl.constexpr,
    W_PACKED: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
):
    """A: int8 codes minus A_OFFSET (0, or 128 for 8-bit asymmetric codes);
    W: 4-bit codes packed in halves (W_PACKED, two dots per K tile) or plain
    int8 codes (one dot per K tile: W8A8 / W4A8 on the INT8 datapath)."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)

    if W_PACKED:
        HALF_K: tl.constexpr = BLOCK_K // 2
        K_half = K // 2
        offs_k = tl.arange(0, HALF_K)
        a_lo_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        a_hi_ptrs = a_lo_ptrs + K_half * stride_ak
        w_ptrs = w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk
        for kp in range(0, tl.cdiv(K_half, HALF_K)):
            k_rem = K_half - kp * HALF_K
            mask_k = offs_k[None, :] < k_rem
            a_lo = tl.load(a_lo_ptrs, mask=mask_m[:, None] & mask_k, other=0)
            a_hi = tl.load(a_hi_ptrs, mask=mask_m[:, None] & mask_k, other=0)
            wp = tl.load(w_ptrs, mask=mask_n[:, None] & mask_k, other=0)
            w_lo = (wp & 0xF).to(tl.int32)
            w_hi = (wp >> 4).to(tl.int32)
            w_lo = tl.where(w_lo >= 8, w_lo - 16, w_lo).to(tl.int8)
            w_hi = tl.where(w_hi >= 8, w_hi - 16, w_hi).to(tl.int8)
            acc = tl.dot(a_lo, tl.trans(w_lo), acc=acc, out_dtype=tl.int32)
            acc = tl.dot(a_hi, tl.trans(w_hi), acc=acc, out_dtype=tl.int32)
            a_lo_ptrs += HALF_K * stride_ak
            a_hi_ptrs += HALF_K * stride_ak
            w_ptrs += HALF_K * stride_wk
    else:
        offs_k = tl.arange(0, BLOCK_K)
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        w_ptrs = w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk
        for kp in range(0, tl.cdiv(K, BLOCK_K)):
            k_rem = K - kp * BLOCK_K
            mask_k = offs_k[None, :] < k_rem
            a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k, other=0)
            w = tl.load(w_ptrs, mask=mask_n[:, None] & mask_k, other=0)
            acc = tl.dot(a, tl.trans(w), acc=acc, out_dtype=tl.int32)
            a_ptrs += BLOCK_K * stride_ak
            w_ptrs += BLOCK_K * stride_wk

    a_scale = tl.load(a_scale_ptr + offs_m, mask=mask_m, other=0.0)
    a_zp = tl.load(a_zp_ptr + offs_m, mask=mask_m, other=0)
    w_scale = tl.load(w_scale_ptr + offs_n, mask=mask_n, other=0.0)
    w_colsum = tl.load(w_colsum_ptr + offs_n, mask=mask_n, other=0)
    # acc was accumulated on (code - A_OFFSET): acc = true_acc - A_OFFSET * colsum
    corrected = acc + (A_OFFSET - a_zp)[:, None] * w_colsum[None, :]
    out = corrected.to(tl.float32) * (a_scale[:, None] * w_scale[None, :])
    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0)
        out = out + bias[None, :]
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, out.to(OUT_DTYPE), mask=mask_m[:, None] & mask_n[None, :])


_TL_DTYPE = {torch.float32: tl.float32, torch.float16: tl.float16, torch.bfloat16: tl.bfloat16}


def w4a4_gemm(
    a_q: torch.Tensor,
    a_scale: torch.Tensor,
    a_zp: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    w_colsum: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
    a_offset: int = 0,
) -> torch.Tensor:
    """a_q int8 (M, K) activation codes minus `a_offset`; w_q either uint8
    (N, K/2) halves-packed signed 4-bit weight codes or int8 (N, K) codes
    (8-bit weights, or 4-bit codes widened); returns (M, N) in out_dtype."""
    M, K = a_q.shape
    assert a_q.dtype == torch.int8
    packed = w_q.dtype == torch.uint8
    if packed:
        N, K_half = w_q.shape
        assert K == 2 * K_half, (K, K_half)
        assert K_half % 16 == 0, "K/2 must be a multiple of 16"
    else:
        assert w_q.dtype == torch.int8 and w_q.shape[1] == K, (w_q.shape, K)
        N = w_q.shape[0]
        assert K % 16 == 0, "K must be a multiple of 16"
    out = torch.empty((M, N), dtype=out_dtype, device=a_q.device)
    if M == 0:
        return out
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)
    _w4a4_gemm_kernel[grid](
        a_q, w_q, out,
        a_scale, a_zp, w_scale, w_colsum, bias if bias is not None else w_scale,
        M, N, K, triton.next_power_of_2(M),
        a_q.stride(0), a_q.stride(1),
        w_q.stride(0), w_q.stride(1),
        out.stride(0), out.stride(1),
        HAS_BIAS=bias is not None,
        OUT_DTYPE=_TL_DTYPE[out_dtype],
        A_OFFSET=int(a_offset),
        W_PACKED=packed,
    )
    return out


# --------------------------------------------------------------------------- #
# standalone dequantization epilogue (for GEMMs that return raw int32)
# --------------------------------------------------------------------------- #
@triton.jit
def _dequant_epilogue_kernel(
    acc_ptr, c_ptr, a_scale_ptr, a_zp_ptr, w_scale_ptr, w_colsum_ptr, bias_ptr,
    M, N, stride_am, stride_cm,
    A_OFFSET: tl.constexpr, HAS_BIAS: tl.constexpr, OUT_DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    acc = tl.load(acc_ptr + offs_m[:, None] * stride_am + offs_n[None, :], mask=mask, other=0)
    a_scale = tl.load(a_scale_ptr + offs_m, mask=mask_m, other=0.0)
    a_zp = tl.load(a_zp_ptr + offs_m, mask=mask_m, other=0)
    w_scale = tl.load(w_scale_ptr + offs_n, mask=mask_n, other=0.0)
    w_colsum = tl.load(w_colsum_ptr + offs_n, mask=mask_n, other=0)
    # acc was accumulated on (code - A_OFFSET): acc = true_acc - A_OFFSET*colsum
    corrected = acc + (A_OFFSET - a_zp)[:, None] * w_colsum[None, :]
    out = corrected.to(tl.float32) * (a_scale[:, None] * w_scale[None, :])
    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0)
        out = out + bias[None, :]
    tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :], out.to(OUT_DTYPE), mask=mask)


def dequant_epilogue(
    acc: torch.Tensor,
    a_scale: torch.Tensor,
    a_zp: torch.Tensor,
    w_scale: torch.Tensor,
    w_colsum: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
    a_offset: int = 0,
) -> torch.Tensor:
    M, N = acc.shape
    out = torch.empty((M, N), dtype=out_dtype, device=acc.device)
    if M == 0:
        return out
    BLOCK_M, BLOCK_N = 32, 128
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _dequant_epilogue_kernel[grid](
        acc, out, a_scale, a_zp, w_scale, w_colsum, bias if bias is not None else w_scale,
        M, N, acc.stride(0), out.stride(0),
        A_OFFSET=a_offset, HAS_BIAS=bias is not None, OUT_DTYPE=_TL_DTYPE[out_dtype],
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=4,
    )
    return out
