"""Integer-side re-implementation of the fake quantizers' arithmetic.

Everything here mirrors, bit for bit, what the fake-quant classes in
ptq4sam3d.quantization.fake_quant compute in float32 -- the same divisions,
the same torch.round (half-to-even), the same clamps -- but returns the
integer codes and the (scale, zero_point) pairs instead of the dequantized
floats. A real kernel then evaluates

    y[m, n] = sum_k (qa[m, k] - zpa[m]) * sa[m] * (qw[n, k] - zpw[n]) * sw[n] + b[n]
            = sa[m] * sw[n] * ( acc[m, n] - zpa[m] * colsum_w[n]
                                - zpw[n] * rowsum_a[m] + K * zpa[m] * zpw[n] ) + b[n]

with acc = qa @ qw^T accumulated exactly in int32, which is mathematically
identical to the fake-quant F.linear on the dequantized operands; the only
difference left is floating-point summation order.
"""

from __future__ import annotations

import torch

from ptq4sam3d.quantization.fake_quant import AdaRoundFakeQuantize, DynamicPerTokenFakeQuantize, QuantizeBase
from ptq4sam3d.quantization.utils_quant import quant_bounds

FP32_EPS = torch.finfo(torch.float32).eps


# --------------------------------------------------------------------------- #
# activations: DynamicPerTokenFakeQuantize
# --------------------------------------------------------------------------- #
def per_token_qparams(x2d: torch.Tensor, bit: int, symmetric: bool, rho: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """(scale[M] fp32, zero_point[M] int32) exactly as DynamicPerTokenFakeQuantize
    derives them from a (M, K) input.

    The fake quantizer does this arithmetic in the INPUT dtype: under fp16
    autocast (the backbone) the range, the scale and min / scale are each
    rounded to fp16 before the codes are computed in float32
    (utils_quant.fake_quantize_per_channel_affine upcasts x and the scale).
    This function must keep the same dtype behaviour -- it is the reference
    the Triton quantizer and the deployed layers are checked against.

    `rho` is the clip ratio of DynamicClipPerTokenFakeQuantize (GPR): the
    scale becomes rho * scale (one fp32 multiply) while the zero point keeps
    the row's real range, so the integer saturation clips the row."""
    quant_min, quant_max = quant_bounds(bit, symmetric)
    min_val = torch.minimum(x2d.amin(dim=1), torch.zeros(x2d.shape[0], device=x2d.device, dtype=x2d.dtype))
    max_val = torch.maximum(x2d.amax(dim=1), torch.zeros(x2d.shape[0], device=x2d.device, dtype=x2d.dtype))
    if symmetric:
        max_abs = torch.maximum(min_val.abs(), max_val)
        scale = (max_abs / ((quant_max - quant_min) / 2.0)).clamp_min(FP32_EPS)
        zero_point = torch.zeros(scale.shape, dtype=torch.int32, device=scale.device)
    else:
        scale = ((max_val - min_val) / float(quant_max - quant_min)).clamp_min(FP32_EPS)
        zero_point = (quant_min - torch.round(min_val / scale)).clamp(quant_min, quant_max).to(torch.int32)
    scale = scale.float()
    if rho != 1.0:
        scale = (scale * rho).clamp_min(FP32_EPS)
    return scale, zero_point


def store_offset_for(bit: int, symmetric: bool) -> int:
    """Codes are held in int8: the 8-bit asymmetric range 0..255 is stored as
    code - 128 (the GEMM epilogue corrects with zp_shift = offset - zero_point);
    every other range fits as is."""
    quant_min, quant_max = quant_bounds(bit, symmetric)
    return 0 if quant_max <= 127 else 128


def quantize_per_token(x2d: torch.Tensor, bit: int, symmetric: bool, rho: float = 1.0, store_offset: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Integer codes (int8 holding quant_min - store_offset .. quant_max - store_offset),
    scale, zero_point (the true zero point) for a (M, K) tensor -- the torch
    reference the Triton quantizer must match."""
    quant_min, quant_max = quant_bounds(bit, symmetric)
    if not (-128 <= quant_min - store_offset and quant_max - store_offset <= 127):
        raise ValueError(f"codes {quant_min}..{quant_max} minus store offset {store_offset} do not fit int8")
    scale, zero_point = per_token_qparams(x2d, bit, symmetric, rho)
    q = torch.round(x2d.float() / scale[:, None]) + zero_point[:, None].float()
    q = (q.clamp(quant_min, quant_max) - store_offset).to(torch.int8)
    return q, scale, zero_point


def dequantize_per_token(q: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor, store_offset: int = 0) -> torch.Tensor:
    return (q.float() + float(store_offset) - zero_point[:, None].float()) * scale[:, None]


# --------------------------------------------------------------------------- #
# weights: FixedFakeQuantize / AdaRoundFakeQuantize (per-output-channel)
# --------------------------------------------------------------------------- #
def export_weight(weight: torch.Tensor, quantizer: QuantizeBase, hardened_check: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Integer codes for `weight` ((N, K) float) under `quantizer`, exactly as
    the quantizer's forward would round them:

      * AdaRound with live alpha  -> floor(w/s) + (alpha >= 0)   (get_hard_value)
      * everything else           -> round(w/s)                  (nearest)

    Returns (qw int8 (N, K) holding quant_min..quant_max, scale fp32 (N,),
    zero_point int32 (N,)). Only per-output-channel (ch_axis=0) or per-tensor
    quantizers are supported, which is all the project uses for weights."""
    if quantizer.ch_axis not in (0, -1):
        raise ValueError(f"unsupported weight ch_axis {quantizer.ch_axis}")
    w = weight.detach().float()
    scale = quantizer.scale.detach().float().to(w.device).reshape(-1)
    zero_point = quantizer.zero_point.detach().to(torch.int32).to(w.device).reshape(-1)
    if quantizer.ch_axis == -1:
        scale = scale.expand(w.shape[0]).contiguous()
        zero_point = zero_point.expand(w.shape[0]).contiguous()
    if scale.numel() != w.shape[0]:
        raise ValueError(f"weight scale has {scale.numel()} entries for {w.shape[0]} output channels; was the quantizer calibrated?")
    raw_scale = scale
    scale = scale.clamp_min(FP32_EPS)  # the fake quantizer's forward clamps the same way
    if isinstance(quantizer, AdaRoundFakeQuantize) and quantizer.adaround and quantizer.alpha is not None:
        q = torch.floor(w / scale[:, None]) + (quantizer.alpha.detach() >= 0).to(w.dtype).to(w.device)
    else:
        q = torch.round(w / scale[:, None])
        if hardened_check and getattr(quantizer, "hardened", False):
            # a hardened (reconstructed) weight lives exactly on the grid of the
            # scale it was hardened with; a different scale here would silently
            # re-round it onto another grid and discard the AdaRound result.
            # Rows whose calibrated scale is below FP32_EPS (all-zero output
            # channels, e.g. unused logits of slat_decoder_mesh.out_layer) are
            # exempt: their weights are ~0 and the forward clamps the scale to
            # eps anyway, which puts the stored value off the eps grid.
            valid = raw_scale > FP32_EPS
            ratio = w[valid] / scale[valid, None]
            off_grid = (ratio - torch.round(ratio)).abs().max().item() if bool(valid.any()) else 0.0
            # the hardened value q*s is stored in the module's weight dtype:
            # exact in fp32, but slat_generator / the decoders keep fp16
            # weights (relative rounding 2^-11, i.e. up to ~0.004 grid units
            # at |q| = 8 and ~0.06 at |q| = 128 for 8-bit weights; bf16 2^-8).
            # Tolerance: twice that bound. A wrong scale puts elements anywhere
            # in [0, 0.5) instead.
            rel = {torch.float16: 2.0 ** -11, torch.bfloat16: 2.0 ** -8}.get(weight.dtype)
            grid_half = max(abs(quantizer.quant_min), abs(quantizer.quant_max))
            tol = 1e-3 if rel is None else max(1e-3, 2.0 * rel * grid_half)
            if off_grid > tol:
                raise ValueError(
                    f"hardened weight is not on this quantizer's grid (max |w/s - round(w/s)| = {off_grid:.3f}, "
                    f"tolerance {tol} for {weight.dtype}); the checkpoint's weight scale does not match the loaded quantizer scale"
                )
    q = (q + zero_point[:, None].float()).clamp(quantizer.quant_min, quantizer.quant_max).to(torch.int8)
    return q, scale, zero_point


def dequantize_weight(qw: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor) -> torch.Tensor:
    return (qw.float() - zero_point[:, None].float()) * scale[:, None]


# --------------------------------------------------------------------------- #
# 4-bit packing
# --------------------------------------------------------------------------- #
def pack_int4_halves(q: torch.Tensor) -> torch.Tensor:
    """Pack a (N, K) int8 tensor of 4-bit codes into (N, K/2) uint8 where byte j
    holds code[:, j] in the low nibble and code[:, j + K/2] in the high nibble.
    This "two halves" layout lets a GEMM kernel read the unpacked activation
    in its natural column order (A[:, j] against the low nibble, A[:, K/2 + j]
    against the high nibble) with no interleaving. Signed codes are stored in
    two's complement (4-bit)."""
    N, K = q.shape
    if K % 2:
        raise ValueError("K must be even to pack int4")
    half = K // 2
    lo = (q[:, :half].to(torch.int16) & 0xF).to(torch.uint8)
    hi = (q[:, half:].to(torch.int16) & 0xF).to(torch.uint8)
    return (lo | (hi << 4)).contiguous()


def unpack_int4_halves(packed: torch.Tensor, signed: bool = True) -> torch.Tensor:
    """Inverse of pack_int4_halves -> (N, K) int8."""
    lo = (packed & 0xF).to(torch.int16)
    hi = (packed >> 4).to(torch.int16)
    if signed:
        lo = torch.where(lo >= 8, lo - 16, lo)
        hi = torch.where(hi >= 8, hi - 16, hi)
    return torch.cat([lo, hi], dim=1).to(torch.int8)


def pack_int4_interleaved(q: torch.Tensor) -> torch.Tensor:
    """Pack (M, K) 4-bit codes into (M, K/2) uint8 with element k at bit
    position 4*(k % 2) of byte k // 2 -- the little-endian-within-word layout
    CUTLASS's int4b_t row-major tensors use (element i of a row sits at bits
    [4i, 4i+4) of the row's byte stream)."""
    M, K = q.shape
    if K % 2:
        raise ValueError("K must be even to pack int4")
    lo = (q[:, 0::2].to(torch.int16) & 0xF).to(torch.uint8)
    hi = (q[:, 1::2].to(torch.int16) & 0xF).to(torch.uint8)
    return (lo | (hi << 4)).contiguous()


# --------------------------------------------------------------------------- #
# helpers for inspecting a fake-quant layer
# --------------------------------------------------------------------------- #
def activation_rho(aq) -> float:
    """The clip ratio of a DynamicClipPerTokenFakeQuantize (1.0 for the plain dynamic quantizer)."""
    return float(getattr(aq, "rho", 1.0))


def activation_quantizer_spec(aq: QuantizeBase) -> dict:
    if not isinstance(aq, DynamicPerTokenFakeQuantize):
        raise TypeError(f"only DynamicPerTokenFakeQuantize activations can be deployed, got {type(aq).__name__}")
    return {"bit": aq.bit, "symmetric": aq.symmetric, "rho": activation_rho(aq)}
