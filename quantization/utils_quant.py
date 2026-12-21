from __future__ import annotations

import torch


def round_ste(x: torch.Tensor) -> torch.Tensor:
    """Round with a straight-through estimator."""
    return (x.round() - x).detach() + x


def grad_scale(x: torch.Tensor, scale: float) -> torch.Tensor:
    return (x - x * scale).detach() + x * scale


def fake_quantize_per_tensor_affine(
    x: torch.Tensor,
    scale: torch.Tensor | float,
    zero_point: torch.Tensor | int | float,
    quant_min: int,
    quant_max: int,
) -> torch.Tensor:
    x_dtype = x.dtype
    x_float = x.float()
    scale_t = torch.as_tensor(scale, dtype=torch.float32, device=x.device).clamp_min(torch.finfo(torch.float32).eps)
    zp_t = torch.as_tensor(zero_point, dtype=torch.float32, device=x.device)
    x_int = round_ste(x_float / scale_t) + zp_t
    x_quant = torch.clamp(x_int, quant_min, quant_max)
    return ((x_quant - zp_t) * scale_t).to(x_dtype)


def fake_quantize_per_channel_affine(
    x: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor,
    ch_axis: int,
    quant_min: int,
    quant_max: int,
) -> torch.Tensor:
    x_dtype = x.dtype
    x_float = x.float()
    if ch_axis < 0:
        ch_axis += x_float.ndim
    shape = [1] * x.ndim
    shape[ch_axis] = x.shape[ch_axis]
    scale = scale.to(device=x.device, dtype=torch.float32).reshape(shape).clamp_min(torch.finfo(torch.float32).eps)
    zero_point = zero_point.to(device=x.device, dtype=torch.float32).reshape(shape)
    x_int = round_ste(x_float / scale) + zero_point
    x_quant = torch.clamp(x_int, quant_min, quant_max)
    return ((x_quant - zero_point) * scale).to(x_dtype)


def fake_quantize_learnable_per_tensor_affine_training(
    x: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor | int | float,
    quant_min: int,
    quant_max: int,
    grad_factor: float,
) -> torch.Tensor:
    return fake_quantize_per_tensor_affine(
        x,
        grad_scale(scale, grad_factor),
        zero_point,
        quant_min,
        quant_max,
    )


def fake_quantize_learnable_per_channel_affine_training(
    x: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor,
    ch_axis: int,
    quant_min: int,
    quant_max: int,
    grad_factor: float,
) -> torch.Tensor:
    return fake_quantize_per_channel_affine(
        x,
        grad_scale(scale, grad_factor),
        zero_point,
        ch_axis,
        quant_min,
        quant_max,
    )


def quant_bounds(bit: int, symmetric: bool) -> tuple[int, int]:
    if symmetric:
        return -(2 ** (bit - 1)), 2 ** (bit - 1) - 1
    return 0, 2**bit - 1
