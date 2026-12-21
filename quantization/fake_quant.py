from __future__ import annotations

import torch
import torch.nn as nn

from .observer import ObserverBase
from .utils_quant import (
    fake_quantize_learnable_per_channel_affine_training,
    fake_quantize_learnable_per_tensor_affine_training,
    fake_quantize_per_channel_affine,
    fake_quantize_per_tensor_affine,
)


class QuantizeBase(nn.Module):
    def __init__(self, observer=ObserverBase, bit: int = 8, symmetric: bool = False, ch_axis: int = -1):
        super().__init__()
        self.observer = observer(bit=bit, symmetric=symmetric, ch_axis=ch_axis)
        self.bit = bit
        self.symmetric = symmetric
        self.ch_axis = ch_axis
        self.quant_min = self.observer.quant_min
        self.quant_max = self.observer.quant_max
        self.observer_enabled = 0
        self.fake_quant_enabled = 0

    def set_bit(self, bit: int) -> None:
        self.observer.set_bit(bit)
        self.bit = bit
        self.quant_min = self.observer.quant_min
        self.quant_max = self.observer.quant_max

    def set_name(self, name: str) -> None:
        self.name = name

    def calculate_qparams(self):
        return self.observer.calculate_qparams()

    def enable_observer(self) -> None:
        self.observer_enabled = 1

    def disable_observer(self) -> None:
        self.observer_enabled = 0

    def enable_fake_quant(self) -> None:
        self.fake_quant_enabled = 1

    def disable_fake_quant(self) -> None:
        self.fake_quant_enabled = 0

    def extra_repr(self) -> str:
        return (
            f"fake_quant_enabled={self.fake_quant_enabled}, observer_enabled={self.observer_enabled}, "
            f"symmetric={self.symmetric}, bit={self.bit}, ch_axis={self.ch_axis}, "
            f"quant_min={self.quant_min}, quant_max={self.quant_max}"
        )


class FixedFakeQuantize(QuantizeBase):
    def __init__(self, observer, bit: int = 8, symmetric: bool = False, ch_axis: int = -1):
        super().__init__(observer, bit=bit, symmetric=symmetric, ch_axis=ch_axis)
        self.register_buffer("scale", torch.ones(1, dtype=torch.float32))
        self.register_buffer("zero_point", torch.zeros(1, dtype=torch.int32))

    def _refresh_qparams(self, x: torch.Tensor) -> None:
        self.observer(x.detach())
        scale, zero_point = self.observer.calculate_qparams()
        scale = scale.to(self.scale.device)
        zero_point = zero_point.to(self.zero_point.device)
        if self.scale.shape != scale.shape:
            self.scale.resize_(scale.shape)
            self.zero_point.resize_(zero_point.shape)
        self.scale.copy_(scale)
        self.zero_point.copy_(zero_point)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.observer_enabled:
            self._refresh_qparams(x)
        if not self.fake_quant_enabled:
            return x
        if self.ch_axis == -1:
            x = fake_quantize_per_tensor_affine(x, self.scale, self.zero_point, self.quant_min, self.quant_max)
        else:
            x = fake_quantize_per_channel_affine(x, self.scale, self.zero_point, self.ch_axis, self.quant_min, self.quant_max)
        return x


class DynamicFakeQuantize(FixedFakeQuantize):
    def _reset_observer(self) -> None:
        self.observer.min_val.fill_(float("inf"))
        self.observer.max_val.fill_(float("-inf"))
        if hasattr(self.observer, "count"):
            self.observer.count = 0

    def _refresh_qparams(self, x: torch.Tensor) -> None:
        self._reset_observer()
        super()._refresh_qparams(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.observer_enabled or self.fake_quant_enabled:
            self._refresh_qparams(x)
        if not self.fake_quant_enabled:
            return x
        if self.ch_axis == -1:
            x = fake_quantize_per_tensor_affine(x, self.scale, self.zero_point, self.quant_min, self.quant_max)
        else:
            x = fake_quantize_per_channel_affine(x, self.scale, self.zero_point, self.ch_axis, self.quant_min, self.quant_max)
        return x


class DynamicPerTokenFakeQuantize(FixedFakeQuantize):
    """Fully dynamic, per-token (per-row) activation quantizer.

    Flattens the input to (-1, C) -- C is always the last dim, the one
    contracted by the following Linear/matmul -- and computes a fresh
    (scale, zero_point) for every remaining row on every forward call. No
    calibration table is needed (there is no stable "token identity" to
    calibrate ahead of time, unlike diffusion timesteps).

    This mirrors real per-token/row-wise dynamic INT8 quantization as used in
    production LLM serving (e.g. SmoothQuant-style activation quantization):
    the per-row scale is pulled out of the INT32 accumulator after the
    matmul, so it only adds a cheap O(N) min/max reduction on top of the
    O(N*C) matmul itself -- it does not give up the INT8 GEMM speed
    advantage the way per-input-channel (contracted-axis) quantization would.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not (self.observer_enabled or self.fake_quant_enabled):
            return x
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        min_val, _ = x2d.min(dim=1)
        max_val, _ = x2d.max(dim=1)
        min_val = torch.minimum(min_val, torch.zeros_like(min_val))
        max_val = torch.maximum(max_val, torch.zeros_like(max_val))
        if self.symmetric:
            max_abs = torch.maximum(min_val.abs(), max_val)
            scale = (max_abs / ((self.quant_max - self.quant_min) / 2.0)).clamp_min(torch.finfo(torch.float32).eps)
            zero_point = torch.zeros_like(scale, dtype=torch.int32)
        else:
            scale = ((max_val - min_val) / float(self.quant_max - self.quant_min)).clamp_min(torch.finfo(torch.float32).eps)
            zero_point = (self.quant_min - torch.round(min_val / scale)).clamp(self.quant_min, self.quant_max).to(torch.int32)
        if not self.fake_quant_enabled:
            return x
        xq = fake_quantize_per_channel_affine(x2d, self._clip_scale(scale), zero_point, 0, self.quant_min, self.quant_max)
        return xq.reshape(orig_shape)

    def _clip_scale(self, scale: torch.Tensor) -> torch.Tensor:
        return scale


class DynamicClipPerTokenFakeQuantize(DynamicPerTokenFakeQuantize):
    """DynamicPerTokenFakeQuantize with a clip ratio `rho` (GPR): the per-row scale becomes rho * scale while the per-row zero point
    keeps the row's real range, so the integer saturation clips each row about
    its true zero. One fp32 nn.Parameter per quantizer (in the state_dict),
    shared by every token / call: searched at the calibrate stage, trained
    during reconstruction (lr_rho, kept >= RHO_MIN, no upper bound). At rho = 1
    the output is bit-identical to the parent class. `rho_fixed` (the pose
    stream, see quant_model.apply_gpr) keeps rho = 1 out of both."""

    RHO_MIN = 1e-3

    def __init__(self, observer, bit: int = 8, symmetric: bool = False, ch_axis: int = -1):
        super().__init__(observer, bit=bit, symmetric=symmetric, ch_axis=ch_axis)
        self.rho = nn.Parameter(torch.ones(()), requires_grad=False)
        self.rho_fixed = False

    def _clip_scale(self, scale: torch.Tensor) -> torch.Tensor:
        return scale.float() * self.rho


class LSQFakeQuantize(FixedFakeQuantize):
    def __init__(
        self,
        observer,
        bit: int = 8,
        symmetric: bool = False,
        ch_axis: int = -1,
        use_grad_scaling: bool = True,
    ):
        QuantizeBase.__init__(self, observer, bit=bit, symmetric=symmetric, ch_axis=ch_axis)
        self.scale = nn.Parameter(torch.ones(1, dtype=torch.float32))
        self.register_buffer("zero_point", torch.zeros(1, dtype=torch.int32))
        self.use_grad_scaling = use_grad_scaling

    def _refresh_qparams(self, x: torch.Tensor) -> None:
        self.observer(x.detach())
        scale, zero_point = self.observer.calculate_qparams()
        if self.scale.shape != scale.shape:
            self.scale = nn.Parameter(torch.ones_like(scale, device=self.scale.device))
            self.zero_point.resize_(zero_point.shape)
        self.scale.data.copy_(scale.to(self.scale.device))
        self.zero_point.copy_(zero_point.to(self.zero_point.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.observer_enabled:
            self._refresh_qparams(x)
        else:
            self.scale.data.abs_().clamp_(min=torch.finfo(self.scale.dtype).eps)
        if not self.fake_quant_enabled:
            return x
        if self.ch_axis == -1:
            grad_factor = 1.0 / max((x.numel() * max(self.quant_max, 1)) ** 0.5, 1.0)
            x = fake_quantize_learnable_per_tensor_affine_training(
                x, self.scale, self.zero_point, self.quant_min, self.quant_max, grad_factor
            )
        else:
            channel_items = max(x.numel() // max(x.shape[self.ch_axis], 1), 1)
            grad_factor = 1.0 / max((channel_items * max(self.quant_max, 1)) ** 0.5, 1.0)
            x = fake_quantize_learnable_per_channel_affine_training(
                x, self.scale, self.zero_point, self.ch_axis, self.quant_min, self.quant_max, grad_factor
            )
        return x


class AdaRoundFakeQuantize(FixedFakeQuantize):
    """Weight quantizer with optional learned rounding offsets."""

    def __init__(self, observer, bit: int = 8, symmetric: bool = False, ch_axis: int = -1):
        super().__init__(observer, bit=bit, symmetric=symmetric, ch_axis=ch_axis)
        self.alpha: nn.Parameter | None = None
        self.adaround = False
        self.round_mode = "nearest"

    def init(self, weight: torch.Tensor, round_mode: str = "learned_hard_sigmoid") -> None:
        """Initialise the learned rounding on `weight`, which must be the tensor
        this quantizer will actually see in forward (W/D for a unit under a live
        D reparameterization, raw W otherwise).

        The quantizer's current scale/zero_point are kept: they are the
        calibrated ones (calibrate stage, saved with the calibrated state and
        restored by the loader), computed on this very tensor -- see
        calibration.calibrate_weight_scales. They are sanity-checked here (one
        finite positive scale per channel) so a quantizer that was never
        calibrated fails loudly instead of rounding on a placeholder."""
        channels = weight.shape[self.ch_axis] if self.ch_axis != -1 else 1
        scale = self.scale.detach()
        if scale.numel() != channels or not bool(torch.isfinite(scale).all()) or not bool((scale > 0).all()):
            raise RuntimeError(
                f"AdaRound init: weight quantizer {getattr(self, 'name', '')} has no calibrated scale for a "
                f"{tuple(weight.shape)} weight (scale shape {tuple(scale.shape)}); load the calibrated state first"
            )
        self.round_mode = round_mode
        scale = self.scale.reshape([-1 if i == self.ch_axis else 1 for i in range(weight.ndim)]) if self.ch_axis != -1 else self.scale
        x_floor = torch.floor(weight.detach() / scale)
        rest = (weight.detach() / scale) - x_floor
        rest = rest.clamp(1e-6, 1 - 1e-6)
        self.alpha = nn.Parameter(torch.log(rest / (1 - rest)))
        self.adaround = True

    def rectified_sigmoid(self) -> torch.Tensor:
        if self.alpha is None:
            raise RuntimeError("AdaRound alpha is not initialized")
        return torch.sigmoid(self.alpha).clamp(0.0, 1.0)

    def get_hard_value(self, weight: torch.Tensor) -> torch.Tensor:
        if self.alpha is None:
            return self(weight)
        scale = self.scale.to(weight.device)
        zp = self.zero_point.to(weight.device)
        if self.ch_axis != -1:
            shape = [1] * weight.ndim
            shape[self.ch_axis] = weight.shape[self.ch_axis]
            scale = scale.reshape(shape)
            zp = zp.reshape(shape)
        q_floor = torch.floor(weight / scale)
        q = q_floor + (self.alpha >= 0).to(weight.dtype) + zp
        q = q.clamp(self.quant_min, self.quant_max)
        return (q - zp) * scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.adaround or self.alpha is None or not self.fake_quant_enabled:
            return super().forward(x)
        scale = self.scale.to(x.device)
        zp = self.zero_point.to(x.device)
        if self.ch_axis != -1:
            shape = [1] * x.ndim
            shape[self.ch_axis] = x.shape[self.ch_axis]
            scale = scale.reshape(shape)
            zp = zp.reshape(shape)
        q_floor = torch.floor(x / scale)
        q = q_floor + self.rectified_sigmoid().to(x.device, x.dtype) + zp
        q = q.clamp(self.quant_min, self.quant_max)
        return (q - zp) * scale


FakeQuantizeDict = {
    "FixedFakeQuantize": FixedFakeQuantize,
    "DynamicFakeQuantize": DynamicFakeQuantize,
    "DynamicPerTokenFakeQuantize": DynamicPerTokenFakeQuantize,
    "DynamicClipPerTokenFakeQuantize": DynamicClipPerTokenFakeQuantize,
    "LSQFakeQuantize": LSQFakeQuantize,
    "LSQPlusFakeQuantize": LSQFakeQuantize,
    "AdaRoundFakeQuantize": AdaRoundFakeQuantize,
}
