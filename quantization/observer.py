from __future__ import annotations

import torch
import torch.nn as nn

from .utils_quant import (
    fake_quantize_per_channel_affine,
    fake_quantize_per_tensor_affine,
    quant_bounds,
)


def _transform_to_ch_axis(x: torch.Tensor, ch_axis: int) -> torch.Tensor:
    if ch_axis == -1:
        return x.reshape(1, -1)
    if ch_axis < 0:
        ch_axis += x.ndim
    order = list(range(x.ndim))
    order[0], order[ch_axis] = order[ch_axis], order[0]
    return x.permute(order).flatten(1)


class ObserverBase(nn.Module):
    def __init__(self, bit: int = 8, symmetric: bool = False, ch_axis: int = -1):
        super().__init__()
        self.bit = bit
        self.symmetric = symmetric
        self.ch_axis = ch_axis
        self.quant_min, self.quant_max = quant_bounds(bit, symmetric)
        self.register_buffer("min_val", torch.tensor(float("inf")))
        self.register_buffer("max_val", torch.tensor(float("-inf")))
        self.register_buffer("eps", torch.tensor(1e-8, dtype=torch.float32))

    def set_bit(self, bit: int) -> None:
        self.bit = bit
        self.quant_min, self.quant_max = quant_bounds(bit, self.symmetric)

    def calculate_qparams(
        self,
        min_val: torch.Tensor | None = None,
        max_val: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        min_val = self.min_val if min_val is None else min_val
        max_val = self.max_val if max_val is None else max_val
        min_val = torch.minimum(min_val, torch.zeros_like(min_val))
        max_val = torch.maximum(max_val, torch.zeros_like(max_val))
        if self.symmetric:
            max_abs = torch.maximum(min_val.abs(), max_val)
            scale = max_abs / ((self.quant_max - self.quant_min) / 2.0)
            zero_point = torch.zeros_like(scale, dtype=torch.int32)
        else:
            scale = (max_val - min_val) / float(self.quant_max - self.quant_min)
            scale = torch.maximum(scale, self.eps.to(scale.device))
            zero_point = self.quant_min - torch.round(min_val / scale)
            zero_point = zero_point.clamp(self.quant_min, self.quant_max).to(torch.int32)
        scale = torch.maximum(scale, self.eps.to(scale.device))
        return scale.float(), zero_point


class MinMaxObserver(ObserverBase):
    def forward(self, x_orig: torch.Tensor) -> torch.Tensor:
        if x_orig.numel() == 0:
            return x_orig
        x = x_orig.detach().float()
        y = _transform_to_ch_axis(x, self.ch_axis)
        cur_min, cur_max = torch.aminmax(y, dim=1)
        if self.ch_axis == -1:
            cur_min, cur_max = cur_min.squeeze(0), cur_max.squeeze(0)
        self.min_val = torch.minimum(self.min_val.to(cur_min.device), cur_min)
        self.max_val = torch.maximum(self.max_val.to(cur_max.device), cur_max)
        return x_orig


class AvgMinMaxObserver(ObserverBase):
    def __init__(self, bit: int = 8, symmetric: bool = False, ch_axis: int = -1):
        super().__init__(bit=bit, symmetric=symmetric, ch_axis=ch_axis)
        self.count = 0

    def forward(self, x_orig: torch.Tensor) -> torch.Tensor:
        if x_orig.numel() == 0:
            return x_orig
        x = x_orig.detach().float()
        y = _transform_to_ch_axis(x, self.ch_axis)
        cur_min, cur_max = torch.aminmax(y, dim=1)
        if self.ch_axis == -1:
            cur_min, cur_max = cur_min.squeeze(0), cur_max.squeeze(0)
        if self.count == 0 or torch.isinf(self.min_val).any():
            self.min_val = cur_min
            self.max_val = cur_max
        else:
            self.min_val = (self.min_val.to(cur_min.device) * self.count + cur_min) / (self.count + 1)
            self.max_val = (self.max_val.to(cur_max.device) * self.count + cur_max) / (self.count + 1)
        self.count += 1
        return x_orig


class MSEObserver(MinMaxObserver):
    """Grid-search clipping observer for low-bit calibration."""

    def __init__(
        self,
        bit: int = 8,
        symmetric: bool = False,
        ch_axis: int = -1,
        num_candidates: int = 80,
        p: float = 2.4,
    ):
        super().__init__(bit=bit, symmetric=symmetric, ch_axis=ch_axis)
        self.num_candidates = num_candidates
        self.p = p

    def _loss(self, x: torch.Tensor, min_val: torch.Tensor, max_val: torch.Tensor) -> torch.Tensor:
        scale, zero_point = self.calculate_qparams(min_val, max_val)
        if self.ch_axis == -1:
            q = fake_quantize_per_tensor_affine(x, scale, zero_point, self.quant_min, self.quant_max)
            return (q - x).abs().pow(self.p).mean()
        q = fake_quantize_per_channel_affine(x, scale, zero_point, self.ch_axis, self.quant_min, self.quant_max)
        y = _transform_to_ch_axis((q - x).abs().pow(self.p), self.ch_axis)
        return y.mean(dim=1)

    def forward(self, x_orig: torch.Tensor) -> torch.Tensor:
        if x_orig.numel() == 0:
            return x_orig
        x = x_orig.detach().float()
        y = _transform_to_ch_axis(x, self.ch_axis)
        base_min, base_max = torch.aminmax(y, dim=1)
        if self.ch_axis == -1:
            base_min, base_max = base_min.squeeze(0), base_max.squeeze(0)
        best_min = base_min.clone()
        best_max = base_max.clone()
        best_loss = torch.full_like(best_min, float("inf"))
        for i in range(self.num_candidates, 0, -1):
            shrink = i / self.num_candidates
            cur_min = base_min * shrink
            cur_max = base_max * shrink
            if self.symmetric:
                max_abs = torch.maximum(cur_min.abs(), cur_max)
                cur_min, cur_max = -max_abs, max_abs
            loss = self._loss(x, cur_min, cur_max)
            best_min = torch.where(loss < best_loss, cur_min, best_min)
            best_max = torch.where(loss < best_loss, cur_max, best_max)
            best_loss = torch.minimum(best_loss, loss)
        self.min_val = best_min if torch.isinf(self.min_val).any() else torch.minimum(self.min_val.to(best_min.device), best_min)
        self.max_val = best_max if torch.isinf(self.max_val).any() else torch.maximum(self.max_val.to(best_max.device), best_max)
        return x_orig


class GSSObserver(MinMaxObserver):
    """Output-aware weight-range observer: per output channel, golden-section
    search of the Min-Max range scale rho in [rho_min, rho_max] minimising the
    weight-induced output error on the layer's quantized calibration input,

        L_i(rho) = e_i^T H e_i,   e_i = Q(W_i; rho * range_MM_i) - W_i,   H = X_A^T X_A

    Every candidate is quantized with this observer's own
    calculate_qparams + the deployed fake-quant rule, so the final scale is
    exactly the best evaluated candidate's. The best candidate over ALL
    evaluated points (both interval ends and every interior point) is kept,
    ties going to the larger rho; the loss is not unimodal, so the interval
    midpoint is never returned.

    Data-driven: the caller must provide H for the layer (set_input_gram,
    fp64 [C_in, C_in]) before observing the weight -- see
    calibration.calibrate_weight_scales, which builds it from the FP IO cache.
    Weights only: per-output-channel (ch_axis=0) on a 2-D [C_out, C_in] weight.
    """

    needs_input_gram = True

    def __init__(
        self,
        bit: int = 8,
        symmetric: bool = False,
        ch_axis: int = -1,
        rho_min: float = 0.5,
        rho_max: float = 1.0,
        tol: float = 0.005,
        max_iters: int = 10,
    ):
        super().__init__(bit=bit, symmetric=symmetric, ch_axis=ch_axis)
        self.rho_min, self.rho_max = rho_min, rho_max
        self.tol, self.max_iters = tol, max_iters
        self.input_gram: torch.Tensor | None = None  # deliberately not a buffer (C_in^2 fp64, never saved)
        self.last_search: dict | None = None

    def set_input_gram(self, gram: torch.Tensor) -> None:
        self.input_gram = gram

    def clear_input_gram(self) -> None:
        self.input_gram = None

    def _bounds(self, base_min, base_max, rho):
        cur_min = (base_min.double() * rho).float()
        cur_max = (base_max.double() * rho).float()
        if self.symmetric:
            max_abs = torch.maximum(cur_min.abs(), cur_max)
            cur_min, cur_max = -max_abs, max_abs
        return cur_min, cur_max

    def _loss(self, x, gram, base_min, base_max, rho):
        scale, zero_point = self.calculate_qparams(*self._bounds(base_min, base_max, rho))
        q = fake_quantize_per_channel_affine(x, scale, zero_point, 0, self.quant_min, self.quant_max)
        err = (q - x).double()
        return ((err @ gram) * err).sum(dim=1)

    def forward(self, x_orig: torch.Tensor) -> torch.Tensor:
        if x_orig.numel() == 0:
            return x_orig
        if self.ch_axis != 0 or x_orig.ndim != 2:
            raise ValueError("GSSObserver calibrates 2-D [C_out, C_in] weights per output channel (ch_axis=0)")
        if self.input_gram is None:
            raise RuntimeError("GSSObserver needs the layer's input Gram matrix: call set_input_gram(H) first")
        x = x_orig.detach().float()
        gram = self.input_gram.to(device=x.device, dtype=torch.float64)
        if gram.shape != (x.shape[1], x.shape[1]):
            raise ValueError(f"input Gram {tuple(gram.shape)} does not match weight {tuple(x.shape)}")
        base_min, base_max = torch.aminmax(x, dim=1)
        C = x.shape[0]
        r = (5.0 ** 0.5 - 1.0) / 2.0
        best_rho = torch.full((C,), float("nan"), dtype=torch.float64, device=x.device)
        best_loss = torch.full((C,), float("inf"), dtype=torch.float64, device=x.device)
        n_eval = 0

        def evaluate(rho):
            nonlocal best_rho, best_loss, n_eval
            n_eval += 1
            loss = self._loss(x, gram, base_min, base_max, rho)
            better = (loss < best_loss) | ((loss == best_loss) & (rho > best_rho))
            best_rho = torch.where(better, rho, best_rho)
            best_loss = torch.where(better, loss, best_loss)
            return loss

        def full(v):
            return torch.full((C,), v, dtype=torch.float64, device=x.device)

        evaluate(full(self.rho_min))
        evaluate(full(self.rho_max))
        a, b = full(self.rho_min), full(self.rho_max)
        c, d = b - r * (b - a), a + r * (b - a)
        lc, ld = evaluate(c), evaluate(d)
        iters = 0
        while not (float((b - a).max()) < self.tol or iters >= self.max_iters):
            left = lc <= ld
            a, b = torch.where(left, a, c), torch.where(left, d, b)
            iters += 1
            if float((b - a).max()) < self.tol or iters >= self.max_iters:
                break
            # reuse: left keeps old c as the new d, right keeps old d as the new c
            p = torch.where(left, b - r * (b - a), a + r * (b - a))
            lp = evaluate(p)
            c, d, lc, ld = (
                torch.where(left, p, d), torch.where(left, c, p),
                torch.where(left, lp, ld), torch.where(left, lc, lp),
            )
        cur_min, cur_max = self._bounds(base_min, base_max, best_rho)
        self.last_search = {"rho": best_rho.detach().cpu(), "loss": best_loss.detach().cpu(), "evaluations": n_eval, "iterations": iters}
        self.min_val = cur_min if torch.isinf(self.min_val).any() else torch.minimum(self.min_val.to(cur_min.device), cur_min)
        self.max_val = cur_max if torch.isinf(self.max_val).any() else torch.maximum(self.max_val.to(cur_max.device), cur_max)
        return x_orig


ObserverDict = {
    "MinMaxObserver": MinMaxObserver,
    "AvgMinMaxObserver": AvgMinMaxObserver,
    "MSEObserver": MSEObserver,
    "GSSObserver": GSSObserver,
}
