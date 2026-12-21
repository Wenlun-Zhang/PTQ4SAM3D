"""Deployed form of the attention Q/K quantization.

The dense attention wrappers (QuantMOTMultiHeadSelfAttention,
QuantMultiHeadAttention) quantize Q and K per (batch, token, head) row with a
DynamicPerTokenFakeQuantize before the FP flash / SDPA kernel. Two deployed
forms exist:

int8 (the deployed model, default)
    `Int8QKAttention` installed as the wrapper's `attention_op`: Q and K are
    quantized to integer codes and the attention runs the integer-Q K^T flash
    kernel of kernels/triton_int8_attn.py. Every quantized operator of the
    model then runs on integer hardware. (Slower than torch's fp16 flash
    kernel on the A6000 -- see README -- but it is the real thing.)

simulated (ablation)
    `TritonPerTokenFakeQuant` in place of `q_post_act_fake_quantize` /
    `k_post_act_fake_quantize`: one fused Triton kernel doing the fake
    quantizer's arithmetic bit-identically (tests/test_qk_quant.py), then
    the FP model's fp16 flash kernel on the dequantized Q / K. Measures what
    the integer GEMMs alone buy with attention at FP speed.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ptq4sam3d.quantization.fake_quant import DynamicPerTokenFakeQuantize

from .kernels.triton_int8_attn import int8_qk_attention, int8_qk_attention_from_codes, quantize_rows
from .kernels.triton_w4a4 import fake_quantize_per_token
from .qparams import activation_rho

ATTENTION_MODES = ("int8", "simulated", "fp", "none")  # fp: Q/K quantizers switched off, FP attention kernel (speed ablation only)


def _check_fake_quantizer(fq) -> None:
    if not isinstance(fq, DynamicPerTokenFakeQuantize):
        raise TypeError(f"expected DynamicPerTokenFakeQuantize, got {type(fq).__name__}")
    if not fq.fake_quant_enabled:
        raise ValueError("fake quantization is disabled on this quantizer")


class TritonPerTokenFakeQuant(nn.Module):
    def __init__(self, quant_min: int, quant_max: int, symmetric: bool, rho: float = 1.0):
        super().__init__()
        self.quant_min = int(quant_min)
        self.quant_max = int(quant_max)
        self.symmetric = bool(symmetric)
        self.rho = float(rho)
        self.fake_quant_enabled = 1  # same switch the fake quantizer exposes

    @classmethod
    def from_fake_quantizer(cls, fq: DynamicPerTokenFakeQuantize) -> "TritonPerTokenFakeQuant":
        _check_fake_quantizer(fq)
        return cls(fq.quant_min, fq.quant_max, fq.symmetric, activation_rho(fq))

    def extra_repr(self) -> str:
        return f"quant_min={self.quant_min}, quant_max={self.quant_max}, symmetric={self.symmetric}, rho={self.rho}"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.fake_quant_enabled:
            return x
        shape = x.shape
        y = fake_quantize_per_token(x.reshape(-1, shape[-1]), self.quant_min, self.quant_max, self.symmetric, self.rho)
        return y.reshape(shape)


class Int8QKAttention(nn.Module):
    """attention_op of a dense attention wrapper: q, k, v [B, L, H, D] ->
    [B, Lq, H, D], Q / K quantized to codes with this quantizer config and
    the integer Q K^T flash kernel. `rho`: {stream: (rho_q, rho_k)} -- the
    clip ratios of the wrapper's Q / K quantizers, per stream for the MOT
    self-attention (its post-Q/K quantizers are per-stream ModuleDicts) or
    under the key None for a single-stream (cross-) attention."""

    def __init__(self, quant_min: int, quant_max: int, symmetric: bool, rho: dict | None = None):
        super().__init__()
        self.quant_min = int(quant_min)
        self.quant_max = int(quant_max)
        self.symmetric = bool(symmetric)
        self.rho = dict(rho) if rho else {None: (1.0, 1.0)}

    @classmethod
    def from_fake_quantizers(cls, q_fq, k_fq) -> "Int8QKAttention":
        """q_fq / k_fq: the wrapper's Q / K quantizers, each a quantizer or a
        per-stream ModuleDict of quantizers."""
        if isinstance(q_fq, nn.ModuleDict) != isinstance(k_fq, nn.ModuleDict):
            raise TypeError("Q and K quantizers must both be per-stream ModuleDicts or both single quantizers")
        pairs = {s: (q_fq[s], k_fq[s]) for s in q_fq} if isinstance(q_fq, nn.ModuleDict) else {None: (q_fq, k_fq)}
        spec = None
        rho = {}
        for stream, (qf, kf) in pairs.items():
            _check_fake_quantizer(qf)
            _check_fake_quantizer(kf)
            this = (qf.quant_min, qf.quant_max, qf.symmetric)
            if this != (kf.quant_min, kf.quant_max, kf.symmetric) or (spec is not None and this != spec):
                raise ValueError("Q and K quantizers differ in (quant_min, quant_max, symmetric)")
            spec = this
            rho[stream] = (activation_rho(qf), activation_rho(kf))
        return cls(*spec, rho=rho)

    def _rho(self, stream=None) -> tuple[float, float]:
        if stream in self.rho:
            return self.rho[stream]
        if len(self.rho) == 1:
            return next(iter(self.rho.values()))
        raise KeyError(f"no Q/K clip ratio for stream {stream!r} (have {list(self.rho)})")

    def extra_repr(self) -> str:
        return f"quant_min={self.quant_min}, quant_max={self.quant_max}, symmetric={self.symmetric}, rho={self.rho}"

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        rho_q, rho_k = self._rho(None)
        return int8_qk_attention(q, k, v, self.quant_min, self.quant_max, self.symmetric, q_rho=rho_q, k_rho=rho_k)

    def forward_mot(self, q: dict, k: dict, v: dict, q_rms: dict, k_rms: dict, protect: list) -> dict:
        """QuantMOTMultiHeadSelfAttention.mm_scale_dot_product_attention with
        the per-stream MultiHeadRMSNorm (q_rms / k_rms: {stream: module with
        .gamma [H, D] and .scale}) fused into the Q / K quantization and the
        K / V concatenation (stream + protected streams) handled as segments
        inside the kernel. q / k / v: {stream: [B, L, H, D]} *before* rms-norm.
        Every stream's K is quantized once, with its own rho; the protected
        (shape) stream's codes are the segment the other stream attends to --
        exactly the fake-quant model's reuse of the shape call's quantized K."""
        others = [n for n in q if n not in protect]
        if len(others) != 1 or len(protect) > 1:
            raise NotImplementedError(f"forward_mot handles one unprotected stream and at most one protected stream, got {others} / {protect}")
        k_codes = {
            s: quantize_rows(k[s], self.quant_min, self.quant_max, self.symmetric, rms_gamma=k_rms[s].gamma, rms_scale=k_rms[s].scale, rho=self._rho(s)[1])
            for s in q
        }

        def attend(s, segment2=None):
            return int8_qk_attention_from_codes(
                q[s], *k_codes[s], v[s], self.quant_min, self.quant_max, self.symmetric,
                q_rms_gamma=q_rms[s].gamma, rms_scale=q_rms[s].scale, segment2=segment2, q_rho=self._rho(s)[0],
            )

        h = {p: attend(p) for p in protect}
        s = others[0]
        h[s] = attend(s, segment2=(*k_codes[protect[0]], v[protect[0]]) if protect else None)
        return h


_ATTENTION_QUANTIZERS = ("q_post_act_fake_quantize", "k_post_act_fake_quantize")


def convert_attention_quantizers(root: nn.Module) -> tuple[list[str], list[tuple[str, str]]]:
    """Simulated mode: replace every enabled DynamicPerTokenFakeQuantize Q/K
    quantizer under `root` (single or per-stream ModuleDict entries) with its
    fused Triton equivalent. Returns (converted names, skipped (name, reason))."""
    converted: list[str] = []
    skipped: list[tuple[str, str]] = []
    for name, module in list(root.named_modules()):
        for attr in _ATTENTION_QUANTIZERS:
            fq = getattr(module, attr, None)
            if fq is None:
                continue
            full = f"{name}.{attr}" if name else attr
            entries = [(f"{full}.{s}", fq, s) for s in fq] if isinstance(fq, nn.ModuleDict) else [(full, module, attr)]
            for label, holder, key in entries:
                sub = holder[key] if isinstance(holder, nn.ModuleDict) else getattr(holder, key)
                if not isinstance(sub, DynamicPerTokenFakeQuantize):
                    skipped.append((label, f"quantizer {type(sub).__name__}"))
                    continue
                if not sub.fake_quant_enabled:
                    skipped.append((label, "fake quantization disabled"))
                    continue
                fused = TritonPerTokenFakeQuant.from_fake_quantizer(sub)
                if isinstance(holder, nn.ModuleDict):
                    holder[key] = fused
                else:
                    setattr(holder, key, fused)
                converted.append(label)
    return converted, skipped


def convert_attention_ops(root: nn.Module) -> tuple[list[str], list[tuple[str, str]]]:
    """int8 mode: give every dense attention wrapper (a module with both Q/K
    quantizers and an `attention_op` slot) an Int8QKAttention. The wrapper's
    scaled_dot_product_attention then skips its fake quantizers and calls the
    integer kernel. Returns (converted names, skipped (name, reason))."""
    converted: list[str] = []
    skipped: list[tuple[str, str]] = []
    for name, module in list(root.named_modules()):
        q_fq = getattr(module, _ATTENTION_QUANTIZERS[0], None)
        k_fq = getattr(module, _ATTENTION_QUANTIZERS[1], None)
        if q_fq is None or k_fq is None:
            continue
        full = name or "<root>"
        if not hasattr(module, "attention_op"):
            skipped.append((full, "attention wrapper has no attention_op slot"))
            continue
        try:
            module.attention_op = Int8QKAttention.from_fake_quantizers(q_fq, k_fq)
        except (TypeError, ValueError, KeyError) as exc:
            skipped.append((full, f"{type(exc).__name__}: {exc}"))
            continue
        converted.append(full)
    return converted, skipped


def disable_attention_quantizers(root: nn.Module) -> tuple[list[str], list[tuple[str, str]]]:
    """fp mode (speed ablation): switch every Q/K fake quantizer under `root`
    off, so the attention runs the FP model's kernel on unquantized Q / K --
    the integer GEMMs alone, attention exactly as in the FP model. Not the
    quantized model any more; timing comparisons only."""
    converted: list[str] = []
    for name, module in list(root.named_modules()):
        for attr in _ATTENTION_QUANTIZERS:
            fq = getattr(module, attr, None)
            if fq is None:
                continue
            full = f"{name}.{attr}" if name else attr
            for key, sub in (fq.items() if isinstance(fq, nn.ModuleDict) else [(None, fq)]):
                if hasattr(sub, "disable_fake_quant"):
                    sub.disable_fake_quant()
                    converted.append(full if key is None else f"{full}.{key}")
    return converted, []


def convert_attention(root: nn.Module, mode: str = "int8") -> tuple[list[str], list[tuple[str, str]]]:
    if mode not in ATTENTION_MODES:
        raise ValueError(f"attention mode {mode!r} not in {ATTENTION_MODES}")
    if mode == "int8":
        return convert_attention_ops(root)
    if mode == "simulated":
        return convert_attention_quantizers(root)
    if mode == "fp":
        return disable_attention_quantizers(root)
    return [], []
