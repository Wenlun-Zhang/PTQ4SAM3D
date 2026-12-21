from __future__ import annotations

import math
import time
from typing import Callable

import torch
import torch.nn as nn


# ----------------------------------------------------------------------------
# Hessian collection
# ----------------------------------------------------------------------------

def _quantized_layers(inference_or_pipeline):
    from ptq4sam3d.quantization.quant_model import iter_sam3d_quant_roots
    from ptq4sam3d.quantization.quantized_module import QuantizedLayer

    for root_name, root in iter_sam3d_quant_roots(inference_or_pipeline):
        for name, m in root.named_modules():
            if isinstance(m, QuantizedLayer) and getattr(m.module, "weight", None) is not None and m.module.weight.ndim == 2:
                yield f"{root_name}.{name}", m


def count_calls(inference_or_pipeline, run_first_sample: Callable[[], None]) -> dict[str, int]:
    """Forward calls per quantized layer in one sample (needed before the kept
    calls can be chosen)."""
    counts: dict[str, int] = {}
    handles = []
    for path, layer in _quantized_layers(inference_or_pipeline):
        counts[path] = 0

        def hook(_m, _args, _path=path):
            counts[_path] += 1
        handles.append(layer.layer_pre_act_fake_quantize.register_forward_pre_hook(hook))
    try:
        with torch.no_grad():
            run_first_sample()
    finally:
        for h in handles:
            h.remove()
    return counts


def collect_hessians(inference_or_pipeline, run_samples: Callable[[Callable[[], None]], None], calls_per_sample: dict[str, int],
                     max_calls: int | None = 16, log=print) -> dict[str, tuple[torch.Tensor, int]]:
    """{layer path: (H fp32 on the layer's device, n_tokens)} over the kept
    calls (cached_call_indices rule) of every sample. Quantizers must be
    disabled by the caller (inputs are the unquantized X̂)."""
    from ptq4sam3d.utils.common import cached_call_indices

    keep = {p: cached_call_indices(max_calls, n) for p, n in calls_per_sample.items()}
    H: dict[str, list] = {}
    idx: dict[str, int] = {}
    handles = []
    for path, layer in _quantized_layers(inference_or_pipeline):
        c_in = layer.module.weight.shape[1]
        H[path] = [torch.zeros(c_in, c_in, dtype=torch.float32, device=layer.module.weight.device), 0]
        idx[path] = 0

        def hook(_m, args, _path=path, _c=c_in):
            i = idx[_path]
            idx[_path] = i + 1
            k = keep[_path]
            if k is not None and i not in k:
                return
            x = args[0]
            x = (x.feats if hasattr(x, "feats") else x).detach().reshape(-1, _c).float()
            acc = H[_path]
            for s in range(0, x.shape[0], 8192):
                chunk = x[s:s + 8192]
                acc[0].addmm_(chunk.t(), chunk)
            acc[1] += x.shape[0]
        handles.append(layer.layer_pre_act_fake_quantize.register_forward_pre_hook(hook))

    def end_sample() -> None:
        for p in idx:
            idx[p] = 0

    st = time.time()
    try:
        with torch.no_grad():
            run_samples(end_sample)
    finally:
        for h in handles:
            h.remove()
    empty = [p for p, (h, n) in H.items() if n == 0]
    if empty:
        raise RuntimeError(f"{len(empty)} layer(s) received no input, e.g. {empty[:3]}")
    log(f"[GPTQ] Hessians of {len(H)} layers in {time.time() - st:.0f}s "
        f"(tokens per layer: min {min(n for _, n in H.values())}, max {max(n for _, n in H.values())})")
    return {p: (h, n) for p, (h, n) in H.items()}


# ----------------------------------------------------------------------------
# GPTQ proper
# ----------------------------------------------------------------------------

def _grid(quantizer, out_features: int, device):
    scale = quantizer.scale.detach().to(device=device, dtype=torch.float32).reshape(-1)
    zp = quantizer.zero_point.detach().to(device=device, dtype=torch.float32).reshape(-1)
    if scale.numel() == 1:
        scale = scale.expand(out_features)
        zp = zp.expand(out_features)
    if scale.numel() != out_features:
        raise RuntimeError(f"quantizer has {scale.numel()} scales for {out_features} output channels")
    return scale.clamp_min(torch.finfo(torch.float32).eps), zp, float(quantizer.quant_min), float(quantizer.quant_max)


def gptq_weight(W: torch.Tensor, H: torch.Tensor, scale: torch.Tensor, zp: torch.Tensor, qmin: float, qmax: float,
                *, block_size: int = 128, damp: float = 0.01, act_order: bool = False) -> tuple[torch.Tensor, dict]:
    """Returns (Q on the grid, same shape/dtype as W; diagnostics). W: (out, in)."""
    dtype = W.dtype
    W = W.detach().float().clone()
    H = H.detach().float().clone()
    n = W.shape[1]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    perm = None
    if act_order:
        perm = torch.argsort(torch.diag(H), descending=True)
        W = W[:, perm]
        H = H[perm][:, perm]
    H += damp * torch.diag(H).mean() * torch.eye(n, device=H.device)
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)
    Q = torch.zeros_like(W)
    s = scale.unsqueeze(1)
    z = zp.unsqueeze(1)

    def quant(w):  # w: (out, k) -> on-grid values
        q = torch.clamp(torch.round(w / s) + z, qmin, qmax)
        return (q - z) * s

    for i1 in range(0, n, block_size):
        i2 = min(i1 + block_size, n)
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            w = W1[:, i]
            d = Hinv1[i, i]
            q = quant(w.unsqueeze(1)).squeeze(1)
            Q1[:, i] = q
            err = (w - q) / d
            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    if perm is not None:
        inv = torch.argsort(perm)
        Q = Q[:, inv]
    return Q.to(dtype), {}


def layer_output_error(W: torch.Tensor, Q: torch.Tensor, H: torch.Tensor, n_tokens: int) -> float:
    """mean over tokens and output channels of ‖(W - Q) x‖² = tr((W-Q) H (W-Q)ᵀ) / (n_tokens · out)."""
    D = (W.float() - Q.float())
    return float((D @ H.float() * D).sum() / max(n_tokens, 1) / W.shape[0])


def run_gptq(inference_or_pipeline, hessians: dict[str, tuple[torch.Tensor, int]], *, block_size: int = 128, damp: float = 0.01,
             act_order: bool = False, log=print) -> dict[str, dict]:
    """GPTQ every quantized layer in place (weights replaced by their on-grid
    GPTQ solution). Returns per-layer diagnostics: output error of nearest
    rounding vs GPTQ on the calibration Hessian."""
    diag: dict[str, dict] = {}
    st = time.time()
    with torch.no_grad():
        for k, (path, layer) in enumerate(_quantized_layers(inference_or_pipeline)):
            H, n = hessians[path]
            W = layer.module.weight.data
            scale, zp, qmin, qmax = _grid(layer.module.weight_fake_quant, W.shape[0], W.device)
            s = scale.unsqueeze(1)
            z = zp.unsqueeze(1)
            Q_rtn = ((torch.clamp(torch.round(W.float() / s) + z, qmin, qmax) - z) * s)
            Q, _ = gptq_weight(W, H, scale, zp, qmin, qmax, block_size=block_size, damp=damp, act_order=act_order)
            diag[path] = {"err_rtn": layer_output_error(W, Q_rtn, H, n), "err_gptq": layer_output_error(W, Q.float(), H, n),
                          "w_rel_change": float((Q.float() - W.float()).norm() / W.float().norm().clamp_min(1e-12))}
            W.copy_(Q.to(W.dtype))
            if (k + 1) % 200 == 0:
                log(f"[GPTQ] {k + 1} layers ({time.time() - st:.0f}s)")
    ratios = torch.tensor([d["err_gptq"] / max(d["err_rtn"], 1e-30) for d in diag.values()])
    log(f"[GPTQ] {len(diag)} layers in {time.time() - st:.0f}s; layer output error GPTQ/RTN: median {ratios.median():.3f}, "
        f"mean {ratios.mean():.3f}, max {ratios.max():.3f}")
    return diag


def nonss_weights(inference_or_pipeline) -> dict[str, torch.Tensor]:
    """{path: weight (cpu)} of every quantized layer outside ss_generator (whose
    state the calibrated-state file does not carry)."""
    out = {}
    for path, layer in _quantized_layers(inference_or_pipeline):
        if not path.startswith("models.ss_generator."):
            out[path] = layer.module.weight.detach().cpu().clone()
    return out


def load_nonss_weights(inference_or_pipeline, weights: dict[str, torch.Tensor]) -> int:
    n = 0
    with torch.no_grad():
        for path, layer in _quantized_layers(inference_or_pipeline):
            if path in weights:
                layer.module.weight.data.copy_(weights[path].to(layer.module.weight.device, layer.module.weight.dtype))
                n += 1
    missing = [p for p, _ in _quantized_layers(inference_or_pipeline) if not p.startswith("models.ss_generator.") and p not in weights]
    if missing:
        raise RuntimeError(f"{len(missing)} non-ss quantized layer(s) have no saved GPTQ weight, e.g. {missing[:3]}")
    return n
