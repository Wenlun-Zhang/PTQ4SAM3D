from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

_SVD = Path(__file__).resolve().parents[2] / "svdquant" / "quantization"
_VETA = Path(__file__).resolve().parents[2] / "veta" / "quantization"
for _p in (_SVD, _VETA):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import svdquant as sv  # noqa: E402  (quantized_linear_paths, _src_hash, KNOWN_HASHES, _SCOPE_PREFIX)
import veta as vt  # noqa: E402  (collect_call_stats: per kept call per-channel max|X|)

ALL_SCOPES = sv.ALL_SCOPES
ROLES = ("qkv", "proj", "fc1", "fc2", "cross_kv")
DEFAULT_ROLES = ("qkv", "proj", "fc1", "cross_kv")
SCOPE = ("ss_generator",)
STREAM = sv.SS_STREAMS[0]               # "shape"
_OTHER_STREAMS = tuple(x for x in sv.SS_STREAMS if x != STREAM)
assert STREAM == "shape", sv.SS_STREAMS
EPS_W = 1e-8   # the official code's epsilon on the weight salience
EPS_S = 1e-5   # floor on s (the official code has none: a dead channel gives s = 0 and x / 0)


# ----------------------------------------------------------------------------
# which linears
# ----------------------------------------------------------------------------

def layer_role(path: str) -> str:
    """Role of a quantized linear in its transformer block (see the module
    docstring); 'other' for linears outside the blocks (slat_generator's
    input layers), which are never balanced."""
    if ".blocks." not in path:
        return "other"
    parts = path.split(".")
    if "to_qkv" in parts or "to_q" in parts:
        return "qkv"
    if "to_kv" in parts:
        return "cross_kv"
    if "to_out" in parts:
        return "proj"
    if path.endswith(".mlp.0"):
        return "fc1"
    if path.endswith(".mlp.2"):
        return "fc2"
    return "other"


def is_shape_stream(path: str) -> bool:
    """True for a linear of the shape stream of an ss_generator MoT block
    (`...blocks.i.self_attn.to_qkv.shape`, `...self_attn.to_out.shape`,
    `...cross_attn.shape.to_q / to_kv`, `...mlp.shape.0 / 2`); False for the
    pose stream and for anything outside the blocks."""
    if ".blocks." not in path:
        return False
    parts = path.split(".")
    return STREAM in parts and not any(o in parts for o in _OTHER_STREAMS)


def balanced_linears(inference_or_pipeline, roles=DEFAULT_ROLES) -> dict[str, nn.Linear]:
    """The linears that get a CSB / SSC scale: SCOPE (ss_generator), shape
    stream only, role in `roles`."""
    bad = [r for r in roles if r not in ROLES]
    if bad:
        raise ValueError(f"unknown ptq4dit roles {bad}; choose from {ROLES}")
    return {p: lin for p, lin in sv.quantized_linear_paths(inference_or_pipeline, list(SCOPE)).items()
            if is_shape_stream(p) and layer_role(p) in roles}


# ----------------------------------------------------------------------------
# CSB + SSC
# ----------------------------------------------------------------------------

def weight_salience(lin: nn.Linear) -> torch.Tensor:
    return lin.weight.detach().abs().amax(dim=0).float().cpu()


def spearman_rho(a: torch.Tensor, w: torch.Tensor) -> float:
    """scipy.stats.spearmanr(a, w)[0] as the official code (ties averaged);
    0 when either vector is constant (scipy returns nan there)."""
    import warnings

    from scipy.stats import ConstantInputWarning, spearmanr

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConstantInputWarning)
        r = spearmanr(a.numpy(), w.numpy())[0]
    return 0.0 if r != r else float(r)


def compute_scales(linears: dict[str, nn.Linear], stats: dict[str, list[list[dict]]], *, ssc: bool = True,
                   log=print) -> tuple[dict[str, torch.Tensor], dict[str, dict]]:
    """{path: s (C, fp32, cpu)} and per-layer diagnostics. `stats` is
    veta.collect_call_stats's output ({path: [per sample: [per kept call:
    {"max": C, ...}]]}). With `ssc`, the activation salience is the
    softmax(−ρ)-weighted mean of the per-call max vectors (over every kept
    call of every sample); without it, the plain max over all kept calls
    (SmoothQuant α = 0.5)."""
    st = time.time()
    scales, diag = {}, {}
    for path, lin in linears.items():
        w = weight_salience(lin)
        calls = [c["max"] for s in stats[path] for c in s]
        A = torch.stack(calls)  # (T, C)
        if ssc:
            rho = torch.tensor([spearman_rho(a, w) for a in A])
            eta = F.softmax(-rho, dim=0)
            x_sal = (A * eta.unsqueeze(1)).sum(dim=0)
        else:
            rho = torch.zeros(A.shape[0])
            eta = torch.full((A.shape[0],), 1.0 / A.shape[0])
            x_sal = A.amax(dim=0)
        s = (x_sal / (w + EPS_W)).sqrt().clamp(min=EPS_S)
        scales[path] = s
        diag[path] = {"role": layer_role(path), "calls": int(A.shape[0]),
                      "rho_min": float(rho.min()), "rho_mean": float(rho.mean()), "rho_max": float(rho.max()),
                      "eta_max": float(eta.max()), "eta_min": float(eta.min()),
                      "x_sal_max": float(x_sal.max()), "x_max_plain": float(A.amax(dim=0).max()), "w_sal_max": float(w.max()),
                      "s_min": float(s.min()), "s_median": float(s.median()), "s_max": float(s.max()),
                      "dead_channels": int((x_sal <= 0).sum())}
    rhos = torch.tensor([d["rho_mean"] for d in diag.values()])
    log(f"[PTQ4DiT] scales of {len(scales)} linears in {time.time() - st:.0f}s (ssc={ssc}); mean rho per layer: "
        f"min {rhos.min():+.3f}, median {rhos.median():+.3f}, max {rhos.max():+.3f}")
    return scales, diag


def build_factors(inference_or_pipeline, run_samples: Callable, *, roles=DEFAULT_ROLES, ssc: bool = True,
                  max_calls: int | None = 16, log=print) -> dict:
    linears = balanced_linears(inference_or_pipeline, roles)
    if not linears:
        raise RuntimeError("no linear selected for balancing")
    stats = vt.collect_call_stats(linears, run_samples, max_calls=max_calls, log=log)
    scales, diag = compute_scales(linears, stats, ssc=ssc, log=log)
    by_role: dict[str, int] = {}
    for p in linears:
        by_role[layer_role(p)] = by_role.get(layer_role(p), 0) + 1
    return {"method": "ptq4dit", "roles": list(roles), "scope": list(SCOPE), "stream": STREAM, "ssc": bool(ssc), "max_calls": max_calls,
            "scales": scales, "diagnostics": diag, "layers_by_role": by_role}


# ----------------------------------------------------------------------------
# application: weights offline, inputs at runtime
# ----------------------------------------------------------------------------

def check_coverage(blob: dict) -> None:
    """Rejects a factor file built with another coverage (e.g. the first port's
    scope=all / both streams)."""
    if list(blob.get("scope") or []) != list(SCOPE) or blob.get("stream") != STREAM:
        raise RuntimeError(f"factor file covers scope={blob.get('scope')} stream={blob.get('stream')}; this pipeline is hard-wired to "
                           f"scope={list(SCOPE)} stream={STREAM!r} -> rebuild with --stage balance")


def apply_factors_to_fp(inference_or_pipeline, blob: dict) -> dict:
    """W̃ = W·diag(s) (over input columns) written into every balanced linear
    of a fresh FP model, in the weight's dtype. Returns {"linears": {path:
    nn.Linear} (the balanced ones), "scaled": n}."""
    check_coverage(blob)
    linears = balanced_linears(inference_or_pipeline, blob["roles"])
    missing = [p for p in linears if p not in blob["scales"]]
    extra = [p for p in blob["scales"] if p not in linears]
    if missing or extra:
        raise RuntimeError(f"factor set differs from the balanced set: missing {missing[:3]}, extra {extra[:3]}")
    with torch.no_grad():
        for path, lin in linears.items():
            W = lin.weight.data
            s = blob["scales"][path].to(W.device, torch.float32)
            W.copy_((W.float() * s.unsqueeze(0)).to(W.dtype))
    return {"linears": linears, "scaled": len(linears)}


class InputScale(nn.Module):
    """x -> x / s (fp32 multiply by 1/s outside autocast, result in x's dtype).
    The vector is a non-persistent buffer: it follows .to(device) but never
    enters a state dict (calibrated state / reconstruction checkpoints)."""

    def __init__(self, s: torch.Tensor):
        super().__init__()
        self.register_buffer("s_inv", (1.0 / s.float()).contiguous(), persistent=False)
        self.calls = 0

    def _scale(self, x: torch.Tensor) -> torch.Tensor:  # not `_apply`: that name is nn.Module's own (.to / .float)
        with torch.autocast("cuda", enabled=False):
            return (x.float() * self.s_inv.to(x.device)).to(x.dtype)

    def forward(self, x):
        self.calls += 1
        if hasattr(x, "feats") and hasattr(x, "replace"):
            return x.replace(self._scale(x.feats))
        return self._scale(x)


def attach_scales(inference_or_pipeline, fp_linears: dict[str, nn.Linear], blob: dict) -> dict:
    """Every quantized layer whose weight is a contiguous row block of a
    balanced FP linear's (scaled) weight receives that linear's InputScale;
    quantized layers of unbalanced linears keep the plain path. Asserts that
    every balanced linear is fully covered (the VETA matcher, restricted to
    the balanced set)."""
    from ptq4sam3d.quantization.quant_model import iter_sam3d_quant_roots
    from ptq4sam3d.quantization.quantized_module import QuantizedLayer

    check_coverage(blob)
    prefixes = tuple(sv._SCOPE_PREFIX[s] for s in SCOPE)
    by_in: dict[int, list[str]] = {}
    for path, lin in fp_linears.items():
        by_in.setdefault(lin.in_features, []).append(path)
    covered: dict[str, list[tuple[int, int]]] = {p: [] for p in fp_linears}
    attached, plain = 0, 0
    for root_name, root in iter_sam3d_quant_roots(inference_or_pipeline):
        for name, m in root.named_modules():
            if not isinstance(m, QuantizedLayer) or getattr(m.module, "weight", None) is None or m.module.weight.ndim != 2:
                continue
            full = f"{root_name}.{name}"
            if not full.startswith(prefixes):
                plain += 1
                continue
            # the main pipeline renames split projections (to_qkv -> to_q / to_k / to_v, to_kv -> to_k / to_v),
            # so a quantized layer's role is decided by matching its weight, not by its name
            w = m.module.weight.data
            o, i = w.shape
            hit = None
            for path in by_in.get(i, []):
                W = fp_linears[path].weight.data
                if W.shape[0] % o:
                    continue
                for k in range(0, W.shape[0], o):
                    if torch.equal(W[k:k + o].to(w.dtype), w):
                        hit = (path, k)
                        break
                if hit:
                    break
            if hit is None:  # a quantized layer of an unbalanced linear (pose stream, fc2): plain path
                plain += 1
                continue
            path, k = hit
            m.ptq4dit_scale = InputScale(blob["scales"][path].to(w.device))
            covered[path].append((k, k + o))
            attached += 1
    partial = []
    for path, blocks in covered.items():
        rows = sorted(blocks)
        total = fp_linears[path].weight.shape[0]
        ok = rows and rows[0][0] == 0 and rows[-1][1] == total and all(a[1] == b[0] for a, b in zip(rows, rows[1:]))
        if not ok:
            partial.append((path, rows))
    if partial:
        raise RuntimeError(f"{len(partial)} balanced FP linear(s) not fully covered by quantized layers, e.g. {partial[:3]}")
    return {"attached": attached, "balanced_linears": len(fp_linears), "plain_quantized_layers": plain}


def scale_modules(inference_or_pipeline) -> list[InputScale]:
    from ptq4sam3d.quantization.quant_model import iter_sam3d_quant_roots
    out = []
    for _, root in iter_sam3d_quant_roots(inference_or_pipeline):
        for m in root.modules():
            t = getattr(m, "ptq4dit_scale", None)
            if isinstance(t, InputScale):
                out.append(t)
    return out


# ----------------------------------------------------------------------------
# forward override (this process only)
# ----------------------------------------------------------------------------

def _forward_with_scale(self, x):
    """QuantizedLayer.forward with x / s before the activation quantizer
    (identical to the original without `ptq4dit_scale`)."""
    t = getattr(self, "ptq4dit_scale", None)
    if t is not None:
        x = t(x)
    x = self._quantize_input(x)
    x = self.module(x)
    if self.activation is not None:
        x = self.activation(x)
    return x


def _apply_linear_with_shared_d_guard(layer, x: torch.Tensor, D: torch.Tensor) -> torch.Tensor:
    """The shared-D path belongs to CSR (off in every baseline); a balanced
    layer must never reach it."""
    if getattr(layer, "ptq4dit_scale", None) is not None:
        raise RuntimeError("the shared-D forward path was reached by a PTQ4DiT-balanced layer (CSR must be off)")
    D = D.to(dtype=x.dtype, device=x.device)
    x_scaled = x * D
    x_quant = layer._quantize_input(x_scaled)
    qlin = layer.module
    w_eff = qlin.weight / D.unsqueeze(0).to(dtype=qlin.weight.dtype)
    w_quant = qlin.weight_fake_quant(w_eff).to(dtype=x_quant.dtype)
    bias = qlin.bias.to(dtype=x_quant.dtype) if qlin.bias is not None else None
    out = F.linear(x_quant, w_quant, bias)
    if layer.activation is not None:
        out = layer.activation(out)
    return out


_INSTALLED = False
KNOWN_HASHES = dict(sv.KNOWN_HASHES)  # the same two main-code functions the SVDQuant / VETA overrides reproduce


def install_override(expected: dict[str, str] | None = None) -> dict[str, str]:
    global _INSTALLED
    from ptq4sam3d.quantization import quant_model
    from ptq4sam3d.quantization.quantized_module import QuantizedLayer

    hashes = {"QuantizedLayer.forward": sv._src_hash(QuantizedLayer.forward),
              "_apply_linear_with_shared_d": sv._src_hash(quant_model._apply_linear_with_shared_d)}
    if _INSTALLED:
        return hashes
    if expected:
        bad = {k: (hashes[k], v) for k, v in expected.items() if v and hashes[k] != v}
        if bad:
            raise RuntimeError(f"main-code forward paths changed since the PTQ4DiT override was written: {bad}")
    QuantizedLayer.forward = _forward_with_scale
    quant_model._apply_linear_with_shared_d = _apply_linear_with_shared_d_guard
    _INSTALLED = True
    return hashes
