from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn

_SQ = Path(__file__).resolve().parents[2] / "smoothquant" / "quantization"
if str(_SQ) not in sys.path:
    sys.path.insert(0, str(_SQ))
import smoothquant as sq  # noqa: E402

ALL_SCOPES = sq.ALL_SCOPES
EPS = 1e-8


# ----------------------------------------------------------------------------
# statistics: per-channel min / max over the kept calibration calls
# ----------------------------------------------------------------------------

def collect_minmax(groups: list[sq.SmoothGroup], run_samples: Callable[[Callable[[], None]], None], max_calls: int | None = 16) -> dict[str, dict]:
    """{group: {"min": tensor[C], "max": tensor[C], "calls": n}} at the smoothed
    linears' inputs, with the main pipeline's per-sample call subsampling
    (cached_call_indices); same structure as smoothquant.collect_activation_maxabs."""
    from ptq4sam3d.utils.common import cached_call_indices

    acc: dict[str, list] = {g.name: [None, None, 0] for g in groups}
    cur: dict[str, list] = {g.name: [] for g in groups}
    handles = []
    for g in groups:
        for _, lin in g.linears:
            def hook(_m, args, _name=g.name):
                x = args[0]
                x = x.feats if hasattr(x, "feats") else x
                x = x.detach().reshape(-1, x.shape[-1]).float()
                cur[_name].append((x.amin(dim=0), x.amax(dim=0)))
            handles.append(lin.register_forward_pre_hook(hook))

    def end_sample() -> None:
        for g in groups:
            calls = cur[g.name]
            if not calls:
                continue
            per_linear = len(calls) // len(g.linears)
            keep = cached_call_indices(max_calls, per_linear)
            for i, (lo, hi) in enumerate(calls):
                if keep is None or (i // len(g.linears)) in keep:
                    a = acc[g.name]
                    a[0] = lo if a[0] is None else torch.minimum(a[0], lo)
                    a[1] = hi if a[1] is None else torch.maximum(a[1], hi)
                    a[2] += 1
            cur[g.name] = []

    try:
        with torch.no_grad():
            run_samples(end_sample)
    finally:
        for h in handles:
            h.remove()
    missing = [n for n, v in acc.items() if v[0] is None]
    if missing:
        raise RuntimeError(f"{len(missing)} group(s) received no input, e.g. {missing[:3]}")
    return {n: {"min": v[0].cpu(), "max": v[1].cpu(), "calls": v[2]} for n, v in acc.items()}


# ----------------------------------------------------------------------------
# factors
# ----------------------------------------------------------------------------

def compute_factors(groups: list[sq.SmoothGroup], stats: dict[str, dict], bit: int) -> dict[str, dict]:
    """Channel-wise asymmetric quantizer (s_c, z_c) at `bit` bits from the
    per-channel ranges, then r1 = s_c / mean(s_c), t = mean(s_c)·(z_c − mean(z_c)).
    Returns {group: {"r1", "t", "s_c", "z_c", "s_tilde", "z_tilde"}}."""
    qmax = 2 ** bit - 1
    out = {}
    for g in groups:
        lo = stats[g.name]["min"].double()
        hi = stats[g.name]["max"].double()
        s_c = ((hi - lo) / qmax).clamp_min(EPS)
        z_c = torch.round(-lo / s_c).clamp(0, qmax)
        s_t = s_c.mean()
        z_t = z_c.mean()
        r1 = (s_c / s_t).clamp_min(EPS)
        t = s_t * (z_c - z_t)
        out[g.name] = {"r1": r1.float(), "t": t.float(), "s_c": s_c.float(), "z_c": z_c.float(),
                       "s_tilde": float(s_t), "z_tilde": float(z_t)}
    return out


# ----------------------------------------------------------------------------
# application (in place, FP-exact)
# ----------------------------------------------------------------------------

def _ensure_bias(lin: nn.Linear) -> None:
    if lin.bias is None:
        lin.bias = nn.Parameter(torch.zeros(lin.out_features, device=lin.weight.device, dtype=lin.weight.dtype))


def apply_factors(groups: list[sq.SmoothGroup], factors: dict[str, dict]) -> dict[str, int]:
    """Scaling part: SmoothQuant's fold with s = r1 (x/r1 into the norm /
    modulation scale rows, W·r1 into the linears). Shift part: + t at the norm
    output (LayerNorm β, modulation shift-row bias, or the replacement affine
    LayerNorm's β) and − W'·t in the linears' biases."""
    counts = sq.apply_factors(groups, {g.name: factors[g.name]["r1"] for g in groups})
    shifted = 0
    seen: set[int] = set()
    with torch.no_grad():
        for g in groups:
            t = factors[g.name]["t"].float()
            C = g.channels
            if g.fold == "adaln_msa":
                mod = g.target
                b = mod.bias.data
                b[0:C] = (b[0:C].float() + t.to(b.device)).to(b.dtype)
            elif g.fold == "adaln_mlp":
                mod = g.target
                b = mod.bias.data
                b[3 * C:4 * C] = (b[3 * C:4 * C].float() + t.to(b.device)).to(b.dtype)
            elif g.fold == "ln_affine":
                ln = g.target
                ln.bias.data.copy_((ln.bias.data.float() + t.to(ln.bias.device)).to(ln.bias.dtype))
            elif g.fold == "ln_plain":
                ln = getattr(g.target, g.target_attr)  # the affine LayerNorm sq.apply_factors just installed
                ln.bias.data.copy_((ln.bias.data.float() + t.to(ln.bias.device)).to(ln.bias.dtype))
            else:
                raise ValueError(g.fold)
            for _, lin in g.linears:
                if id(lin) in seen:
                    continue
                seen.add(id(lin))
                _ensure_bias(lin)
                W = lin.weight.data.float()  # already W' = W·diag(r1)
                corr = W @ t.to(W.device)
                lin.bias.data.copy_((lin.bias.data.float() - corr).to(lin.bias.dtype))
            shifted += 1
    counts["shifted_groups"] = shifted
    return counts


def reparam_fp_model(inference_or_pipeline, run_samples: Callable, *, bit: int, scope="all", max_calls: int | None = 16, log=print) -> tuple[dict, dict]:
    """The whole `factors` stage on a freshly built FP model: statistics ->
    (r1, t) per group -> in-place fold. Returns (factors, record)."""
    groups = sq.enumerate_groups(inference_or_pipeline, scope)
    log(f"[REPQ] {len(groups)} post-LN groups, {sum(len(g.linears) for g in groups)} linears, activation bit {bit}, "
        f"kept calls per sample per module: {'all' if max_calls is None else max_calls}")
    st = time.time()
    stats = collect_minmax(groups, run_samples, max_calls)
    log(f"[REPQ] channel ranges collected in {time.time() - st:.0f}s")
    factors = compute_factors(groups, stats, bit)
    # how uneven the channel ranges were: ratio of the widest to the narrowest channel range, per group
    spread = torch.tensor([float(f["s_c"].max() / f["s_c"].min().clamp_min(EPS)) for f in factors.values()])
    r1_all = torch.cat([f["r1"] for f in factors.values()])
    log(f"[REPQ] channel-range spread max/min per group: median {spread.median():.1f} (max {spread.max():.1f}); "
        f"r1: min {r1_all.min():.3g}, median {r1_all.median():.3g}, max {r1_all.max():.3g}")
    counts = apply_factors(groups, factors)
    log(f"[REPQ] applied: {counts}")
    record = {"bit": bit, "max_calls": max_calls, "scope": list(ALL_SCOPES) if scope in ("all", None) else list(scope),
              "groups": {g.name: {"linears": [n for n, _ in g.linears], "fold": g.fold, "calls": stats[g.name]["calls"],
                                  "s_tilde": factors[g.name]["s_tilde"], "z_tilde": factors[g.name]["z_tilde"],
                                  "spread": float(factors[g.name]["s_c"].max() / factors[g.name]["s_c"].min().clamp_min(EPS))} for g in groups}}
    return factors, record


def apply_saved(inference_or_pipeline, blob: dict) -> dict[str, int]:
    groups = sq.enumerate_groups(inference_or_pipeline, blob["scope"])
    missing = [g.name for g in groups if g.name not in blob["factors"]]
    extra = set(blob["factors"]) - {g.name for g in groups}
    if missing or extra:
        raise RuntimeError(f"factor / group mismatch: missing {missing[:3]}, extra {sorted(extra)[:3]}")
    return apply_factors(groups, blob["factors"])
