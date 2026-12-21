from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Iterable

import torch
import torch.nn as nn

SS_STREAMS = ("shape", "6drotation_normalized")
DECODERS = ("slat_decoder_gs", "slat_decoder_mesh")  # slat_decoder_gs_4 never runs (pipeline default decode formats)
ALL_SCOPES = ("ss_generator", "slat_generator", "slat_decoder_gs", "slat_decoder_mesh")
EPS = 1e-5  # the official implementation's clamp on act / weight ranges and on s


@dataclass
class SmoothGroup:
    """One smoothing factor: the linears that read the same (normalized)
    input and the operator the factor is folded into."""

    name: str
    linears: list[tuple[str, nn.Linear]]
    fold: str  # adaln_msa | adaln_mlp | ln_affine | ln_plain
    target: nn.Module  # adaLN_modulation[1] Linear | affine LayerNorm | (parent, attr) holder for ln_plain
    target_attr: str | None = None  # ln_plain: attribute name of the norm on its parent
    channels: int = 0
    stats: dict = field(default_factory=dict)

    @property
    def in_features(self) -> int:
        return self.linears[0][1].in_features


# ----------------------------------------------------------------------------
# enumeration
# ----------------------------------------------------------------------------

def _models(inference_or_pipeline):
    pipeline = getattr(inference_or_pipeline, "_pipeline", inference_or_pipeline)
    return pipeline.models


def _linear(module) -> nn.Linear:
    if not isinstance(module, nn.Linear):
        raise TypeError(f"expected nn.Linear, got {type(module).__name__}")
    return module


def enumerate_groups(inference_or_pipeline, scope: Iterable[str] | str = "all") -> list[SmoothGroup]:
    scopes = tuple(ALL_SCOPES) if scope in ("all", None) else tuple(scope)
    unknown = [s for s in scopes if s not in ALL_SCOPES]
    if unknown:
        raise ValueError(f"unknown smoothquant scope {unknown}; choose from {ALL_SCOPES} or 'all'")
    models = _models(inference_or_pipeline)
    groups: list[SmoothGroup] = []

    if "ss_generator" in scopes:
        backbone = models["ss_generator"].reverse_fn.backbone
        for i, block in enumerate(backbone.blocks):
            base = f"ss_generator.blocks.{i}"
            mod = _linear(block.adaLN_modulation[1])
            C = block.self_attn.channels
            groups.append(SmoothGroup(
                f"{base}.self_attn", [(f"{base}.self_attn.to_qkv.{s}", _linear(block.self_attn.to_qkv[s])) for s in SS_STREAMS],
                "adaln_msa", mod, channels=C))
            for s in SS_STREAMS:
                groups.append(SmoothGroup(
                    f"{base}.cross_attn.{s}", [(f"{base}.cross_attn.{s}.to_q", _linear(block.cross_attn[s].to_q))],
                    "ln_affine", block.norm2[s], channels=C))
            groups.append(SmoothGroup(
                f"{base}.mlp", [(f"{base}.mlp.{s}.mlp.0", _linear(block.mlp[s].mlp[0])) for s in SS_STREAMS],
                "adaln_mlp", mod, channels=C))

    if "slat_generator" in scopes:
        backbone = models["slat_generator"].reverse_fn.backbone
        for i, block in enumerate(backbone.blocks):
            base = f"slat_generator.blocks.{i}"
            mod = _linear(block.adaLN_modulation[1])
            C = block.self_attn.channels
            groups.append(SmoothGroup(f"{base}.self_attn", [(f"{base}.self_attn.to_qkv", _linear(block.self_attn.to_qkv))], "adaln_msa", mod, channels=C))
            groups.append(SmoothGroup(f"{base}.cross_attn", [(f"{base}.cross_attn.to_q", _linear(block.cross_attn.to_q))], "ln_affine", block.norm2, channels=C))
            groups.append(SmoothGroup(f"{base}.mlp", [(f"{base}.mlp.mlp.0", _linear(block.mlp.mlp[0]))], "adaln_mlp", mod, channels=C))

    for name in DECODERS:
        if name not in scopes:
            continue
        for i, block in enumerate(models[name].blocks):
            base = f"{name}.blocks.{i}"
            C = block.attn.channels
            # the decoders' LayerNorms are non-affine in the checkpoint (ln_plain: replaced by an
            # affine one); a norm that is already affine (e.g. a second application, the inverse
            # round trip of `verify`) is folded into like any affine LayerNorm
            for unit, attr, lin in (("attn", "norm1", block.attn.to_qkv), ("mlp", "norm2", block.mlp.mlp[0])):
                norm = getattr(block, attr)
                if norm.weight is None:
                    groups.append(SmoothGroup(f"{base}.{unit}", [(f"{base}.{unit}.{'to_qkv' if unit == 'attn' else 'mlp.0'}", _linear(lin))], "ln_plain", block, attr, channels=C))
                else:
                    groups.append(SmoothGroup(f"{base}.{unit}", [(f"{base}.{unit}.{'to_qkv' if unit == 'attn' else 'mlp.0'}", _linear(lin))], "ln_affine", norm, channels=C))

    for g in groups:
        for _, lin in g.linears:
            if lin.in_features != g.channels:
                raise RuntimeError(f"{g.name}: linear in_features {lin.in_features} != block channels {g.channels}")
        tgt = getattr(g.target, g.target_attr) if g.fold == "ln_plain" else g.target
        if g.fold == "ln_affine" and (not isinstance(tgt, nn.LayerNorm) or tgt.weight is None):
            raise RuntimeError(f"{g.name}: fold target is not an affine LayerNorm")
        if g.fold == "ln_plain" and (not isinstance(tgt, nn.LayerNorm) or tgt.weight is not None):
            raise RuntimeError(f"{g.name}: expected a non-affine LayerNorm at {g.target_attr}")
        if g.fold in ("adaln_msa", "adaln_mlp") and tgt.out_features != 6 * g.channels:
            raise RuntimeError(f"{g.name}: adaLN modulation has {tgt.out_features} outputs, expected {6 * g.channels}")
    return groups


# ----------------------------------------------------------------------------
# activation statistics
# ----------------------------------------------------------------------------

def collect_activation_maxabs(groups: list[SmoothGroup], run_samples: Callable[[Callable[[], None]], None], max_calls: int | None = 16) -> dict[str, dict]:
    """Per-channel max|X| at every smoothed linear's input over the kept
    forward calls of every calibration sample. `run_samples(end_sample)` runs
    the samples and calls `end_sample()` after each one; of a module's calls
    within one sample (its diffusion trajectory, both CFG branches) at most
    `max_calls` are kept, spread evenly with the first and last call included
    -- ptq4sam3d.utils.common.cached_call_indices, the rule of the main
    pipeline's IO cache and calibration captures (None = every call). Over the
    kept calls the statistic is the max over all tokens. Returns
    {group: {"act_max": tensor[C] (fp32, cpu), "calls": kept calls}}."""
    from ptq4sam3d.utils.common import cached_call_indices

    acc: dict[str, list] = {g.name: [None, 0] for g in groups}      # running max over kept calls, kept-call count
    cur: dict[str, list[torch.Tensor]] = {g.name: [] for g in groups}  # this sample's per-call max vectors, per group
    handles = []
    for g in groups:
        for _, lin in g.linears:
            def hook(_m, args, _name=g.name):
                x = args[0]
                x = x.feats if hasattr(x, "feats") else x
                cur[_name].append(x.detach().reshape(-1, x.shape[-1]).abs().amax(dim=0).float())
            handles.append(lin.register_forward_pre_hook(hook))

    def end_sample() -> None:
        for g in groups:
            calls = cur[g.name]
            if not calls:
                continue
            # a group's linears share one input: several linears -> several hooks per call; count calls per linear
            per_linear = len(calls) // len(g.linears)
            keep = cached_call_indices(max_calls, per_linear)
            for i, v in enumerate(calls):
                if keep is None or (i // len(g.linears)) in keep:
                    acc[g.name][0] = v if acc[g.name][0] is None else torch.maximum(acc[g.name][0], v)
                    acc[g.name][1] += 1
            cur[g.name] = []

    try:
        with torch.no_grad():
            run_samples(end_sample)
    finally:
        for h in handles:
            h.remove()
    if any(cur[g.name] for g in groups):
        raise RuntimeError("run_samples must call end_sample() after every sample")
    missing = [n for n, (v, _) in acc.items() if v is None]
    if missing:
        raise RuntimeError(f"{len(missing)} smoothing group(s) received no input, e.g. {missing[:3]}")
    return {n: {"act_max": v.cpu(), "calls": c} for n, (v, c) in acc.items()}


# ----------------------------------------------------------------------------
# factors
# ----------------------------------------------------------------------------

def group_weight_maxabs(group: SmoothGroup) -> torch.Tensor:
    """max|W_{:,j}| over the concatenated output rows of the group's linears."""
    return torch.cat([lin.weight.detach().abs().amax(dim=0).float().cpu().unsqueeze(0) for _, lin in group.linears]).amax(dim=0)


def compute_factors(groups: list[SmoothGroup], stats: dict[str, dict], alpha: float) -> dict[str, torch.Tensor]:
    """s = act_max^alpha / w_max^(1 - alpha), clamped like the official code."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    factors = {}
    for g in groups:
        a = stats[g.name]["act_max"].clamp(min=EPS)
        w = group_weight_maxabs(g).clamp(min=EPS)
        factors[g.name] = (a.pow(alpha) / w.pow(1.0 - alpha)).clamp(min=EPS)
    return factors


# ----------------------------------------------------------------------------
# application (in place, FP-exact)
# ----------------------------------------------------------------------------

def _fold_modulation_rows(mod: nn.Linear, D: torch.Tensor, shift_rows: slice, scale_rows: slice) -> None:
    w = mod.weight.data
    b = mod.bias.data
    Dw = D.to(device=w.device, dtype=torch.float32)
    w[shift_rows] = (w[shift_rows].float() * Dw.unsqueeze(1)).to(w.dtype)
    b[shift_rows] = (b[shift_rows].float() * Dw).to(b.dtype)
    w[scale_rows] = (w[scale_rows].float() * Dw.unsqueeze(1)).to(w.dtype)
    b[scale_rows] = (b[scale_rows].float() * Dw + (Dw - 1.0)).to(b.dtype)


def apply_factors(groups: list[SmoothGroup], factors: dict[str, torch.Tensor]) -> dict[str, int]:
    """W <- W * s on every linear of every group (a linear object shared by
    two names is scaled once); X <- X / s folded into the group's target.
    Idempotence is NOT guaranteed: apply exactly once per freshly built model."""
    counts = {"linears": 0, "adaln": 0, "ln_affine": 0, "ln_plain": 0}
    scaled: set[int] = set()
    with torch.no_grad():
        for g in groups:
            s = factors[g.name].float()
            if s.numel() != g.in_features:
                raise RuntimeError(f"{g.name}: factor has {s.numel()} entries, linear has {g.in_features} inputs")
            for _, lin in g.linears:
                if id(lin) in scaled:
                    continue
                w = lin.weight.data
                w.copy_((w.float() * s.to(w.device).unsqueeze(0)).to(w.dtype))
                scaled.add(id(lin))
                counts["linears"] += 1
            D = 1.0 / s
            C = g.channels
            if g.fold == "adaln_msa":
                _fold_modulation_rows(g.target, D, slice(0, C), slice(C, 2 * C))
                counts["adaln"] += 1
            elif g.fold == "adaln_mlp":
                _fold_modulation_rows(g.target, D, slice(3 * C, 4 * C), slice(4 * C, 5 * C))
                counts["adaln"] += 1
            elif g.fold == "ln_affine":
                ln = g.target
                Dd = D.to(ln.weight.device)
                ln.weight.data.copy_((ln.weight.data.float() * Dd).to(ln.weight.dtype))
                ln.bias.data.copy_((ln.bias.data.float() * Dd).to(ln.bias.dtype))
                counts["ln_affine"] += 1
            elif g.fold == "ln_plain":
                old = getattr(g.target, g.target_attr)
                # LayerNorm32 normalizes in fp32 and needs fp32 affine parameters
                # (the model's own affine norms stay fp32 under its fp16 conversion)
                new = type(old)(old.normalized_shape, eps=old.eps, elementwise_affine=True)
                new = new.to(device=g.linears[0][1].weight.device, dtype=torch.float32)
                new.weight.data.copy_(D.to(new.weight.device, new.weight.dtype))
                new.bias.data.zero_()
                setattr(g.target, g.target_attr, new)
                counts["ln_plain"] += 1
            else:
                raise ValueError(g.fold)
    return counts


def smooth_inference(inference_or_pipeline, factors: dict[str, torch.Tensor], scope="all") -> dict[str, int]:
    """Enumerate the groups of a freshly built FP model and apply saved factors."""
    groups = enumerate_groups(inference_or_pipeline, scope)
    missing = [g.name for g in groups if g.name not in factors]
    if missing:
        raise RuntimeError(f"{len(missing)} group(s) have no saved factor, e.g. {missing[:3]}; scope changed since `smooth`?")
    extra = set(factors) - {g.name for g in groups}
    if extra:
        raise RuntimeError(f"{len(extra)} saved factor(s) have no group in this scope, e.g. {sorted(extra)[:3]}")
    return apply_factors(groups, factors)


def factor_summary(factors: dict[str, torch.Tensor]) -> dict[str, dict[str, float]]:
    out = {}
    for name, s in factors.items():
        out[name] = {"min": float(s.min()), "median": float(s.median()), "max": float(s.max()), "n": int(s.numel())}
    return out


def smooth_fp_model(inference_or_pipeline, run_samples: Callable[[Callable[[], None]], None], alpha: float, scope="all",
                    max_calls: int | None = 16, log=print) -> tuple[dict[str, torch.Tensor], dict]:
    """The whole `smooth` stage on a freshly built FP model: statistics on
    `run_samples(end_sample)` (see collect_activation_maxabs), factors,
    in-place application. Returns (factors, record)."""
    groups = enumerate_groups(inference_or_pipeline, scope)
    log(f"[SMOOTH] {len(groups)} smoothing groups, {sum(len(g.linears) for g in groups)} linears, alpha={alpha}, "
        f"kept calls per sample per module: {'all' if max_calls is None else max_calls}")
    st = time.time()
    stats = collect_activation_maxabs(groups, run_samples, max_calls)
    log(f"[SMOOTH] activation statistics collected in {time.time() - st:.0f}s "
        f"(calls per group: min {min(v['calls'] for v in stats.values())}, max {max(v['calls'] for v in stats.values())})")
    factors = compute_factors(groups, stats, alpha)
    counts = apply_factors(groups, factors)
    log(f"[SMOOTH] applied: {counts}")
    record = {
        "alpha": alpha,
        "max_calls": max_calls,
        "scope": list(ALL_SCOPES) if scope in ("all", None) else list(scope),
        "groups": {g.name: {"linears": [n for n, _ in g.linears], "fold": g.fold, "calls": stats[g.name]["calls"]} for g in groups},
        "factors": factor_summary(factors),
    }
    return factors, record
