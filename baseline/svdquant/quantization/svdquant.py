from __future__ import annotations

import hashlib
import inspect
import sys
import time
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

_SQ = Path(__file__).resolve().parents[2] / "smoothquant" / "quantization"
if str(_SQ) not in sys.path:
    sys.path.insert(0, str(_SQ))
import smoothquant as sq  # noqa: E402  (baseline/smoothquant/quantization/smoothquant.py)

ALL_SCOPES = sq.ALL_SCOPES
SS_STREAMS = sq.SS_STREAMS

# ----------------------------------------------------------------------------
# layer subsets: where the costly part (branch / rotation) is allowed
# ----------------------------------------------------------------------------

REPARAM_LAYERS = "reparam"
COSTLY_SCOPE = ("ss_generator",)
COSTLY_LAYERS = REPARAM_LAYERS


def is_reparam_position(path: str) -> bool:
    """True for the FP linears whose input PTQ4SAM3D's CSR rescales (adaLN
    term: self_attn.to_qkv / mlp.0; LN term: cross_attn.to_q). Out-projections,
    fc2 and cross-attention's context projections are not reparameterized
    there, nor is anything outside the transformer blocks."""
    if ".blocks." not in path:
        return False
    parts = path.split(".")
    return "to_qkv" in parts or path.endswith(".to_q") or path.endswith(".mlp.0")


def select_layers(linears: dict, layers: str = "all") -> dict:
    if layers in ("all", None):
        return dict(linears)
    if layers == REPARAM_LAYERS:
        return {p: l for p, l in linears.items() if is_reparam_position(p)}
    raise ValueError(f"unknown layer subset {layers!r}; choose 'all' or '{REPARAM_LAYERS}'")


# ----------------------------------------------------------------------------
# which linears: exactly the ones the main pipeline quantizes
# ----------------------------------------------------------------------------

# the main pipeline's skip rules (quant_model.quantize_sam3d_inference), minus the
# "blocks.*.mlp.*" pattern that only defers ss_generator's MLP to the shared-c_fc builder
_SKIP_EXTRA = ("*.depth_model*", "*.pose_decoder*", "*.latent_mapping*", "*.t_embedder*", "*.d_embedder*",
               "*.adaLN_modulation*", "*.slat_decoder_gs_4*")
_SCOPE_PREFIX = {"ss_generator": "models.ss_generator.", "slat_generator": "models.slat_generator.",
                 "slat_decoder_gs": "models.slat_decoder_gs.", "slat_decoder_mesh": "models.slat_decoder_mesh."}


def quantized_linear_paths(inference_or_pipeline, scope="all") -> dict[str, nn.Linear]:
    """{full path: nn.Linear} of every linear the main pipeline will quantize
    (SparseLinear is an nn.Linear subclass), restricted to `scope`."""
    from ptq4sam3d.quantization.quant_model import FP_UNITS, iter_sam3d_quant_roots

    scopes = tuple(ALL_SCOPES) if scope in ("all", None) else tuple(scope)
    prefixes = tuple(_SCOPE_PREFIX[s] for s in scopes)
    skip = [*FP_UNITS, *_SKIP_EXTRA]
    out: dict[str, nn.Linear] = {}
    for root_name, root in iter_sam3d_quant_roots(inference_or_pipeline):
        for name, m in root.named_modules():
            full = f"{root_name}.{name}"
            if not isinstance(m, nn.Linear) or not full.startswith(prefixes):
                continue
            if any(fnmatch(full, p) or fnmatch(full, p + ".*") or full.startswith(p + ".") for p in skip):
                continue
            out[full] = m
    return out


# ----------------------------------------------------------------------------
# smoothing: SmoothQuant's groups + `to_out` (folded into the V rows)
# ----------------------------------------------------------------------------

@dataclass
class OutGroup:
    """to_out linears that read one attention output; λ folds into the V rows
    (output side) of the producers: (linear, row slice) pairs."""

    name: str
    linears: list[tuple[str, nn.Linear]]
    producers: list[tuple[nn.Linear, slice]]
    channels: int


def enumerate_out_groups(inference_or_pipeline, scope="all") -> list[OutGroup]:
    scopes = tuple(ALL_SCOPES) if scope in ("all", None) else tuple(scope)
    models = getattr(inference_or_pipeline, "_pipeline", inference_or_pipeline).models
    groups: list[OutGroup] = []
    if "ss_generator" in scopes:
        for i, block in enumerate(models["ss_generator"].reverse_fn.backbone.blocks):
            base = f"ss_generator.blocks.{i}"
            C = block.self_attn.channels
            # joint attention over both streams' tokens: every to_out reads V rows of BOTH streams -> one λ
            groups.append(OutGroup(f"{base}.self_attn.to_out",
                                   [(f"{base}.self_attn.to_out.{s}", block.self_attn.to_out[s]) for s in SS_STREAMS],
                                   [(block.self_attn.to_qkv[s], slice(2 * C, 3 * C)) for s in SS_STREAMS], C))
            for s in SS_STREAMS:
                ca = block.cross_attn[s]
                groups.append(OutGroup(f"{base}.cross_attn.{s}.to_out", [(f"{base}.cross_attn.{s}.to_out", ca.to_out)],
                                       [(ca.to_kv, slice(C, 2 * C))], C))
    if "slat_generator" in scopes:
        for i, block in enumerate(models["slat_generator"].reverse_fn.backbone.blocks):
            base = f"slat_generator.blocks.{i}"
            C = block.self_attn.channels
            groups.append(OutGroup(f"{base}.self_attn.to_out", [(f"{base}.self_attn.to_out", block.self_attn.to_out)],
                                   [(block.self_attn.to_qkv, slice(2 * C, 3 * C))], C))
            groups.append(OutGroup(f"{base}.cross_attn.to_out", [(f"{base}.cross_attn.to_out", block.cross_attn.to_out)],
                                   [(block.cross_attn.to_kv, slice(C, 2 * C))], C))
    for name in sq.DECODERS:
        if name not in scopes:
            continue
        for i, block in enumerate(models[name].blocks):
            base = f"{name}.blocks.{i}"
            C = block.attn.channels
            groups.append(OutGroup(f"{base}.attn.to_out", [(f"{base}.attn.to_out", block.attn.to_out)],
                                   [(block.attn.to_qkv, slice(2 * C, 3 * C))], C))
    for g in groups:
        for _, lin in g.linears:
            assert lin.in_features == g.channels, g.name
        for prod, rows in g.producers:
            assert rows.stop - rows.start == g.channels and prod.out_features >= rows.stop, g.name
    return groups


def apply_out_factors(groups: list[OutGroup], factors: dict[str, torch.Tensor]) -> int:
    """W_out[:, j] *= λ_j ; producer V rows j: weight row *= 1/λ_j, bias *= 1/λ_j (exact:
    attention output = convex combination of V rows)."""
    n = 0
    with torch.no_grad():
        for g in groups:
            s = factors[g.name].float()
            for _, lin in g.linears:
                w = lin.weight.data
                w.copy_((w.float() * s.to(w.device).unsqueeze(0)).to(w.dtype))
            D = (1.0 / s)
            for prod, rows in g.producers:
                w = prod.weight.data
                Dd = D.to(w.device)
                w[rows] = (w[rows].float() * Dd.unsqueeze(1)).to(w.dtype)
                if prod.bias is not None:
                    b = prod.bias.data
                    b[rows] = (b[rows].float() * Dd).to(b.dtype)
            n += 1
    return n


def _as_sq_groups(out_groups: list[OutGroup]) -> list[sq.SmoothGroup]:
    """Stats / factor helpers of smoothquant.py only use .name/.linears/.in_features."""
    return [sq.SmoothGroup(g.name, g.linears, "v_rows", None, channels=g.channels) for g in out_groups]


# ----------------------------------------------------------------------------
# low-rank split
# ----------------------------------------------------------------------------

def svd_split(weight: torch.Tensor, rank: int, factor_dtype=torch.float16) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(L1 (out x r), L2 (r x in)) in `factor_dtype`, R = Ŵ - L1 L2 in fp32 (so the stored
    factors and R reproduce Ŵ exactly in fp32)."""
    W = weight.detach().float()
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    r = min(rank, S.numel())
    L1 = (U[:, :r] * S[:r].unsqueeze(0)).to(factor_dtype)
    L2 = Vh[:r].to(factor_dtype)
    R = W - L1.float() @ L2.float()
    return L1, L2, R


def decompose(linears: dict[str, nn.Linear], rank: int, factor_dtype=torch.float16, log=print) -> dict[str, dict]:
    """SVD every linear (on its device), write R into its weight, return
    {path: {"L1", "L2", "stats": {...}}} (factors on cpu)."""
    out = {}
    st = time.time()
    with torch.no_grad():
        for k, (path, lin) in enumerate(linears.items()):
            W = lin.weight.data
            L1, L2, R = svd_split(W, rank, factor_dtype)
            stats = {"max_ratio": float(R.abs().max() / W.float().abs().max().clamp_min(1e-12)),
                     "fro_ratio": float(R.norm() / W.float().norm().clamp_min(1e-12))}
            W.copy_(R.to(W.dtype))
            out[path] = {"L1": L1.cpu(), "L2": L2.cpu(), "stats": stats}
            if (k + 1) % 200 == 0:
                log(f"[SVD] {k + 1}/{len(linears)} ({time.time() - st:.0f}s)")
    return out


def write_residuals(linears: dict[str, nn.Linear], factors: dict[str, dict]) -> int:
    """Later stages: Ŵ is in the FP weights (folds re-applied); replace by R = Ŵ - L1 L2."""
    n = 0
    with torch.no_grad():
        for path, lin in linears.items():
            f = factors[path]
            W = lin.weight.data
            R = W.float() - f["L1"].to(W.device).float() @ f["L2"].to(W.device).float()
            W.copy_(R.to(W.dtype))
            n += 1
    return n


# ----------------------------------------------------------------------------
# attaching the branches to the quantized model (by weight identity)
# ----------------------------------------------------------------------------

class LowRankBranch(nn.Module):
    """y += x L2ᵀ L1ᵀ on the unquantized input (16-bit factors)."""

    def __init__(self, L1: torch.Tensor, L2: torch.Tensor):
        super().__init__()
        self.register_buffer("L1", L1.contiguous())
        self.register_buffer("L2", L2.contiguous())
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        L1 = self.L1.to(x.dtype)
        L2 = self.L2.to(x.dtype)
        return (x @ L2.t()) @ L1.t()


def attach_lowrank(inference_or_pipeline, fp_linears: dict[str, nn.Linear], factors: dict[str, dict], branch_scope="all") -> dict:
    """For every quantized layer (QuantizedLayer with a weight) inside
    `branch_scope` find the FP linear whose (residual) weight contains the
    layer's weight as a contiguous row block, and give it the matching rows of
    L1 (L2 shared). Asserts that every in-scope quantized layer maps and every
    decomposed FP linear is fully covered; layers outside the branch scope keep
    the plain path."""
    from ptq4sam3d.quantization.quant_model import iter_sam3d_quant_roots
    from ptq4sam3d.quantization.quantized_module import QuantizedLayer

    scopes = tuple(ALL_SCOPES) if branch_scope in ("all", None) else tuple(branch_scope)
    branch_prefixes = tuple(_SCOPE_PREFIX[s] for s in scopes)
    by_in: dict[int, list[str]] = {}
    for path, lin in fp_linears.items():
        by_in.setdefault(lin.in_features, []).append(path)
    covered: dict[str, list[tuple[int, int]]] = {p: [] for p in fp_linears}
    attached, unmatched, plain = 0, [], 0
    for root_name, root in iter_sam3d_quant_roots(inference_or_pipeline):
        for name, m in root.named_modules():
            if not isinstance(m, QuantizedLayer) or getattr(m.module, "weight", None) is None or m.module.weight.ndim != 2:
                continue
            if not f"{root_name}.{name}".startswith(branch_prefixes):  # outside the branch scope: plain quantized layer
                plain += 1
                continue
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
            if hit is None:  # no decomposed FP linear holds this weight: outside the branch layer subset -> plain path
                plain += 1
                continue
            path, k = hit
            f = factors[path]
            m.svd_lowrank = LowRankBranch(f["L1"][k:k + o].to(w.device), f["L2"].to(w.device))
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
        raise RuntimeError(f"{len(partial)} decomposed FP linear(s) not fully covered by quantized layers, e.g. {partial[:3]}")
    return {"attached": attached, "fp_linears": len(fp_linears), "plain_out_of_branch_scope": plain}


def lowrank_modules(inference_or_pipeline) -> list[LowRankBranch]:
    from ptq4sam3d.quantization.quant_model import iter_sam3d_quant_roots
    out = []
    for _, root in iter_sam3d_quant_roots(inference_or_pipeline):
        for m in root.modules():
            lr = getattr(m, "svd_lowrank", None)
            if isinstance(lr, LowRankBranch):
                out.append(lr)
    return out


def _src_hash(fn) -> str:
    return hashlib.sha1(inspect.getsource(fn).encode()).hexdigest()[:16]


def _forward_with_branch(self, x):
    """QuantizedLayer.forward + low-rank branch (identical to the original when
    the layer has no `svd_lowrank`)."""
    branch = getattr(self, "svd_lowrank", None)
    xq = self._quantize_input(x)
    y = self.module(xq)
    if branch is not None:
        if hasattr(x, "feats") and hasattr(x, "replace"):
            y = y.replace(y.feats + branch(x.feats).to(y.feats.dtype))
        else:
            y = y + branch(x).to(y.dtype)
    if self.activation is not None:
        y = self.activation(y)
    return y


def _apply_linear_with_shared_d_branch(layer, x: torch.Tensor, D: torch.Tensor) -> torch.Tensor:
    """quant_model._apply_linear_with_shared_d + low-rank branch on the
    unscaled input (D only concerns the quantized path: x D (R/D)ᵀ = x Rᵀ)."""
    D = D.to(dtype=x.dtype, device=x.device)
    x_scaled = x * D
    x_quant = layer._quantize_input(x_scaled)
    qlin = layer.module
    w_eff = qlin.weight / D.unsqueeze(0).to(dtype=qlin.weight.dtype)
    w_quant = qlin.weight_fake_quant(w_eff).to(dtype=x_quant.dtype)
    bias = qlin.bias.to(dtype=x_quant.dtype) if qlin.bias is not None else None
    out = F.linear(x_quant, w_quant, bias)
    branch = getattr(layer, "svd_lowrank", None)
    if branch is not None:
        out = out + branch(x).to(out.dtype)
    if layer.activation is not None:
        out = layer.activation(out)
    return out


_INSTALLED = False
# source hashes (first 16 hex of sha1) of the two main-code functions this override reproduces;
# filled in after the first run, checked by install_override(KNOWN_HASHES)
KNOWN_HASHES: dict[str, str] = {"QuantizedLayer.forward": "549fa1121998be3f", "_apply_linear_with_shared_d": "686d6d559403d38a"}


def install_override(expected: dict[str, str] | None = None) -> dict[str, str]:
    """Replace the two functions in the loaded main modules. Returns the source
    hashes of the originals; with `expected`, mismatching hashes raise."""
    global _INSTALLED
    from ptq4sam3d.quantization import quant_model
    from ptq4sam3d.quantization.quantized_module import QuantizedLayer

    hashes = {"QuantizedLayer.forward": _src_hash(QuantizedLayer.forward),
              "_apply_linear_with_shared_d": _src_hash(quant_model._apply_linear_with_shared_d)}
    if _INSTALLED:
        return hashes
    if expected:
        bad = {k: (hashes[k], v) for k, v in expected.items() if v and hashes[k] != v}
        if bad:
            raise RuntimeError(f"main-code forward paths changed since the SVDQuant override was written: {bad}")
    QuantizedLayer.forward = _forward_with_branch
    quant_model._apply_linear_with_shared_d = _apply_linear_with_shared_d_branch
    _INSTALLED = True
    return hashes


# ----------------------------------------------------------------------------
# the `svd` stage
# ----------------------------------------------------------------------------

def build_factors(inference_or_pipeline, run_samples: Callable, *, alpha: float, rank: int, scope="all",
                  smooth_out: bool = True, max_calls: int | None = 16, factor_dtype=torch.float16, branch_scope=None, branch_layers: str = "all", log=print) -> dict:
    """On a freshly built FP model: statistics -> λ (SmoothQuant groups + to_out
    groups) -> folds -> SVD of every quantized linear (R written into the
    weights). Returns the factor blob to save.

    `branch_scope` (default = `scope`) restricts the low-rank branch (the part
    with an inference cost: the 16-bit L1 L2 matmuls) to a subset of the
    models; the smoothing folds (exact, free) still follow `scope`. Linears
    outside `branch_scope` keep their smoothed weight whole (no residual) and
    are quantized like any plain layer (GPTQ / nearest on the full weight)."""
    if branch_scope is None:
        branch_scope = scope
    sq_groups = sq.enumerate_groups(inference_or_pipeline, scope)
    out_groups = enumerate_out_groups(inference_or_pipeline, scope) if smooth_out else []
    stat_groups = sq_groups + _as_sq_groups(out_groups)
    log(f"[SVD] smoothing groups: {len(sq_groups)} norm-preceded + {len(out_groups)} to_out; alpha={alpha}, rank={rank}")
    st = time.time()
    stats = sq.collect_activation_maxabs(stat_groups, run_samples, max_calls)
    log(f"[SVD] activation statistics in {time.time() - st:.0f}s")
    factors = sq.compute_factors(stat_groups, stats, alpha)
    sq_f = {g.name: factors[g.name] for g in sq_groups}
    out_f = {g.name: factors[g.name] for g in out_groups}
    counts = sq.apply_factors(sq_groups, sq_f)
    n_out = apply_out_factors(out_groups, out_f)
    log(f"[SVD] folds applied: {counts}, to_out groups {n_out}")
    linears = select_layers(quantized_linear_paths(inference_or_pipeline, branch_scope), branch_layers)
    log(f"[SVD] decomposing {len(linears)} linears (rank {rank}; branch scope {branch_scope}, layers {branch_layers})")
    st = time.time()
    lowrank = decompose(linears, rank, factor_dtype, log)
    log(f"[SVD] decomposition in {time.time() - st:.0f}s")
    ratios = torch.tensor([v["stats"]["max_ratio"] for v in lowrank.values()])
    fro = torch.tensor([v["stats"]["fro_ratio"] for v in lowrank.values()])
    log(f"[SVD] max|R|/max|Ŵ|: median {ratios.median():.3f} (min {ratios.min():.3f}, max {ratios.max():.3f}); "
        f"‖R‖/‖Ŵ‖: median {fro.median():.3f}")
    return {"alpha": alpha, "rank": rank, "scope": list(ALL_SCOPES) if scope in ("all", None) else list(scope),
            "branch_scope": list(ALL_SCOPES) if branch_scope in ("all", None) else list(branch_scope), "branch_layers": branch_layers,
            "smooth_out": smooth_out, "max_calls": max_calls, "factor_dtype": str(factor_dtype),
            "smooth": sq_f, "smooth_out_factors": out_f, "lowrank": {p: {"L1": v["L1"], "L2": v["L2"]} for p, v in lowrank.items()},
            "stats": {p: v["stats"] for p, v in lowrank.items()},
            "calls": {g.name: stats[g.name]["calls"] for g in stat_groups}}


def apply_factors_to_fp(inference_or_pipeline, blob: dict) -> dict:
    """Later stages: re-apply the folds and write the residuals into a fresh FP model."""
    scope = blob["scope"]
    sq_groups = sq.enumerate_groups(inference_or_pipeline, scope)
    counts = sq.apply_factors(sq_groups, blob["smooth"])
    n_out = 0
    if blob.get("smooth_out", False):
        n_out = apply_out_factors(enumerate_out_groups(inference_or_pipeline, scope), blob["smooth_out_factors"])
    linears = select_layers(quantized_linear_paths(inference_or_pipeline, blob.get("branch_scope", scope)), blob.get("branch_layers", "all"))
    missing = [p for p in linears if p not in blob["lowrank"]]
    extra = [p for p in blob["lowrank"] if p not in linears]
    if missing or extra:
        raise RuntimeError(f"decomposed set differs from the branch-scope quantized set: missing {missing[:3]}, extra {extra[:3]}")
    n = write_residuals(linears, blob["lowrank"])
    return {**counts, "to_out": n_out, "residuals": n, "linears": linears}
