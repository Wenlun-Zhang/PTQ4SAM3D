"""VETA-DiT (Xu et al., "Variance-Equalized and Temporally Adaptive Quantization
for Efficient 4-bit Diffusion Transformers", NeurIPS 2025) for SAM 3D Objects,
on top of the main PTQ4SAM3D pipeline without modifying it (same rules as the
SmoothQuant / SVDQuant baselines: offline rewrite of the FP weights + a
runtime override of the main quantized layer's forward, installed in this
process only).

Per quantized linear `Y = X Wᵀ` (input channels j = 1..C):

    scaling      m_j = max|W_{:,j}|^α / max|X_j|^(1-α)            (the paper's SmoothQuant-style
                                                                  "channel mask", α = 0.5; X·m, W/m)
    rotation     T = K·H                                          (K: eigenvectors of the covariance of the
                                                                  synthetic calibration tensor X̃ (scaled), H: random
                                                                  Hadamard; T orthogonal)
    transformed  A = diag(m)·T,  W' = W·diag(1/m)·T               (X·A)·W'ᵀ = X·Wᵀ exactly
    quantized    Y = Q(X·A) Q(W')ᵀ                                (main pipeline's per-token / per-channel quantizers;
                                                                  optional GPTQ on W' with the Hessian of X·A)

The "temporally adaptive" part is the calibration tensor: for every kept call
t of a sample (the main pipeline's `cached_call_indices` rule, 16 calls spread
over the trajectory), the incoherence s_t = max|X̂^(t)| / (‖X̂^(t)‖_F / √(n_t C))
of the SCALED input, α_t = softmax_t(s_t^κ), and X̃ = Σ_t α_t X̂^(t) per sample;
the covariance is taken over the rows of every sample's X̃. Nothing per
timestep survives into inference.

Everything is streamed: pass 1 keeps two C-vectors per kept call (per-channel
max|X| and Σ X², from which m and every s_t follow exactly), pass 2 accumulates
X̃ per sample in fp32 and folds it into Gram / mean accumulators, in chunks of
linears that fit a GPU-memory budget. Only the factor file lands on disk.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

_SVD = Path(__file__).resolve().parents[2] / "svdquant" / "quantization"
if str(_SVD) not in sys.path:
    sys.path.insert(0, str(_SVD))
import svdquant as sv  # noqa: E402  (baseline/svdquant/quantization/svdquant.py: quantized_linear_paths, _src_hash)

ALL_SCOPES = sv.ALL_SCOPES
quantized_linear_paths = sv.quantized_linear_paths
select_layers = sv.select_layers  # "all" | "reparam" (PTQ4SAM3D's CSR positions: to_qkv, cross to_q, mlp.0)
COSTLY_SCOPE, COSTLY_LAYERS = sv.COSTLY_SCOPE, sv.COSTLY_LAYERS  # fixed rule: the online scaling + rotation only there (see svdquant.py)
EPS = 1e-5  # clamp on the ranges entering m (as SmoothQuant / the official VETA code)


def _feats(x):
    return x.feats if hasattr(x, "feats") else x


# ----------------------------------------------------------------------------
# pass 1: per-call statistics (max|X_j|, Σ_i X_ij², tokens) over the kept calls
# ----------------------------------------------------------------------------

def collect_call_stats(linears: dict[str, nn.Linear], run_samples: Callable[[Callable[[], None]], None],
                       max_calls: int | None = 16, log=print) -> dict[str, list[list[dict]]]:
    """{path: [per sample: [per kept call: {"max": C fp32, "sumsq": C fp32, "tokens": n, "call": i}]]}
    (cpu). `run_samples(end_sample)` runs the calibration samples and calls
    end_sample() after each; within a sample the kept calls follow
    ptq4sam3d.utils.common.cached_call_indices(max_calls, n_calls)."""
    from ptq4sam3d.utils.common import cached_call_indices

    out: dict[str, list[list[dict]]] = {p: [] for p in linears}
    cur: dict[str, list[dict]] = {p: [] for p in linears}
    handles = []
    for path, lin in linears.items():
        def hook(_m, args, _p=path):
            x = _feats(args[0]).detach()
            x = x.reshape(-1, x.shape[-1]).float()
            cur[_p].append({"max": x.abs().amax(dim=0), "sumsq": (x * x).sum(dim=0), "tokens": int(x.shape[0])})
        handles.append(lin.register_forward_pre_hook(hook))

    def end_sample() -> None:
        for p, calls in cur.items():
            keep = cached_call_indices(max_calls, len(calls))
            kept = [{**c, "call": i} for i, c in enumerate(calls) if keep is None or i in keep]
            for c in kept:
                c["max"] = c["max"].cpu()
                c["sumsq"] = c["sumsq"].cpu()
            out[p].append(kept)
            cur[p] = []

    st = time.time()
    try:
        with torch.no_grad():
            run_samples(end_sample)
    finally:
        for h in handles:
            h.remove()
    if any(cur[p] for p in linears):
        raise RuntimeError("run_samples must call end_sample() after every sample")
    empty = [p for p, s in out.items() if not s or any(not calls for calls in s)]
    if empty:
        raise RuntimeError(f"{len(empty)} linear(s) received no input in some sample, e.g. {empty[:3]}")
    n_calls = [len(calls) for s in out.values() for calls in s]
    log(f"[VETA] pass 1: statistics of {len(out)} linears x {len(next(iter(out.values())))} samples in {time.time() - st:.0f}s "
        f"(kept calls per sample per linear: min {min(n_calls)}, max {max(n_calls)})")
    return out


# ----------------------------------------------------------------------------
# scaling m and incoherence weights α_t
# ----------------------------------------------------------------------------

def compute_scales(linears: dict[str, nn.Linear], stats: dict[str, list[list[dict]]], alpha: float) -> dict[str, torch.Tensor]:
    """m_j = max|W_{:,j}|^α / max|X_j|^(1-α) (the official code's channel_mask = SmoothQuant's 1/s)."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    scales = {}
    for path, lin in linears.items():
        a = torch.stack([c["max"] for s in stats[path] for c in s]).amax(dim=0).clamp(min=EPS)
        w = lin.weight.detach().abs().amax(dim=0).float().cpu().clamp(min=EPS)
        scales[path] = (w.pow(alpha) / a.pow(1.0 - alpha)).clamp(min=EPS)
    return scales


def incoherence_scores(stats_sample: list[dict], m: torch.Tensor) -> torch.Tensor:
    """s_t of the scaled input X̂ = X·diag(m) for every kept call of one sample:
    max|X̂| / (‖X̂‖_F / √(n_t C)), from the per-channel statistics (exact)."""
    C = m.numel()
    s = []
    for c in stats_sample:
        mx = (c["max"] * m).amax()
        fro = (c["sumsq"] * m * m).sum().sqrt()
        s.append(mx * math.sqrt(c["tokens"] * C) / fro.clamp_min(1e-12))
    return torch.stack(s)


def incoherence_weights(stats: dict[str, list[list[dict]]], scales: dict[str, torch.Tensor], kappa: float = 1.0) -> dict[str, list[dict]]:
    """{path: [per sample: {"scores": [s_t], "weights": [α_t], "calls": [call idx], "tokens": n}]}
    with α = softmax(s^κ) over the sample's kept calls (eq. 15 of the paper; κ = 1 in the official code)."""
    out = {}
    for path, per_sample in stats.items():
        m = scales[path]
        rec = []
        for calls in per_sample:
            s = incoherence_scores(calls, m)
            w = torch.softmax(s.pow(kappa), dim=0)
            toks = {c["tokens"] for c in calls}
            if len(toks) != 1:
                raise RuntimeError(f"{path}: kept calls of one sample have different token counts {sorted(toks)}; "
                                   "the weighted sum over calls needs identical shapes")
            rec.append({"scores": s.tolist(), "weights": w.tolist(), "calls": [c["call"] for c in calls], "tokens": toks.pop()})
        out[path] = rec
    return out


# ----------------------------------------------------------------------------
# pass 2: covariance of the synthetic calibration tensor, chunked by GPU budget
# ----------------------------------------------------------------------------

def plan_chunks(linears: dict[str, nn.Linear], weights: dict[str, list[dict]], budget_bytes: float) -> list[list[str]]:
    """Greedy packing of linears into chunks whose fp32 X̃ buffers (largest
    sample) + Gram accumulators fit `budget_bytes`."""
    need = {}
    for path, lin in linears.items():
        C = lin.in_features
        toks = max(r["tokens"] for r in weights[path])
        need[path] = 4 * (toks * C + C * C + C)
    chunks: list[list[str]] = []
    cur: list[str] = []
    used = 0
    for path in linears:  # model order
        b = need[path]
        if b > budget_bytes:
            raise RuntimeError(f"{path} alone needs {b / 2**30:.1f} GiB of pass-2 buffers, over the budget {budget_bytes / 2**30:.1f} GiB")
        if cur and used + b > budget_bytes:
            chunks.append(cur)
            cur, used = [], 0
        cur.append(path)
        used += b
    if cur:
        chunks.append(cur)
    return chunks


def accumulate_covariances(linears: dict[str, nn.Linear], run_samples: Callable[[Callable[[], None]], None],
                           weights: dict[str, list[dict]], scales: dict[str, torch.Tensor], budget_bytes: float,
                           on_done: Callable[[str, torch.Tensor, int], None], log=print) -> None:
    """For every linear: X̃_s = Σ_t α_t X̂^(t) per sample (X̂ = X·diag(m)), then
    cov over the rows of all samples' X̃. `on_done(path, cov fp64 (C x C, gpu), rows)`
    is called per linear as soon as its chunk is complete (the caller turns it
    into the KLT and frees it)."""
    chunks = plan_chunks(linears, weights, budget_bytes)
    log(f"[VETA] pass 2: {len(linears)} linears in {len(chunks)} chunk(s) under {budget_bytes / 2**30:.1f} GiB")
    for ci, chunk in enumerate(chunks):
        st = time.time()
        dev = {p: linears[p].weight.device for p in chunk}
        C = {p: linears[p].in_features for p in chunk}
        G = {p: torch.zeros(C[p], C[p], dtype=torch.float32, device=dev[p]) for p in chunk}
        u = {p: torch.zeros(C[p], dtype=torch.float32, device=dev[p]) for p in chunk}
        N = {p: 0 for p in chunk}
        buf: dict[str, torch.Tensor | None] = {p: None for p in chunk}
        idx = {p: 0 for p in chunk}
        sample = {"i": 0}
        handles = []
        for path in chunk:
            def hook(_m, args, _p=path):
                i = idx[_p]
                idx[_p] = i + 1
                rec = weights[_p][sample["i"]]
                if i not in rec["calls"]:
                    return
                a = rec["weights"][rec["calls"].index(i)]
                x = _feats(args[0]).detach()
                x = x.reshape(-1, x.shape[-1]).float() * scales[_p].to(x.device)
                if buf[_p] is None:
                    buf[_p] = x * a
                else:
                    buf[_p].add_(x, alpha=a)
            handles.append(linears[path].register_forward_pre_hook(hook))

        def end_sample() -> None:
            for p in chunk:
                x = buf[p]
                if x is None:
                    raise RuntimeError(f"{p}: no kept call seen in sample {sample['i']}")
                exp = len(weights[p][sample["i"]]["calls"])
                if idx[p] < max(weights[p][sample["i"]]["calls"]) + 1:
                    raise RuntimeError(f"{p}: sample {sample['i']} had {idx[p]} calls, pass 1 saw more (kept {exp})")
                G[p].addmm_(x.t(), x)
                u[p].add_(x.sum(dim=0))
                N[p] += x.shape[0]
                buf[p] = None
                idx[p] = 0
            sample["i"] += 1
            torch.cuda.empty_cache()

        try:
            with torch.no_grad():
                run_samples(end_sample)
        finally:
            for h in handles:
                h.remove()
        for p in chunk:
            n = N[p]
            mean = u[p].double() / n
            cov = (G[p].double() - n * torch.outer(mean, mean)) / max(n - 1, 1)
            del G[p], u[p]
            on_done(p, cov, n)
            del cov
        torch.cuda.empty_cache()
        log(f"[VETA] pass 2: chunk {ci + 1}/{len(chunks)} ({len(chunk)} linears) in {time.time() - st:.0f}s")


# ----------------------------------------------------------------------------
# Hadamard and KLT
# ----------------------------------------------------------------------------

def _paley_hadamard(q: int) -> torch.Tensor:
    """Paley construction I: a Hadamard matrix of order q + 1 for a prime q ≡ 3 (mod 4)."""
    if q % 4 != 3 or any(q % d == 0 for d in range(2, int(q ** 0.5) + 1)):
        raise ValueError(f"Paley I needs a prime q = 3 mod 4, got {q}")
    residues = {(x * x) % q for x in range(1, q)}
    chi = torch.tensor([0] + [1 if r in residues else -1 for r in range(1, q)], dtype=torch.float64)
    Q = torch.stack([chi[(torch.arange(q) - i) % q] for i in range(q)])  # Q_ij = chi(j - i)
    H = torch.ones(q + 1, q + 1, dtype=torch.float64)
    H[1:, 0] = -1.0
    H[1:, 1:] = Q + torch.eye(q, dtype=torch.float64)
    return H


def hadamard_matrix(n: int) -> torch.Tensor:
    """Unnormalized ±1 Hadamard matrix of order n = 2^k, 12·2^k or 20·2^k (Sylvester
    doubling of a Paley seed); raises for other orders."""
    o, k = n, 0
    while o % 2 == 0 and o > 1:
        o //= 2
        k += 1
    if o == 1:
        H = torch.ones(1, 1, dtype=torch.float64)
    elif o in (3, 5) and k >= 2:  # 12 = 3·4, 20 = 5·4
        H = _paley_hadamard(4 * o - 1)
        k -= 2
    else:
        raise ValueError(f"no Hadamard construction for order {n} (= 2^{k} x {o}); supported: 2^k, 12·2^k, 20·2^k")
    two = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float64)
    for _ in range(k):
        H = torch.kron(two, H)
    if not torch.equal(H @ H.t(), n * torch.eye(n, dtype=torch.float64)):
        raise RuntimeError(f"Hadamard construction failed for order {n}")
    return H


def random_hadamard(n: int, seed: int, device) -> torch.Tensor:
    """H·diag(±1)/√n (QuaRot-style random sign flip; orthogonal, fp64)."""
    H = hadamard_matrix(n).to(device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    signs = (torch.randint(0, 2, (n,), generator=g) * 2 - 1).double().to(device)
    return (H * signs.unsqueeze(0)) / math.sqrt(n)


def klt_hadamard(cov: torch.Tensor, seed: int) -> tuple[torch.Tensor, dict]:
    """T = K·H (fp64 on cov's device) with K the eigenvectors of `cov`
    (ascending eigenvalues, as torch.linalg.eigh returns them) and H a random
    Hadamard. Returns (T, diagnostics)."""
    cov = 0.5 * (cov + cov.t())
    evals, K = torch.linalg.eigh(cov)
    orth = (K.t() @ K - torch.eye(K.shape[0], dtype=K.dtype, device=K.device)).abs().max().item()
    if orth > 1e-6:  # eigh of a symmetric matrix returns orthonormal vectors; re-orthonormalize if not
        K, _ = torch.linalg.qr(K)
    H = random_hadamard(K.shape[0], seed, K.device)
    T = K @ H
    tt = (T.t() @ T - torch.eye(T.shape[0], dtype=T.dtype, device=T.device)).abs().max().item()
    ev = evals.clamp_min(0)
    # per-channel variance before (diag of cov) and after (should be ~ mean eigenvalue everywhere)
    var_in = torch.diag(cov)
    var_out = torch.diag(T.t() @ cov @ T)
    diag = {"orth_err_K": orth, "orth_err_T": tt,
            "var_in_max_over_mean": float(var_in.max() / var_in.mean().clamp_min(1e-30)),
            "var_out_max_over_mean": float(var_out.max() / var_out.mean().clamp_min(1e-30)),
            "eig_max_over_mean": float(ev.max() / ev.mean().clamp_min(1e-30))}
    return T, diag


# ----------------------------------------------------------------------------
# the `transform` stage: statistics -> m, α_t -> covariances -> T per linear
# ----------------------------------------------------------------------------

def build_factors(inference_or_pipeline, run_samples: Callable, *, alpha: float, kappa: float = 1.0, scope="all",
                  max_calls: int | None = 16, hadamard_seed: int = 0, budget_bytes: float = 12 * 2**30,
                  factor_dtype=torch.float16, layers: str = "all", log=print) -> dict:
    """On a freshly built FP model (nothing is modified here). Returns the
    factor blob: scales m (fp32) and rotations T (`factor_dtype`) per quantized
    linear plus records."""
    linears = select_layers(quantized_linear_paths(inference_or_pipeline, scope), layers)
    log(f"[VETA] {len(linears)} quantized linears in scope {scope}, layers {layers}; alpha={alpha}, kappa={kappa}, kept calls {max_calls}")
    stats = collect_call_stats(linears, run_samples, max_calls, log)
    scales = compute_scales(linears, stats, alpha)
    weights = incoherence_weights(stats, scales, kappa)
    del stats
    rotations: dict[str, torch.Tensor] = {}
    diags: dict[str, dict] = {}

    def on_done(path: str, cov: torch.Tensor, rows: int) -> None:
        T, d = klt_hadamard(cov, hadamard_seed + len(rotations))
        d["rows"] = rows
        rotations[path] = T.to(factor_dtype).cpu()
        diags[path] = d

    accumulate_covariances(linears, run_samples, weights, scales, budget_bytes, on_done, log)
    v_in = torch.tensor([d["var_in_max_over_mean"] for d in diags.values()])
    v_out = torch.tensor([d["var_out_max_over_mean"] for d in diags.values()])
    log(f"[VETA] per-channel variance max/mean: before median {v_in.median():.1f} (max {v_in.max():.0f}) -> "
        f"after median {v_out.median():.3f} (max {v_out.max():.3f}); T orthogonality error max "
        f"{max(d['orth_err_T'] for d in diags.values()):.1e}")
    return {"method": "veta", "alpha": alpha, "kappa": kappa, "max_calls": max_calls, "hadamard_seed": hadamard_seed,
            "scope": list(ALL_SCOPES) if scope in ("all", None) else list(scope), "layers": layers, "factor_dtype": str(factor_dtype),
            "scales": scales, "rotations": rotations,
            "incoherence": {p: [{"scores": r["scores"], "weights": r["weights"], "calls": r["calls"], "tokens": r["tokens"]}
                                for r in recs] for p, recs in weights.items()},
            "diagnostics": diags}


# ----------------------------------------------------------------------------
# applying the factors: rotated weights into the FP model, transforms on the
# quantized layers, runtime override
# ----------------------------------------------------------------------------

def apply_factors_to_fp(inference_or_pipeline, blob: dict) -> dict:
    """W' = W·diag(1/m)·T written into every quantized linear of a fresh FP
    model (in the weight's dtype; the product formed in fp32). Returns
    {"linears": {path: nn.Linear}, "rotated": n}."""
    linears = select_layers(quantized_linear_paths(inference_or_pipeline, blob["scope"]), blob.get("layers", "all"))
    missing = [p for p in linears if p not in blob["rotations"]]
    extra = [p for p in blob["rotations"] if p not in linears]
    if missing or extra:
        raise RuntimeError(f"factor set differs from the quantized set: missing {missing[:3]}, extra {extra[:3]}")
    n = 0
    with torch.no_grad():
        for path, lin in linears.items():
            W = lin.weight.data
            m = blob["scales"][path].to(W.device, torch.float32)
            T = blob["rotations"][path].to(W.device, torch.float32)
            W.copy_(((W.float() / m.unsqueeze(0)) @ T).to(W.dtype))
            n += 1
    return {"linears": linears, "rotated": n}


class InputTransform(nn.Module):
    """x -> x·A with A = diag(m)·T (fp32 matmul outside autocast, result in x's dtype)."""

    def __init__(self, A: torch.Tensor):
        super().__init__()
        self.register_buffer("A", A.contiguous())
        self.calls = 0

    def _apply_dense(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", enabled=False):
            return (x.float() @ self.A.float()).to(x.dtype)

    def forward(self, x):
        self.calls += 1
        if hasattr(x, "feats") and hasattr(x, "replace"):
            return x.replace(self._apply_dense(x.feats))
        return self._apply_dense(x)


def attach_transforms(inference_or_pipeline, fp_linears: dict[str, nn.Linear], blob: dict) -> dict:
    """Every quantized layer (QuantizedLayer with a 2-D weight) is matched to the
    FP linear whose (rotated) weight contains the layer's weight as a contiguous
    row block, and receives that linear's input transform (row blocks of one
    linear share one A). Asserts full coverage both ways, as the SVDQuant
    baseline does for its branches."""
    from ptq4sam3d.quantization.quant_model import iter_sam3d_quant_roots
    from ptq4sam3d.quantization.quantized_module import QuantizedLayer

    scopes = tuple(ALL_SCOPES) if blob["scope"] in ("all", None) else tuple(blob["scope"])
    prefixes = tuple(sv._SCOPE_PREFIX[s] for s in scopes)
    by_in: dict[int, list[str]] = {}
    for path, lin in fp_linears.items():
        by_in.setdefault(lin.in_features, []).append(path)
    covered: dict[str, list[tuple[int, int]]] = {p: [] for p in fp_linears}
    A_cache: dict[str, torch.Tensor] = {}
    attached, unmatched, skipped = 0, [], 0
    for root_name, root in iter_sam3d_quant_roots(inference_or_pipeline):
        for name, m in root.named_modules():
            if not isinstance(m, QuantizedLayer) or getattr(m.module, "weight", None) is None or m.module.weight.ndim != 2:
                continue
            if not f"{root_name}.{name}".startswith(prefixes):  # quantized layers outside the scope keep the plain path
                skipped += 1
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
            if hit is None:  # no transformed FP linear holds this weight: outside the layer subset -> plain path
                skipped += 1
                continue
            path, k = hit
            if path not in A_cache:
                mm = blob["scales"][path].to(w.device, torch.float32)
                T = blob["rotations"][path].to(w.device, torch.float32)
                A_cache[path] = (mm.unsqueeze(1) * T).to(blob["rotations"][path].dtype)
            m.veta_transform = InputTransform(A_cache[path])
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
        raise RuntimeError(f"{len(partial)} rotated FP linear(s) not fully covered by quantized layers, e.g. {partial[:3]}")
    return {"attached": attached, "fp_linears": len(fp_linears), "transforms": len(A_cache), "out_of_scope": skipped}


def transform_modules(inference_or_pipeline) -> list[InputTransform]:
    from ptq4sam3d.quantization.quant_model import iter_sam3d_quant_roots
    out = []
    for _, root in iter_sam3d_quant_roots(inference_or_pipeline):
        for m in root.modules():
            t = getattr(m, "veta_transform", None)
            if isinstance(t, InputTransform):
                out.append(t)
    return out


def _forward_with_transform(self, x):
    """QuantizedLayer.forward with the input transform applied before the
    activation quantizer (identical to the original without `veta_transform`)."""
    t = getattr(self, "veta_transform", None)
    if t is not None:
        x = t(x)
    x = self._quantize_input(x)
    x = self.module(x)
    if self.activation is not None:
        x = self.activation(x)
    return x


def _apply_linear_with_shared_d_guard(layer, x: torch.Tensor, D: torch.Tensor) -> torch.Tensor:
    """The shared-D path belongs to CSR (off in every baseline); a transformed
    layer must never reach it."""
    if getattr(layer, "veta_transform", None) is not None:
        raise RuntimeError("the shared-D forward path was reached by a VETA-transformed layer (CSR must be off)")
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
KNOWN_HASHES = dict(sv.KNOWN_HASHES)  # the same two main-code functions the SVDQuant override reproduces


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
            raise RuntimeError(f"main-code forward paths changed since the VETA override was written: {bad}")
    QuantizedLayer.forward = _forward_with_transform
    quant_model._apply_linear_with_shared_d = _apply_linear_with_shared_d_guard
    _INSTALLED = True
    return hashes
