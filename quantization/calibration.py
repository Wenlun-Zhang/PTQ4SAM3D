from __future__ import annotations

import copy
import time
import zlib
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .quant_model import (
    QuantMLP,
    QuantMOTMultiHeadSelfAttention,
    QuantMultiHeadAttention,
    default_sam3d_block_specs,
)
from .quantized_module import to_namespace
from .state import disable_all, enable_quantization
from ptq4sam3d.utils.common import cached_call_indices

EPS = 1e-8
SHAPE_KEY = "shape"
POSE_KEY = "6drotation_normalized"
STREAMS = (SHAPE_KEY, POSE_KEY)

GRID_21 = [round(0.05 * i, 2) for i in range(21)]

# Key under which the calibrated-state file carries every model's quantization
# parameters (collect_quant_params: weight scales / zero points, clip rhos),
# next to ss_generator's own state_dict.
QUANT_PARAMS_KEY = "__quant_params__"

# gpr clip-ratio search: golden section on
# [RHO_LO, RHO_HI], tolerance and iteration cap as GSSObserver's.
RHO_LO, RHO_HI, RHO_TOL, RHO_MAX_ITERS = 0.5, 1.0, 0.005, 10


# ============================================================================
# config-gate readers: ptq4sam3d.csr.{adaln,rms,ln} (CSR, cross-stream
# reparameterization; rms = the self-attention Q/K RMSNorm reciprocal
# balance) and ptq4sam3d.gpr (GPR, geometry-preserving reconstruction:
# activation clip rho + GSS pose weights + the GPR loss terms). A missing
# key reads as off.
# ============================================================================


def _switches(qconfig):
    return getattr(to_namespace(qconfig), "ptq4sam3d", None)


def _csr(qconfig):
    return getattr(_switches(qconfig), "csr", None)


def qk_balance_enabled(qconfig) -> bool:
    """`ptq4sam3d.csr.rms`: the self-attention Q/K RMSNorm reciprocal balance (QK-balance below)."""
    return bool(getattr(_csr(qconfig), "rms", False))


def adaln_reparam_enabled(qconfig) -> bool:
    """Gates BOTH Self-Attention D_SA and MLP D_MLP (one shared switch, per
    the config schema -- they are conceptually the same AdaLN Equivalent
    Reparameterization applied to two different branches)."""
    return bool(getattr(_csr(qconfig), "adaln", False))


def ln_reparam_enabled(qconfig) -> bool:
    """Gates the Cross-Attention LayerNorm Equivalent Reparameterization
    (D_CA)."""
    return bool(getattr(_csr(qconfig), "ln", False))


def gpr_enabled(qconfig) -> bool:
    """`ptq4sam3d.gpr`: trainable activation clip (rho) with GSS weight
    scales on the pose stream, and the GPR loss terms (boundary + contrast,
    solver/recon.py) in the ss_generator reconstruction."""
    return bool(getattr(_switches(qconfig), "gpr", False))


def squared_ratio_error(pred: torch.Tensor, target: torch.Tensor, eps: float = EPS) -> float:
    """Relative squared L2 error: sum((pred-target)^2) / (sum(target^2)+eps).
    The metric the D searches below select alpha/lambda with."""
    pred = pred.flatten().float()
    target = target.flatten().float()
    return float(((pred - target) ** 2).sum() / ((target ** 2).sum() + eps))


def _make_primed_state(quantizer, W_ref: torch.Tensor) -> dict:
    """A weight quantizer's scale/zero_point/observer.min_val/max_val buffers
    are scalar-shaped until its first real forward call resizes them to the
    true per-output-channel shape. Snapshotting "pristine" state before that
    resize would make a later load_state_dict(strict=True) restore fail with
    a shape mismatch once a candidate has actually resized them. Prime once
    on a same-shaped reference tensor to force the resize, then reset the
    VALUES back to a genuine virgin (inf/-inf) state before snapshotting."""
    with torch.no_grad():
        was_observer = quantizer.observer_enabled
        was_fake_quant = quantizer.fake_quant_enabled
        quantizer.enable_observer()
        quantizer.disable_fake_quant()
        quantizer(W_ref.detach())
        quantizer.observer.min_val.fill_(float("inf"))
        quantizer.observer.max_val.fill_(float("-inf"))
        quantizer.observer_enabled = was_observer
        quantizer.fake_quant_enabled = was_fake_quant
    return copy.deepcopy(quantizer.state_dict())


def _search_weight_quantizer(quantizer):
    """The weight quantizer a D grid search quantizes its candidates with. The
    layer's own quantizer, unless its observer is data-driven (GPR's
    GSSObserver on the pose stream, which would need an input Gram per
    candidate D): then a private copy with the data-free MSEObserver, used for
    the search only -- the real quantizer is calibrated once D is decided
    (calibrate_weight_scales)."""
    if not getattr(quantizer.observer, "needs_input_gram", False):
        return quantizer
    from .observer import ObserverDict

    proxy = copy.deepcopy(quantizer)
    old = quantizer.observer
    proxy.observer = ObserverDict["MSEObserver"](bit=old.bit, symmetric=old.symmetric, ch_axis=old.ch_axis).to(quantizer.scale.device)
    return proxy


def quantize_weight_static_isolated(quantizer, W: torch.Tensor, pristine_state: dict) -> torch.Tensor:
    """Candidate-independent static quantization:
    restores the EXACT pristine state_dict before every call, then
    calibrates fresh on W only. quantized_weight(candidate) is then a pure
    function of (W, pristine state) -- independent of what candidates were
    evaluated before it on this same quantizer object, eliminating
    MSEObserver's monotonic min/max accumulation across candidates."""
    quantizer.load_state_dict(copy.deepcopy(pristine_state), strict=True)
    with torch.no_grad():
        quantizer.enable_observer()
        quantizer.disable_fake_quant()
        quantizer(W.detach())
        quantizer.disable_observer()
        quantizer.enable_fake_quant()
        quantizer.adaround = False
        quantizer.alpha = None
        Wq = quantizer(W.detach())
    quantizer.disable_observer()
    quantizer.disable_fake_quant()
    return Wq


_CAPTURE_TOKEN_CAP = 512


class CallSubsampler:
    """Decides which forward calls of each calibration sample the capture
    hooks keep: `max_calls` per sample, spread evenly over the sample's calls
    (ptq4sam3d.utils.common.cached_call_indices, the IO-cache rule; None =
    every call). The number of calls per sample is only known once a sample
    has finished, so the first sample is captured completely and pruned at
    its end (`end_sample`); the keep set learned there filters later samples
    at capture time, keeping host memory at one full sample plus the kept
    entries."""

    def __init__(self, max_calls: int | None):
        self.max_calls = max_calls
        self.calls_per_sample: int | None = None
        self.keep: set[int] | None = None

    def wants(self, call_idx: int) -> bool:
        return self.keep is None or call_idx in self.keep

    def end_sample(self, n_calls: int) -> set[int] | None:
        """Call indices to retain for a sample that made `n_calls` calls.
        Idempotent per sample: every capture store calls it with its own
        count; the first call fixes the keep set for the following samples."""
        keep = cached_call_indices(self.max_calls, n_calls)
        if self.calls_per_sample is None:
            self.calls_per_sample = n_calls
            self.keep = keep
        elif n_calls != self.calls_per_sample:
            print(
                f"[CALIB] warning: {n_calls} forward calls in this sample vs {self.calls_per_sample} "
                "in the first one; the capture-time filter used the first sample's step indices",
                flush=True,
            )
        return keep


def _prune_sample_entries(lists: list[list], entry_calls: list[int], start: int, keep: set[int] | None) -> None:
    """Drop, in place, the entries appended since `start` (one sample) whose
    per-sample call index is not in `keep`. `lists` are appended in lockstep
    with `entry_calls`."""
    if keep is None:
        return
    retain = [i for i in range(start, len(entry_calls)) if entry_calls[i] in keep]
    for lst in lists:
        lst[start:] = [lst[i] for i in retain]
    entry_calls[start:] = [entry_calls[i] for i in retain]


def _stable_seed(key) -> int:
    """Process-independent 32-bit seed for a capture key (Python's hash() of a
    key containing strings is salted per process)."""
    return zlib.crc32(repr(key).encode()) & 0xFFFFFFFF


def _subsample_tokens(x: torch.Tensor, cap: int, seed_key) -> torch.Tensor:
    """x: (B, L, C). Returns (B, min(L,cap), C), subsampled along L with a
    fixed per-call seed for reproducibility (same convention as QK-balance's
    own token capping)."""
    L = x.shape[1]
    if L <= cap:
        return x
    gen = torch.Generator(device="cpu").manual_seed(_stable_seed(seed_key))
    idx = torch.randperm(L, generator=gen, device="cpu")[:cap]
    return x[:, idx.to(x.device), :]


def install_adaln_ln_capture_hooks(ss_backbone, blocks: list[int], subsampler: CallSubsampler):
    """Captures, per block: a bounded, step-subsampled set of (t_emb,
    z0[stream], z2[stream]) raw inputs (pre-AdaLN-modulation residual-stream
    values and the shared conditioning vector) for the self-attn and mlp
    searches, plus an UNBOUNDED running min/max of each stream's cross_attn
    norm2 output for the CA anchor (lightweight: two vectors per stream, no
    need to bound) and a bounded, token-subsampled set of norm2 OUTPUT
    samples (x_ln) for the CA functional comparison. Returns (captures,
    handles); call `end_adaln_ln_sample` after every calibration sample and
    remove the handles afterward."""
    captures: dict[int, dict] = {}
    handles = []
    for b in blocks:
        block = ss_backbone.blocks[b]
        cap = {
            "call_idx": 0,  # per-sample forward-call index of this block
            "sample_start": 0,  # entry index where the current sample's entries begin
            "keep": False,
            "entry_call": [],  # per entry: the call index it came from (aligned with t_emb)
            "t_emb": [],
            "z0": {s: [] for s in STREAMS},
            "z2": {s: [] for s in STREAMS},
            "norm2_min": {s: None for s in STREAMS},
            "norm2_max": {s: None for s in STREAMS},
            "x_ln": {s: [] for s in STREAMS},
        }
        captures[b] = cap

        def _block_pre_hook(mod, args, _cap=cap, _b=b):
            call_idx = _cap["call_idx"]
            _cap["call_idx"] = call_idx + 1
            _cap["keep"] = subsampler.wants(call_idx)
            if _cap["keep"]:
                _cap["t_emb"].append(args[1].detach().float().cpu())
                _cap["entry_call"].append(call_idx)

        handles.append(block.register_forward_pre_hook(_block_pre_hook))

        for s in STREAMS:
            def _norm1_pre(mod, args, _cap=cap, _s=s, _b=b):
                if _cap["keep"]:
                    x = _subsample_tokens(args[0].detach().float(), _CAPTURE_TOKEN_CAP, (_b, _s, "z0", _cap["call_idx"]))
                    _cap["z0"][_s].append(x.cpu())

            handles.append(block.norm1[s].register_forward_pre_hook(_norm1_pre))

            def _norm3_pre(mod, args, _cap=cap, _s=s, _b=b):
                if _cap["keep"]:
                    x = _subsample_tokens(args[0].detach().float(), _CAPTURE_TOKEN_CAP, (_b, _s, "z2", _cap["call_idx"]))
                    _cap["z2"][_s].append(x.cpu())

            handles.append(block.norm3[s].register_forward_pre_hook(_norm3_pre))

            def _norm2_hook(mod, args, out, _cap=cap, _s=s, _b=b):
                feat = out.detach().float()
                flat = feat.reshape(-1, feat.shape[-1])
                mn = flat.min(dim=0).values
                mx = flat.max(dim=0).values
                if _cap["norm2_min"][_s] is None:
                    _cap["norm2_min"][_s] = mn
                    _cap["norm2_max"][_s] = mx
                else:
                    _cap["norm2_min"][_s] = torch.minimum(_cap["norm2_min"][_s], mn)
                    _cap["norm2_max"][_s] = torch.maximum(_cap["norm2_max"][_s], mx)
                # Bounded, token-subsampled per-entry samples of norm2's
                # actual OUTPUT (x_ln), used by the CA lambda search's
                # functional comparison (the running min/max above is only
                # enough for the D_repq anchor, not for evaluating candidate
                # lambdas on real data).
                if _cap["keep"]:
                    x_ln = _subsample_tokens(feat, _CAPTURE_TOKEN_CAP, (_b, _s, "x_ln", _cap["call_idx"]))
                    _cap["x_ln"][_s].append(x_ln.cpu())

            handles.append(block.norm2[s].register_forward_hook(_norm2_hook))
    return captures, handles


def end_adaln_ln_sample(captures: dict[int, dict], subsampler: CallSubsampler) -> None:
    """After one calibration sample: keep only the subsampler's call indices
    of that sample's entries and reset the per-sample counters."""
    for cap in captures.values():
        keep = subsampler.end_sample(cap["call_idx"])
        lists = [cap["t_emb"]] + [cap[key][s] for key in ("z0", "z2", "x_ln") for s in STREAMS]
        _prune_sample_entries(lists, cap["entry_call"], cap["sample_start"], keep)
        cap["call_idx"] = 0
        cap["sample_start"] = len(cap["t_emb"])


def remove_capture_hooks(handles) -> None:
    for h in handles:
        h.remove()


def _weight_salience(W: torch.Tensor) -> torch.Tensor:
    """max abs value per INPUT channel (column) -- the axis D operates on."""
    return W.detach().abs().max(dim=0).values


def _log_interp(D_a: torch.Tensor, D_b: torch.Tensor, t: float) -> torch.Tensor:
    return torch.exp((1 - t) * torch.log(D_a) + t * torch.log(D_b))


def _grid_search_shared_d(
    *,
    module: nn.Module,  # the real self_attn / shared_cfc module (for quantizer state control)
    weight_tensors: dict[tuple[str, str], torch.Tensor],  # (stream, proj) -> raw weight [out,in]
    quantizers: dict[tuple[str, str], nn.Module],  # (stream, proj) -> weight_fake_quant
    set_weight: Callable[[str, str, torch.Tensor], None],  # (stream, proj, tensor) -> None
    anchors: dict[str, torch.Tensor],  # stream -> D_m
    entries: list[dict],  # each: {"x": {stream: tensor}, "gate": tensor}
    forward_fn: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]],
    grid: list[float] = GRID_21,
) -> tuple[float, torch.Tensor, dict]:
    """Returns (t_star, D(t_star), diagnostics). `forward_fn` must call the
    REAL module (self_attn or shared_cfc) with the given {stream: input}
    dict and return {stream: output} -- weights are patched via `set_weight`
    before each call, so forward_fn should NOT itself apply any D (the
    un-reparameterized path, i.e. adaln_enabled=False on the module).

    Comparison protocol: the FP
    target is computed with EVERY quantizer in `module` disabled (pure FP32);
    each candidate is then evaluated with activation quantization ACTIVE
    (enable_quantization(module) -- a true W4A4 comparison, not weight-only)
    and only the specific weight quantizers being candidate-substituted
    disabled (since their output is supplied directly via `set_weight`)."""
    streams = list(anchors.keys())
    D_a, D_b = anchors[streams[0]], anchors[streams[1]]

    pristine = {
        key: _make_primed_state(quantizers[key], weight_tensors[key]) for key in weight_tensors
    }

    # ---- FP target: Identity (D=ones), weights left as the TRUE original FP
    # values, EVERY quantizer (weight and activation) in `module` disabled. ----
    def _gate_mul(y_s: torch.Tensor, gate: torch.Tensor | None) -> torch.Tensor:
        return y_s if gate is None else y_s * gate.unsqueeze(1)

    disable_all([module])
    fp_targets = []
    for entry in entries:
        with torch.no_grad():
            y = forward_fn(entry["x"])
        gate = entry.get("gate")
        fp_targets.append({s: _gate_mul(y[s].float(), gate) for s in streams})

    # ---- Candidates: activation quantization ACTIVE; EVERY weight
    # quantizer in `module` stays untouched (still disabled, from the
    # disable_all above) -- only the ones under search get explicitly
    # substituted via set_weight + quantize_weight_static_isolated. This
    # must NOT be a blanket enable_quantization(module): other weight
    # quantizers in the same module (e.g. self_attn's to_out) have not been
    # range-calibrated yet at this point in calibrate_quant_model (that runs
    # AFTER this search) and would crash on their still-scalar scale buffer
    # if turned on. "act_fake_quant" is a substring of every activation
    # quantizer's attribute name (q_post_act_fake_quantize, layer_pre_act_
    # fake_quantize, ...) and of none of the weight ones (weight_fake_quant).
    enable_quantization([module], quantizer_type="act_fake_quant")
    for q in quantizers.values():
        q.disable_observer()
        q.disable_fake_quant()

    def evaluate(t: float) -> dict[str, float]:
        D = _log_interp(D_a, D_b, t) if t is not None else torch.ones_like(D_a)
        for key, W in weight_tensors.items():
            w_eff = W / D.unsqueeze(0).to(dtype=W.dtype)
            Wq = quantize_weight_static_isolated(quantizers[key], w_eff, pristine[key]).to(dtype=W.dtype)
            set_weight(key[0], key[1], Wq)
        losses = {s: [] for s in streams}
        for entry, target in zip(entries, fp_targets):
            x_scaled = {s: (entry["x"][s] * D.to(dtype=entry["x"][s].dtype)) for s in streams}
            with torch.no_grad():
                y = forward_fn(x_scaled)
            gate = entry.get("gate")
            for s in streams:
                yq = _gate_mul(y[s].float(), gate)
                losses[s].append(squared_ratio_error(yq, target[s]))
        return {s: sum(losses[s]) / len(losses[s]) for s in streams}

    L_identity = evaluate(None)
    R = {}
    L_by_t = {}
    for t in grid:
        L = evaluate(t)
        L_by_t[t] = L
        R[t] = {s: L[s] / (L_identity[s] + EPS) for s in streams}
    J = {t: 0.5 * R[t][streams[0]] + 0.5 * R[t][streams[1]] for t in grid}
    t_star = min(grid, key=lambda t: J[t])

    for key, W in weight_tensors.items():
        set_weight(key[0], key[1], W)  # restore true original FP weights
        # Also restore the quantizer's pristine (virgin-range) state: the
        # search left each weight quantizer holding the LAST candidate's
        # calibration, which would otherwise be unioned into the real
        # calibration that follows (the observer only ever widens).
        quantizers[key].load_state_dict(copy.deepcopy(pristine[key]), strict=True)

    diagnostics = {"L_identity": L_identity, "R": R, "J": J, "t_star": t_star}
    return t_star, _log_interp(D_a, D_b, t_star), diagnostics


# ============================================================================
# Self-Attention D_SA
# ============================================================================

def _self_attn_anchor(block, stream: str, cap: dict, device) -> torch.Tensor:
    sa = block.self_attn
    s_w = torch.maximum(
        torch.maximum(
            _weight_salience(sa.to_q[stream].module.weight),
            _weight_salience(sa.to_k[stream].module.weight),
        ),
        _weight_salience(sa.to_v[stream].module.weight),
    )
    s_x = None
    for t_emb, z0 in zip(cap["t_emb"], cap["z0"][stream]):
        x, _ = _self_attn_x_and_gate(block, stream, t_emb.to(device), z0.to(device))
        x_flat = x.reshape(-1, x.shape[-1]).abs().max(dim=0).values
        s_x = x_flat if s_x is None else torch.maximum(s_x, x_flat)
    return torch.sqrt((s_w + EPS) / (s_x + EPS))


def _self_attn_x_and_gate(block, stream: str, t_emb: torch.Tensor, z0: torch.Tensor):
    shift_msa, scale_msa, gate_msa, _, _, _ = block.adaLN_modulation(t_emb).chunk(6, dim=1)
    h = block.norm1[stream](z0).float()
    x = h * (1 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
    return x, gate_msa.float()


def calibrate_self_attn_adaln(block, cap: dict, device, dtype, grid: list[float] = GRID_21):
    """Runs the D_SA grid search for one ss_generator block and ACTIVATES the
    chosen D on its self_attn module (see QuantMOTMultiHeadSelfAttention.
    enable_adaln_sa) -- marked learnable, ready for later gradient refinement
    during reconstruction. Returns (t_star, D_star, diagnostics)."""
    sa = block.self_attn
    anchors = {s: _self_attn_anchor(block, s, cap, device) for s in STREAMS}

    PROJS = (("Q", sa.to_q), ("K", sa.to_k), ("V", sa.to_v))
    weight_tensors = {(s, p): proj_dict[s].module.weight.data.clone() for s in STREAMS for p, proj_dict in PROJS}
    quantizers = {(s, p): _search_weight_quantizer(proj_dict[s].module.weight_fake_quant) for s in STREAMS for p, proj_dict in PROJS}

    def set_weight(stream, proj, tensor):
        proj_dict = dict(PROJS)[proj]
        proj_dict[stream].module.weight.data = tensor

    entries = []
    for t_emb, z0_s, z0_p in zip(cap["t_emb"], cap["z0"][SHAPE_KEY], cap["z0"][POSE_KEY]):
        t_emb_d = t_emb.to(device)
        x_s, gate = _self_attn_x_and_gate(block, SHAPE_KEY, t_emb_d, z0_s.to(device))
        x_p, _ = _self_attn_x_and_gate(block, POSE_KEY, t_emb_d, z0_p.to(device))
        entries.append({"x": {SHAPE_KEY: x_s.to(dtype), POSE_KEY: x_p.to(dtype)}, "gate": gate})

    def forward_fn(x_dict):
        return sa({s: v.to(dtype) for s, v in x_dict.items()})

    t_star, D_star, diag = _grid_search_shared_d(
        module=sa,
        weight_tensors=weight_tensors,
        quantizers=quantizers,
        set_weight=set_weight,
        anchors=anchors,
        entries=entries,
        forward_fn=forward_fn,
        grid=grid,
    )
    sa.enable_adaln_sa(D_star, learnable=True)
    return t_star, D_star, diag


# ============================================================================
# MLP D_MLP
# ============================================================================

def _mlp_anchor(block, stream: str, cap: dict, device) -> torch.Tensor:
    shared_cfc = block.mlp_shared_cfc
    s_w = _weight_salience(shared_cfc.c_fc[stream].module.weight)
    s_x = None
    for t_emb, z2 in zip(cap["t_emb"], cap["z2"][stream]):
        x, _ = _mlp_x_and_gate(block, stream, t_emb.to(device), z2.to(device))
        x_flat = x.reshape(-1, x.shape[-1]).abs().max(dim=0).values
        s_x = x_flat if s_x is None else torch.maximum(s_x, x_flat)
    return torch.sqrt((s_w + EPS) / (s_x + EPS))


def _mlp_x_and_gate(block, stream: str, t_emb: torch.Tensor, z2: torch.Tensor):
    _, _, _, shift_mlp, scale_mlp, gate_mlp = block.adaLN_modulation(t_emb).chunk(6, dim=1)
    h = block.norm3[stream](z2).float()
    x = h * (1 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
    return x, gate_mlp.float()


def calibrate_mlp_adaln(block, cap: dict, device, dtype, grid: list[float] = GRID_21):
    """Runs the D_MLP grid search for one ss_generator block's shared c_fc
    unit (PRE-GELU boundary) and ACTIVATES the chosen D (see
    QuantMLPSharedCFC.enable_adaln_mlp) -- marked learnable. Returns
    (t_star, D_star, diagnostics)."""
    shared_cfc = block.mlp_shared_cfc
    anchors = {s: _mlp_anchor(block, s, cap, device) for s in STREAMS}

    weight_tensors = {(s, "cfc"): shared_cfc.c_fc[s].module.weight.data.clone() for s in STREAMS}
    quantizers = {(s, "cfc"): _search_weight_quantizer(shared_cfc.c_fc[s].module.weight_fake_quant) for s in STREAMS}

    def set_weight(stream, proj, tensor):
        shared_cfc.c_fc[stream].module.weight.data = tensor

    entries = []
    for t_emb, z2_s, z2_p in zip(cap["t_emb"], cap["z2"][SHAPE_KEY], cap["z2"][POSE_KEY]):
        t_emb_d = t_emb.to(device)
        x_s, _ = _mlp_x_and_gate(block, SHAPE_KEY, t_emb_d, z2_s.to(device))
        x_p, _ = _mlp_x_and_gate(block, POSE_KEY, t_emb_d, z2_p.to(device))
        # No gate here: gate_mlp multiplies the COMPLETE MLP branch output
        # (post c_proj), outside the PRE-GELU c_fc boundary this search is
        # evaluated at -- see _grid_search_shared_d's
        # gate=None handling.
        entries.append({"x": {SHAPE_KEY: x_s.to(dtype), POSE_KEY: x_p.to(dtype)}})

    def forward_fn(x_dict):
        return shared_cfc({s: v.to(dtype) for s, v in x_dict.items()})

    t_star, D_star, diag = _grid_search_shared_d(
        module=shared_cfc,
        weight_tensors=weight_tensors,
        quantizers=quantizers,
        set_weight=set_weight,
        anchors=anchors,
        entries=entries,
        forward_fn=forward_fn,
        grid=grid,
    )
    shared_cfc.enable_adaln_mlp(D_star, learnable=True)
    return t_star, D_star, diag


# ============================================================================
# Cross-Attention D_CA (independent per (block, stream); scale-only, no
# zero-point, lambda grid on D_repq -- RepQ-ViT-style post-LN channel range)
# ============================================================================

def calibrate_cross_attn_ln(block, stream: str, cap: dict, device, dtype, grid: list[float] = GRID_21):
    """D_repq[j] = s_bar/sj[j], sj[j] = (max-min of norm2's output channel j
    over calibration data)/15 -- the RepQ-ViT derivation. D_CA(lambda) = D_repq^lambda, selected independently per
    (block, stream) by Identity-normalized relative-L2 error directly on
    cross_attn's own to_q(x_ln) output (the local boundary this
    reparameterization touches -- same "evaluate at the direct projection
    boundary" precedent as the MLP PRE-GELU search), with candidate-isolated
    weight quantization on to_q. Activates the chosen D (see
    QuantMultiHeadAttention.enable_ln_ca) -- marked learnable. Returns
    (t_star, D_star, diagnostics)."""
    ca = block.cross_attn[stream]
    mn, mx = cap["norm2_min"][stream], cap["norm2_max"][stream]
    rng = (mx - mn).clamp_min(EPS)
    sj = rng / 15.0
    s_bar = sj.mean()
    D_repq = (s_bar / sj).to(device)

    qlin = ca.to_q.module
    W_raw = qlin.weight.data.clone()
    quantizer = _search_weight_quantizer(qlin.weight_fake_quant)
    pristine = _make_primed_state(quantizer, W_raw)

    x_entries = [z.to(device=device, dtype=dtype) for z in cap["x_ln"][stream]]

    def D_of(t: float | None) -> torch.Tensor:
        if t is None:
            return torch.ones_like(D_repq)
        return torch.exp(t * torch.log(D_repq))

    # FP target: Identity, every quantizer in `ca` (weight + activation)
    # disabled -- pure FP32, matching the self-attn/mlp search protocol.
    disable_all([ca])
    fp_targets = []
    for x in x_entries:
        with torch.no_grad():
            fp_targets.append(ca.to_q(x).float())

    # Candidates: activation quantization ACTIVE (true W4A4 comparison); every
    # weight quantizer in `ca` stays untouched (still disabled, from
    # disable_all above) except to_q's own, substituted directly below --
    # NOT a blanket enable_quantization(ca), since to_k/to_v/to_out's weight
    # quantizers have not been range-calibrated yet at this point in
    # calibrate_quant_model (see the matching note in _grid_search_shared_d).
    enable_quantization([ca], quantizer_type="act_fake_quant")
    quantizer.disable_observer()
    quantizer.disable_fake_quant()

    def evaluate(t: float | None) -> float:
        D = D_of(t)
        w_eff = W_raw / D.unsqueeze(0).to(dtype=W_raw.dtype)
        Wq = quantize_weight_static_isolated(quantizer, w_eff, pristine).to(dtype=W_raw.dtype)
        qlin.weight.data = Wq
        losses = []
        for x, target in zip(x_entries, fp_targets):
            x_scaled = (x.float() * D).to(dtype=dtype)
            with torch.no_grad():
                yq = ca.to_q(x_scaled).float()
            losses.append(squared_ratio_error(yq, target))
        return sum(losses) / len(losses)

    L_identity = evaluate(None)
    R = {}
    for t in grid:
        R[t] = evaluate(t) / (L_identity + EPS)
    t_star = min(grid, key=lambda t: R[t])
    qlin.weight.data = W_raw
    # Restore the pristine (virgin-range) quantizer state too -- the search
    # left it holding the LAST candidate's (t=1.0, full D_repq) calibration,
    # which the observer would otherwise union into the real calibration
    # that follows (which would leave the scale far too coarse).
    quantizer.load_state_dict(copy.deepcopy(pristine), strict=True)

    D_star = D_of(t_star)
    ca.enable_ln_ca(D_star, learnable=True)
    diag = {"D_repq": D_repq, "L_identity": L_identity, "R": R, "t_star": t_star}
    return t_star, D_star, diag


def _reset_observer(quantizer) -> None:
    """MSEObserver/MinMaxObserver only ever WIDEN their stored range across
    calls (min-of-mins / max-of-maxes), so a (re)calibration that intends to
    REPLACE the range must clear the previous state first -- otherwise it
    silently unions with whatever was observed before (raw W, a leftover
    grid-search candidate, ...). Same reset _make_primed_state relies on."""
    obs = quantizer.observer
    obs.min_val.fill_(float("inf"))
    obs.max_val.fill_(float("-inf"))
    if hasattr(obs, "count"):
        obs.count = 0


def _recalibrate_weight_range(quantizer, W_eff: torch.Tensor) -> None:
    """Weight-RANGE calibration of one quantizer on exactly the tensor its live
    forward quantizes (W/D under an active D reparameterization, the raw W
    otherwise): reset the observer (it only ever widens, see _reset_observer),
    observe W_eff, derive scale/zero_point."""
    with torch.no_grad():
        _reset_observer(quantizer)
        quantizer.enable_observer()
        quantizer.disable_fake_quant()
        quantizer(W_eff.detach())
        quantizer.disable_observer()
        quantizer.enable_fake_quant()


def calibrate_adaln_and_ln(
    inference,
    *,
    do_adaln: bool,
    do_ln: bool,
    subsampler: CallSubsampler,
    blocks: list[int] | None = None,
    grid: list[float] = GRID_21,
) -> dict:
    """Install capture hooks, THEN return a context the caller uses to run
    its own calibration-sample forward-pass loop (so this shares that loop
    with QK-balance's own capture, rather than re-running the model), calling
    `.end_sample()` after every sample, THEN call `.finish()` to remove the
    hooks and run the requested searches.

    Both do_adaln and do_ln can be independently False (config-gated) --
    unlike QK-balance (which only ever touches self_attn), ln's capture (CA
    norm2 range + x_ln samples) is independent of adaln's (self-attn/mlp
    residual-stream captures), so either can run alone without the other.
    """
    if not (do_adaln or do_ln):
        return {
            "handles": [],
            "captures": {},
            "end_sample": lambda: None,
            "finish": lambda: {"self_attn": {}, "mlp": {}, "cross_attn": {}},
        }

    pipeline = getattr(inference, "_pipeline", inference)
    ss_backbone = pipeline.models["ss_generator"].reverse_fn.backbone
    if blocks is None:
        blocks = list(range(len(ss_backbone.blocks)))
    device = next(ss_backbone.parameters()).device
    dtype = next(ss_backbone.parameters()).dtype

    captures, handles = install_adaln_ln_capture_hooks(ss_backbone, blocks, subsampler)

    def finish() -> dict:
        remove_capture_hooks(handles)
        results = {"self_attn": {}, "mlp": {}, "cross_attn": {}}
        for b in blocks:
            block = ss_backbone.blocks[b]
            cap = captures[b]
            if do_adaln:
                results["self_attn"][b] = calibrate_self_attn_adaln(block, cap, device, dtype, grid=grid)
                results["mlp"][b] = calibrate_mlp_adaln(block, cap, device, dtype, grid=grid)
            if do_ln:
                results["cross_attn"][b] = {
                    s: calibrate_cross_attn_ln(block, s, cap, device, dtype, grid=grid) for s in STREAMS
                }
        return results

    return {
        "handles": handles,
        "captures": captures,
        "end_sample": lambda: end_adaln_ln_sample(captures, subsampler),
        "finish": finish,
    }


# ============================================================================
# QK-balance: self-attn's P99 reciprocal Q/K RMSNorm reparameterization,
# gated by the qconfig flag ptq4sam3d.csr.rms (default False: no balance).
# Folds into self_attn's q_rms_norm/k_rms_norm gamma. Applied to self_attn
# only: cross_attn's Q/K reciprocal balance is not a reliable gain, so it is
# not implemented there.
# ============================================================================

_SS_GENERATOR_PREFIX = "models.ss_generator."


def iter_ss_generator_reparam_modules(inference_or_pipeline):
    """Yield (path, module) for every ss_generator self_attn/cross_attn/mlp
    module eligible for QK reciprocal balance, scoped to exactly the 24 MOT
    blocks via the same paths used to build them (so this is robust to any
    nesting quirks in the underlying model, e.g. mlp's
    "6drotation_normalized.mlp" chain)."""
    pipeline = getattr(inference_or_pipeline, "_pipeline", inference_or_pipeline)
    models = getattr(pipeline, "models", None)
    if models is None or "ss_generator" not in models:
        return
    root = models["ss_generator"]
    for path, cls in default_sam3d_block_specs():
        if cls not in (QuantMOTMultiHeadSelfAttention, QuantMultiHeadAttention, QuantMLP):
            continue
        if not path.startswith(_SS_GENERATOR_PREFIX + "reverse_fn.backbone.blocks."):
            continue
        rel = path[len(_SS_GENERATOR_PREFIX):]
        module = root
        for part in rel.split("."):
            module = getattr(module, part, None)
            if module is None:
                break
        if module is not None:
            yield path, module


def _p99_reciprocal_d(cap: dict) -> torch.Tensor:
    """cap['q']/cap['k']: lists of (..., num_heads, head_dim) fp16 CPU tensors
    (whatever leading batch/token dims the captured call had), already
    abs-valued at capture time. Flattens every leading dim into one axis and
    flat-pools across all captured calls, returning
    d = sqrt(P99(|K|) / P99(|Q|)), shape (num_heads, head_dim)."""
    q_all = torch.cat([t.reshape(-1, t.shape[-2], t.shape[-1]) for t in cap["q"]], dim=0).float()
    k_all = torch.cat([t.reshape(-1, t.shape[-2], t.shape[-1]) for t in cap["k"]], dim=0).float()
    q_p99 = torch.quantile(q_all, 0.99, dim=0)
    k_p99 = torch.quantile(k_all, 0.99, dim=0)
    return torch.sqrt(k_p99 / q_p99.clamp_min(1e-8))


_QK_CAPTURE_TOKEN_CAP = 1024
_QK_BALANCE_LATENTS = ("shape",)


def install_qk_capture_hooks(inference_or_pipeline, subsampler: CallSubsampler):
    """Stage 2 calibration, part 1: install forward hooks capturing
    post-Stage-1, pre-quantization |Q|/|K| (post-RMSNorm) for every
    ss_generator self_attn module, restricted to _QK_BALANCE_LATENTS (see
    its docstring -- cross_attn is intentionally excluded too, see
    module-level docstring above). Call this BEFORE the activation
    calibration pass (so hooks see the true FP distribution the pass
    produces), call `end_qk_sample` after every sample, then call
    finalize_qk_balance with the returned state afterwards -- one
    calibration pass serves both purposes, no re-run needed. Returns a state
    dict for finalize_qk_balance."""
    captures: dict[str, dict[str, list]] = {}
    handles = []
    call_counters: dict[str, int] = {}  # per-sample call index per (path, q|k)

    def _record(path, which, tensor):
        counter_key = f"{path}::{which}"
        call_idx = call_counters.get(counter_key, 0)
        call_counters[counter_key] = call_idx + 1
        if not subsampler.wants(call_idx):
            return
        flat = tensor.detach().reshape(-1, tensor.shape[-2], tensor.shape[-1])
        if flat.shape[0] > _QK_CAPTURE_TOKEN_CAP:
            gen = torch.Generator(device="cpu").manual_seed(_stable_seed((path, which, call_idx)))
            idx = torch.randperm(flat.shape[0], generator=gen, device="cpu")[:_QK_CAPTURE_TOKEN_CAP]
            flat = flat[idx.to(flat.device)]
        store = captures.setdefault(
            path, {"q": [], "k": [], "q_calls": [], "k_calls": [], "q_start": 0, "k_start": 0}
        )
        store[which].append(flat.abs().to(torch.float16).cpu())
        store[f"{which}_calls"].append(call_idx)

    for path, module in iter_ss_generator_reparam_modules(inference_or_pipeline):
        if not isinstance(module, QuantMOTMultiHeadSelfAttention):
            continue
        if not module.qk_rms_norm:
            continue
        for latent_name in module.q_rms_norm.keys():
            if latent_name not in _QK_BALANCE_LATENTS:
                continue
            sub_path = f"{path}::{latent_name}"
            handles.append(module.q_rms_norm[latent_name].register_forward_hook(
                lambda m, i, o, p=sub_path: _record(p, "q", o)))
            handles.append(module.k_rms_norm[latent_name].register_forward_hook(
                lambda m, i, o, p=sub_path: _record(p, "k", o)))

    return {"captures": captures, "handles": handles, "call_counters": call_counters, "subsampler": subsampler}


def end_qk_sample(state) -> None:
    """After one calibration sample: keep only the subsampler's call indices
    of that sample's Q/K captures and reset the per-sample counters."""
    subsampler: CallSubsampler = state["subsampler"]
    for path, store in state["captures"].items():
        for which in ("q", "k"):
            n_calls = state["call_counters"].get(f"{path}::{which}", 0)
            keep = subsampler.end_sample(n_calls)
            _prune_sample_entries([store[which]], store[f"{which}_calls"], store[f"{which}_start"], keep)
            store[f"{which}_start"] = len(store[which])
    state["call_counters"].clear()


def finalize_qk_balance(inference_or_pipeline, state, learnable: bool = True) -> None:
    """Stage 2 calibration, part 2: remove the capture hooks, compute the
    per-(block, head, channel) P99-based reciprocal scale d, and activate it
    on each self_attn module (see enable_qk_balance) as a live, learnable
    nn.Parameter (default) ready for later gradient refinement during
    reconstruction -- NOT permanently folded into q_rms_norm/k_rms_norm's
    gamma. Call once, after the activation-calibration pass, before weight
    calibration (so the weight observer sees the final, balanced weight --
    though gamma itself is never weight-quantized, so this ordering only
    matters for readability/consistency, not correctness)."""
    for h in state["handles"]:
        h.remove()
    captures = state["captures"]

    for path, module in iter_ss_generator_reparam_modules(inference_or_pipeline):
        if not isinstance(module, QuantMOTMultiHeadSelfAttention):
            continue
        if not module.qk_rms_norm:
            continue
        d = None
        for latent_name in module.q_rms_norm.keys():
            if latent_name not in _QK_BALANCE_LATENTS:
                continue
            sub_path = f"{path}::{latent_name}"
            cap = captures.pop(sub_path, None)
            if cap is None or not cap["q"]:
                continue
            d = _p99_reciprocal_d(cap)
        if d is not None:
            module.enable_qk_balance(d, learnable=learnable)


# ============================================================================
# Generic (non-reparameterization) weight-range calibration -- applies to
# every weight-quantized module in the project, not just the three
# reparameterized branches above.
# ============================================================================

def calibration_targets(inference):
    return [inference._pipeline.models]


def _iter_models(targets):
    for target in targets:
        models = target.items() if isinstance(target, (dict, nn.ModuleDict)) else [(None, target)]
        for name, model in models:
            if isinstance(model, nn.Module):
                yield name, model


def iter_weight_quantized_modules(targets):
    for _, model in _iter_models(targets):
        for _, child in model.named_modules():
            if hasattr(child, "weight_fake_quant"):
                yield child


def effective_weight_map(targets) -> dict[int, torch.Tensor]:
    """{id(QLinear): W/D} for every weight under an active D_SA/D_MLP/D_CA
    reparameterization (each D-holding class's reparam_effective_weights());
    weights absent from the map are quantized as their raw W."""
    effective: dict[int, torch.Tensor] = {}
    for _, model in _iter_models(targets):
        for sub in model.modules():
            fn = getattr(sub, "reparam_effective_weights", None)
            if fn is not None:
                effective.update(fn())
    return effective


_GRAM_CHUNK = 8192


def _needs_input_gram(module) -> bool:
    return bool(getattr(module.weight_fake_quant.observer, "needs_input_gram", False))


def _iter_unit_entries(io_cache_path: Path, unit_name: str, sample_indices: set[int] | None):
    """Streams a reconstruction unit's FP IO-cache entries one file at a time
    (only the requested source samples), so host memory holds one entry."""
    from ptq4sam3d.solver.recon import ReconEntry, _module_cache_dir

    module_dir = _module_cache_dir(Path(io_cache_path), unit_name)
    for path in sorted(module_dir.glob("*.pt")):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if sample_indices is not None and int(payload["sample_index"]) not in sample_indices:
            continue
        entry = payload.get("entry")
        if isinstance(entry, ReconEntry):
            yield entry


def accumulate_unit_input_grams(unit: nn.Module, entries, layers: dict[int, nn.Module]) -> dict[int, tuple[torch.Tensor, int]]:
    """H = X_A^T X_A (fp64; fp32 GEMM per 8192-token chunk) for every
    QuantizedLayer of `unit` whose QLinear is in `layers` (id -> QLinear),
    from the unit's FP forward over `entries` (every quantizer of the unit
    disabled, any D reparameterization live -- FP-exact). X is captured at the
    layer's activation quantizer, i.e. exactly the tensor the deployed layer
    quantizes (x*D under a live D), and X_A is a fake-quant-enabled copy of
    that same quantizer applied to it. Returns {id(QLinear): (H, n_tokens)}."""
    from ptq4sam3d.quantization.quantized_module import QuantizedLayer
    from ptq4sam3d.solver.recon import _call_module, _module_device, _to_device

    grams: dict[int, list] = {}
    handles = []
    for sub in unit.modules():
        if isinstance(sub, QuantizedLayer) and id(sub.module) in layers:
            act_q = copy.deepcopy(sub.layer_pre_act_fake_quantize)  # copied BEFORE the hook is attached
            act_q.disable_observer()
            act_q.enable_fake_quant()
            key = id(sub.module)
            c_in = sub.module.weight.shape[1]
            grams[key] = [None, 0]

            def hook(_mod, args, _key=key, _act_q=act_q, _c_in=c_in):
                x = args[0].detach().reshape(-1, _c_in)
                with torch.no_grad():
                    xa = _act_q(x)
                    H = grams[_key][0]
                    if H is None:
                        H = grams[_key][0] = torch.zeros(_c_in, _c_in, dtype=torch.float64, device=x.device)
                    for i in range(0, xa.shape[0], _GRAM_CHUNK):
                        chunk = xa[i : i + _GRAM_CHUNK].float()
                        H += (chunk.T @ chunk).double()
                grams[_key][1] += xa.shape[0]

            handles.append(sub.layer_pre_act_fake_quantize.register_forward_pre_hook(hook))
    if not handles:
        return {}
    device = _module_device(unit)
    disable_all([unit])
    try:
        with torch.no_grad():
            for entry in entries:
                _call_module(unit, _to_device(entry, device))
    finally:
        for h in handles:
            h.remove()
    return {k: (v[0], v[1]) for k, v in grams.items() if v[0] is not None}


def calibrate_weight_scales(
    targets,
    *,
    inference=None,
    io_cache_path: Path | None = None,
    sample_indices: list[int] | None = None,
    log: Callable[[str], None] = print,
) -> dict:
    """The ONE weight-range calibration of the pipeline: every weight quantizer
    of every model is calibrated exactly once, on the tensor its live forward
    quantizes -- W/D for a weight under an active D reparameterization (so this
    must run after the D's are decided), the raw W otherwise.

    Data-driven observers (needs_input_gram, e.g. GSSObserver) get their
    layer's input Gram H from the FP IO cache under `io_cache_path` (all
    cached source samples, or `sample_indices`), built per reconstruction unit
    (accumulate_unit_input_grams) and released right after that unit's layers
    are calibrated. A data-driven layer that receives no input raises.
    Returns counts and per-layer diagnostics."""
    effective = effective_weight_map(targets)
    modules = [m for m in iter_weight_quantized_modules(targets) if getattr(m, "weight", None) is not None]
    data_layers = {id(m): m for m in modules if _needs_input_gram(m)}
    counts = {"raw": 0, "reparam": 0, "data_driven": 0}
    diagnostics: dict[str, dict] = {}

    def calibrate(module) -> None:
        w_eff = effective.get(id(module))
        counts["reparam" if w_eff is not None else "raw"] += 1
        _recalibrate_weight_range(module.weight_fake_quant, module.weight.detach() if w_eff is None else w_eff)

    done: set[int] = set()
    if data_layers:
        if inference is None or io_cache_path is None:
            raise ValueError("a data-driven weight observer needs the inference and the FP IO cache (io_cache_path)")
        from ptq4sam3d.solver.recon import iter_reconstruction_modules

        wanted = set(sample_indices) if sample_indices is not None else None
        st = time.time()
        for unit_name, unit in iter_reconstruction_modules(inference):
            layers = {id(sub): sub for sub in unit.modules() if id(sub) in data_layers}
            if not layers:
                continue
            grams = accumulate_unit_input_grams(unit, _iter_unit_entries(io_cache_path, unit_name, wanted), layers)
            names = {id(sub): name for name, sub in unit.named_modules()}
            for key, module in layers.items():
                if key not in grams or grams[key][1] == 0:
                    continue
                H, n_tokens = grams[key]
                obs = module.weight_fake_quant.observer
                obs.set_input_gram(H)
                try:
                    calibrate(module)
                finally:
                    obs.clear_input_gram()
                done.add(key)
                counts["data_driven"] += 1
                search = getattr(obs, "last_search", None) or {}
                rho = search.get("rho")
                diagnostics[f"{unit_name}.{names[key]}".rstrip(".")] = {
                    "tokens": int(n_tokens),
                    "evaluations": search.get("evaluations"),
                    **({} if rho is None else {
                        "rho_mean": float(rho.mean()), "rho_median": float(rho.median()),
                        "rho_at_min": float((rho <= obs.rho_min + 1e-12).double().mean()),
                        "rho_at_max": float((rho >= obs.rho_max - 1e-12).double().mean()),
                    }),
                }
            del grams
            log(f"[CALIB] data-driven weight scales: {unit_name} ({len(layers)} layer(s), {time.time() - st:.0f}s)")
        missing = [k for k in data_layers if k not in done]
        if missing:
            raise RuntimeError(f"{len(missing)} data-driven weight quantizer(s) received no input from the IO cache")
    for module in modules:
        if id(module) not in data_layers:
            calibrate(module)
    counts["diagnostics"] = diagnostics
    return counts


# ============================================================================
# GPR: activation clip ratio rho
# ============================================================================

def golden_section_search(f, lo: float = RHO_LO, hi: float = RHO_HI, tol: float = RHO_TOL, max_iters: int = RHO_MAX_ITERS):
    """GSSObserver's loop on a scalar: both interval ends are evaluated, the
    best evaluated point is kept (ties -> the larger argument), never the
    interval midpoint. Returns (argmin, min)."""
    r = (5.0 ** 0.5 - 1.0) / 2.0
    best = [hi, float("inf")]

    def ev(a):
        loss = f(a)
        if loss < best[1] or (loss == best[1] and a > best[0]):
            best[0], best[1] = a, loss
        return loss

    ev(lo)
    ev(hi)
    a, b = lo, hi
    c, d = b - r * (b - a), a + r * (b - a)
    lc, ld = ev(c), ev(d)
    it = 0
    while not ((b - a) < tol or it >= max_iters):
        left = lc <= ld
        a, b = (a, d) if left else (c, b)
        it += 1
        if (b - a) < tol or it >= max_iters:
            break
        p = b - r * (b - a) if left else a + r * (b - a)
        lp = ev(p)
        c, d, lc, ld = (p, c, lp, lc) if left else (d, p, ld, lp)
    return best[0], best[1]


def clip_quantizers(module: nn.Module) -> list:
    """(path, quantizer, consuming QLinear or None) of every trainable-rho
    activation quantizer inside `module` (rho_fixed ones excluded)."""
    from .fake_quant import DynamicClipPerTokenFakeQuantize
    from .quantized_module import QuantizedLayer

    consumers = {id(sub.layer_pre_act_fake_quantize): sub.module for sub in module.modules() if isinstance(sub, QuantizedLayer)}
    return [
        (name, q, consumers.get(id(q)))
        for name, q in module.named_modules()
        if isinstance(q, DynamicClipPerTokenFakeQuantize) and not q.rho_fixed
    ]


def calibrate_clip_rho(inference, io_cache_path: Path, *, log: Callable[[str], None] = print) -> dict:
    """GPR: one clip ratio per trainable-rho activation quantizer, searched
    independently (every other quantizer as calibrated so far, rho = 1) by
    golden section on [RHO_LO, RHO_HI] of the quantizer's local W4A4 output
    error over the FP IO cache: for a Linear's
    input quantizer mean((F.linear(Q_rho(x), W4) - F.linear(x, W/D))^2), W4
    being the calibrated nearest-rounded weight; for a post-Q/K quantizer
    mean((Q_rho(x) - x)^2). x is the exact tensor the quantizer sees (x*D under
    a live D, the RMS-normed Q / K). Sets each quantizer's rho and returns
    {quantizer path: {"rho", "loss", "loss_rho1"}}."""
    from ptq4sam3d.solver.recon import _call_module, _module_device, _to_device, iter_reconstruction_modules, load_cached_entries

    from .utils_quant import fake_quantize_per_channel_affine

    effective = effective_weight_map(calibration_targets(inference))
    results: dict[str, dict] = {}
    st = time.time()
    for unit_name, unit in iter_reconstruction_modules(inference):
        quants = clip_quantizers(unit)
        if not quants:
            continue
        entries = load_cached_entries(Path(io_cache_path), unit_name)
        device = _module_device(unit)
        disable_all([unit])
        # one FP pass over the unit's entries captures every quantizer's input (host memory)
        captured: dict[str, list[torch.Tensor]] = {rel: [] for rel, _, _ in quants}
        handles = [q.register_forward_pre_hook(lambda _m, args, _xs=captured[rel]: _xs.append(args[0].detach().cpu())) for rel, q, _ in quants]
        with torch.no_grad():
            for entry in entries:
                _call_module(unit, _to_device(entry, device))
        for handle in handles:
            handle.remove()
        del entries
        for rel, quantizer, qlin in quants:
            xs = captured.pop(rel)
            if not xs:
                continue
            probe = copy.deepcopy(quantizer)
            probe.disable_observer()
            probe.enable_fake_quant()
            w4 = w_eff = bias = None
            weight = getattr(qlin, "weight", None) if qlin is not None else None
            if weight is not None and weight.ndim == 2 and xs[0].shape[-1] == weight.shape[1]:
                w_eff = effective.get(id(qlin), weight.detach())
                wq = qlin.weight_fake_quant
                w4 = fake_quantize_per_channel_affine(w_eff, wq.scale, wq.zero_point, 0, wq.quant_min, wq.quant_max).detach()
                bias = qlin.bias.detach() if qlin.bias is not None else None
            numel = sum(x.numel() if w4 is None else x.shape[:-1].numel() * w4.shape[0] for x in xs)

            def loss(rho: float) -> float:
                probe.rho.data.fill_(rho)
                total = 0.0
                with torch.no_grad():
                    for x in xs:
                        x = x.to(device)
                        if w4 is None:
                            total += float((probe(x).float() - x.float()).double().pow(2).sum())
                        else:
                            b = bias.to(x.dtype) if bias is not None else None
                            ref = F.linear(x, w_eff.to(x.dtype), b)
                            out = F.linear(probe(x), w4.to(x.dtype), b)
                            total += float((out.float() - ref.float()).double().pow(2).sum())
                return total / numel

            rho, best = golden_section_search(loss)
            quantizer.rho.data.fill_(rho)
            results[f"{unit_name}.{rel}"] = {"rho": rho, "loss": best, "loss_rho1": loss(1.0), "kind": "linear" if w4 is not None else "self"}
            del xs
        log(f"[CALIB] clip rho: {unit_name} ({len(quants)} quantizer(s), {time.time() - st:.0f}s)")
    return results


def collect_quant_params(targets) -> dict[str, dict[str, dict[str, torch.Tensor]]]:
    """{model: {module path: {...}}}: every weight quantizer's scale / zero_point
    and every clip quantizer's rho -- saved with the calibrated state so later
    stages never re-calibrate."""
    from .fake_quant import DynamicClipPerTokenFakeQuantize

    saved: dict[str, dict[str, dict[str, torch.Tensor]]] = {}
    for model_name, model in _iter_models(targets):
        entries = {}
        for name, child in model.named_modules():
            quantizer = getattr(child, "weight_fake_quant", None)
            if quantizer is not None and getattr(child, "weight", None) is not None:
                entries[name] = {
                    "scale": quantizer.scale.detach().cpu().clone(),
                    "zero_point": quantizer.zero_point.detach().cpu().clone(),
                }
            elif isinstance(child, DynamicClipPerTokenFakeQuantize):
                entries[name] = {"rho": child.rho.detach().cpu().clone()}
        saved[str(model_name)] = entries
    return saved


def apply_quant_params(targets, saved: dict) -> int:
    """Inverse of collect_quant_params: resize and copy every saved
    scale/zero_point into its weight quantizer and every rho into its clip
    quantizer. Raises if a quantizer of the current model has no saved entry (a
    calibrated state from a different quantization layout)."""
    from .fake_quant import DynamicClipPerTokenFakeQuantize

    applied = 0
    missing = []
    for model_name, model in _iter_models(targets):
        entries = saved.get(str(model_name), {})
        for name, child in model.named_modules():
            quantizer = getattr(child, "weight_fake_quant", None)
            is_weight = quantizer is not None and getattr(child, "weight", None) is not None
            if not is_weight and not isinstance(child, DynamicClipPerTokenFakeQuantize):
                continue
            entry = entries.get(name)
            if entry is None:
                missing.append(f"{model_name}.{name}")
                continue
            with torch.no_grad():
                if is_weight:
                    for attr in ("scale", "zero_point"):
                        buf = getattr(quantizer, attr)
                        value = entry[attr].to(device=buf.device, dtype=buf.dtype)
                        if buf.shape != value.shape:
                            buf.resize_(value.shape)
                        buf.copy_(value)
                else:
                    child.rho.data.copy_(entry["rho"].to(child.rho.device))
            applied += 1
    if missing:
        raise RuntimeError(f"{len(missing)} quantizer(s) have no saved parameters, e.g. {missing[:3]}")
    return applied


# ============================================================================
# Top-level orchestrator.
# ============================================================================

def calibrate_quant_model(
    inference,
    benchmark_root: Path,
    samples: list[dict],
    use_pointmap: bool,
    act_sample_count: int = 4,
    qconfig=None,
    *,
    run_sample_fn: Callable,
    calib_steps: int | None = 16,
    io_cache_path: Path | None = None,
):
    """`run_sample_fn(inference, benchmark_root, sample, use_pointmap)` runs
    one calibration sample through the full inference pipeline (dataset/
    image-loading concerns live at the solver layer, e.g.
    ptq4sam3d.solver.run_ptq4sam3d.run_one_sample -- this module stays
    solver-agnostic and only needs a callable). Every sample runs its full
    diffusion trajectory; the capture hooks keep `calib_steps` of its forward
    calls per block, spread evenly (None = all calls)."""
    if len(samples) < act_sample_count:
        raise ValueError(f"Calibration needs at least {act_sample_count} samples, got {len(samples)}")

    targets = calibration_targets(inference)
    act_samples = samples[:act_sample_count]
    do_qk_balance = qconfig is not None and qk_balance_enabled(qconfig)
    do_adaln = qconfig is not None and adaln_reparam_enabled(qconfig)
    do_ln = qconfig is not None and ln_reparam_enabled(qconfig)
    subsampler = CallSubsampler(calib_steps)

    with torch.no_grad():
        st = time.time()
        # No activation-observer pass here: every activation quantizer under
        # the project's standard configs is DynamicPerTokenFakeQuantize
        # (fake_quant.py), fully dynamic --
        # scale/zero_point are recomputed from the actual input on every
        # forward call, with no persistent calibrated state at all. Enabling
        # their observer here was a pure no-op (verified: it computes
        # min/max then throws the result away without touching self.observer
        # or any buffer, since fake_quant stays disabled) left over from an
        # earlier static (LSQ/Fixed) activation-quantizer config. disable_all
        # alone (below) already puts every quantizer -- weight and
        # activation -- into a harmless passthrough, which is exactly the
        # clean-FP state the qk-balance capture pass (and the adaln/ln
        # calibration searches) need.
        disable_all(targets)

        # adaln (Self-Attention D_SA + MLP D_MLP) and ln (Cross-Attention
        # D_CA) are initialized FIRST, from calibration-sample statistics,
        # via a static grid search (candidate-isolated weight quantization);
        # each chosen D is immediately marked as a LIVE, LEARNABLE parameter
        # (not folded into any stored weight) ready for later gradient
        # refinement during reconstruction. qk-balance's own P99 calibration
        # runs in this SAME pass: D's reparameterization is FP-exact, so it
        # does not change what qk-balance observes (verified), and all three
        # searches/captures can safely share one combined calibration-sample
        # forward-pass loop. Order among adaln/ln/qk themselves does not
        # matter (mutually independent D's on disjoint parameter axes) --
        # only "adaln+ln+qk all BEFORE weight-range calibration" matters,
        # since the weight observer below must see the POST-D weight
        # distribution, not the original one (same principle QK-balance's
        # gamma fold already required).
        adaln_ln_ctx = calibrate_adaln_and_ln(inference, do_adaln=do_adaln, do_ln=do_ln, subsampler=subsampler)
        qk_state = install_qk_capture_hooks(inference, subsampler) if do_qk_balance else None
        for index, sample in enumerate(act_samples):
            run_sample_fn(inference, benchmark_root, sample, use_pointmap)
            adaln_ln_ctx["end_sample"]()
            if qk_state is not None:
                end_qk_sample(qk_state)
            if index == 0 and subsampler.calls_per_sample is not None:
                keep = subsampler.keep
                print(
                    f"[CALIB] {subsampler.calls_per_sample} forward calls per sample per block; "
                    f"keeping {'all' if keep is None else len(keep)} per sample"
                    f"{'' if keep is None else ' at call indices ' + str(sorted(keep))}",
                    flush=True,
                )
        if qk_state is not None:
            finalize_qk_balance(inference, qk_state)
        adaln_ln_ctx["finish"]()

        disable_all(targets)
        # One weight-range calibration for every weight quantizer, AFTER the
        # D's above are decided: W/D for reparameterized weights, raw W else.
        counts = calibrate_weight_scales(
            targets, inference=inference, io_cache_path=io_cache_path, log=lambda m: print(m, flush=True)
        )
        print(
            f"[CALIB] weight scales: {counts['reparam']} on W/D, {counts['raw']} on raw W "
            f"({counts['data_driven']} data-driven)",
            flush=True,
        )
        weight_scale_diagnostics = counts["diagnostics"]

        # GPR: the activation clip ratios, last -- on the weights (scales
        # above, D's) as they will be used; the pose stream stays at rho = 1.
        clip_rho = {}
        if qconfig is not None and gpr_enabled(qconfig):
            if io_cache_path is None:
                raise ValueError("GPR's clip-ratio search needs the FP IO cache (io_cache_path)")
            clip_rho = calibrate_clip_rho(inference, io_cache_path, log=lambda m: print(m, flush=True))
            rhos = [v["rho"] for v in clip_rho.values()]
            print(f"[CALIB] clip rho: {len(rhos)} quantizers, mean {sum(rhos) / max(len(rhos), 1):.3f}, "
                  f"at 0.5: {sum(r <= RHO_LO + 1e-9 for r in rhos)}, at 1: {sum(r >= RHO_HI - 1e-9 for r in rhos)}", flush=True)

        disable_all(targets)
        enable_quantization(targets)
        ed = time.time()

    print("Calibration time: {}".format(ed - st), flush=True)
    return {"weight_scale_diagnostics": weight_scale_diagnostics, "clip_rho": clip_rho}
