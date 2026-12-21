from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn

from ptq4sam3d.quantization.fake_quant import AdaRoundFakeQuantize, DynamicClipPerTokenFakeQuantize
from ptq4sam3d.quantization.quant_model import POSE_STREAM, QuantizedBlockBase, iter_sam3d_quant_roots
from ptq4sam3d.quantization.quantized_module import QuantizedLayer, to_namespace
from ptq4sam3d.quantization.state import enable_quantization
from ptq4sam3d.utils.common import cached_call_indices, load_mask, load_pointmap, resolve_path
from sam3d_objects.model.backbone.tdfy_dit.modules import sparse as sp


logger = logging.getLogger("ptq4sam3d")
RECON_LOG_INTERVAL = 500


@dataclass
class ReconEntry:
    args: tuple
    kwargs: dict
    output: Any | None = None


class DiskModuleIOHook:
    """Saves module IO snapshots to disk, one file per call, for later
    reconstruction. `keep` (from cached_call_indices) selects which calls of
    the sample are kept; calls beyond `expected_calls` (a module invoked more
    often than the diffusion step count) are kept only when `keep` is None."""

    def __init__(
        self,
        *,
        module_name: str,
        module_dir: Path,
        sample_id: str,
        sample_index: int,
        keep: set[int] | None = None,
    ):
        self.module_name = module_name
        self.module_dir = module_dir
        self.sample_id = sample_id
        self.sample_index = sample_index
        self.keep = keep
        self.call_index = 0
        self.saved = 0

    def __call__(self, module, args, kwargs, output):
        call_index = self.call_index
        self.call_index += 1
        if self.keep is not None and call_index not in self.keep:
            return
        entry = ReconEntry(
            _move_to_cpu(_detach_tree(args)),
            _move_to_cpu(_detach_tree(kwargs)),
            _move_to_cpu(_detach_tree(output)),
        )
        _save_recon_entry(self.module_dir, self.module_name, self.sample_id, self.sample_index, call_index, entry)
        self.saved += 1


def _save_recon_entry(module_dir: Path, module_name: str, sample_id: str, sample_index: int, call_index: int, entry: ReconEntry) -> None:
    path = module_dir / f"sample{sample_index:06d}_call{call_index:06d}.pt"
    torch.save(
        {
            "module": module_name,
            "sample_id": sample_id,
            "sample_index": sample_index,
            "call_index": call_index,
            "entry": entry,
        },
        path,
    )


def _safe_module_name(name: str) -> str:
    return name.replace("/", "_").replace(":", "_")


def _module_cache_dir(io_cache_path: Path, name: str) -> Path:
    return io_cache_path / "modules" / _safe_module_name(name)


def _is_sparse_tensor(obj) -> bool:
    return isinstance(obj, sp.SparseTensor)


def _is_spconv_tensor(obj) -> bool:
    return hasattr(obj, "features") and hasattr(obj, "indices") and hasattr(obj, "spatial_shape") and hasattr(obj, "batch_size")


def _move_spconv_tensor(obj, device=None):
    features = obj.features.to(device=device)
    indices = obj.indices.to(device=device)
    new_obj = obj.__class__(features, indices, obj.spatial_shape, obj.batch_size)
    for attr in (
        "benchmark",
        "benchmark_record",
        "thrust_allocator",
        "_timer",
        "force_algo",
        "int8_scale",
    ):
        if hasattr(obj, attr):
            setattr(new_obj, attr, getattr(obj, attr))
    return new_obj


def _move_sparse_tensor(obj: sp.SparseTensor, device=None):
    feats = obj.feats.to(device=device)
    coords = obj.coords.to(device=device)
    spatial_cache = _move_tree(getattr(obj, "_spatial_cache", {}), device=device)
    new_obj = sp.SparseTensor(
        feats=feats,
        coords=coords,
        shape=obj.shape,
        layout=obj.layout,
    )
    new_obj._scale = getattr(obj, "_scale", (1, 1, 1))
    new_obj._spatial_cache = spatial_cache
    return new_obj


def _move_tree(obj, device=None):
    if torch.is_tensor(obj):
        return obj.to(device=device)
    if _is_sparse_tensor(obj):
        return _move_sparse_tensor(obj, device=device)
    if _is_spconv_tensor(obj):
        return _move_spconv_tensor(obj, device=device)
    if isinstance(obj, tuple):
        return tuple(_move_tree(value, device=device) for value in obj)
    if isinstance(obj, list):
        return [_move_tree(value, device=device) for value in obj]
    if isinstance(obj, dict):
        return {key: _move_tree(value, device=device) for key, value in obj.items()}
    return obj


def _detach_tree(obj):
    if torch.is_tensor(obj) or _is_sparse_tensor(obj):
        return obj.detach()
    if isinstance(obj, tuple):
        return tuple(_detach_tree(value) for value in obj)
    if isinstance(obj, list):
        return [_detach_tree(value) for value in obj]
    if isinstance(obj, dict):
        return {key: _detach_tree(value) for key, value in obj.items()}
    return obj


def _move_to_cpu(obj):
    return _move_tree(obj, device="cpu")


def _to_device(obj, device):
    if isinstance(obj, ReconEntry):
        return ReconEntry(
            _to_device(obj.args, device),
            _to_device(obj.kwargs, device),
            _to_device(obj.output, device),
        )
    return _move_tree(obj, device=device)


def _lp_loss(pred: torch.Tensor, target: torch.Tensor, p: float) -> torch.Tensor:
    diff = (pred.float() - target.float()).abs().pow(p)
    if diff.dim() > 1:
        diff = diff.sum(dim=-1)
    return diff.mean()


def _tree_loss(pred, target, p: float = 2.0):
    if torch.is_tensor(pred) and torch.is_tensor(target):
        return _lp_loss(pred, target, p)
    if _is_sparse_tensor(pred) and _is_sparse_tensor(target):
        return _lp_loss(pred.feats, target.feats, p)
    if isinstance(pred, tuple) and isinstance(target, tuple):
        losses = [_tree_loss(a, b, p) for a, b in zip(pred, target) if _loss_supported(a, b)]
        return _mean_losses(losses, pred)
    if isinstance(pred, list) and isinstance(target, list):
        losses = [_tree_loss(a, b, p) for a, b in zip(pred, target) if _loss_supported(a, b)]
        return _mean_losses(losses, pred)
    if isinstance(pred, dict) and isinstance(target, dict):
        losses = [_tree_loss(pred[key], target[key], p) for key in pred.keys() & target.keys() if _loss_supported(pred[key], target[key])]
        return _mean_losses(losses, pred)
    raise TypeError(f"Unsupported reconstruction output types: {type(pred)} and {type(target)}")


def _loss_supported(pred, target) -> bool:
    if torch.is_tensor(pred) and torch.is_tensor(target):
        return True
    if _is_sparse_tensor(pred) and _is_sparse_tensor(target):
        return True
    if isinstance(pred, (tuple, list, dict)) and isinstance(target, type(pred)):
        return True
    return False


def _mean_losses(losses: list[torch.Tensor], reference):
    if not losses:
        device = _infer_device(reference)
        return torch.zeros((), device=device)
    return sum(losses) / len(losses)


def _infer_device(obj):
    if torch.is_tensor(obj):
        return obj.device
    if _is_sparse_tensor(obj):
        return obj.device
    if isinstance(obj, (tuple, list)):
        for value in obj:
            device = _infer_device(value)
            if device is not None:
                return device
    if isinstance(obj, dict):
        for value in obj.values():
            device = _infer_device(value)
            if device is not None:
                return device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _module_device(module: nn.Module):
    for param in module.parameters():
        return param.device
    for buffer in module.buffers():
        return buffer.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LinearTempDecay:
    def __init__(self, t_max: int = 20000, warm_up: float = 0.2, start_b: float = 20.0, end_b: float = 2.0):
        self.t_max = t_max
        self.start_decay = warm_up * t_max
        self.start_b = start_b
        self.end_b = end_b

    def __call__(self, step: int) -> float:
        if step < self.start_decay:
            return self.start_b
        if step > self.t_max:
            return self.end_b
        rel_t = (step - self.start_decay) / max(self.t_max - self.start_decay, 1.0)
        return self.end_b + (self.start_b - self.end_b) * max(0.0, 1.0 - rel_t)


class ReconstructionLoss:
    def __init__(
        self,
        *,
        module: nn.Module,
        iters: int,
        p: float,
        weight: float = 0.01,
        b_range: tuple[float, float] = (20.0, 2.0),
        warm_up: float = 0.2,
    ):
        self.module = module
        self.iters = iters
        self.p = p
        self.weight = weight
        self.loss_start = iters * warm_up
        self.temp_decay = LinearTempDecay(iters, warm_up=warm_up, start_b=b_range[0], end_b=b_range[1])
        self.count = 0
        self.last_total_loss: float | None = None
        self.last_rec_loss: float | None = None
        self.last_round_loss: float | None = None
        self.last_b: float | None = None

    def _round_loss(self, b: float, device: torch.device) -> torch.Tensor:
        round_loss = torch.zeros((), device=device)
        if self.count < self.loss_start:
            return round_loss
        for layer in self.module.modules():
            quantizer = getattr(layer, "weight_fake_quant", None)
            if isinstance(quantizer, AdaRoundFakeQuantize) and quantizer.alpha is not None:
                round_vals = quantizer.rectified_sigmoid()
                round_loss = round_loss + self.weight * (1 - ((round_vals - 0.5).abs() * 2).pow(b)).sum()
        return round_loss

    def from_rec_loss(self, rec_loss: torch.Tensor):
        self.count += 1
        b = self.temp_decay(self.count)
        round_loss = self._round_loss(b, rec_loss.device)
        total_loss = rec_loss + round_loss

        self.last_total_loss = float(total_loss.detach().cpu())
        self.last_rec_loss = float(rec_loss.detach().cpu())
        self.last_round_loss = float(round_loss.detach().cpu())
        self.last_b = b

        if self.count % RECON_LOG_INTERVAL == 0:
            print(
                "Total loss:\t{:.6g} (rec:{:.6g}, round:{:.6g})\tb={:.2f}\tcount={}".format(
                    self.last_total_loss,
                    self.last_rec_loss,
                    self.last_round_loss,
                    b,
                    self.count,
                ),
                flush=True,
            )
        return total_loss

    def __call__(self, pred, target):
        return self.from_rec_loss(_tree_loss(pred, target, p=self.p))


def _call_module(module: nn.Module, entry: ReconEntry):
    return module(*entry.args, **entry.kwargs)


def _run_one_sample(inference, benchmark_root, sample, use_pointmap: bool, seed: int):
    from inference import load_image

    rgb_path = resolve_path(benchmark_root, sample["rgb_path"])
    mask_path = resolve_path(benchmark_root, sample["mask_path"])
    pointmap = load_pointmap(benchmark_root, sample) if use_pointmap else None
    return inference(
        load_image(str(rgb_path)),
        load_mask(mask_path),
        seed=seed,
        pointmap=pointmap,
    )


def get_module_by_path(inference_or_pipeline, path: str):
    obj = getattr(inference_or_pipeline, "_pipeline", inference_or_pipeline)
    for part in path.split("."):
        if isinstance(obj, dict):
            obj = obj[part]
        elif isinstance(obj, (nn.ModuleDict, nn.ModuleList, nn.Sequential)):
            obj = obj[part] if isinstance(obj, nn.ModuleDict) else obj[int(part)]
        else:
            obj = getattr(obj, part)
    return obj


def iter_reconstruction_modules(inference_or_pipeline):
    for root_name, root_module in iter_sam3d_quant_roots(inference_or_pipeline):
        blocked_prefixes: list[str] = []
        for local_name, module in root_module.named_modules():
            full_name = root_name if not local_name else f"{root_name}.{local_name}"
            if any(full_name.startswith(prefix + ".") for prefix in blocked_prefixes):
                continue
            if isinstance(module, QuantizedBlockBase):
                blocked_prefixes.append(full_name)
                if getattr(module, "recon_split_children", False):
                    # e.g. ss_generator's QuantMLPStream (see
                    # _build_ss_generator_shared_mlp in quant_model.py): yield
                    # c_proj as an independent reconstruction unit instead of
                    # treating the whole per-stream wrapper as one atomic
                    # block (its c_fc is a separate, jointly-owned unit --
                    # QuantMLPSharedCFC -- discovered elsewhere in this walk).
                    for child_name, child in module.named_children():
                        if isinstance(child, QuantizedLayer):
                            yield f"{full_name}.{child_name}", child
                else:
                    yield full_name, module
            elif isinstance(module, QuantizedLayer):
                yield full_name, module


def iter_reconstruction_module_names(inference_or_pipeline):
    return [name for name, _ in iter_reconstruction_modules(inference_or_pipeline)]


def is_modulation_unit(name: str) -> bool:
    """True for a transformer block's adaLN_modulation projection -- the
    SAME pattern for ss_generator and slat_generator alike (both build this
    layer identically; share_mod=False for both, confirmed live)."""
    return ".adaLN_modulation." in name


def assert_no_modulation_targets(targets: list[tuple[str, nn.Module]]) -> None:
    offenders = [name for name, _ in targets if is_modulation_unit(name)]
    if offenders:
        raise RuntimeError(
            "adaLN_modulation must stay an FP (unquantized) layer, but these were wrapped as "
            f"quantized reconstruction units: {offenders[:3]}{'...' if len(offenders) > 3 else ''} "
            "-- check the '*.adaLN_modulation*' skip pattern in quant_model.quantize_sam3d_inference."
        )


def collect_reconstruction_parameters(module: nn.Module, round_mode: str = "learned_hard_sigmoid"):
    """Returns (rounding_params, reparam_params): AdaRound rounding alphas
    (lr_w) and, separately, any live D-diagonal reparameterization
    parameter(s) (lr_d) found via the common `reparam_parameters()` method
    (see QuantMLPSharedCFC/QuantMOTMultiHeadSelfAttention/
    QuantMultiHeadAttention) -- kept as two distinct lists so the caller can
    build a two-parameter-group optimizer instead of a single shared lr.

    AdaRound keeps the calibrated weight scale (the calibrate stage's single
    weight-range calibration, restored with the calibrated state)."""
    rounding_params = []
    reparam_params = []
    seen_reparam_owners = set()
    # Under a live D reparameterization the forward quantizes W/D, never the
    # raw stored W (see _apply_linear_with_shared_d) -- so AdaRound's rounding
    # init must use W/D too.
    effective_weights: dict[int, torch.Tensor] = {}
    for sub in module.modules():
        fn = getattr(sub, "reparam_effective_weights", None)
        if fn is not None:
            effective_weights.update(fn())
    for layer in module.modules():
        if hasattr(layer, "weight_fake_quant"):
            quantizer = layer.weight_fake_quant
            weight = getattr(layer, "weight", None)
            if isinstance(quantizer, AdaRoundFakeQuantize) and weight is not None:
                init_weight = effective_weights.get(id(layer), weight.detach())
                quantizer.init(init_weight, round_mode=round_mode)
                if quantizer.alpha is not None:
                    rounding_params.append(quantizer.alpha)
        if hasattr(layer, "reparam_parameters") and id(layer) not in seen_reparam_owners:
            seen_reparam_owners.add(id(layer))
            reparam_params.extend(layer.reparam_parameters())
    return rounding_params, reparam_params


def collect_adaln_d_parameters(module: nn.Module) -> list[nn.Parameter]:
    """The AdaLN D diagonals ONLY (self_attn's log_D_sa, mlp_shared_cfc's
    log_D_mlp) among `module`'s live reparam parameters -- the ones whose
    value changes the tensor W/D that AdaRound's floor grid is computed on.
    QK-balance's log_d_qk and cross-attn LN's log_D_ca are deliberately NOT
    included: they do not touch any AdaRound-quantized weight (QK) or are
    kept trainable for the whole run by design (LN)."""
    params: list[nn.Parameter] = []
    seen: set[int] = set()
    for sub in module.modules():
        for attr in ("log_D_sa", "log_D_mlp"):
            param = getattr(sub, attr, None)
            if isinstance(param, nn.Parameter) and bool(getattr(sub, "adaln_enabled", False)) and id(param) not in seen:
                seen.add(id(param))
                params.append(param)
    return params


def freeze_reconstruction_module(module: nn.Module) -> None:
    for param in module.parameters():
        param.requires_grad_(False)


def enable_reconstruction_parameters(params: list[nn.Parameter]) -> None:
    for param in params:
        param.requires_grad_(True)


def harden_adaround_weights(module: nn.Module) -> int:
    """Hardens every AdaRound-quantized weight found in `module`.

    Pre-step: any submodule with a live D-diagonal reparameterization
    (D_SA/D_MLP/D_CA -- see QuantMOTMultiHeadSelfAttention/QuantMLPSharedCFC/
    QuantMultiHeadAttention) gets `fold_reparam_weights()` called first,
    permanently dividing its OWN weight(s) by the current (converged) D.
    This is required for correctness, not just tidiness: during training,
    the AdaRound quantizer was calibrated and trained against W/D (see
    _apply_linear_with_shared_d/_apply_q_proj), never the raw stored W, so
    hardening W directly here (the no-op case for everything without an
    active D) would use the wrong scale and round the wrong fractional
    values for anything that DOES have one.

    `fold_reparam_weights()` does NOT reset the D parameter/enabled flag
    itself -- it stashes the folded D value on the submodule (see its own
    docstring for the exact attribute) for the caller to use when folding
    the sibling adaLN_modulation / norm2 gamma afterward (this function has
    no reference to those siblings); resetting D to Identity + disabled is
    the caller's responsibility once that sibling fold is also complete.
    """
    hardened = 0
    with torch.no_grad():
        for sub in module.modules():
            fold_fn = getattr(sub, "fold_reparam_weights", None)
            if fold_fn is not None:
                fold_fn()
        for layer in module.modules():
            quantizer = getattr(layer, "weight_fake_quant", None)
            weight = getattr(layer, "weight", None)
            if isinstance(quantizer, AdaRoundFakeQuantize) and weight is not None and quantizer.adaround:
                weight.data.copy_(quantizer.get_hard_value(weight.data).to(device=weight.device, dtype=weight.dtype))
                quantizer.adaround = False
                quantizer.alpha = None
                quantizer.hardened = True  # weight now lies exactly on this quantizer's (scale, zero_point) grid
                hardened += 1
    return hardened


def finalize_qk_fold(self_attn: nn.Module) -> None:
    """Permanently folds QK-balance's converged reciprocal d into
    q_rms_norm/k_rms_norm's gamma (gamma_q *= d, gamma_k /= d -- the exact
    fold the original, non-learnable QK-balance scheme always used; see
    quant_model.enable_qk_balance's docstring for why this must be the SAME
    d applied to every latent), then resets d to Identity and disables the
    runtime path. Self-contained: no sibling module needed. No-op if
    qk_enabled is False. `self_attn`'s own weight (to_q/to_k/to_v) is NOT
    touched here -- it has no bearing on gamma, see
    QuantMOTMultiHeadSelfAttention.fold_reparam_weights for that (AdaRound-
    relevant) half, already applied via harden_adaround_weights during this
    unit's own reconstruction_step_from_fp_cache call."""
    if not self_attn.qk_enabled:
        return
    with torch.no_grad():
        d = torch.exp(self_attn.log_d_qk).detach()
        for latent_name in self_attn.q_rms_norm.keys():
            gamma_q = self_attn.q_rms_norm[latent_name].gamma
            gamma_k = self_attn.k_rms_norm[latent_name].gamma
            d_lc = d.to(device=gamma_q.device, dtype=gamma_q.dtype)
            gamma_q.data.mul_(d_lc)
            gamma_k.data.div_(d_lc)
        self_attn.log_d_qk.data.zero_()
        self_attn.log_d_qk.requires_grad_(False)
        self_attn.qk_enabled = torch.tensor(False, device=self_attn.qk_enabled.device)


def finalize_ln_fold(cross_attn: nn.Module, norm2: nn.Module) -> None:
    """Permanently folds Cross-Attention LayerNorm Equivalent
    Reparameterization's converged D_CA into the sibling norm2's gamma/beta
    (gamma'=gamma*D, beta'=beta*D -- mathematically equivalent to scaling
    norm2's OUTPUT, which is this module's own input, see
    QuantMultiHeadAttention's class docstring), then resets D_CA to Identity
    and disables the runtime path. `cross_attn`'s own to_q weight is NOT
    folded here -- that already happened via QuantMultiHeadAttention.
    fold_reparam_weights, called automatically by harden_adaround_weights
    during this unit's own reconstruction_step_from_fp_cache call. `norm2`
    must be the matching stream's norm2 module (a plain, un-quantized
    LayerNorm32 -- this class has no reference to it, it lives on the parent
    transformer block). No-op if ln_enabled is False."""
    if not cross_attn.ln_enabled:
        return
    with torch.no_grad():
        D = torch.exp(cross_attn.log_D_ca).detach().to(device=norm2.weight.device, dtype=norm2.weight.dtype)
        norm2.weight.data.mul_(D)
        norm2.bias.data.mul_(D)
        cross_attn.log_D_ca.data.zero_()
        cross_attn.log_D_ca.requires_grad_(False)
        cross_attn.ln_enabled = torch.tensor(False, device=cross_attn.ln_enabled.device)


def fold_adaln_into_modulation(block: nn.Module) -> dict[str, torch.Tensor | None]:
    """Permanently folds self_attn's converged D_SA and/or mlp_shared_cfc's
    converged D_MLP into the block's adaLN_modulation Linear's weight/bias
    (the row slices producing shift_msa/scale_msa and shift_mlp/scale_mlp
    respectively -- see MOTModulatedTransformerCrossBlock._forward's chunk
    order: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp,
    each occupying `channels` contiguous output rows). Uses each branch's
    `last_folded_D_sa`/`last_folded_D_mlp` (populated by
    fold_reparam_weights, called automatically by harden_adaround_weights
    during that branch's OWN reconstruction_step_from_fp_cache call, or
    restored from the branch's checkpoint sidecar by apply_*_sidecar) --
    i.e. this must run AFTER both self_attn and mlp_shared_cfc are final for
    this block. Driven by finalize_adaln_modulation_folds (end of every
    run_reconstruction call: shard, single-process and merge alike).

    adaLN_modulation is an FP layer (never quantized, see
    quant_model.quantize_sam3d_inference's skip list), so this is a pure
    value correction of FP weights and the fold is exact.

    Fold equations (D applied to modulation's OUTPUT, so each affected
    row's weight/bias get the same treatment a Linear's output-side scale
    always does):
        shift' = D * shift               -> W'[rows] = D*W[rows], b' = D*b
        scale' = D * scale + (D - I)     -> W'[rows] = D*W[rows], b' = D*b + (D-1)

    Resets BOTH branches' D to Identity and disables their runtime path only
    once this fold completes (this is the LAST step needing their converged
    D value), and clears last_folded_D_* so a repeated call is a no-op
    (idempotent). Returns {"D_SA": tensor|None, "D_MLP": tensor|None} for
    the caller's own bookkeeping (e.g. logging).

    `block` may be a slat_generator (or decoder) block instead of
    ss_generator's: `mlp_shared_cfc` only ever exists on ss_generator blocks
    (see _build_ss_generator_shared_mlp's own scope guard) and
    slat_generator's self_attn (QuantSparseMultiHeadAttention) has no
    `last_folded_D_sa` at all -- hence `getattr(..., None)` throughout
    instead of direct attribute access, so a non-ss_generator block cleanly
    resolves to "nothing to fold" rather than raising."""
    sa = getattr(block, "self_attn", None)
    shared_cfc = getattr(block, "mlp_shared_cfc", None)
    D_SA = getattr(sa, "last_folded_D_sa", None)
    D_MLP = getattr(shared_cfc, "last_folded_D_mlp", None)
    if D_SA is None and D_MLP is None:
        return {"D_SA": None, "D_MLP": None}

    qlin = block.adaLN_modulation[1]
    qlin = getattr(qlin, "module", qlin)  # plain FP nn.Linear now; tolerate a legacy QuantizedLayer wrapper
    C = sa.channels
    with torch.no_grad():
        if D_SA is not None:
            D = D_SA.to(device=qlin.weight.device, dtype=qlin.weight.dtype)
            # shift_msa: rows [0, C)
            qlin.weight.data[0:C, :] *= D.unsqueeze(1)
            qlin.bias.data[0:C] *= D
            # scale_msa: rows [C, 2C)
            qlin.weight.data[C:2 * C, :] *= D.unsqueeze(1)
            qlin.bias.data[C:2 * C] = qlin.bias.data[C:2 * C] * D + (D - 1.0)
            sa.log_D_sa.data.zero_()
            sa.log_D_sa.requires_grad_(False)
            sa.adaln_enabled = torch.tensor(False, device=sa.adaln_enabled.device)
            sa.last_folded_D_sa = None
        if D_MLP is not None:
            D = D_MLP.to(device=qlin.weight.device, dtype=qlin.weight.dtype)
            # shift_mlp: rows [3C, 4C)
            qlin.weight.data[3 * C:4 * C, :] *= D.unsqueeze(1)
            qlin.bias.data[3 * C:4 * C] *= D
            # scale_mlp: rows [4C, 5C)
            qlin.weight.data[4 * C:5 * C, :] *= D.unsqueeze(1)
            qlin.bias.data[4 * C:5 * C] = qlin.bias.data[4 * C:5 * C] * D + (D - 1.0)
            shared_cfc.log_D_mlp.data.zero_()
            shared_cfc.log_D_mlp.requires_grad_(False)
            shared_cfc.adaln_enabled = torch.tensor(False, device=shared_cfc.adaln_enabled.device)
            shared_cfc.last_folded_D_mlp = None
    return {"D_SA": D_SA, "D_MLP": D_MLP}


_REPARAM_SIDECAR_KEY = "__reparam_sidecar__"


def _block_root(name: str) -> str | None:
    """Returns the parent transformer-block dotted path for a reconstruction
    target name, so a unit's finalize step can reach sibling modules that are
    NOT its own reconstruction cache entry (self_attn/mlp_shared_cfc's
    last_folded_D_* for fold_adaln_into_modulation; a cross_attn stream's
    sibling norm2 for finalize_ln_fold). None if `name` doesn't match any of
    the known per-block unit patterns (e.g. a plain top-level QuantizedLayer
    with no reparam siblings)."""
    for marker in (".self_attn", ".mlp_shared_cfc"):
        if name.endswith(marker):
            return name[: -len(marker)]
    idx = name.find(".cross_attn.")
    if idx != -1:
        return name[:idx]
    return None


def finalize_adaln_modulation_folds(quant_inference, targets: list[tuple[str, nn.Module]] | None = None) -> int:
    """Folds every block's converged D_SA / D_MLP into that block's FP
    adaLN_modulation weight/bias (fold_adaln_into_modulation) -- the last
    step of the Self-Attention / MLP AdaLN Equivalent Reparameterization.

    Runs at the END of every run_reconstruction call. By then each
    self_attn / mlp_shared_cfc target either finished its own reconstruction
    in this process (fold_reparam_weights left last_folded_D_* on it) or was
    checkpoint-loaded (apply_*_sidecar restored last_folded_D_*); blocks
    whose units are still untrained (another shard's assignment) carry no
    last_folded_D_* and are left untouched -- the merge pass folds them.
    Idempotent: fold_adaln_into_modulation clears last_folded_D_* once
    applied, so a block is never folded twice. Returns the number of blocks
    folded in this call."""
    targets = list(iter_reconstruction_modules(quant_inference)) if targets is None else targets
    folded = 0
    for name, module in targets:
        if not (name.endswith(".self_attn") or name.endswith(".mlp_shared_cfc")):
            continue
        if getattr(module, "last_folded_D_sa", None) is None and getattr(module, "last_folded_D_mlp", None) is None:
            continue
        block_path = _block_root(name)
        block = get_module_by_path(quant_inference, block_path) if block_path else None
        if block is None:
            continue
        result = fold_adaln_into_modulation(block)
        if result["D_SA"] is not None or result["D_MLP"] is not None:
            folded += 1
            print(
                f"[RECON] {block_path}: folded "
                f"{'D_SA ' if result['D_SA'] is not None else ''}{'D_MLP ' if result['D_MLP'] is not None else ''}"
                "into the FP adaLN_modulation",
                flush=True,
            )
    return folded


def _detach_cpu(tensor: torch.Tensor | None) -> torch.Tensor | None:
    return tensor.detach().cpu().clone() if tensor is not None else None


def collect_self_attn_sidecar(self_attn: nn.Module) -> dict:
    """Captures state that `collect_hardened_weights` cannot see because it
    lives outside any AdaRound-quantized `weight`: QK-balance's folded gamma
    (q_rms_norm/k_rms_norm are plain parameters, mutated in place by
    finalize_qk_fold -- call this AFTER that fold) and `last_folded_D_sa`
    (fold_adaln_into_modulation's dependency on this unit, which may run in a
    different process/shard than the one that reconstructed self_attn)."""
    sidecar: dict[str, Any] = {}
    q_rms = getattr(self_attn, "q_rms_norm", None)
    k_rms = getattr(self_attn, "k_rms_norm", None)
    if q_rms is not None and k_rms is not None:
        sidecar["q_rms_norm_gamma"] = {key: _detach_cpu(v.gamma) for key, v in q_rms.items()}
        sidecar["k_rms_norm_gamma"] = {key: _detach_cpu(v.gamma) for key, v in k_rms.items()}
    sidecar["last_folded_D_sa"] = _detach_cpu(getattr(self_attn, "last_folded_D_sa", None))
    return sidecar


def apply_self_attn_sidecar(self_attn: nn.Module, sidecar: dict) -> None:
    """Restores a sidecar built on a DIFFERENT process's self_attn instance.
    Must also force qk_enabled/log_d_qk to the same disabled+zeroed state
    finalize_qk_fold leaves them in on that other process -- without this,
    THIS process's self_attn still has its own fresh-calibrated (untrained)
    log_d_qk and qk_enabled=True, so its forward would redundantly re-apply
    an unrelated d on top of gamma that is already permanently folded."""
    q_rms = getattr(self_attn, "q_rms_norm", None)
    k_rms = getattr(self_attn, "k_rms_norm", None)
    with torch.no_grad():
        if q_rms is not None and "q_rms_norm_gamma" in sidecar:
            for key, tensor in sidecar["q_rms_norm_gamma"].items():
                gamma = q_rms[key].gamma
                gamma.data.copy_(tensor.to(device=gamma.device, dtype=gamma.dtype))
        if k_rms is not None and "k_rms_norm_gamma" in sidecar:
            for key, tensor in sidecar["k_rms_norm_gamma"].items():
                gamma = k_rms[key].gamma
                gamma.data.copy_(tensor.to(device=gamma.device, dtype=gamma.dtype))
        if hasattr(self_attn, "log_d_qk"):
            self_attn.log_d_qk.data.zero_()
            self_attn.log_d_qk.requires_grad_(False)
        if hasattr(self_attn, "qk_enabled"):
            self_attn.qk_enabled = torch.tensor(False, device=self_attn.qk_enabled.device)
    D = sidecar.get("last_folded_D_sa")
    self_attn.last_folded_D_sa = D.to(_module_device(self_attn)) if D is not None else None
    if D is not None:
        _disable_folded_adaln(self_attn, "log_D_sa")


def _disable_folded_adaln(unit: nn.Module, log_d_attr: str) -> None:
    """A checkpointed self_attn/mlp_shared_cfc weight is ALREADY divided by
    its converged D (fold_reparam_weights ran before the save), so the live
    AdaLN path must be off on this process too -- exactly the state
    fold_adaln_into_modulation leaves the unit in on the process that trained
    it. Without this, a merge/inference process that loads BOTH this unit's
    and its block's modulation checkpoint (so fold_adaln_into_modulation
    never runs here) keeps adaln_enabled=True with log_D = the calibrated
    D_init: FP-exact (the D cancels), but the weight quantizer then sees
    (W/D_final)/D_init while the hardened rounding was decided on W/D_final
    (measured per-channel D_final/D_init 0.16x..15x). Same reset
    apply_cross_attn_sidecar already does for ln_enabled/log_D_ca."""
    with torch.no_grad():
        log_d = getattr(unit, log_d_attr, None)
        if log_d is not None:
            log_d.data.zero_()
            log_d.requires_grad_(False)
        if hasattr(unit, "adaln_enabled"):
            unit.adaln_enabled = torch.tensor(False, device=unit.adaln_enabled.device)


def collect_mlp_shared_cfc_sidecar(shared_cfc: nn.Module) -> dict:
    """`last_folded_D_mlp` is fold_adaln_into_modulation's other dependency.
    No own-parameter mutation to capture here: fold_reparam_weights divides
    c_fc's own weight in place, which IS an AdaRound weight and so is already
    covered by collect_hardened_weights."""
    return {"last_folded_D_mlp": _detach_cpu(getattr(shared_cfc, "last_folded_D_mlp", None))}


def apply_mlp_shared_cfc_sidecar(shared_cfc: nn.Module, sidecar: dict) -> None:
    D = sidecar.get("last_folded_D_mlp")
    shared_cfc.last_folded_D_mlp = D.to(_module_device(shared_cfc)) if D is not None else None
    if D is not None:
        _disable_folded_adaln(shared_cfc, "log_D_mlp")


def collect_cross_attn_sidecar(norm2: nn.Module) -> dict:
    """Captures LN Equivalent Reparameterization's folded norm2 gamma/beta --
    norm2 is a sibling of the cross_attn unit (lives on the parent block), so
    collect_hardened_weights(cross_attn) never sees it. Call AFTER
    finalize_ln_fold so norm2 already reflects the permanent fold."""
    return {"norm2_weight": _detach_cpu(norm2.weight), "norm2_bias": _detach_cpu(norm2.bias)}


def apply_cross_attn_sidecar(cross_attn: nn.Module, norm2: nn.Module, sidecar: dict) -> None:
    """Restores a sidecar built on a DIFFERENT process's cross_attn/norm2
    pair. Must also force ln_enabled/log_D_ca to the same disabled+zeroed
    state finalize_ln_fold leaves them in on that other process -- same
    reasoning as apply_self_attn_sidecar's qk_enabled/log_d_qk reset."""
    with torch.no_grad():
        if "norm2_weight" in sidecar and sidecar["norm2_weight"] is not None:
            norm2.weight.data.copy_(sidecar["norm2_weight"].to(device=norm2.weight.device, dtype=norm2.weight.dtype))
        if "norm2_bias" in sidecar and sidecar["norm2_bias"] is not None:
            norm2.bias.data.copy_(sidecar["norm2_bias"].to(device=norm2.bias.device, dtype=norm2.bias.dtype))
        if hasattr(cross_attn, "log_D_ca"):
            cross_attn.log_D_ca.data.zero_()
            cross_attn.log_D_ca.requires_grad_(False)
        if hasattr(cross_attn, "ln_enabled"):
            cross_attn.ln_enabled = torch.tensor(False, device=cross_attn.ln_enabled.device)


def apply_reparam_sidecar_for_unit(quant_inference, name: str, quant_module: nn.Module, sidecar: dict) -> None:
    """Dispatches a loaded sidecar to the right apply_* function based on
    which kind of reconstruction unit `name` refers to. No-op for unit kinds
    with no sidecar content (plain AdaRound-only units, e.g. mlp.*.c_proj).

    Name patterns alone are NOT a safe gate: `iter_reconstruction_modules`
    walks every quantized model in the pipeline, and slat_generator/decoders
    reuse generic names like "self_attn"/"cross_attn" for plain
    `QuantSparseMultiHeadAttention` units that have NONE of the AdaLN/QK-
    balance/LN reparam attributes -- calling `apply_self_attn_sidecar` on one
    would raise (it unconditionally touches `qk_enabled`). Every branch below
    additionally checks `hasattr` for the attribute the corresponding
    finalize_*/collect_*_sidecar function actually requires, matching the
    same guard in the main `run_reconstruction` loop."""
    if name.endswith(".self_attn") and hasattr(quant_module, "qk_enabled"):
        apply_self_attn_sidecar(quant_module, sidecar)
    elif name.endswith(".mlp_shared_cfc") and hasattr(quant_module, "adaln_enabled"):
        apply_mlp_shared_cfc_sidecar(quant_module, sidecar)
    elif ".cross_attn." in name and hasattr(quant_module, "ln_enabled"):
        block_path = _block_root(name)
        stream = name.rsplit(".", 1)[-1]
        block = get_module_by_path(quant_inference, block_path) if block_path else None
        if block is not None:
            apply_cross_attn_sidecar(quant_module, block.norm2[stream], sidecar)


_CLIP_RHO_KEY = "__clip_rho__"


def collect_clip_rhos(module: nn.Module) -> dict[str, torch.Tensor]:
    return {name: q.rho.detach().cpu().clone() for name, q in module.named_modules() if isinstance(q, DynamicClipPerTokenFakeQuantize)}


def apply_clip_rhos(module: nn.Module, rhos: dict[str, torch.Tensor]) -> int:
    by_name = dict(module.named_modules())
    with torch.no_grad():
        for name, value in rhos.items():
            by_name[name].rho.data.copy_(value.to(by_name[name].rho.device))
    return len(rhos)


def collect_hardened_weights(module: nn.Module) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
    """Snapshot every AdaRound-quantized weight tensor inside `module`, keyed by its
    path relative to `module` (so the checkpoint can be re-applied to the same
    submodule structure in a freshly built model)."""
    weights: dict[str, torch.Tensor | dict[str, torch.Tensor]] = {}
    for name, layer in module.named_modules():
        quantizer = getattr(layer, "weight_fake_quant", None)
        weight = getattr(layer, "weight", None)
        if isinstance(quantizer, AdaRoundFakeQuantize) and weight is not None:
            entry = {
                "weight": weight.detach().cpu().clone(),
                "w_scale": quantizer.scale.detach().cpu().clone(),
                "w_zero_point": quantizer.zero_point.detach().cpu().clone(),
            }
            bias = getattr(layer, "bias", None)
            if bias is not None:
                entry["bias"] = bias.detach().cpu().clone()
            weights[name] = entry
    rhos = collect_clip_rhos(module)
    if rhos:
        weights[_CLIP_RHO_KEY] = rhos  # the unit's trained clip ratios travel with its weights
    return weights


def apply_hardened_weights(module: nn.Module, weights: dict[str, torch.Tensor | dict[str, torch.Tensor]]) -> int:
    """Inverse of `collect_hardened_weights`: copy saved tensors back in and mark
    the corresponding AdaRound quantizers as hardened (adaround=False), so they
    behave exactly as if reconstruction had just run in this process.

    Accepts BOTH the old flat (bare Tensor, weight-only) and the bugfixed
    {"weight":..., "bias":...} entry formats, so existing on-disk checkpoints
    saved before this fix still load (just without a bias restore -- use a
    repair script to patch those specific entries when bias actually
    matters)."""
    applied = 0
    by_name = dict(module.named_modules())
    if _CLIP_RHO_KEY in weights:
        applied += apply_clip_rhos(module, weights[_CLIP_RHO_KEY])
    with torch.no_grad():
        for key, saved in weights.items():
            layer = by_name.get(key)
            if layer is None:
                continue
            quantizer = getattr(layer, "weight_fake_quant", None)
            weight = getattr(layer, "weight", None)
            if isinstance(quantizer, AdaRoundFakeQuantize) and weight is not None:
                tensor = saved["weight"] if isinstance(saved, dict) else saved
                weight.data.copy_(tensor.to(device=weight.device, dtype=weight.dtype))
                if isinstance(saved, dict) and "bias" in saved:
                    bias = getattr(layer, "bias", None)
                    if bias is not None:
                        bias.data.copy_(saved["bias"].to(device=bias.device, dtype=bias.dtype))
                if isinstance(saved, dict) and "w_scale" in saved:
                    # restore the grid the weight was hardened on (see collect_hardened_weights)
                    scale = saved["w_scale"].to(device=quantizer.scale.device, dtype=quantizer.scale.dtype)
                    zp = saved["w_zero_point"].to(device=quantizer.zero_point.device, dtype=quantizer.zero_point.dtype)
                    if quantizer.scale.shape != scale.shape:
                        quantizer.scale.resize_(scale.shape)
                        quantizer.zero_point.resize_(zp.shape)
                    quantizer.scale.copy_(scale)
                    quantizer.zero_point.copy_(zp)
                    quantizer.hardened = True
                else:
                    print(f"[RECON] WARNING: checkpoint entry {key} has no w_scale; "
                          "the hardened weight is re-rounded on the calibrated scale, which differs for units with a trained D", flush=True)
                quantizer.adaround = False
                quantizer.alpha = None
                applied += 1
    return applied


def _recon_checkpoint_path(recon_weights_path: Path, module_name: str) -> Path:
    return recon_weights_path / f"{_safe_module_name(module_name)}.pt"


def save_recon_checkpoint(recon_weights_path: Path, module_name: str, weights: dict[str, torch.Tensor]) -> None:
    recon_weights_path.mkdir(parents=True, exist_ok=True)
    path = _recon_checkpoint_path(recon_weights_path, module_name)
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(weights, tmp_path)
    tmp_path.replace(path)  # atomic rename: concurrent readers never see a partial file


def load_recon_checkpoint(recon_weights_path: Path, module_name: str) -> dict[str, torch.Tensor] | None:
    path = _recon_checkpoint_path(recon_weights_path, module_name)
    if not path.exists():
        return None
    return torch.load(path, map_location="cpu", weights_only=True)


_ATTENTION_COST_MULTIPLIER = 8.0


def estimate_module_cost(io_cache_path: Path, module_name: str) -> float:
    """Proxy for a module's reconstruction compute cost, used to balance module
    shards across GPUs. Base signal is total bytes of the module's cached FP IO
    tensors (iteration count is fixed across modules, so this scales with the
    per-iteration tensor size); self/cross-attention modules are additionally
    weighted up (see `_ATTENTION_COST_MULTIPLIER`) since attention's quadratic
    cost is not reflected by cache size alone."""
    module_dir = _module_cache_dir(io_cache_path, module_name)
    if not module_dir.exists():
        return 0.0
    size = float(sum(p.stat().st_size for p in module_dir.glob("*.pt")))
    if "self_attn" in module_name or "cross_attn" in module_name:
        size *= _ATTENTION_COST_MULTIPLIER
    return size


def partition_modules_by_cost(module_names: list[str], costs: dict[str, int], num_shards: int) -> list[list[str]]:
    """Greedy longest-processing-time-first (LPT) balanced partition: sort modules
    by descending cost, always add the next one to the currently lightest shard.
    Deterministic given (module_names, costs), so independent processes reading
    the same cache directory converge on the identical partition without any
    coordination file."""
    order = sorted(module_names, key=lambda n: costs.get(n, 0), reverse=True)
    shards: list[list[str]] = [[] for _ in range(num_shards)]
    loads = [0] * num_shards
    for name in order:
        idx = min(range(num_shards), key=lambda i: loads[i])
        shards[idx].append(name)
        loads[idx] += costs.get(name, 0)
    return shards


def load_cached_entries(io_cache_path: Path, module_name: str) -> list[ReconEntry]:
    module_dir = _module_cache_dir(io_cache_path, module_name)
    if not module_dir.exists():
        return []
    entries: list[ReconEntry] = []
    for path in sorted(module_dir.glob("*.pt")):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        entry = payload.get("entry")
        if isinstance(entry, ReconEntry):
            entry.sample_index = int(payload["sample_index"])  # which cache sample (-> its boundary mask) the call belongs to
            entries.append(entry)
    return entries


# ---- GPR (geometry-preserving reconstruction, ptq4sam3d.gpr): two geometry terms on
# ss_generator's shape-stream outputs, added to L_rec of the shape-stream units:
#   L_GPR = L_rec + lambda_boundary * L_bnd + lambda_contrast * L_con
#   L_bnd  boundary term:  mean over boundary tokens i of ||e_i||^2        (e = y_q - y_fp per token)
#   L_con  contrast term:  mean over 6-connected token edges (i, j) with an endpoint in the
#          boundary set of ((e_i - e_j) . u_ij)^2, u_ij the unit FP contrast
# Boundary tokens: the FP sample's ss tokens touching the +-1 voxel surface band (boundary_token_mask,
# saved by the cache stage). Weights: recon.gpr_lambda_boundary / recon.gpr_lambda_contrast (default 1 / 1).
SS_TOKENS, SS_RES = 4096, 16
SHAPE_STREAM = "shape"
GPR_LAMBDA_BOUNDARY, GPR_LAMBDA_CONTRAST = 1.0, 1.0


def boundary_token_mask(occupancy: torch.Tensor) -> torch.Tensor:
    """FP 64^3 occupancy logits -> bool [4096]: tokens (4^3 voxel blocks, token
    i = 256 x + 16 y + z) that touch the surface band (occupied voxels dilated
    minus eroded, 3^3 kernel, i.e. +-1 voxel around the surface)."""
    occ = (occupancy.detach() > 0).float()[None, None]
    band = (torch.nn.functional.max_pool3d(occ, 3, 1, 1) > 0) & ~(-torch.nn.functional.max_pool3d(-occ, 3, 1, 1) > 0)
    return band[0, 0].reshape(SS_RES, 4, SS_RES, 4, SS_RES, 4).permute(0, 2, 4, 1, 3, 5).reshape(SS_TOKENS, 64).any(1).cpu()


def boundary_edges(mask: torch.Tensor, device) -> tuple[torch.Tensor, torch.Tensor]:
    """6-connected 16^3 token edges with at least one endpoint in `mask`"""
    idx = torch.arange(SS_TOKENS).reshape(SS_RES, SS_RES, SS_RES)
    I = torch.cat([idx[:-1].reshape(-1), idx[:, :-1].reshape(-1), idx[:, :, :-1].reshape(-1)])
    J = torch.cat([idx[1:].reshape(-1), idx[:, 1:].reshape(-1), idx[:, :, 1:].reshape(-1)])
    keep = mask[I] | mask[J]
    return I[keep].to(device), J[keep].to(device)


def _token_views(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[B, 4096, C] float views of a shape-stream output and its FP target"""
    return pred.float().reshape(-1, SS_TOKENS, pred.shape[-1]), target.detach().float().reshape(-1, SS_TOKENS, target.shape[-1])


def gpr_boundary_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """L_bnd: mean over the boundary tokens (mask, bool [4096]) of ||e_i||^2,
    e = pred - target, i.e. L_rec's per-token squared error restricted to the
    boundary tokens; averaged over B. An empty mask gives 0 with zero gradient."""
    yq, yf = _token_views(pred, target)
    if not bool(mask.any()):
        return yq.new_zeros(())
    return ((yq[:, mask] - yf[:, mask]) ** 2).sum(-1).mean()


def gpr_contrast_loss(pred: torch.Tensor, target: torch.Tensor, edges: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """L_con: mean over edges of ((e_i - e_j) . u_ij)^2 with e = pred - target
    and u_ij the normalised FP contrast target_i - target_j; edges with (almost)
    no FP contrast (n < max(1e-6, 1e-3 median n)) are dropped, an empty set
    gives 0 with zero gradient. pred / target: [B, 4096, C], averaged over B."""
    I, J = edges
    yq, yf = _token_views(pred, target)
    total = yq.new_zeros(())
    for b in range(yq.shape[0]):
        d = yf[b, I] - yf[b, J]
        n = d.norm(dim=1)
        valid = n >= max(1e-6, 1e-3 * float(n.median()))
        if not bool(valid.any()):
            continue
        err = yq[b] - yf[b]
        proj = ((err[I[valid]] - err[J[valid]]) * (d[valid] / n[valid, None])).sum(1)
        total = total + proj.pow(2).mean()
    return total / yq.shape[0]


class GPRGeometry:
    """One cache sample's boundary geometry on `device`: the boundary token
    mask and the 6-connected token edges touching it."""

    def __init__(self, mask: torch.Tensor, device):
        self.mask = mask.to(device)
        self.edges = boundary_edges(mask, device)


def gpr_loss(pred: torch.Tensor, target: torch.Tensor, geometry: GPRGeometry, lambda_boundary: float, lambda_contrast: float) -> torch.Tensor:
    """lambda_boundary * L_bnd + lambda_contrast * L_con on one shape-stream output (a zero weight skips its term)"""
    total = pred.new_zeros((), dtype=torch.float32)
    if lambda_boundary:
        total = total + lambda_boundary * gpr_boundary_loss(pred, target, geometry.mask)
    if lambda_contrast:
        total = total + lambda_contrast * gpr_contrast_loss(pred, target, geometry.edges)
    return total


def gpr_lambdas(recon_cfg) -> tuple[float, float]:
    """(lambda_boundary, lambda_contrast) from recon.gpr_lambda_boundary / recon.gpr_lambda_contrast"""
    return float(getattr(recon_cfg, "gpr_lambda_boundary", GPR_LAMBDA_BOUNDARY)), float(getattr(recon_cfg, "gpr_lambda_contrast", GPR_LAMBDA_CONTRAST))


def gpr_unit(name: str) -> bool:
    """GPR applies to ss_generator units with a shape-stream output: the pose stream's own units are plain L_rec"""
    return ".ss_generator." in name and POSE_STREAM not in name.split(".")


def reconstruction_step_from_fp_cache(
    module: nn.Module,
    fp_entries: list[ReconEntry],
    recon_cfg,
    gpr_masks: dict[int, torch.Tensor] | None = None,
):
    """One unit's AdaRound reconstruction on its cached FP IO. `gpr_masks`
    ({cache sample index: boundary token mask}, GPR, ss_generator shape
    units only) adds the GPR terms on the shape-stream output,
    lambda_boundary * L_bnd + lambda_contrast * L_con (recon.gpr_lambda_*,
    default 1 / 1), relative to that stream's L_rec (a dict output averages
    L_rec over its streams, so the terms are scaled by 1/len(dict) alike). Clip rhos (GPR)
    train with the rounding, lr_rho, clamped to >= RHO_MIN after every step."""
    round_mode = getattr(recon_cfg, "round_mode", "learned_hard_sigmoid")
    freeze_reconstruction_module(module)
    rounding_params, reparam_params = collect_reconstruction_parameters(module, round_mode=round_mode)
    rho_params = [q.rho for q in module.modules() if isinstance(q, DynamicClipPerTokenFakeQuantize) and not q.rho_fixed]
    enable_reconstruction_parameters(rounding_params + reparam_params + rho_params)
    if not rounding_params and not reparam_params and not rho_params:
        return {"optimized": False, "iters": 0, "final_loss": None, "reason": "no learnable quantizer parameters"}
    if not fp_entries:
        return {"optimized": False, "iters": 0, "final_loss": None, "reason": "empty fp cache"}

    device = _module_device(module)
    iters = int(getattr(recon_cfg, "iters", 20000))
    # lr_w: weight-rounding (AdaRound alpha) learning rate. lr_d: D-diagonal
    # reparameterization learning rate (D_SA/D_MLP/D_CA/QK-balance's d, when
    # present on `module` -- see reparam_parameters() on the respective
    # QuantMOTMultiHeadSelfAttention/QuantMLPSharedCFC/QuantMultiHeadAttention
    # classes). Kept as a SEPARATE parameter group (lr_d, configured per exp)
    # rather than folded into the single optimizer, so
    # D's step size doesn't get coupled to whatever lr_w is configured for
    # rounding. The AdaLN D's are additionally frozen after warm-up (below).
    lr_w = float(getattr(recon_cfg, "lr_w", 1.0e-3))
    p = float(getattr(recon_cfg, "p", 2.0))
    batch_size = int(getattr(recon_cfg, "batch_size", 1))
    warm_up = float(getattr(recon_cfg, "warm_up", 0.2))
    weight = float(getattr(recon_cfg, "weight", 0.01))
    b_range = tuple(float(value) for value in getattr(recon_cfg, "b_range", (20.0, 2.0)))

    param_groups = []
    if rounding_params:
        param_groups.append({"params": rounding_params, "lr": lr_w})
    if reparam_params:
        lr_d = float(getattr(recon_cfg, "lr_d", lr_w * 0.05))
        param_groups.append({"params": reparam_params, "lr": lr_d})
    if rho_params:
        param_groups.append({"params": rho_params, "lr": float(getattr(recon_cfg, "lr_rho", 1.0e-4))})
    opt = torch.optim.Adam(param_groups)
    lambda_boundary, lambda_contrast = gpr_lambdas(recon_cfg)
    geometry = {} if gpr_masks is None else {idx: GPRGeometry(mask, device) for idx, mask in gpr_masks.items()}
    loss_func = ReconstructionLoss(
        module=module,
        iters=iters,
        p=p,
        weight=weight,
        b_range=b_range,
        warm_up=warm_up,
    )

    # AdaLN D (log_D_sa / log_D_mlp) is only trained during the warm-up
    # phase (the round-loss-free first `warm_up` fraction, same point the
    # rounding regularizer switches on). After that it is frozen: AdaRound's
    # scale and floor grid were computed on W/D (see
    # collect_reconstruction_parameters), so letting D keep moving while the
    # rounding is being pushed to 0/1 would silently shift the very floor
    # each alpha is deciding on. QK-balance's d and cross-attn's D_CA are
    # NOT frozen -- they train for the full run.
    adaln_d_params = collect_adaln_d_parameters(module)
    adaln_freeze_step = int(round(warm_up * iters)) if adaln_d_params else None

    module.train()
    for step in range(iters):
        if adaln_freeze_step is not None and step == adaln_freeze_step:
            for param in adaln_d_params:
                param.requires_grad_(False)
                param.grad = None  # Adam skips params with grad None from here on
            print(f"[RECON] step {step}/{iters}: froze {len(adaln_d_params)} AdaLN D parameter(s) (end of warm-up)", flush=True)
        opt.zero_grad(set_to_none=True)
        rec_loss = None
        step_batch_size = min(batch_size, len(fp_entries))
        for _ in range(step_batch_size):
            index = torch.randint(0, len(fp_entries), ()).item()
            fp_entry = _to_device(fp_entries[index], device)
            pred = _call_module(module, fp_entry)
            entry_loss = _tree_loss(pred, fp_entry.output, p=p)
            if geometry:
                pred_s, target_s = (pred[SHAPE_STREAM], fp_entry.output[SHAPE_STREAM]) if isinstance(pred, dict) else (pred, fp_entry.output)
                entry_loss = entry_loss + gpr_loss(pred_s, target_s, geometry[fp_entries[index].sample_index], lambda_boundary, lambda_contrast) / (len(pred) if isinstance(pred, dict) else 1)
            rec_loss = entry_loss if rec_loss is None else rec_loss + entry_loss
        loss = loss_func.from_rec_loss(rec_loss / step_batch_size)
        loss.backward()
        opt.step()
        if rho_params:
            with torch.no_grad():
                for param in rho_params:
                    param.clamp_(min=DynamicClipPerTokenFakeQuantize.RHO_MIN)
    hardened = harden_adaround_weights(module)
    for param in rho_params:
        param.requires_grad_(False)
    module.eval()
    return {
        "optimized": True,
        "iters": iters,
        "final_loss": loss_func.last_total_loss,
        "final_rec_loss": loss_func.last_rec_loss,
        "final_round_loss": loss_func.last_round_loss,
        "final_b": loss_func.last_b,
        "hardened_adaround": hardened,
        "cache_size": len(fp_entries),
        "adaln_d_frozen_at": adaln_freeze_step,
        "gpr": {"lambda_boundary": lambda_boundary, "lambda_contrast": lambda_contrast} if geometry else False,
        "rho": {"n": len(rho_params), **({"min": float(min(float(r) for r in rho_params)), "max": float(max(float(r) for r in rho_params))} if rho_params else {})},
    }


def build_fp_io_cache(
    *,
    fp_inference,
    module_names: list[str],
    io_cache_path,
    benchmark_root,
    samples: list[dict],
    use_pointmap: bool,
    max_calls: int | None,
    seed: int,
    fp_overrides: dict[str, dict] | None = None,
    masks: bool = True,
):
    """Per sample, at most `max_calls` forward calls of every unit are cached,
    spread evenly over all calls the unit receives during one sample (a
    counting pass on the first sample measures that number per unit: e.g. 44
    for ss_generator blocks = 25 diffusion steps with CFG doubling 19 of them,
    38 for slat blocks; see cached_call_indices).

    `fp_overrides[name]`, when present, changes how that reconstruction
    unit's FP-side inputs/outputs are captured, for units whose quantized-
    model structure has no literal counterpart in the plain FP reference
    model (see QuantMLPSharedCFC/QuantMLPStream in quant_model.py):

      {"kind": "rename", "fp_path": str} -- hook this path instead of `name`
      (e.g. an attribute-style quantized path standing in for a position-
      indexed nn.Sequential child on the FP side).

      {"kind": "joint_dict", "sources": {tag: fp_path, ...}} -- this unit has
      NO single FP counterpart at all (e.g. a shared reconstruction unit
      spanning two originally-independent streams): hook every `fp_path` in
      `sources` directly, and merge their per-call captures (paired by call
      order within the same sample) into one {tag: tensor} dict-shaped
      ReconEntry per call -- consumed transparently by the existing
      dict-aware `_tree_loss`, no training-loop changes needed.

    Absent `fp_overrides` (or a name missing from it), behavior is identical
    to before: hook `name` directly on the FP model.

    The same FP runs also record every sample's boundary token mask (the
    ss_decoder's 64^3 occupancy of the final FP shape latent, see
    boundary_token_mask) in <io_cache_path>/boundary_masks.pt, the mask the
    GPR loss uses; `masks=False` leaves them out."""
    fp_overrides = fp_overrides or {}
    io_cache_path = Path(io_cache_path)
    modules_root = io_cache_path / "modules"
    modules_root.mkdir(parents=True, exist_ok=True)
    ss_decoder = getattr(fp_inference, "_pipeline", fp_inference).models["ss_decoder"]
    boundary_masks: dict[int, torch.Tensor] = {}

    module_dirs: dict[str, Path] = {}
    for name in module_names:
        module_dir = _module_cache_dir(io_cache_path, name)
        module_dir.mkdir(parents=True, exist_ok=True)
        for stale in module_dir.glob("*.pt"):
            stale.unlink()
        module_dirs[name] = module_dir

    total_saved = {name: 0 for name in module_names}

    # counting pass: how often is each unit called during one sample?
    def _fp_paths(name: str) -> list[str]:
        override = fp_overrides.get(name)
        if override and override["kind"] == "joint_dict":
            return list(override["sources"].values())
        return [override["fp_path"] if override and override["kind"] == "rename" else name]

    call_counts: dict[str, int] = {}
    count_handles = []
    for name in module_names:
        for fp_path in _fp_paths(name):
            def _count(mod, args, output, _key=fp_path):
                call_counts[_key] = call_counts.get(_key, 0) + 1

            count_handles.append(get_module_by_path(fp_inference, fp_path).register_forward_hook(_count))
    if count_handles:
        try:
            with torch.no_grad():
                _run_one_sample(fp_inference, benchmark_root, samples[0], use_pointmap, seed)
        finally:
            for handle in count_handles:
                handle.remove()
    expected_calls = {name: min(call_counts.get(p, 0) for p in _fp_paths(name)) for name in module_names}
    keep_by_name = {name: cached_call_indices(max_calls, max(expected_calls[name], 1)) for name in module_names}
    distinct = sorted({expected_calls[name] for name in module_names})
    print(
        f"[CACHE] calls per sample per unit: {distinct}; caching "
        + ("all" if max_calls is None else f"at most {max_calls}, spread evenly over each unit's calls"),
        flush=True,
    )
    for sample_index, sample in enumerate(samples):
        handles = []
        hooks: list[DiskModuleIOHook] = []
        joint_units: list[tuple[str, dict[str, str]]] = []
        joint_captures: dict[str, dict[str, list]] = {}
        for name in module_names:
            override = fp_overrides.get(name)
            if override and override["kind"] == "joint_dict":
                sources = override["sources"]
                captures = {tag: [] for tag in sources}
                joint_captures[name] = captures
                for tag, fp_path in sources.items():
                    module = get_module_by_path(fp_inference, fp_path)

                    def _capture(mod, args, kwargs, output, _bucket=captures[tag]):
                        _bucket.append((_move_to_cpu(_detach_tree(args)), _move_to_cpu(_detach_tree(output))))

                    handles.append(module.register_forward_hook(_capture, with_kwargs=True))
                joint_units.append((name, sources))
                continue
            fp_path = override["fp_path"] if override and override["kind"] == "rename" else name
            module = get_module_by_path(fp_inference, fp_path)
            hook = DiskModuleIOHook(
                module_name=name,
                module_dir=module_dirs[name],
                sample_id=sample.get("sample_id", str(sample_index)),
                sample_index=sample_index,
                keep=keep_by_name[name],
            )
            handles.append(module.register_forward_hook(hook, with_kwargs=True))
            hooks.append(hook)

        def _mask_hook(mod, args, output, _index=sample_index):
            boundary_masks[_index] = boundary_token_mask(output[0, 0])

        if masks:
            handles.append(ss_decoder.register_forward_hook(_mask_hook))
        try:
            with torch.no_grad():
                _run_one_sample(fp_inference, benchmark_root, sample, use_pointmap, seed)
        finally:
            for handle in handles:
                handle.remove()
            for hook in hooks:
                total_saved[hook.module_name] += hook.saved
            sample_id = sample.get("sample_id", str(sample_index))
            for name, sources in joint_units:
                tags = list(sources.keys())
                captures = joint_captures[name]
                n_calls = min(len(captures[tag]) for tag in tags)
                keep = keep_by_name[name]
                for call_index in range(n_calls):
                    if keep is not None and call_index not in keep:
                        continue
                    # each tag's capture: (args, output); args == (x,) (single
                    # positional tensor -- the c_fc Linear's own input).
                    joint_args = ({tag: captures[tag][call_index][0][0] for tag in tags},)
                    joint_output = {tag: captures[tag][call_index][1] for tag in tags}
                    entry = ReconEntry(joint_args, {}, joint_output)
                    _save_recon_entry(module_dirs[name], name, sample_id, sample_index, call_index, entry)
                    total_saved[name] += 1
        tokens = f" (boundary tokens {int(boundary_masks[sample_index].sum())}/{SS_TOKENS})" if masks else ""
        print(f"[CACHE] sample {sample_index + 1}/{len(samples)} {sample.get('sample_id')} saved{tokens}", flush=True)

    if masks:
        torch.save(
            {"masks": boundary_masks, "samples": [sample.get("sample_id", str(index)) for index, sample in enumerate(samples)]},
            io_cache_path / "boundary_masks.pt",
        )
        print(f"[CACHE] saved boundary masks: {io_cache_path / 'boundary_masks.pt'}", flush=True)
    metadata = {
        "format": "ptq4sam3d_fp_io_cache_v1",
        "num_modules": len(module_names),
        "num_samples": len(samples),
        "max_calls": max_calls,
        "modules": [
            {
                "name": name,
                "dir": str(_module_cache_dir(io_cache_path, name).relative_to(io_cache_path)),
                "entries": total_saved[name],
                "calls_per_sample": expected_calls[name],
                "cached_call_indices": None if keep_by_name[name] is None else sorted(keep_by_name[name]),
            }
            for name in module_names
        ],
        "samples": [sample.get("sample_id", str(index)) for index, sample in enumerate(samples)],
    }
    (io_cache_path / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"[CACHE] saved metadata: {io_cache_path / 'metadata.json'}", flush=True)
    return metadata


def run_reconstruction(
    *,
    quant_inference,
    qconfig,
    io_cache_path,
    module_names: list[str] | None = None,
    recon_weights_path: Path | str | None = None,
    train_missing: bool = True,
    gpr_masks: dict[int, torch.Tensor] | None = None,
):
    """Reconstruct (AdaRound-train) every target module, or only `module_names`
    when sharding the work across processes/GPUs by module instead of by sample.

    `train_missing=False` (the inference stage) turns the call into a pure
    load: every target must already have a checkpoint under
    `recon_weights_path`, otherwise a RuntimeError lists the missing units
    instead of silently training them in-process.

    When `recon_weights_path` is given, each module's hardened weights are saved
    there after training, and re-loaded (skipping training) on any later call
    that encounters an existing checkpoint for that module -- this is what lets
    several module-shard processes run independently and a final "merge" call
    (module_names=None, i.e. the full target list) pick up all their results
    instead of retraining them.

    adaLN_modulation projections are NOT reconstruction targets: they stay
    FP (see quant_model.quantize_sam3d_inference's skip list). The converged
    D_SA / D_MLP of the AdaLN Equivalent Reparameterization are folded into
    their FP weight/bias at the end of this call
    (finalize_adaln_modulation_folds), for every block whose self_attn /
    mlp_shared_cfc are final by then -- so a single sharded wave covers all
    units and the merge pass completes whatever folds the shards could not.

    IMPORTANT, unlike before: `targets` always covers the FULL module list,
    never pre-filtered down to `module_names` -- only which units get
    TRAINED is restricted that way (see `is_selected` below). This is
    required for correctness, not just convenience: finalize_qk_fold,
    finalize_ln_fold and fold_adaln_into_modulation need sibling units'
    state (self_attn's last_folded_D_sa, mlp_shared_cfc's
    last_folded_D_mlp, a cross_attn stream's sibling norm2) that may have
    been produced by a DIFFERENT shard process in an earlier wave -- the
    only way this process can see it is to checkpoint-load every target
    that already has one, including units outside its own `module_names`
    assignment. That checkpoint load now also restores a "reparam
    sidecar" (collect_*_sidecar/apply_*_sidecar below) carrying state
    collect_hardened_weights cannot see: QK-balance's folded gamma, LN
    Equivalent Reparameterization's folded norm2 gamma/beta, and the
    last_folded_D_sa/last_folded_D_mlp values fold_adaln_into_modulation
    needs. A target with neither a checkpoint nor `is_selected=True` is
    simply skipped -- its wave hasn't completed yet, an orchestration
    precondition owned by the CLI's wave sequencing, not re-verified here.
    """
    qconfig = to_namespace(qconfig)
    recon_cfg = getattr(qconfig, "recon", SimpleNamespace())
    summaries = []
    targets = list(iter_reconstruction_modules(quant_inference))
    assert_no_modulation_targets(targets)
    selected = set(module_names) if module_names is not None else None
    print(
        "[RECON] modules:", len(targets),
        "selected for training this call:", len(targets) if selected is None else len(selected),
        flush=True,
    )
    enable_quantization([quant_inference._pipeline.models])

    recon_weights_path = Path(recon_weights_path) if recon_weights_path is not None else None
    if not train_missing:
        missing = [
            name for name, _ in targets
            if recon_weights_path is None or not _recon_checkpoint_path(recon_weights_path, name).exists()
        ]
        if missing:
            raise RuntimeError(
                f"{len(missing)}/{len(targets)} reconstruction units have no checkpoint under "
                f"{recon_weights_path} (e.g. {missing[:3]}); run --stage recon for every module shard first, "
                "or pass --train_missing to train them in this process"
            )

    for index, (name, quant_module) in enumerate(targets):
        is_selected = selected is None or name in selected
        st = time.time()
        quant_module_name = quant_module.__class__.__name__

        cached_weights = load_recon_checkpoint(recon_weights_path, name) if recon_weights_path is not None else None
        if cached_weights is not None:
            sidecar = cached_weights.pop(_REPARAM_SIDECAR_KEY, None)
            applied = apply_hardened_weights(quant_module, cached_weights)
            if sidecar is not None:
                apply_reparam_sidecar_for_unit(quant_inference, name, quant_module, sidecar)
            result = {
                "name": name,
                "quant_module": quant_module_name,
                "optimized": False,
                "loaded_checkpoint": True,
                "applied": applied,
                "time": time.time() - st,
            }
            summaries.append(result)
            print(f"[RECON] {index + 1}/{len(targets)} {name} quant_module={quant_module_name} loaded cached checkpoint (applied={applied})", flush=True)
            continue

        if not is_selected:
            print(f"[RECON] {index + 1}/{len(targets)} {name} skipped (not selected this call, no checkpoint yet)", flush=True)
            continue

        print(f"[RECON] {index + 1}/{len(targets)} {name} quant_module={quant_module_name}", flush=True)
        fp_entries = load_cached_entries(Path(io_cache_path), name)

        result = reconstruction_step_from_fp_cache(
            quant_module, fp_entries, recon_cfg, gpr_masks=gpr_masks if gpr_masks is not None and gpr_unit(name) else None
        )
        print(f"[RECON] done {name} {result}", flush=True)
        result.update({"name": name, "quant_module": quant_module_name, "time": time.time() - st})
        summaries.append(result)

        # Name patterns alone are NOT a safe gate here: iter_reconstruction_modules
        # walks every quantized model in the pipeline, and slat_generator/decoders
        # reuse generic names like "self_attn"/"cross_attn" for plain
        # QuantSparseMultiHeadAttention units that have NONE of the AdaLN/
        # QK-balance/LN reparam attributes -- calling finalize_qk_fold on one
        # would raise (it unconditionally touches qk_enabled). Each branch
        # below additionally checks hasattr for an attribute that's always
        # present on construction for the real (ss_generator-only) reparam
        # classes, never lazily added later (unlike last_folded_D_sa/_mlp,
        # which only exist after a fold has already run once).
        sidecar = None
        if result.get("optimized"):
            if name.endswith(".self_attn") and hasattr(quant_module, "qk_enabled"):
                finalize_qk_fold(quant_module)
                sidecar = collect_self_attn_sidecar(quant_module)
            elif name.endswith(".mlp_shared_cfc") and hasattr(quant_module, "adaln_enabled"):
                sidecar = collect_mlp_shared_cfc_sidecar(quant_module)
            elif ".cross_attn." in name and hasattr(quant_module, "ln_enabled"):
                block_path = _block_root(name)
                stream = name.rsplit(".", 1)[-1]
                block = get_module_by_path(quant_inference, block_path) if block_path else None
                if block is not None:
                    norm2 = block.norm2[stream]
                    finalize_ln_fold(quant_module, norm2)
                    sidecar = collect_cross_attn_sidecar(norm2)

        if recon_weights_path is not None and result.get("optimized"):
            weights = collect_hardened_weights(quant_module)
            if sidecar:
                weights[_REPARAM_SIDECAR_KEY] = sidecar
            save_recon_checkpoint(recon_weights_path, name, weights)
            print(f"[RECON] saved checkpoint for {name} ({len(weights)} tensors)", flush=True)

        del fp_entries
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    folded = finalize_adaln_modulation_folds(quant_inference, targets)
    print(f"[RECON] finalized AdaLN folds into FP adaLN_modulation for {folded} block(s)", flush=True)
    return summaries
