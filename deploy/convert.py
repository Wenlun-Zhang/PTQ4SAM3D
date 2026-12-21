"""Convert a (calibrated / reconstructed) fake-quant model into the deployed
integer model by swapping every supported QuantizedLayer for IntLinearW4A4.

Supported: QuantizedLayer wrapping QLinear or QSparseLinear whose activation
quantizer is DynamicPerTokenFakeQuantize and whose 4-bit weight quantizer has
been calibrated (per-channel scale) -- that is every quantized layer of
the pipeline (the 3-D convolutions are not quantized; they run as the
original FP modules). Attention: by
default (`attention="int8"`) every dense attention wrapper gets an
Int8QKAttention (qk_quant.py) -- Q / K quantized to integer codes and the
integer-Q K^T flash kernel -- so that every quantized operator of the deployed
model runs on integer hardware. `attention="simulated"` instead keeps the FP
flash kernel and only fuses the Q/K fake quantizers (ablation: attention at
FP speed with dequantized fp16 Q/K).

Live diagonal reparameterizations (D_SA / D_MLP on ss_generator's self_attn
and mlp_shared_cfc, D_CA on its cross_attn) are folded here: the QuantizedLayer
is exported with weight W/D and the IntLinear multiplies its input by D
before quantization, exactly what _apply_linear_with_shared_d computed, and
the unit's adaln_enabled / ln_enabled flag is cleared so its forward takes the
plain `layer(x)` path.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ptq4sam3d.quantization.fake_quant import DynamicPerTokenFakeQuantize
from ptq4sam3d.quantization.quantized_module import QLinear, QSparseLinear, QuantizedLayer

from .int_linear import InputQuantCache, IntLinearW4A4


def _set_by_path(root: nn.Module, path: str, new: nn.Module) -> None:
    parent_path, _, child = path.rpartition(".")
    parent = root.get_submodule(parent_path) if parent_path else root
    if isinstance(parent, (nn.Sequential, nn.ModuleList)):
        parent[int(child)] = new
    elif isinstance(parent, nn.ModuleDict):
        parent[child] = new
    else:
        setattr(parent, child, new)


def _fold_live_reparams(root: nn.Module) -> dict[int, torch.Tensor]:
    """Return {id(QuantizedLayer): D} for every layer currently fed through a
    live D reparameterization, and switch those units to the plain path."""
    folded: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for unit in root.modules():
            if getattr(unit, "adaln_enabled", None) is not None and bool(unit.adaln_enabled):
                if hasattr(unit, "log_D_sa"):
                    D = torch.exp(unit.log_D_sa.detach())
                    for proj in (unit.to_q, unit.to_k, unit.to_v):
                        for layer in proj.values():
                            folded[id(layer)] = D
                    unit.log_D_sa.data.zero_()
                elif hasattr(unit, "log_D_mlp"):
                    D = torch.exp(unit.log_D_mlp.detach())
                    for layer in unit.c_fc.values():
                        folded[id(layer)] = D
                    unit.log_D_mlp.data.zero_()
                unit.adaln_enabled = torch.tensor(False, device=unit.adaln_enabled.device)
            if getattr(unit, "ln_enabled", None) is not None and bool(unit.ln_enabled):
                D = torch.exp(unit.log_D_ca.detach())
                folded[id(unit.to_q)] = D
                unit.log_D_ca.data.zero_()
                unit.ln_enabled = torch.tensor(False, device=unit.ln_enabled.device)
    return folded


_HOST_FLAGS = ("adaln_enabled", "ln_enabled", "qk_enabled")


def _flags_to_host(root: nn.Module) -> int:
    """Move the units' bool switch buffers to the CPU. `if not self.adaln_enabled`
    on a CUDA bool tensor is a device-to-host synchronization at every call
    (five per MOT block, ~120 per backbone call: the GPU queue drains each
    time), and it makes the backbone uncapturable in a CUDA graph (graph.py).
    The values never change on the deployed model. Returns the count moved."""
    moved = 0
    for m in root.modules():
        for name in _HOST_FLAGS:
            buf = m._buffers.get(name)
            if buf is not None and buf.is_cuda:
                m._buffers[name] = buf.detach().cpu()
                moved += 1
    return moved


def share_input_quantization(root: nn.Module) -> int:
    """Give the q/k/v projections of every attention module one
    InputQuantCache, so the input they all read is quantized once per call
    instead of three times. Cross-attention k/v of ALL modules under `root`
    share a single cache: they read the same context tensor (ss_generator's
    image condition is identical for its 24 blocks), so it is quantized once
    per backbone call. Cross-attention to_q gets a cache of its own so a
    deployed block (block.py) can pre-fill it. Bit-identical results.

    Codes depend on the clip ratio, so sharing is per rho: projections with
    different rho (GPR's shape stream, where q / k / v each trained
    their own) get separate caches -- a deployed block then emits one code
    set per rho from a single producer pass. Returns the number of caches
    shared by more than one layer."""
    groups = 0
    context_caches: dict[float, InputQuantCache] = {}
    for unit in root.modules():
        if not all(hasattr(unit, a) for a in ("to_q", "to_k", "to_v")):
            continue
        cross = getattr(unit, "_type", "self") == "cross"
        if isinstance(unit.to_q, nn.ModuleDict):  # per-latent projections (QuantMOTMultiHeadSelfAttention)
            candidates = [[unit.to_q[k], unit.to_k[k], unit.to_v[k]] for k in unit.to_q.keys()]
        elif not cross:
            candidates = [[unit.to_q, unit.to_k, unit.to_v]]
        else:  # cross-attention: k and v read the context, q reads x
            candidates = [[unit.to_k, unit.to_v]]
            if isinstance(unit.to_q, IntLinearW4A4):
                unit.to_q.input_cache = InputQuantCache()
        for members in candidates:
            if not all(isinstance(m, IntLinearW4A4) for m in members):
                continue
            by_rho: dict[float, list[IntLinearW4A4]] = {}
            for m in members:
                by_rho.setdefault(m.a_rho, []).append(m)
            for rho, same in by_rho.items():
                cache = context_caches.setdefault(rho, InputQuantCache()) if cross else InputQuantCache()
                for m in same:
                    m.input_cache = cache
                if len(same) > 1 or cross:
                    groups += 1
    return groups


def convert_quantized_layers(
    root: nn.Module,
    backend: str = "triton",
    verbose: bool = True,
    share_inputs: bool = True,
    attention: str = "int8",
    fuse_producers: bool = True,
) -> dict:
    """In-place conversion. Returns {"root": root (a new module if `root`
    itself was a QuantizedLayer), "converted": [names], "skipped": [(name, reason)],
    "attention": [names of attention wrappers / Q-K quantizers converted],
    "blocks": [names of MOT blocks given the fused forward]}.
    `attention`: "int8" (integer Q K^T kernel, default), "simulated" (fused
    Q/K fake quantizers + FP flash kernel) or "none" (leave attention as is).
    `fuse_producers`: quantize-in-producer fusion of ss_generator's MOT blocks
    (block.py; needs share_inputs and an integer backend)."""
    folded = _fold_live_reparams(root)
    targets = [(name, m) for name, m in root.named_modules() if isinstance(m, QuantizedLayer)]
    converted: list[str] = []
    skipped: list[tuple[str, str]] = []
    new_root = root
    for name, layer in targets:
        qlin = layer.module
        if not isinstance(qlin, (QLinear, QSparseLinear)):
            skipped.append((name, f"wraps {type(qlin).__name__}"))
            continue
        aq = layer.layer_pre_act_fake_quantize
        if not isinstance(aq, DynamicPerTokenFakeQuantize):
            skipped.append((name, f"activation quantizer {type(aq).__name__}"))
            continue
        if not aq.fake_quant_enabled or not qlin.weight_fake_quant.fake_quant_enabled:
            skipped.append((name, "quantization not enabled on this layer"))
            continue
        try:
            new = IntLinearW4A4.from_quantized_layer(layer, input_scale=folded.get(id(layer)), backend=backend)
        except Exception as exc:  # calibrated-shape problems etc.
            skipped.append((name, f"{type(exc).__name__}: {exc}"))
            continue
        new = new.to(qlin.weight.device)
        if name == "":
            new_root = new
        else:
            _set_by_path(root, name, new)
        converted.append(name or "<root>")
    groups = share_input_quantization(new_root) if share_inputs else 0
    from .qk_quant import convert_attention

    qk_converted, qk_skipped = convert_attention(new_root, attention)
    skipped.extend(qk_skipped)
    blocks_converted: list[str] = []
    if fuse_producers and share_inputs and backend in ("triton", "cutlass", "int8"):
        from .block import install_deployed_blocks

        blocks_converted, blocks_skipped = install_deployed_blocks(new_root)
        skipped.extend(blocks_skipped)
    _flags_to_host(new_root)
    attn_msg = {
        "int8": f"{len(qk_converted)} attention op(s) on the integer QK^T kernel",
        "simulated": f"{len(qk_converted)} attention Q/K quantizer(s) fused (FP flash kernel)",
        "fp": f"{len(qk_converted)} attention Q/K quantizer(s) switched OFF (FP attention; speed ablation, not the quantized model)",
        "none": "attention left as is",
    }[attention]
    if verbose:
        fallbacks: dict[str, int] = {}
        for m in new_root.modules():
            if isinstance(m, IntLinearW4A4) and m.backend != backend:
                fallbacks[m.backend] = fallbacks.get(m.backend, 0) + 1
        fb = "".join(f", {n} on {b} (alignment fallback)" for b, n in fallbacks.items())
        print(
            f"[DEPLOY] converted {len(converted)} QuantizedLayer(s) to IntLinearW4A4 ({backend}{fb}); skipped {len(skipped)}; "
            f"{groups} shared-input group(s); {attn_msg}; {len(blocks_converted)} MOT block(s) with fused producers",
            flush=True,
        )
        reasons: dict[str, int] = {}
        for _, r in skipped:
            key = r.split(":")[0]
            reasons[key] = reasons.get(key, 0) + 1
        for r, n in sorted(reasons.items(), key=lambda kv: -kv[1]):
            print(f"[DEPLOY]   skipped {n:4d}  {r}", flush=True)
    return {"root": new_root, "converted": converted, "skipped": skipped, "attention": qk_converted, "blocks": blocks_converted}


def set_backend(root: nn.Module, backend: str) -> int:
    n = 0
    for m in root.modules():
        if isinstance(m, IntLinearW4A4):
            m.set_backend(backend)
            n += 1
    return n
