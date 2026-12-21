"""Deployed forms of ss_generator's MOT transformer block and its MLP streams:
quantize-in-producer fusion (README, "What is not deployed yet", item 2).

After `convert_quantized_layers` every linear of the block is an
IntLinearW4A4 that quantizes its own input per token. The block's `_forward`
below produces those codes directly from the residual stream instead:

    norm1 + adaLN(msa) + quantize -> one kernel -> self_attn.to_q / to_k / to_v
    norm2 (affine)     + quantize -> one kernel -> cross_attn.to_q
    norm3 + adaLN(mlp) + quantize -> one kernel -> mlp.c_fc
    gelu_tanh          + quantize -> one kernel -> mlp.c_proj

(kernels/triton_fused.py). The two residual updates inside the block
(`x + self_attn_out * gate_msa`, `x + cross_attn_out`) are fused into the
producer kernel that follows them (`residual_ln_modulate_quantize`: writes
the new residual stream and the next layer's codes in one pass), the last
one (`x + mlp_out * gate_mlp`) is one `gated_residual` kernel. The
self-attention's MultiHeadRMSNorm on Q / K and the (stream, pose) K / V
concatenation are handled inside the integer attention
(`Int8QKAttention.forward_mot`, see qk_quant.py / triton_int8_attn.py).
The MLP path hands the codes straight to the
layers (`IntLinearW4A4.forward_prequantized`). The attention wrappers keep
their original forward, which calls `layer(x)` on a float tensor; the block
pre-fills each projection's shared InputQuantCache with the codes under an
*uninitialized* key tensor of the right shape, so the projections hit the
cache and never read the key. The cache is marked strict for that call: a
miss raises instead of quantizing garbage. The cross-attention context (the
same tensor for all 24 blocks) is quantized once per backbone call through
one InputQuantCache shared by every block's to_k / to_v.

Installed by `install_deployed_blocks` (class swap on the existing module
instances; no parameters change). Only blocks whose quantized linears all run
an integer backend are converted; the residual stream must be fp32 and 3-D
([B, L, C] per stream), which is what ss_generator uses.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from sam3d_objects.model.backbone.tdfy_dit.modules import sparse as sp

from ptq4sam3d.quantization.quant_model import (
    QuantMLPStream,
    QuantMOTMultiHeadSelfAttention,
    QuantMultiHeadAttention,
    QuantSparseFeedForwardNet,
    QuantSparseMultiHeadAttention,
)

from .int_linear import InputQuantCache, IntLinearW4A4
from .kernels.triton_fused import gated_residual, gelu_quantize, ln_modulate_quantize, residual_ln_modulate_quantize

_INTEGER_BACKENDS = ("triton", "cutlass", "int8")


def _is_int_layer(m) -> bool:
    return isinstance(m, IntLinearW4A4) and m.backend in _INTEGER_BACKENDS


class DeployedMLPStream(QuantMLPStream):
    """QuantMLPStream whose GELU is fused with c_proj's input quantization;
    `forward_prequantized` additionally takes c_fc's input as codes."""

    def _gelu_then_proj(self, h: torch.Tensor) -> torch.Tensor:
        c_proj = self.c_proj
        _, offset = c_proj.input_quant_spec()
        h2d = h.reshape(-1, h.shape[-1])
        codes = gelu_quantize(h2d, c_proj.a_qmin, c_proj.a_qmax, c_proj.a_symmetric, offset, rho=c_proj.a_rho, store_offset=c_proj.a_store_offset)
        return c_proj.forward_prequantized(codes, h.shape[:-1])

    def forward_prequantized(self, codes: tuple, lead_shape: tuple) -> torch.Tensor:
        c_fc = self.shared_cfc.c_fc[self.latent_name]
        return self._gelu_then_proj(c_fc.forward_prequantized(codes, lead_shape))

    def forward(self, x):
        h = self.shared_cfc.forward_stream(self.latent_name, x)
        return self._gelu_then_proj(h)


def _prefill(layer: IntLinearW4A4, codes: tuple, like: torch.Tensor) -> torch.Tensor:
    """Store producer-made codes in `layer`'s input cache under a fresh,
    uninitialized key tensor shaped like the float input would be; return
    the key for the wrapper's forward."""
    key = torch.empty_like(like)
    variant, _ = layer.input_quant_spec()
    cache = layer.input_cache
    cache.put(key, layer.input_scale, variant, codes)
    cache.strict = True
    return key


def _release(layer: IntLinearW4A4) -> None:
    cache = layer.input_cache
    cache.key = None
    cache.value = None
    cache.strict = False


def _group_rhos(layers) -> list[float]:
    """The distinct clip ratios of layers reading one producer output, in
    first-seen order (at most three: q / k / v)."""
    rhos: list[float] = []
    for layer in layers:
        if layer.a_rho not in rhos:
            rhos.append(layer.a_rho)
    return rhos


def _prefill_group(layers, codes_by_rho: list, rhos: list[float], like: torch.Tensor) -> torch.Tensor:
    """Pre-fill every layer's cache with the code set of its rho (layers of
    equal rho share one cache, so the same entry is written more than once);
    one key tensor serves them all."""
    key = torch.empty_like(like)
    for layer in layers:
        variant, _ = layer.input_quant_spec()
        cache = layer.input_cache
        cache.put(key, layer.input_scale, variant, codes_by_rho[rhos.index(layer.a_rho)])
        cache.strict = True
    return key


def _release_group(layers) -> None:
    for layer in layers:
        _release(layer)


class DeployedMOTBlock(nn.Module):
    """`_forward` of MOTModulatedTransformerCrossBlock with the producers of
    every quantized linear's input fused with its quantization. Installed by
    class swap: `block.__class__ = type("...", (DeployedMOTBlock, type(block)), {})`
    is not needed because this class only overrides `_forward`; see
    install_deployed_blocks."""

    def _forward(self, x: dict, mod: torch.Tensor, context: torch.Tensor):
        if self.share_mod:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=1)
        else:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(mod).chunk(6, dim=1)
        sa: QuantMOTMultiHeadSelfAttention = self.self_attn

        # --- self-attention: norm1 + modulate -> codes for to_q / to_k / to_v
        #     (one pass; one code set per distinct rho among the three) ---
        keys = {}
        for name, xs in x.items():
            layers = [sa.to_q[name], sa.to_k[name], sa.to_v[name]]
            layer = layers[0]
            _, offset = layer.input_quant_spec()
            rhos = _group_rhos(layers)
            codes = ln_modulate_quantize(
                xs, self.norm1[name].eps, layer.a_qmin, layer.a_qmax, layer.a_symmetric, offset,
                mod_scale=scale_msa, mod_shift=shift_msa, rho=rhos, store_offset=layer.a_store_offset,
            )
            keys[name] = _prefill_group(layers, codes, rhos, xs)
        h = sa(keys)
        for name in x:
            _release_group([sa.to_q[name], sa.to_k[name], sa.to_v[name]])

        # --- residual (gated) + cross-attention: norm2 (affine) -> codes for to_q;
        #     context codes shared across blocks (per rho) ---
        x_new, h2 = {}, {}
        for name, xs in x.items():
            ca: QuantMultiHeadAttention = self.cross_attn[name]
            layer = ca.to_q
            norm = self.norm2[name]
            _, offset = layer.input_quant_spec()
            x_new[name], codes = residual_ln_modulate_quantize(
                xs, h[name], gate_msa, norm.eps, layer.a_qmin, layer.a_qmax, layer.a_symmetric, offset,
                weight=norm.weight, bias=norm.bias, rho=layer.a_rho, store_offset=layer.a_store_offset,
            )
            key = _prefill(layer, codes, xs)
            h2[name] = ca(key, context)
            _release(layer)
        x, h = x_new, h2

        # --- residual + MLP: norm3 + modulate -> codes for c_fc; gelu -> codes for c_proj ---
        x_new, h3 = {}, {}
        for name, xs in x.items():
            mlp: DeployedMLPStream = self.mlp[name]
            c_fc = mlp.shared_cfc.c_fc[name]
            _, offset = c_fc.input_quant_spec()
            x_new[name], codes = residual_ln_modulate_quantize(
                xs, h[name], None, self.norm3[name].eps, c_fc.a_qmin, c_fc.a_qmax, c_fc.a_symmetric, offset,
                mod_scale=scale_mlp, mod_shift=shift_mlp, rho=c_fc.a_rho, store_offset=c_fc.a_store_offset,
            )
            h3[name] = mlp.forward_prequantized(codes, xs.shape[:-1])
        x, h = x_new, h3
        return {name: gated_residual(x[name], h[name], gate_mlp) for name in x}


# --------------------------------------------------------------------------- #
# sparse blocks: slat_generator (ModulatedSparseTransformerCrossBlock) and the
# Gaussian / mesh decoders (SparseTransformerBlock). Same fusions on sparse
# feats [N, C] (fp16 streams: the kernels reproduce LayerNorm32's cast and the
# fp16 modulation / residual roundings); the batch of every row comes from
# coords[:, 0] instead of row // L.
# --------------------------------------------------------------------------- #
class DeployedSparseFFN(QuantSparseFeedForwardNet):
    """QuantSparseFeedForwardNet with the GELU fused into c_proj's input
    quantization; `forward_prequantized` takes c_fc's input as codes."""

    def _gelu_then_proj(self, h_feats: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        c_proj = self.c_proj
        _, offset = c_proj.input_quant_spec()
        codes = gelu_quantize(h_feats, c_proj.a_qmin, c_proj.a_qmax, c_proj.a_symmetric, offset, rho=c_proj.a_rho, store_offset=c_proj.a_store_offset)
        return c_proj.forward_prequantized(codes, h_feats.shape[:-1], out_dtype)

    def forward_prequantized(self, codes: tuple, like, out_dtype: torch.dtype):
        """`like`: the SparseTensor whose feats the codes were made from."""
        h = self.c_fc.forward_prequantized(codes, (like.feats.shape[0],), out_dtype)
        return like.replace(self._gelu_then_proj(h, out_dtype))

    def forward(self, x):
        h = self.c_fc(x)
        return x.replace(self._gelu_then_proj(h.feats, h.feats.dtype))


class DeployedSparseAttention(QuantSparseMultiHeadAttention):
    """QuantSparseMultiHeadAttention whose full attention, for a single
    sequence (batch size 1: every sample of the inference pipeline), calls
    the dense flash kernel without a mask. The sparse backends express the
    batch as a block-diagonal mask; for one sequence that mask is all-pass,
    and the sdpa fallback still materializes it as an [N, N] additive tensor
    (288 MB at 12k tokens) and runs the mem-efficient kernel against it --
    2.4x the flash time. Same attention, same inputs, flash numerics (what
    the xformers backend computes for one sequence too). Batches of several
    sequences take the original path. The graphed slat blocks (graph.py)
    need this path as well: the backends' mask construction copies host
    tensors to the device, which is not permitted during capture."""

    single_sequence_flash = True  # class switch for the ablation / numerics check

    @staticmethod
    def _flash(q_feats: torch.Tensor, k_feats: torch.Tensor, v_feats: torch.Tensor) -> torch.Tensor:
        # [T, H, C] -> [1, H, T, C]
        q_, k_, v_ = (t.unsqueeze(0).transpose(1, 2) for t in (q_feats, k_feats, v_feats))
        return F.scaled_dot_product_attention(q_, k_, v_).transpose(1, 2).squeeze(0)

    def _full_attention(self, q, k, v):
        if self.single_sequence_flash and isinstance(q, sp.SparseTensor) and q.shape[0] == 1:
            if isinstance(k, sp.SparseTensor):  # self-attention
                if k.shape[0] == 1:
                    return q.replace(self._flash(q.feats, k.feats, v.feats))
            elif k.shape[0] == 1:  # cross-attention: k / v dense [1, L, H, C]
                return q.replace(self._flash(q.feats, k[0], v[0]))
        return super()._full_attention(q, k, v)


def _sparse_producer_args(x, norm):
    """kwargs shared by the sparse producers: the per-row batch index and the
    LayerNorm's affine parameters when it has them."""
    kw = {"batch_index": x.coords[:, 0]}
    if norm.weight is not None:
        kw["weight"] = norm.weight
        kw["bias"] = norm.bias
    return kw


class DeployedModulatedSparseCrossBlock(nn.Module):
    """`_forward` of ModulatedSparseTransformerCrossBlock (slat_generator) with
    fused producers / residuals, see DeployedMOTBlock."""

    def _forward(self, x, mod: torch.Tensor, context: torch.Tensor):
        if self.share_mod:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=1)
        else:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(mod).chunk(6, dim=1)
        sa: QuantSparseMultiHeadAttention = self.self_attn
        ca: QuantSparseMultiHeadAttention = self.cross_attn
        feats = x.feats
        out_dtype = sa.to_q._out_dtype(feats)

        layers = [sa.to_q, sa.to_k, sa.to_v]
        layer = sa.to_q
        _, offset = layer.input_quant_spec()
        rhos = _group_rhos(layers)
        codes = ln_modulate_quantize(
            feats, self.norm1.eps, layer.a_qmin, layer.a_qmax, layer.a_symmetric, offset,
            mod_scale=scale_msa, mod_shift=shift_msa, rho=rhos, store_offset=layer.a_store_offset, **_sparse_producer_args(x, self.norm1),
        )
        key = _prefill_group(layers, codes, rhos, feats)
        h = sa(x.replace(key))
        _release_group(layers)

        layer = ca.to_q
        _, offset = layer.input_quant_spec()
        feats, codes = residual_ln_modulate_quantize(
            feats, h.feats, gate_msa, self.norm2.eps, layer.a_qmin, layer.a_qmax, layer.a_symmetric, offset,
            rho=layer.a_rho, store_offset=layer.a_store_offset, **_sparse_producer_args(x, self.norm2),
        )
        x = x.replace(feats)
        key = _prefill(layer, codes, feats)
        h = ca(x.replace(key), context)
        _release(layer)

        mlp: DeployedSparseFFN = self.mlp
        c_fc = mlp.c_fc
        _, offset = c_fc.input_quant_spec()
        feats, codes = residual_ln_modulate_quantize(
            feats, h.feats, None, self.norm3.eps, c_fc.a_qmin, c_fc.a_qmax, c_fc.a_symmetric, offset,
            mod_scale=scale_mlp, mod_shift=shift_mlp, rho=c_fc.a_rho, store_offset=c_fc.a_store_offset, **_sparse_producer_args(x, self.norm3),
        )
        x = x.replace(feats)
        h = mlp.forward_prequantized(codes, x, out_dtype)
        return x.replace(gated_residual(feats, h.feats, gate_mlp, batch_index=x.coords[:, 0]))


class DeployedSparseBlock(nn.Module):
    """`_forward` of SparseTransformerBlock (the Gaussian / mesh decoders):
    LayerNorm -> attention -> residual, LayerNorm -> FFN -> residual, fused."""

    def _forward(self, x):
        attn: QuantSparseMultiHeadAttention = self.attn
        feats = x.feats
        out_dtype = attn.to_q._out_dtype(feats)

        layers = [attn.to_q, attn.to_k, attn.to_v]
        layer = attn.to_q
        _, offset = layer.input_quant_spec()
        rhos = _group_rhos(layers)
        codes = ln_modulate_quantize(
            feats, self.norm1.eps, layer.a_qmin, layer.a_qmax, layer.a_symmetric, offset, rho=rhos, store_offset=layer.a_store_offset, **_sparse_producer_args(x, self.norm1)
        )
        key = _prefill_group(layers, codes, rhos, feats)
        h = attn(x.replace(key))
        _release_group(layers)

        mlp: DeployedSparseFFN = self.mlp
        c_fc = mlp.c_fc
        _, offset = c_fc.input_quant_spec()
        feats, codes = residual_ln_modulate_quantize(
            feats, h.feats, None, self.norm2.eps, c_fc.a_qmin, c_fc.a_qmax, c_fc.a_symmetric, offset,
            rho=c_fc.a_rho, store_offset=c_fc.a_store_offset, **_sparse_producer_args(x, self.norm2),
        )
        x = x.replace(feats)
        h = mlp.forward_prequantized(codes, x, out_dtype)
        return x.replace(gated_residual(feats, h.feats, None, batch_index=x.coords[:, 0]))


def _qkv_ready(layers, what: str) -> str | None:
    """q / k / v read one producer output: all integer IntLinears with a cache
    (shared per rho by convert.share_input_quantization), the same quantizer
    spec apart from rho, no live input scale."""
    for tag, layer in zip(("q", "k", "v"), layers):
        if not _is_int_layer(layer):
            return f"{what}.to_{tag} is not an integer IntLinear"
        if layer.input_cache is None:
            return f"{what}.to_{tag} has no input cache"
        if layer.input_scale is not None:
            return f"{what}.to_{tag} has a live input scale"
    if len({(l.a_qmin, l.a_qmax, l.a_symmetric, l.a_store_offset, l.input_quant_spec()[1]) for l in layers}) != 1:
        return f"{what} q/k/v quantize their input differently"
    return None


def _sparse_attn_ready(unit, what: str) -> str | None:
    if not isinstance(unit, QuantSparseMultiHeadAttention):
        return f"{what} is not the quantized sparse attention wrapper"
    if getattr(unit, "_type", "self") == "self":
        return _qkv_ready([unit.to_q, unit.to_k, unit.to_v], what)
    if not _is_int_layer(unit.to_q):
        return f"{what}.to_q is not an integer IntLinear"
    if unit.to_q.input_cache is None:
        return f"{what}.to_q has no input cache"
    if unit.to_q.input_scale is not None:
        return f"{what}.to_q has a live input scale"
    return None


def _sparse_ffn_ready(mlp, what: str) -> str | None:
    if not isinstance(mlp, QuantSparseFeedForwardNet):
        return f"{what} is not QuantSparseFeedForwardNet"
    if not _is_int_layer(mlp.c_fc) or not _is_int_layer(mlp.c_proj):
        return f"{what} c_fc / c_proj are not integer IntLinears"
    if not (isinstance(mlp.act, nn.GELU) and mlp.act.approximate == "tanh"):
        return f"{what} activation is {mlp.act}, fused kernel implements GELU(approximate='tanh')"
    return None


def _sparse_cross_block_ready(block) -> str | None:
    for unit, what in ((block.self_attn, "self_attn"), (block.cross_attn, "cross_attn")):
        r = _sparse_attn_ready(unit, what)
        if r:
            return r
    r = _sparse_ffn_ready(block.mlp, "mlp")
    if r:
        return r
    if getattr(block, "use_checkpoint", False):
        return "use_checkpoint"
    return None


def _sparse_block_ready(block) -> str | None:
    r = _sparse_attn_ready(block.attn, "attn")
    if r:
        return r
    r = _sparse_ffn_ready(block.mlp, "mlp")
    if r:
        return r
    if getattr(block, "use_checkpoint", False):
        return "use_checkpoint"
    return None


def _block_ready(block) -> str | None:
    """None if the block can take the fused forward, else the reason."""
    sa = getattr(block, "self_attn", None)
    if not isinstance(sa, QuantMOTMultiHeadSelfAttention):
        return "self_attn is not the quantized MOT wrapper"
    for name in sa.to_q.keys():
        r = _qkv_ready([sa.to_q[name], sa.to_k[name], sa.to_v[name]], f"self_attn.{name}")
        if r:
            return r
        if bool(sa.adaln_enabled):
            return "self_attn adaln still live"
        if block.norm1[name].weight is not None or block.norm3[name].weight is not None:
            return "norm1 / norm3 expected without affine parameters"
        if block.norm2[name].weight is None:
            return "norm2 expected with affine parameters"
        ca = block.cross_attn[name]
        if not isinstance(ca, QuantMultiHeadAttention) or not _is_int_layer(ca.to_q):
            return f"cross_attn.{name}.to_q is not an integer IntLinear"
        if ca.to_q.input_cache is None:
            return f"cross_attn.{name}.to_q has no input cache"
        if ca.to_q.input_scale is not None or bool(getattr(ca, "ln_enabled", False)):
            return "live D_CA on cross_attn (not folded)"
        mlp = block.mlp[name]
        if not isinstance(mlp, QuantMLPStream):
            return f"mlp.{name} is not QuantMLPStream"
        if bool(mlp.shared_cfc.adaln_enabled):
            return "mlp adaln still live"
        c_fc = mlp.shared_cfc.c_fc[name]
        if not _is_int_layer(c_fc) or not _is_int_layer(mlp.c_proj):
            return f"mlp.{name} c_fc / c_proj are not integer IntLinears"
        act = mlp.act
        if not (isinstance(act, nn.GELU) and act.approximate == "tanh"):
            return f"mlp.{name} activation is {act}, fused kernel implements GELU(approximate='tanh')"
    if getattr(block, "use_checkpoint", False):
        return "use_checkpoint"
    return None


def install_deployed_blocks(root: nn.Module) -> tuple[list[str], list[tuple[str, str]]]:
    """Swap every ready MOT block of `root` to the fused forward (and its MLP
    streams to DeployedMLPStream). Returns (converted block names,
    skipped (name, reason))."""
    from sam3d_objects.model.backbone.tdfy_dit.modules.sparse.transformer.blocks import SparseTransformerBlock
    from sam3d_objects.model.backbone.tdfy_dit.modules.sparse.transformer.modulated import ModulatedSparseTransformerCrossBlock
    from sam3d_objects.model.backbone.tdfy_dit.modules.transformer.modulated import MOTModulatedTransformerCrossBlock

    converted: list[str] = []
    skipped: list[tuple[str, str]] = []
    for name, block in list(root.named_modules()):
        if isinstance(block, (DeployedMOTBlock, DeployedModulatedSparseCrossBlock, DeployedSparseBlock)):
            continue
        if isinstance(block, MOTModulatedTransformerCrossBlock):
            ready, mixin = _block_ready, DeployedMOTBlock
        elif isinstance(block, ModulatedSparseTransformerCrossBlock):
            ready, mixin = _sparse_cross_block_ready, DeployedModulatedSparseCrossBlock
        elif isinstance(block, SparseTransformerBlock):
            ready, mixin = _sparse_block_ready, DeployedSparseBlock
        else:
            continue
        reason = ready(block)
        if reason is not None:
            skipped.append((name or "<root>", reason))
            continue
        if mixin is DeployedMOTBlock:
            for stream in block.mlp.values():
                if not isinstance(stream, DeployedMLPStream):
                    stream.__class__ = DeployedMLPStream
        elif not isinstance(block.mlp, DeployedSparseFFN):
            block.mlp.__class__ = DeployedSparseFFN
        if mixin is not DeployedMOTBlock:
            units = (block.self_attn, block.cross_attn) if mixin is DeployedModulatedSparseCrossBlock else (block.attn,)
            for unit in units:
                if type(unit) is QuantSparseMultiHeadAttention:
                    unit.__class__ = DeployedSparseAttention
        block.__class__ = type("Deployed" + type(block).__name__, (mixin, type(block)), {})
        converted.append(name or "<root>")
    return converted, skipped
