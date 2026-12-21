from __future__ import annotations

from fnmatch import fnmatch
import math
import os
from types import SimpleNamespace

os.environ.setdefault("LIDRA_SKIP_INIT", "true")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from torch.utils import _pytree

from sam3d_objects.model.backbone.tdfy_dit.modules import sparse as sp
from sam3d_objects.model.backbone.tdfy_dit.modules.attention.full_attn import (
    scaled_dot_product_attention,
)
from sam3d_objects.model.backbone.tdfy_dit.modules.attention.modules import (
    MOTMultiHeadSelfAttention,
    MultiHeadAttention,
)
from sam3d_objects.model.backbone.tdfy_dit.modules.sparse.attention.modules import (
    SparseMultiHeadAttention,
)
from sam3d_objects.model.backbone.tdfy_dit.modules.sparse.attention.full_attn import (
    sparse_scaled_dot_product_attention,
)
from sam3d_objects.model.backbone.tdfy_dit.modules.sparse.attention.serialized_attn import (
    sparse_serialized_scaled_dot_product_self_attention,
)
from sam3d_objects.model.backbone.tdfy_dit.modules.sparse.attention.windowed_attn import (
    sparse_windowed_scaled_dot_product_self_attention,
)
from sam3d_objects.model.backbone.tdfy_dit.modules.sparse.linear import SparseLinear
from sam3d_objects.model.backbone.tdfy_dit.modules.sparse.transformer.blocks import (
    SparseFeedForwardNet,
)
from sam3d_objects.model.backbone.tdfy_dit.models.mm_latent import Latent
from sam3d_objects.model.backbone.tdfy_dit.models.structured_latent_flow import (
    SparseResBlock3d,
)

from .quantized_module import (
    QUANTIZABLE_TYPES,
    Quantizer,
    QuantizedBlock,
    QuantizedLayer,
    to_namespace,
)


def _matches_any(name: str, patterns: list[str]) -> bool:
    return any(fnmatch(name, pattern) for pattern in patterns)


def _child_prefix(prefix: str, name: str) -> str:
    return name if not prefix else f"{prefix}.{name}"


def _set_child(module: nn.Module, child_name: str, child: nn.Module) -> None:
    if isinstance(module, (nn.Sequential, nn.ModuleList)):
        module[int(child_name)] = child
    elif isinstance(module, nn.ModuleDict):
        module[child_name] = child
    else:
        setattr(module, child_name, child)


class QuantizedBlockBase(QuantizedBlock):
    block_kind = "generic"

    def __init__(self):
        super().__init__()
        # When True, iter_reconstruction_modules (recon.py) yields this
        # block's direct QuantizedLayer children as INDEPENDENT reconstruction
        # units instead of treating the whole block as one atomic unit.
        # Default False reproduces the original always-atomic behavior for
        # every existing block; ss_generator's per-stream MLP wrapper opts in
        # (see QuantMLPStream, built by _build_ss_generator_shared_mlp).
        self.recon_split_children = False


class QuantMLP(QuantizedBlockBase):
    block_kind = "mlp"

    def __init__(self, org_module: nn.Module, w_qconfig=None, a_qconfig=None):
        super().__init__()
        if hasattr(org_module, "frequency_embedding_size"):
            self.frequency_embedding_size = org_module.frequency_embedding_size
            self.is_timestep_embedder = True
            mlp = org_module.mlp
        elif isinstance(org_module, nn.Sequential):
            self.is_timestep_embedder = False
            mlp = org_module
        elif hasattr(org_module, "mlp"):
            self.is_timestep_embedder = False
            mlp = org_module.mlp
        else:
            self.is_timestep_embedder = False
            mlp = org_module
        self.c_fc = self._quantize_linear_like(mlp[0], w_qconfig, a_qconfig)
        self.act = mlp[1]
        self.c_proj = self._quantize_linear_like(mlp[2], w_qconfig, a_qconfig)

    @staticmethod
    def _quantize_linear_like(module: nn.Module, w_qconfig, a_qconfig) -> nn.Module:
        if isinstance(module, (SparseLinear, nn.Linear)):
            return QuantizedLayer(module, None, w_qconfig, a_qconfig)
        return module

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(
            -np.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32)
            / half
        ).to(device=t.device)
        t = t[:, None].float()
        args = t * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
            )
        return embedding

    def forward(self, x):
        if self.is_timestep_embedder:
            t = x
            if t.ndim == 0:
                t = t.unsqueeze(0)
            h = self.timestep_embedding(t, self.frequency_embedding_size)
        else:
            h = x
        h = self.act(self.c_fc(h))
        return self.c_proj(h)


def _apply_linear_with_shared_d(layer: QuantizedLayer, x: torch.Tensor, D: torch.Tensor) -> torch.Tensor:
    """Apply a QuantizedLayer wrapping a Linear with a SHARED diagonal D
    reparameterization folded in on the fly: x*D into the activation
    quantizer, each weight INPUT (column) divided by D into the weight
    quantizer -- FP-exact, and mathematically identical to `layer(x)` when
    D is all-ones. Shared by the Self-Attention and MLP AdaLN Equivalent
    Reparameterization schemes, both of which fold
    the SAME way at the SAME point (the shared stream's input activation).

    D is applied here rather than hard-folded into the stored weight so it
    stays a live, differentiable nn.Parameter the caller can keep refining
    by gradient descent through reconstruction (see each caller's
    enable_adaln_* method)."""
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


class QuantMLPSharedCFC(QuantizedBlockBase):
    """ss_generator's dual-stream MLP input projection (c_fc), owned as ONE
    joint reconstruction unit shared by the Shape and Pose streams.

    Both streams' c_fc read from the SAME AdaLN MLP modulation row (MLP
    AdaLN Equivalent Reparameterization), which is why their reconstruction must be co-owned here instead of split
    across the two streams' independent QuantMLPStream wrappers -- this is
    the atomic unit the shared D_MLP diagonal attaches to. Each stream's own
    weight-rounding stays fully independent (two separate AdaRoundFakeQuantize
    instances); only the reconstruction UNIT and D_MLP are shared.

    Registered exactly once, directly on the transformer block (see
    `_build_ss_generator_shared_mlp`), and referenced -- not re-registered --
    by both streams' QuantMLPStream so it is never double-discovered or
    double-reconstructed.
    """

    block_kind = "mlp_shared_cfc"

    def __init__(self, c_fc_shape: nn.Module, c_fc_pose: nn.Module, w_qconfig=None, a_qconfig=None):
        super().__init__()
        self.c_fc = nn.ModuleDict(
            {
                "shape": QuantizedLayer(c_fc_shape, None, w_qconfig, a_qconfig),
                "6drotation_normalized": QuantizedLayer(c_fc_pose, None, w_qconfig, a_qconfig),
            }
        )
        # Dotted paths to each stream's PRE-GELU c_fc Linear on the PLAIN
        # (unquantized) FP reference model -- this unit has no literal
        # counterpart there, so build_fp_io_cache (recon.py) hooks these two
        # real paths directly and merges their captures into one joint
        # {stream: tensor} cache entry instead of hooking this module itself.
        self.fp_sources: dict[str, str] | None = None
        # MLP AdaLN Equivalent Reparameterization: ONE shared diagonal D_MLP
        # across both streams, same fold as D_SA (see
        # _apply_linear_with_shared_d) -- log_D_mlp=0 (D_MLP=Identity) and
        # adaln_enabled=False reproduce the original computation exactly.
        # A registered BUFFER (not a plain python bool): a plain attribute is
        # silently absent from state_dict(), so a multi-GPU module-sharded
        # recon process loading a shared calibrated_state_path would get the
        # correct log_D_mlp VALUE but this flag would stay at its freshly-
        # constructed default (False) -- D looks calibrated but is silently
        # inactive. Buffer status makes save/load always carry both together.
        self.register_buffer("adaln_enabled", torch.tensor(False))
        in_features = c_fc_shape.weight.shape[1]
        self.log_D_mlp = nn.Parameter(torch.zeros(in_features), requires_grad=False)

    def enable_adaln_mlp(self, D_init: torch.Tensor, learnable: bool = True) -> None:
        """Activate the MLP AdaLN Equivalent Reparameterization with the
        given calibrated D_MLP (shape (in_features,)), marked learnable by
        default for later gradient refinement during reconstruction."""
        with torch.no_grad():
            self.log_D_mlp.data = torch.log(D_init).to(
                device=self.log_D_mlp.device, dtype=self.log_D_mlp.dtype
            )
        self.log_D_mlp.requires_grad_(learnable)
        self.adaln_enabled = torch.tensor(True, device=self.adaln_enabled.device)

    def reparam_parameters(self) -> list[nn.Parameter]:
        """Live reparameterization-diagonal parameter(s) currently active on
        this module, for recon.py's collect_reconstruction_parameters to
        optimize in their OWN parameter group (lr_d) -- separate from
        AdaRound rounding (lr_w). Common interface shared by every D-holding
        class (QuantMOTMultiHeadSelfAttention, QuantMLPSharedCFC,
        QuantMultiHeadAttention) so the generic recon loop never needs to
        know their individual attribute names."""
        return [self.log_D_mlp] if self.adaln_enabled else []

    def reparam_effective_weights(self) -> dict[int, torch.Tensor]:
        """{id(QLinear): W/D} for every weight this unit's live forward
        actually quantizes (see _apply_linear_with_shared_d) -- the tensor an
        AdaRound quantizer must be initialized on, NOT the raw stored W. Empty
        when adaln is disabled (raw W is then the effective weight)."""
        if not self.adaln_enabled:
            return {}
        D = torch.exp(self.log_D_mlp).detach()
        return {
            id(layer.module): layer.module.weight.detach() / D.unsqueeze(0).to(dtype=layer.module.weight.dtype)
            for layer in self.c_fc.values()
        }

    def fold_reparam_weights(self) -> None:
        """Permanently divides both streams' c_fc weight by the current
        (converged) D_MLP, so the subsequent AdaRound rounding harden (see
        recon.py's harden_adaround_weights, which calls this automatically)
        operates on exactly the tensor it was calibrated/trained against.
        Stashes the folded value on `last_folded_D_mlp` (None if adaln was
        never enabled) for the caller to fold into the sibling
        adaLN_modulation afterward -- this class has no reference to that
        sibling (see quant_model._build_ss_generator_shared_mlp). Does NOT
        reset log_D_mlp/adaln_enabled itself; that is the caller's job, done
        only once the modulation fold is also complete (see
        ptq4sam3d.solver.recon's harden/fold orchestration)."""
        if not self.adaln_enabled:
            self.last_folded_D_mlp = None
            return
        D = torch.exp(self.log_D_mlp).detach().clone()
        for layer in self.c_fc.values():
            qlin = layer.module
            qlin.weight.data = qlin.weight.data / D.unsqueeze(0).to(dtype=qlin.weight.dtype)
        self.last_folded_D_mlp = D

    def forward_stream(self, latent_name: str, x):
        """Live inference-graph call: one stream, one tensor in/out --
        exactly what each stream's QuantMLPStream needs to stay a drop-in
        replacement in the original per-latent ModuleDict calling
        convention (see MOTModulatedTransformerCrossBlock._forward)."""
        layer = self.c_fc[latent_name]
        if not self.adaln_enabled:
            return layer(x)
        return _apply_linear_with_shared_d(layer, x, torch.exp(self.log_D_mlp))

    def forward(self, x: dict) -> dict:
        """Joint call convention used ONLY by the reconstruction pipeline
        (build_fp_io_cache / reconstruction_step_from_fp_cache): `x` is
        {stream: tensor}, never invoked by the live inference graph."""
        return {latent_name: self.forward_stream(latent_name, v) for latent_name, v in x.items()}


class QuantMLPStream(QuantizedBlockBase):
    """One stream's MLP branch as deployed in the live inference graph:
    delegates its c_fc call to the block's shared QuantMLPSharedCFC (held by
    plain reference, see below) and owns its own independent c_proj -- an
    independent reconstruction unit, discovered via `recon_split_children`
    exactly like any other split block (see iter_reconstruction_modules)."""

    block_kind = "mlp_stream"

    def __init__(
        self,
        shared_cfc: QuantMLPSharedCFC,
        latent_name: str,
        act: nn.Module,
        c_proj: nn.Module,
        c_proj_fp_path: str,
        w_qconfig=None,
        a_qconfig=None,
    ):
        super().__init__()
        # Bypasses nn.Module's normal child registration (object.__setattr__,
        # not plain assignment): shared_cfc is already registered exactly
        # once, directly on the parent block (_build_ss_generator_shared_mlp)
        # -- registering it again here too would let BOTH streams'
        # QuantMLPStream independently discover and reconstruct it (whole,
        # including the OTHER stream's c_fc), a double-counting bug.
        object.__setattr__(self, "shared_cfc", shared_cfc)
        self.latent_name = latent_name
        self.act = act
        self.c_proj = QuantizedLayer(c_proj, None, w_qconfig, a_qconfig)
        # Dotted path to this stream's c_proj Linear on the PLAIN FP model --
        # differs from this unit's quantized-side name (an attribute-style
        # "...mlp.<stream>.c_proj" path) because the FP side still has the
        # original positional Sequential ("...mlp.<stream>.mlp.2").
        self.c_proj.fp_path = c_proj_fp_path
        self.recon_split_children = True

    def forward(self, x):
        h = self.shared_cfc.forward_stream(self.latent_name, x)
        h = self.act(h)
        return self.c_proj(h)


class QuantMOTMultiHeadSelfAttention(QuantizedBlockBase):
    block_kind = "mot_self_attention"

    def __init__(self, org_module: nn.Module, w_qconfig=None, a_qconfig=None):
        super().__init__()
        self.channels = org_module.channels
        self.head_dim = org_module.head_dim
        self.ctx_channels = org_module.ctx_channels
        self.num_heads = org_module.num_heads
        self._type = org_module._type
        self.attn_mode = org_module.attn_mode
        self.window_size = org_module.window_size
        self.shift_window = org_module.shift_window
        self.use_rope = org_module.use_rope
        self.qk_rms_norm = org_module.qk_rms_norm
        self.protect_modality_list = org_module.protect_modality_list
        if self._type == "self":
            self.to_q = nn.ModuleDict()
            self.to_k = nn.ModuleDict()
            self.to_v = nn.ModuleDict()
            for latent_name, to_qkv in org_module.to_qkv.items():
                q_linear, k_linear, v_linear = self._split_linear(
                    to_qkv, 3, self.channels, self.channels
                )
                self.to_q[latent_name] = QuantizedLayer(
                    q_linear, None, w_qconfig, a_qconfig
                )
                self.to_k[latent_name] = QuantizedLayer(
                    k_linear, None, w_qconfig, a_qconfig
                )
                self.to_v[latent_name] = QuantizedLayer(
                    v_linear, None, w_qconfig, a_qconfig
                )
        else:
            raise NotImplementedError
        if hasattr(org_module, "q_rms_norm"):
            self.q_rms_norm = org_module.q_rms_norm
            self.k_rms_norm = org_module.k_rms_norm
        self.q_post_act_fake_quantize = nn.ModuleDict({name: Quantizer(None, a_qconfig) for name in self.to_q})
        self.k_post_act_fake_quantize = nn.ModuleDict({name: Quantizer(None, a_qconfig) for name in self.to_q})
        self.attention_op = None
        self.to_out = nn.ModuleDict(
            {
                latent_name: QuantizedLayer(to_out, None, w_qconfig, a_qconfig)
                for latent_name, to_out in org_module.to_out.items()
            }
        )
        if hasattr(org_module, "rope"):
            self.rope = org_module.rope
        # Self-Attention AdaLN Equivalent Reparameterization:
        # ONE shared diagonal D_SA = D_S^(1-alpha)*D_P^alpha across BOTH
        # streams (not per-stream), applied as x -> x*D_SA on the shared
        # AdaLN-modulated input feeding to_q/to_k/to_v, with each weight's
        # INPUT (column) axis divided by D_SA to compensate -- FP-exact.
        # log_D_sa=0 (D_SA=Identity) and adaln_enabled=False reproduce the
        # original, un-reparameterized computation exactly; see
        # enable_adaln_sa (set by calibration) for how this gets activated.
        # Registered BUFFERS (not plain python bools) -- see the matching
        # note on QuantMLPSharedCFC.adaln_enabled for why: a plain attribute
        # is silently absent from state_dict(), which would break multi-GPU
        # module-sharded recon loading a shared calibrated_state_path (D's
        # VALUE loads fine, but the flag gating whether it's applied would
        # silently stay False).
        self.register_buffer("adaln_enabled", torch.tensor(False))
        self.log_D_sa = nn.Parameter(torch.zeros(self.channels), requires_grad=False)
        # QK-balance: see enable_qk_balance for why this is ONE shared
        # (num_heads, head_dim) parameter, never per-latent.
        self.register_buffer("qk_enabled", torch.tensor(False))
        self.log_d_qk = nn.Parameter(torch.zeros(self.num_heads, self.head_dim), requires_grad=False)

    def enable_adaln_sa(self, D_init: torch.Tensor, learnable: bool = True) -> None:
        """Activate the Self-Attention AdaLN Equivalent Reparameterization
        with the given calibrated D_SA (shape (channels,)), and mark it as a
        learnable parameter (default) ready for later gradient refinement
        during reconstruction. Pass learnable=False to keep it fixed at the
        calibrated value (e.g. for a diagnostic-only run)."""
        with torch.no_grad():
            self.log_D_sa.data = torch.log(D_init).to(
                device=self.log_D_sa.device, dtype=self.log_D_sa.dtype
            )
        self.log_D_sa.requires_grad_(learnable)
        self.adaln_enabled = torch.tensor(True, device=self.adaln_enabled.device)

    def _apply_qkv_proj(self, x: torch.Tensor, layer: QuantizedLayer) -> torch.Tensor:
        """Apply one of to_q/to_k/to_v to one stream's input, folding in the
        shared D_SA reparameterization (see _apply_linear_with_shared_d)
        when adaln_enabled. The un-reparameterized path (`layer(x)` directly)
        is kept as the literal original code when disabled, to guarantee
        zero behavior change for adaln=False runs."""
        if not self.adaln_enabled:
            return layer(x)
        return _apply_linear_with_shared_d(layer, x, torch.exp(self.log_D_sa))

    @staticmethod
    def _split_linear(
        org_module: nn.Linear,
        chunks: int,
        in_features: int,
        out_features: int,
    ) -> tuple[nn.Linear, ...]:
        use_bias = org_module.bias is not None
        device = org_module.weight.device
        dtype = org_module.weight.dtype
        linears = []
        for idx in range(chunks):
            linear = nn.Linear(
                in_features,
                out_features,
                bias=use_bias,
                device=device,
                dtype=dtype,
            )
            start = idx * out_features
            end = (idx + 1) * out_features
            linear.weight.data.copy_(org_module.weight.data[start:end])
            if use_bias:
                linear.bias.data.copy_(org_module.bias.data[start:end])
            linears.append(linear)
        return tuple(linears)

    def enable_qk_balance(self, d_init: torch.Tensor, learnable: bool = True) -> None:
        """QK-balance: a single shared per-(head,channel) reciprocal scale d
        (shape (num_heads, head_dim)), applied as an EXTRA multiply after
        q_rms_norm/k_rms_norm's own (unmodified) gamma -- mathematically
        identical to folding d into gamma (FP-exact: (Q*d)(K/d)^T == Q K^T,
        since gamma multiplies elementwise after RMSNorm's own normalize(),
        and scalar multiplication is associative), but keeps d a live,
        independent nn.Parameter instead of permanently baking it into gamma,
        so it can be refined by gradient descent during reconstruction.

        d MUST be the SAME tensor applied to every latent this module has
        (never a separate d per latent) -- mm_scale_dot_product_attention has
        every non-protected modality's Q attend over a concatenation of its
        own K and the protected modality's K, so (Q*d)(K/d)^T only cancels
        exactly in EVERY resulting dot-product term (including the cross
        term) when all latents share one d. A single nn.Parameter here
        enforces that invariant structurally: there is no per-latent d for
        gradient descent to pull apart during reconstruction."""
        if not self.qk_rms_norm:
            raise RuntimeError("enable_qk_balance requires qk_rms_norm=True")
        with torch.no_grad():
            self.log_d_qk.data = torch.log(d_init).to(
                device=self.log_d_qk.device, dtype=self.log_d_qk.dtype
            )
        self.log_d_qk.requires_grad_(learnable)
        self.qk_enabled = torch.tensor(True, device=self.qk_enabled.device)

    def reparam_parameters(self) -> list[nn.Parameter]:
        """Live reparameterization-diagonal parameter(s) currently active on
        this module -- D_SA (adaln) and/or d (qk-balance), independently
        gated -- see QuantMLPSharedCFC.reparam_parameters for why this common
        interface exists. Both get the SAME lr_d parameter group when both
        are active: they're on disjoint parameter axes (verified orthogonal,
        no interaction), so sharing one lr is a reasonable default."""
        params = []
        if self.adaln_enabled:
            params.append(self.log_D_sa)
        if self.qk_enabled:
            params.append(self.log_d_qk)
        return params

    def reparam_effective_weights(self) -> dict[int, torch.Tensor]:
        """{id(QLinear): W/D_SA} for to_q/to_k/to_v of every stream -- see
        QuantMLPSharedCFC.reparam_effective_weights. QK-balance's d does not
        touch any quantized weight, so it is irrelevant here."""
        if not self.adaln_enabled:
            return {}
        D = torch.exp(self.log_D_sa).detach()
        out: dict[int, torch.Tensor] = {}
        for proj_dict in (self.to_q, self.to_k, self.to_v):
            for layer in proj_dict.values():
                qlin = layer.module
                out[id(qlin)] = qlin.weight.detach() / D.unsqueeze(0).to(dtype=qlin.weight.dtype)
        return out

    def fold_reparam_weights(self) -> None:
        """Permanently divides to_q/to_k/to_v's weight (all streams) by the
        current (converged) D_SA, so the subsequent AdaRound rounding harden
        (see recon.py's harden_adaround_weights, which calls this
        automatically) operates on exactly the tensor it was calibrated/
        trained against. Stashes the folded value on `last_folded_D_sa`
        (None if adaln was never enabled) for the caller to fold into the
        sibling adaLN_modulation afterward. Does NOT touch QK-balance's d
        (qk_enabled/log_d_qk) at all -- that folds into q_rms_norm/
        k_rms_norm's gamma, which is never weight-quantized, so it has no
        bearing on AdaRound hardening and is handled by a separate,
        self-contained step (see finalize_qk_fold). Does NOT reset
        log_D_sa/adaln_enabled itself; that is the caller's job, done only
        once the modulation fold is also complete."""
        if not self.adaln_enabled:
            self.last_folded_D_sa = None
            return
        D = torch.exp(self.log_D_sa).detach().clone()
        for proj_dict in (self.to_q, self.to_k, self.to_v):
            for layer in proj_dict.values():
                qlin = layer.module
                qlin.weight.data = qlin.weight.data / D.unsqueeze(0).to(dtype=qlin.weight.dtype)
        self.last_folded_D_sa = D

    def _apply_q_rms_norm(self, x: torch.Tensor, module: nn.Module) -> torch.Tensor:
        out = module(x)
        if self.qk_enabled:
            out = out * torch.exp(self.log_d_qk).to(dtype=out.dtype, device=out.device)
        return out

    def _apply_k_rms_norm(self, x: torch.Tensor, module: nn.Module) -> torch.Tensor:
        out = module(x)
        if self.qk_enabled:
            out = out / torch.exp(self.log_d_qk).to(dtype=out.dtype, device=out.device)
        return out

    def _reshape(self, qkv, tensor_shape, num_heads):
        B, L, _ = tensor_shape
        return qkv.reshape(B, L, 3, num_heads, -1)

    def _reshape_qkv(self, qkv, tensor_shape, num_heads):
        B, L, _ = tensor_shape
        return qkv.reshape(B, L, num_heads, -1)

    def _reshape_back(self, qkv, tensor_shape):
        B, L, _ = tensor_shape
        return qkv.reshape(B, L, -1)

    def _apply_module(self, x, module):
        return module(x)

    def _moduledict_to_dict(self, module):
        return {key: module for key, module in module.items()}

    def unbind_qkv(self, qkv):
        q, k, v = {}, {}, {}
        for latent_name, _qkv in qkv.items():
            _q, _k, _v = _qkv.unbind(dim=2)
            q[latent_name] = _q
            k[latent_name] = _k
            v[latent_name] = _v
        return q, k, v

    def _get_shape(self, x):
        return x.shape

    def concatenate_tensor(self, tensor_dict, latent_names):
        merged = []
        indicies_mapping = {}
        total_tokens = 0
        for latent_name in latent_names:
            merged.append(tensor_dict[latent_name])
            cur_token_len = tensor_dict[latent_name].shape[1]
            indicies_mapping[latent_name] = [total_tokens, cur_token_len]
            total_tokens += cur_token_len
        return torch.cat(merged, dim=1), indicies_mapping

    def unpack_tensors(self, h_others, indicies_mapping):
        h = {}
        for latent_name, (start, cur_token_len) in indicies_mapping.items():
            h[latent_name] = h_others[:, start : start + cur_token_len]
        return h

    def mm_scale_dot_product_attention(self, q, k, v):
        """q, k, v: {stream: [B, L, H, C]} (the layout full_attn.scaled_dot_product_attention
        takes). Q and K are fake-quantized per (batch, token, head) row by the
        stream's own post-Q/K quantizers; the attention runs through the same
        flash / SDPA kernel as the FP model. The protected (shape) stream's K is
        quantized once, in its own call, and the other streams attend to those
        same quantized rows (detached, as in the FP model): row-wise identical
        to quantizing the concatenation, and the form in which a deployed
        kernel reuses the shape K codes. In the deployed model `attention_op`
        (integer Q K^T kernel) does the quantization itself."""
        if self.attention_op is None:
            q = {name: self.q_post_act_fake_quantize[name](t) for name, t in q.items()}
            k = {name: self.k_post_act_fake_quantize[name](t) for name, t in k.items()}
        attn = scaled_dot_product_attention if self.attention_op is None else self.attention_op
        h = {name: attn(q[name], k[name], v[name]) for name in self.protect_modality_list}
        other_modalities = [n for n in q if n not in self.protect_modality_list]
        _q, indicies_mapping = self.concatenate_tensor(q, other_modalities)
        o_k, _ = self.concatenate_tensor(k, other_modalities)
        o_v, _ = self.concatenate_tensor(v, other_modalities)
        p_k, _ = self.concatenate_tensor(k, self.protect_modality_list)
        p_v, _ = self.concatenate_tensor(v, self.protect_modality_list)
        h_others = attn(_q, torch.cat([o_k, p_k.detach()], dim=1), torch.cat([o_v, p_v.detach()], dim=1))
        h.update(self.unpack_tensors(h_others, indicies_mapping))
        return h

    def forward(self, x: dict) -> torch.Tensor:
        shapes = _pytree.tree_map(self._get_shape, x)
        if self._type == "self":
            q = _pytree.tree_map(
                self._apply_qkv_proj, x, self._moduledict_to_dict(self.to_q)
            )
            k = _pytree.tree_map(
                self._apply_qkv_proj, x, self._moduledict_to_dict(self.to_k)
            )
            v = _pytree.tree_map(
                self._apply_qkv_proj, x, self._moduledict_to_dict(self.to_v)
            )
            q = _pytree.tree_map(
                partial(self._reshape_qkv, num_heads=self.num_heads), q, shapes
            )
            k = _pytree.tree_map(
                partial(self._reshape_qkv, num_heads=self.num_heads), k, shapes
            )
            v = _pytree.tree_map(
                partial(self._reshape_qkv, num_heads=self.num_heads), v, shapes
            )
            if self.use_rope:
                raise NotImplementedError
            if self.attn_mode == "full":
                if self.qk_rms_norm and self.attention_op is not None and hasattr(self.attention_op, "forward_mot") and not bool(self.qk_enabled):
                    # deployed: rms-norm fused into the Q / K quantization,
                    # stream + protected-stream K / V attended as segments
                    # (no concatenation); QK-balance d is folded into gamma
                    h = self.attention_op.forward_mot(
                        q, k, v, self._moduledict_to_dict(self.q_rms_norm), self._moduledict_to_dict(self.k_rms_norm),
                        list(self.protect_modality_list),
                    )
                elif self.qk_rms_norm:
                    q = _pytree.tree_map(
                        self._apply_q_rms_norm, q, self._moduledict_to_dict(self.q_rms_norm)
                    )
                    k = _pytree.tree_map(
                        self._apply_k_rms_norm, k, self._moduledict_to_dict(self.k_rms_norm)
                    )
                    h = self.mm_scale_dot_product_attention(q, k, v)
                else:
                    h = self.mm_scale_dot_product_attention(q, k, v)
            elif self.attn_mode == "windowed":
                raise NotImplementedError("Windowed attention is not yet implemented")
        else:
            raise NotImplementedError
        h = _pytree.tree_map(self._reshape_back, h, shapes)
        h = _pytree.tree_map(
            self._apply_module, h, self._moduledict_to_dict(self.to_out)
        )
        return h


class QuantMultiHeadAttention(QuantizedBlockBase):
    block_kind = "attention"

    def __init__(self, org_module: nn.Module, w_qconfig=None, a_qconfig=None):
        super().__init__()
        self.channels = org_module.channels
        self.head_dim = org_module.head_dim
        self.ctx_channels = org_module.ctx_channels
        self.num_heads = org_module.num_heads
        self._type = org_module._type
        self.attn_mode = org_module.attn_mode
        self.window_size = org_module.window_size
        self.shift_window = org_module.shift_window
        self.use_rope = org_module.use_rope
        self.qk_rms_norm = org_module.qk_rms_norm
        if self._type == "self":
            q_linear, k_linear, v_linear = self._split_linear(
                org_module.to_qkv, 3, self.channels, self.channels
            )
            self.to_q = QuantizedLayer(q_linear, None, w_qconfig, a_qconfig)
            self.to_k = QuantizedLayer(k_linear, None, w_qconfig, a_qconfig)
            self.to_v = QuantizedLayer(v_linear, None, w_qconfig, a_qconfig)
        else:
            k_linear, v_linear = self._split_linear(
                org_module.to_kv, 2, self.ctx_channels, self.channels
            )
            self.to_q = QuantizedLayer(org_module.to_q, None, w_qconfig, a_qconfig)
            self.to_k = QuantizedLayer(k_linear, None, w_qconfig, a_qconfig)
            self.to_v = QuantizedLayer(v_linear, None, w_qconfig, a_qconfig)
        if hasattr(org_module, "q_rms_norm"):
            self.q_rms_norm = org_module.q_rms_norm
            self.k_rms_norm = org_module.k_rms_norm
        # Q/K-only attention quantization, see QuantMOTMultiHeadSelfAttention.__init__.
        self.q_post_act_fake_quantize = Quantizer(None, a_qconfig)
        self.k_post_act_fake_quantize = Quantizer(None, a_qconfig)
        # Deployment hook, see QuantMOTMultiHeadSelfAttention.attention_op.
        self.attention_op = None
        self.to_out = QuantizedLayer(org_module.to_out, None, w_qconfig, a_qconfig)
        if hasattr(org_module, "rope"):
            self.rope = org_module.rope
        # Cross-Attention LayerNorm Equivalent Reparameterization
        # (scale-only, no zero-point): D_CA = D_repq^lambda, PER
        # (block, stream) -- unlike D_SA/D_MLP this is never shared across
        # streams, so it lives directly on this instance (each cross_attn
        # stream already has its own QuantMultiHeadAttention). Mathematically
        # equivalent to folding D into norm2's gamma/beta (gamma'=gamma*D,
        # beta'=beta*D) since norm2's output IS this module's own input `x`
        # -- so it's applied the same way as D_SA/D_MLP, directly on `x`
        # before to_q, with no need to reach into the sibling norm2 module.
        # Only meaningful for cross-attention (self-attention in this
        # project never uses this class with ln reparam); ln_enabled stays
        # False for self._type=="self" instances. A registered BUFFER (not a
        # plain python bool) -- see the matching note on
        # QuantMLPSharedCFC.adaln_enabled for why (state_dict visibility
        # across multi-GPU module-sharded recon).
        self.register_buffer("ln_enabled", torch.tensor(False))
        self.log_D_ca = nn.Parameter(torch.zeros(self.channels), requires_grad=False)

    def enable_ln_ca(self, D_init: torch.Tensor, learnable: bool = True) -> None:
        """Activate the Cross-Attention LayerNorm Equivalent Reparameterization
        with the given calibrated D_CA (shape (channels,)), marked learnable
        by default for later gradient refinement during reconstruction."""
        with torch.no_grad():
            self.log_D_ca.data = torch.log(D_init).to(
                device=self.log_D_ca.device, dtype=self.log_D_ca.dtype
            )
        self.log_D_ca.requires_grad_(learnable)
        self.ln_enabled = torch.tensor(True, device=self.ln_enabled.device)

    def reparam_parameters(self) -> list[nn.Parameter]:
        """See QuantMLPSharedCFC.reparam_parameters for why this common
        interface exists."""
        return [self.log_D_ca] if self.ln_enabled else []

    def reparam_effective_weights(self) -> dict[int, torch.Tensor]:
        """{id(to_q QLinear): W/D_CA} -- see QuantMLPSharedCFC.reparam_effective_weights."""
        if not self.ln_enabled:
            return {}
        D = torch.exp(self.log_D_ca).detach()
        qlin = self.to_q.module
        return {id(qlin): qlin.weight.detach() / D.unsqueeze(0).to(dtype=qlin.weight.dtype)}

    def fold_reparam_weights(self) -> None:
        """Permanently divides to_q's weight by the current (converged)
        D_CA, so the subsequent AdaRound rounding harden (see recon.py's
        harden_adaround_weights, which calls this automatically) operates on
        exactly the tensor it was calibrated/trained against. Stashes the
        folded value on `last_folded_D_ca` (None if ln was never enabled)
        for the caller to fold into the sibling norm2's gamma/beta
        afterward (this class has no reference to that sibling -- norm2
        lives on the parent transformer block, not here). Does NOT reset
        log_D_ca/ln_enabled itself; that is the caller's job, done only once
        the norm2 fold is also complete."""
        if not self.ln_enabled:
            self.last_folded_D_ca = None
            return
        D = torch.exp(self.log_D_ca).detach().clone()
        qlin = self.to_q.module
        qlin.weight.data = qlin.weight.data / D.unsqueeze(0).to(dtype=qlin.weight.dtype)
        self.last_folded_D_ca = D

    @staticmethod
    def _split_linear(
        org_module: nn.Linear,
        chunks: int,
        in_features: int,
        out_features: int,
    ) -> tuple[nn.Linear, ...]:
        use_bias = org_module.bias is not None
        device = org_module.weight.device
        dtype = org_module.weight.dtype
        linears = []
        for idx in range(chunks):
            linear = nn.Linear(
                in_features,
                out_features,
                bias=use_bias,
                device=device,
                dtype=dtype,
            )
            start = idx * out_features
            end = (idx + 1) * out_features
            linear.weight.data.copy_(org_module.weight.data[start:end])
            if use_bias:
                linear.bias.data.copy_(org_module.bias.data[start:end])
            linears.append(linear)
        return tuple(linears)

    def _apply_q_proj(self, x: torch.Tensor) -> torch.Tensor:
        """Apply to_q, folding in D_CA (see _apply_linear_with_shared_d)
        when ln_enabled. The un-reparameterized path (`self.to_q(x)`
        directly) is kept as the literal original code when disabled, to
        guarantee zero behavior change for ln=False runs."""
        if not self.ln_enabled:
            return self.to_q(x)
        return _apply_linear_with_shared_d(self.to_q, x, torch.exp(self.log_D_ca))

    def _scaled_dot_product_attention(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        """q, k, v: [B, L, H, C]. Q and K fake-quantized per (batch, token, head)
        row, then the FP model's own flash / SDPA kernel; P and V stay float.
        In the deployed model `attention_op` (integer Q K^T kernel) replaces
        both."""
        if self.attention_op is not None:
            return self.attention_op(q, k, v)
        q = self.q_post_act_fake_quantize(q)
        k = self.k_post_act_fake_quantize(k)
        return scaled_dot_product_attention(q, k, v)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, L, C = x.shape
        if self._type == "self":
            q = self.to_q(x).reshape(B, L, self.num_heads, -1)
            k = self.to_k(x).reshape(B, L, self.num_heads, -1)
            v = self.to_v(x).reshape(B, L, self.num_heads, -1)
            if self.use_rope:
                q, k = self.rope(q, k, indices)
            if self.attn_mode == "full":
                if self.qk_rms_norm:
                    q = self.q_rms_norm(q)
                    k = self.k_rms_norm(k)
                h = self._scaled_dot_product_attention(q, k, v)
            elif self.attn_mode == "windowed":
                raise NotImplementedError("Windowed attention is not yet implemented")
        else:
            if context is None:
                raise ValueError("Cross attention requires context.")
            Lkv = context.shape[1]
            q = self._apply_q_proj(x).reshape(B, L, self.num_heads, -1)
            k = self.to_k(context).reshape(B, Lkv, self.num_heads, -1)
            v = self.to_v(context).reshape(B, Lkv, self.num_heads, -1)
            if self.qk_rms_norm:
                q = self.q_rms_norm(q)
                k = self.k_rms_norm(k)
            h = self._scaled_dot_product_attention(q, k, v)
        h = h.reshape(B, L, -1)
        h = self.to_out(h)
        return h


class QuantLatent(QuantizedBlockBase):
    block_kind = "latent_mapping"

    def __init__(self, org_module: nn.Module, w_qconfig=None, a_qconfig=None):
        super().__init__()
        self.input_layer = QuantizedLayer(org_module.input_layer, None, w_qconfig, a_qconfig)
        self.input_layer.in_features = org_module.input_layer.in_features
        self.input_layer.out_features = org_module.input_layer.out_features
        self.out_layer = QuantizedLayer(org_module.out_layer, None, w_qconfig, a_qconfig)
        self.out_layer.in_features = org_module.out_layer.in_features
        self.out_layer.out_features = org_module.out_layer.out_features
        if isinstance(org_module.pos_emb, torch.nn.Parameter):
            self.register_parameter("pos_emb", org_module.pos_emb)
        else:
            self.register_buffer("pos_emb", org_module.pos_emb)

    def to_input(self, x):
        x = self.input_layer(x)
        x = x + self.pos_emb[None]
        return x

    def to_output(self, h):
        h = F.layer_norm(h, h.shape[-1:])
        h = self.out_layer(h)
        return h


class QuantSparseResBlock3d(QuantizedBlockBase):
    block_kind = "sparse_resblock3d"

    def __init__(self, org_module: nn.Module, w_qconfig=None, a_qconfig=None):
        super().__init__()
        self.channels = org_module.channels
        self.emb_channels = org_module.emb_channels
        self.out_channels = org_module.out_channels
        self.downsample = org_module.downsample
        self.upsample = org_module.upsample
        self.norm1 = org_module.norm1
        self.norm2 = org_module.norm2
        self.conv1 = org_module.conv1
        self.conv2 = org_module.conv2
        self.emb_layers = nn.Sequential(
            org_module.emb_layers[0],
            QuantizedLayer(org_module.emb_layers[1], None, w_qconfig, a_qconfig),
        )
        if isinstance(org_module.skip_connection, nn.Identity):
            self.skip_connection = org_module.skip_connection
        else:
            self.skip_connection = QuantizedLayer(org_module.skip_connection, None, w_qconfig, a_qconfig)
        self.updown = org_module.updown

    def _updown(self, x: sp.SparseTensor) -> sp.SparseTensor:
        if self.updown is not None:
            x = self.updown(x)
        return x

    def forward(self, x: sp.SparseTensor, emb: torch.Tensor) -> sp.SparseTensor:
        emb_out = self.emb_layers(emb).type(x.dtype)
        scale, shift = torch.chunk(emb_out, 2, dim=1)
        x = self._updown(x)
        h = x.replace(self.norm1(x.feats))
        h = h.replace(F.silu(h.feats))
        h = self.conv1(h)
        h = h.replace(self.norm2(h.feats)) * (1 + scale) + shift
        h = h.replace(F.silu(h.feats))
        h = self.conv2(h)
        h = h + self.skip_connection(x)
        return h


class QuantSparseMultiHeadAttention(QuantizedBlockBase):
    block_kind = "sparse_attention"

    def __init__(self, org_module: nn.Module, w_qconfig=None, a_qconfig=None):
        super().__init__()
        self.channels = org_module.channels
        self.ctx_channels = org_module.ctx_channels
        self.num_heads = org_module.num_heads
        self._type = org_module._type
        self.attn_mode = org_module.attn_mode
        self.window_size = org_module.window_size
        self.shift_sequence = org_module.shift_sequence
        self.shift_window = org_module.shift_window
        self.serialize_mode = org_module.serialize_mode
        self.use_rope = org_module.use_rope
        self.qk_rms_norm = org_module.qk_rms_norm
        if self._type == "self":
            q_linear, k_linear, v_linear = self._split_linear(
                org_module.to_qkv, 3, self.channels, self.channels
            )
            self.to_q = QuantizedLayer(q_linear, None, w_qconfig, a_qconfig)
            self.to_k = QuantizedLayer(k_linear, None, w_qconfig, a_qconfig)
            self.to_v = QuantizedLayer(v_linear, None, w_qconfig, a_qconfig)
        else:
            k_linear, v_linear = self._split_linear(
                org_module.to_kv, 2, self.ctx_channels, self.channels
            )
            self.to_q = QuantizedLayer(org_module.to_q, None, w_qconfig, a_qconfig)
            self.to_k = QuantizedLayer(k_linear, None, w_qconfig, a_qconfig)
            self.to_v = QuantizedLayer(v_linear, None, w_qconfig, a_qconfig)
        if hasattr(org_module, "q_rms_norm"):
            self.q_rms_norm = org_module.q_rms_norm
            self.k_rms_norm = org_module.k_rms_norm
        self.to_out = QuantizedLayer(org_module.to_out, None, w_qconfig, a_qconfig)
        if hasattr(org_module, "rope"):
            self.rope = org_module.rope

    @staticmethod
    def _split_linear(
        org_module: nn.Linear,
        chunks: int,
        in_features: int,
        out_features: int,
    ) -> tuple[nn.Linear, ...]:
        use_bias = org_module.bias is not None
        device = org_module.weight.device
        dtype = org_module.weight.dtype
        linears = []
        for idx in range(chunks):
            linear = nn.Linear(
                in_features,
                out_features,
                bias=use_bias,
                device=device,
                dtype=dtype,
            )
            start = idx * out_features
            end = (idx + 1) * out_features
            linear.weight.data.copy_(org_module.weight.data[start:end])
            if use_bias:
                linear.bias.data.copy_(org_module.bias.data[start:end])
            linears.append(linear)
        return tuple(linears)

    @staticmethod
    def _linear(module: nn.Linear, x):
        if isinstance(x, sp.SparseTensor):
            return x.replace(module(x.feats))
        return module(x)

    @staticmethod
    def _reshape_chs(x, shape):
        if isinstance(x, sp.SparseTensor):
            return x.reshape(*shape)
        return x.reshape(*x.shape[:2], *shape)

    def _fused_pre(self, x, num_fused: int):
        if isinstance(x, sp.SparseTensor):
            x_feats = x.feats.unsqueeze(0)
        else:
            x_feats = x
        x_feats = x_feats.reshape(*x_feats.shape[:2], num_fused, self.num_heads, -1)
        return x.replace(x_feats.squeeze(0)) if isinstance(x, sp.SparseTensor) else x_feats

    def _rope_qk(self, q: sp.SparseTensor, k: sp.SparseTensor):
        q_feats, k_feats = self.rope(q.feats, k.feats, q.coords[:, 1:])
        return q.replace(q_feats), k.replace(k_feats)

    @staticmethod
    def _pack_qkv(q, k, v):
        if isinstance(q, sp.SparseTensor):
            return q.replace(torch.stack([q.feats, k.feats, v.feats], dim=1))
        return torch.stack([q, k, v], dim=2)

    @staticmethod
    def _seqlens(x):
        if isinstance(x, sp.SparseTensor):
            return [x.layout[i].stop - x.layout[i].start for i in range(x.shape[0])]
        return [x.shape[1]] * x.shape[0]

    @staticmethod
    def _segment(x, index: int):
        if isinstance(x, sp.SparseTensor):
            return x.feats[x.layout[index]]
        return x[index]

    def _full_attention(self, q, k, v):
        if isinstance(q, sp.SparseTensor):
            if isinstance(k, sp.SparseTensor):
                kv = k.replace(torch.stack([k.feats, v.feats], dim=1))
                return sparse_scaled_dot_product_attention(q, kv)
            return sparse_scaled_dot_product_attention(q, k, v)

        q_seqlen = self._seqlens(q)
        out = []
        scale_factor = 1 / math.sqrt(q.shape[-1])
        for batch_idx in range(len(q_seqlen)):
            q_i = self._segment(q, batch_idx).permute(1, 0, 2).float()
            k_i = self._segment(k, batch_idx).permute(1, 0, 2).float()
            v_i = self._segment(v, batch_idx).permute(1, 0, 2)
            attn_weight = q_i @ k_i.transpose(-2, -1) * scale_factor
            attn_weight = attn_weight - attn_weight.amax(dim=-1, keepdim=True)
            attn_weight = torch.softmax(attn_weight, dim=-1).to(v_i.dtype)
            out_i = attn_weight @ v_i
            out.append(out_i.permute(1, 0, 2))

        return torch.stack(out, dim=0)

    def forward(self, x, context=None):
        if self._type == "self":
            q = self._linear(self.to_q, x)
            k = self._linear(self.to_k, x)
            v = self._linear(self.to_v, x)
            q = self._reshape_chs(q, (self.num_heads, -1))
            k = self._reshape_chs(k, (self.num_heads, -1))
            v = self._reshape_chs(v, (self.num_heads, -1))
            if self.use_rope:
                q, k = self._rope_qk(q, k)
            if self.qk_rms_norm:
                q = self.q_rms_norm(q)
                k = self.k_rms_norm(k)
            if self.attn_mode == "full":
                h = self._full_attention(q, k, v)
            elif self.attn_mode == "serialized":
                qkv = self._pack_qkv(q, k, v)
                h = sparse_serialized_scaled_dot_product_self_attention(
                    qkv,
                    self.window_size,
                    serialize_mode=self.serialize_mode,
                    shift_sequence=self.shift_sequence,
                    shift_window=self.shift_window,
                )
            elif self.attn_mode == "windowed":
                qkv = self._pack_qkv(q, k, v)
                h = sparse_windowed_scaled_dot_product_self_attention(
                    qkv, self.window_size, shift_window=self.shift_window
                )
        else:
            q = self._linear(self.to_q, x)
            q = self._reshape_chs(q, (self.num_heads, -1))
            k = self._linear(self.to_k, context)
            v = self._linear(self.to_v, context)
            k = self._reshape_chs(k, (self.num_heads, -1))
            v = self._reshape_chs(v, (self.num_heads, -1))
            if self.qk_rms_norm:
                q = self.q_rms_norm(q)
                k = self.k_rms_norm(k)
            h = self._full_attention(q, k, v)
        h = self._reshape_chs(h, (-1,))
        h = self._linear(self.to_out, h)
        return h


class QuantSparseFeedForwardNet(QuantizedBlockBase):
    block_kind = "sparse_ffn"

    def __init__(self, org_module: nn.Module, w_qconfig=None, a_qconfig=None):
        super().__init__()
        self.c_fc = QuantizedLayer(org_module.mlp[0], None, w_qconfig, a_qconfig)
        self.act = org_module.mlp[1]
        self.c_proj = QuantizedLayer(org_module.mlp[2], None, w_qconfig, a_qconfig)

    def forward(self, x: sp.SparseTensor) -> sp.SparseTensor:
        return self.c_proj(self.act(self.c_fc(x)))


def _range_paths(template: str, start: int, end: int) -> list[str]:
    return [template.format(i=i) for i in range(start, end + 1)]


def default_sam3d_block_specs() -> list[tuple[str, type[QuantizedBlockBase]]]:
    specs: list[tuple[str, type[QuantizedBlockBase]]] = [
        ("models.ss_generator.reverse_fn.backbone.d_embedder.mlp", QuantMLP),
        ("models.ss_generator.reverse_fn.backbone.t_embedder", QuantMLP),
        ("models.slat_generator.reverse_fn.backbone.t_embedder.mlp", QuantMLP),
    ]

    for latent_name in ["6drotation_normalized", "scale", "shape", "translation", "translation_scale"]:
        specs.extend(
            [
                (
                    f"models.ss_generator.reverse_fn.backbone.latent_mapping.{latent_name}",
                    QuantLatent,
                ),
                (
                    f"models.ss_generator.reverse_fn.latent_mapping.{latent_name}",
                    QuantLatent,
                ),
            ]
        )

    for i in range(24):
        base = f"models.ss_generator.reverse_fn.backbone.blocks.{i}"
        specs.extend(
            [
                (f"{base}.self_attn", QuantMOTMultiHeadSelfAttention),
                (f"{base}.cross_attn.shape", QuantMultiHeadAttention),
                (f"{base}.cross_attn.6drotation_normalized", QuantMultiHeadAttention),
                # NOTE: {base}.mlp.{shape,6drotation_normalized} are deliberately
                # absent here -- the dual-stream shared-c_fc/independent-c_proj
                # structure they need can't be expressed as a single path ->
                # single wrapper replacement (one physical module shared by two
                # sibling paths). Built instead by _build_ss_generator_shared_mlp,
                # called from quantize_sam3d_inference after this generic pass
                # (see its "*.mlp.*" skip pattern for ss_generator's blocks).
                (f"models.slat_generator.reverse_fn.backbone.blocks.{i}.self_attn", QuantSparseMultiHeadAttention),
                (f"models.slat_generator.reverse_fn.backbone.blocks.{i}.cross_attn", QuantSparseMultiHeadAttention),
                (f"models.slat_generator.reverse_fn.backbone.blocks.{i}.mlp", QuantSparseFeedForwardNet),
            ]
        )

    specs.extend(
        (path, QuantSparseResBlock3d)
        for path in _range_paths("models.slat_generator.reverse_fn.backbone.input_blocks.{i}", 0, 7)
    )
    specs.extend(
        (path, QuantSparseResBlock3d)
        for path in _range_paths("models.slat_generator.reverse_fn.backbone.out_blocks.{i}", 0, 7)
    )
    # models.ss_decoder (the sparse-structure VAE decoder) is pure 3-D
    # convolution + GroupNorm and is NOT quantized (see quantize_sam3d_inference).
    for decoder_name in ["slat_decoder_gs", "slat_decoder_gs_4", "slat_decoder_mesh"]:
        for i in range(12):
            specs.extend(
                [
                    (f"models.{decoder_name}.blocks.{i}.attn", QuantSparseMultiHeadAttention),
                    (f"models.{decoder_name}.blocks.{i}.mlp.mlp", QuantMLP),
                ]
            )
    return specs


specials: dict[type[nn.Module], type[QuantizedBlockBase]] = {
    MOTMultiHeadSelfAttention: QuantMOTMultiHeadSelfAttention,
    MultiHeadAttention: QuantMultiHeadAttention,
    Latent: QuantLatent,
    SparseResBlock3d: QuantSparseResBlock3d,
    SparseMultiHeadAttention: QuantSparseMultiHeadAttention,
    SparseFeedForwardNet: QuantSparseFeedForwardNet,
}


def _is_compatible_block(module: nn.Module, wrapper_cls: type[QuantizedBlockBase]) -> bool:
    required_attrs = {
        QuantMLP: (),
        QuantMOTMultiHeadSelfAttention: ("channels", "head_dim", "to_out", "protect_modality_list"),
        QuantMultiHeadAttention: ("channels", "head_dim", "to_out"),
        QuantLatent: ("input_layer", "out_layer", "pos_emb"),
        QuantSparseResBlock3d: (
            "channels",
            "emb_channels",
            "out_channels",
            "norm1",
            "norm2",
            "conv1",
            "conv2",
            "emb_layers",
            "skip_connection",
        ),
        QuantSparseMultiHeadAttention: ("channels", "ctx_channels", "num_heads", "to_out"),
        QuantSparseFeedForwardNet: ("mlp",),
    }
    return all(hasattr(module, attr) for attr in required_attrs.get(wrapper_cls, ()))


def _make_quantized_leaf(
    module: nn.Module,
    w_qconfig,
    a_qconfig,
) -> nn.Module:
    return QuantizedLayer(module, w_qconfig, a_qconfig)


def _replace_quant_blocks(
    module: nn.Module,
    config_quant,
    *,
    prefix: str = "",
    skip_patterns: list[str] | None = None,
    path_specials: dict[str, type[QuantizedBlockBase]] | None = None,
) -> None:
    skip_patterns = skip_patterns or []
    path_specials = path_specials or {}
    w_qconfig = config_quant.w_qconfig
    a_qconfig = config_quant.a_qconfig

    for child_name, child in list(module.named_children()):
        full_name = _child_prefix(prefix, child_name)
        if _matches_any(full_name, skip_patterns):
            continue
        if isinstance(child, (QuantizedBlockBase, QuantizedLayer)):
            continue

        path_wrapper = path_specials.get(full_name)
        if path_wrapper is not None:
            if _is_compatible_block(child, path_wrapper):
                _set_child(module, child_name, path_wrapper(child, w_qconfig, a_qconfig))
                continue
            _replace_quant_blocks(
                child,
                config_quant,
                prefix=full_name,
                skip_patterns=skip_patterns,
                path_specials=path_specials,
            )
            continue

        type_wrapper = specials.get(type(child))
        if type_wrapper is not None:
            _set_child(module, child_name, type_wrapper(child, w_qconfig, a_qconfig))
            continue

        _replace_quant_blocks(
            child,
            config_quant,
            prefix=full_name,
            skip_patterns=skip_patterns,
            path_specials=path_specials,
        )


def _replace_quant_layers(
    module: nn.Module,
    config_quant,
    *,
    prefix: str = "",
    skip_patterns: list[str] | None = None,
) -> None:
    skip_patterns = skip_patterns or []
    w_qconfig = config_quant.w_qconfig
    a_qconfig = config_quant.a_qconfig

    for child_name, child in list(module.named_children()):
        full_name = _child_prefix(prefix, child_name)
        if _matches_any(full_name, skip_patterns):
            continue
        if isinstance(child, (QuantizedBlockBase, QuantizedLayer)):
            continue

        if type(child) in QUANTIZABLE_TYPES:
            _set_child(module, child_name, _make_quantized_leaf(child, w_qconfig, a_qconfig))
            continue

        _replace_quant_layers(
            child,
            config_quant,
            prefix=full_name,
            skip_patterns=skip_patterns,
        )


def quantize_model(
    model: nn.Module,
    config_quant,
    *,
    prefix: str = "",
    skip_patterns: list[str] | None = None,
    path_specials: dict[str, type[QuantizedBlockBase]] | None = None,
):
    """D4C-style quantize_model entry point.

    Exact type matches in ``specials`` are converted to SAM3D block wrappers.
    Other quantizable leaf layers are converted through ``quantized_module.py``.
    """
    type_wrapper = specials.get(type(model))
    if type_wrapper is not None:
        return type_wrapper(model, config_quant.w_qconfig, config_quant.a_qconfig)

    _replace_quant_blocks(
        model,
        config_quant,
        prefix=prefix,
        skip_patterns=skip_patterns,
        path_specials=path_specials,
    )
    _replace_quant_layers(
        model,
        config_quant,
        prefix=prefix,
        skip_patterns=skip_patterns,
    )
    return model


def iter_sam3d_quant_roots(inference_or_pipeline):
    """Yield named nn.Module roots from a notebook.Inference or raw pipeline object."""
    pipeline = getattr(inference_or_pipeline, "_pipeline", inference_or_pipeline)
    if hasattr(pipeline, "models"):
        for name, module in pipeline.models.items():
            if isinstance(module, nn.Module):
                yield f"models.{name}", module


def _infer_pipeline_device(inference_or_pipeline) -> torch.device | None:
    pipeline = getattr(inference_or_pipeline, "_pipeline", inference_or_pipeline)
    device = getattr(pipeline, "device", None)
    if device is not None:
        return torch.device(device)
    for _, module in iter_sam3d_quant_roots(inference_or_pipeline):
        for tensor in module.parameters(recurse=True):
            return tensor.device
        for tensor in module.buffers(recurse=True):
            return tensor.device
    return None


FP_UNITS = (
    "models.slat_generator.reverse_fn.backbone.input_blocks.0",
    "models.slat_generator.reverse_fn.backbone.out_blocks.0",
    "models.slat_generator.reverse_fn.backbone.out_blocks.1",
    "models.slat_generator.reverse_fn.backbone.out_layer",
    "models.slat_decoder_gs.input_layer",
    "models.slat_decoder_gs.out_layer",
    "models.slat_decoder_mesh.input_layer",
    "models.slat_decoder_mesh.out_layer",
)


POSE_STREAM = "6drotation_normalized"


def apply_gpr(inference_or_pipeline) -> dict:
    """ptq4sam3d.gpr on the freshly quantized model (its activation
    quantizers are already DynamicClipPerTokenFakeQuantize, see
    quantize_sam3d_inference): ss_generator's pose stream keeps rho = 1 (its
    quantizers are marked rho_fixed, so neither the calibrate search nor the
    reconstruction touches them) and calibrates its weight scales with the
    output-aware GSSObserver; everything else
    keeps the configured (MSE) weight observer and a trainable rho."""
    from .fake_quant import DynamicClipPerTokenFakeQuantize
    from .observer import GSSObserver

    pipeline = getattr(inference_or_pipeline, "_pipeline", inference_or_pipeline)
    counts = {"rho_fixed": 0, "gss_weights": 0}
    for name, sub in pipeline.models["ss_generator"].named_modules():
        if POSE_STREAM not in name.split("."):
            continue
        if isinstance(sub, DynamicClipPerTokenFakeQuantize):
            sub.rho_fixed = True
            counts["rho_fixed"] += 1
        quantizer = getattr(sub, "weight_fake_quant", None)
        if quantizer is not None and getattr(sub, "weight", None) is not None:
            old = quantizer.observer
            quantizer.observer = GSSObserver(bit=old.bit, symmetric=old.symmetric, ch_axis=old.ch_axis).to(quantizer.scale.device)
            counts["gss_weights"] += 1
    return counts


def quantize_sam3d_inference(inference_or_pipeline, qconfig):
    """Quantize SAM3D inference modules in-place.

    This follows the D4C layout: special SAM3D blocks are replaced first during
    traversal; all remaining supported leaf layers are wrapped by QuantizedLayer.
    """
    qconfig = to_namespace(qconfig)
    from .calibration import gpr_enabled

    gpr = gpr_enabled(qconfig)
    if gpr:
        qconfig.a_qconfig.quantizer = "DynamicClipPerTokenFakeQuantize"
    skip_patterns = [
        *FP_UNITS,
        "*.depth_model*",
        "*.pose_decoder*",
        "*.latent_mapping*",
        "*.t_embedder*",
        "*.d_embedder*",
        "*.adaLN_modulation*",
        "*.slat_decoder_gs_4*",
        "models.ss_generator.reverse_fn.backbone.blocks.*.mlp.*",
    ]
    path_specials = dict(default_sam3d_block_specs())
    device = _infer_pipeline_device(inference_or_pipeline)

    for root_name, root_module in iter_sam3d_quant_roots(inference_or_pipeline):
        quantize_model(
            root_module,
            qconfig,
            prefix=root_name,
            skip_patterns=skip_patterns,
            path_specials=path_specials,
        )
        if device is not None:
            root_module.to(device)
    _build_ss_generator_shared_mlp(inference_or_pipeline, qconfig)
    if gpr:
        counts = apply_gpr(inference_or_pipeline)
        print(f"[QUANT] GPR: pose stream rho fixed on {counts['rho_fixed']} activation quantizers, "
              f"GSS weight observer on {counts['gss_weights']} layers", flush=True)
    return inference_or_pipeline


def _resolve_module_path(inference_or_pipeline, path: str):
    """Minimal dotted-path module resolver, local to this file to avoid a
    circular import with recon.py's get_module_by_path (which imports FROM
    this module). Mirrors its attribute/ModuleDict/ModuleList/Sequential
    access logic exactly for the paths produced by default_sam3d_block_specs."""
    obj = getattr(inference_or_pipeline, "_pipeline", inference_or_pipeline)
    for part in path.split("."):
        if isinstance(obj, dict):
            obj = obj[part]
        elif isinstance(obj, (nn.ModuleDict, nn.ModuleList, nn.Sequential)):
            obj = obj[part] if isinstance(obj, nn.ModuleDict) else obj[int(part)]
        else:
            obj = getattr(obj, part)
    return obj


def _build_ss_generator_shared_mlp(inference_or_pipeline, qconfig) -> int:
    """Build ss_generator's per-block dual-stream MLP input projection as the
    structure required by the MLP AdaLN Equivalent Reparameterization:

        Shape c_fc + Pose c_fc  -> ONE joint reconstruction unit
            (QuantMLPSharedCFC; both streams read the SAME AdaLN MLP
            modulation row, so their reconstruction must be co-owned;
            the shared D_MLP diagonal attaches here)
        Shape c_proj, Pose c_proj -> each an INDEPENDENT reconstruction unit
            (QuantMLPStream.c_proj, via recon_split_children)

    Both streams get the same symmetric split.

    Runs AFTER quantize_model's generic pass, which leaves this subtree
    untouched (see quantize_sam3d_inference's "*.mlp.*" skip pattern for
    ss_generator's blocks) since a single-path-to-single-wrapper replacement
    can't express a module shared by two sibling ModuleDict entries."""
    qconfig = to_namespace(qconfig)
    w_qconfig = qconfig.w_qconfig
    a_qconfig = qconfig.a_qconfig
    pipeline = getattr(inference_or_pipeline, "_pipeline", inference_or_pipeline)
    models = getattr(pipeline, "models", None)
    if models is None or "ss_generator" not in models:
        return 0

    count = 0
    for i in range(24):
        base = f"models.ss_generator.reverse_fn.backbone.blocks.{i}"
        block = _resolve_module_path(inference_or_pipeline, base)
        mlp_dict = block.mlp
        streams = {
            "shape": mlp_dict["shape"],
            "6drotation_normalized": mlp_dict["6drotation_normalized"],
        }
        c_fc = {name: ffn.mlp[0] for name, ffn in streams.items()}
        act = {name: ffn.mlp[1] for name, ffn in streams.items()}
        c_proj = {name: ffn.mlp[2] for name, ffn in streams.items()}

        device = c_fc["shape"].weight.device

        shared_cfc = QuantMLPSharedCFC(c_fc["shape"], c_fc["6drotation_normalized"], w_qconfig, a_qconfig)
        shared_cfc.fp_sources = {
            name: f"{base}.mlp.{name}.mlp.0" for name in streams
        }
        shared_cfc.to(device)
        # Sole canonical registration of the shared unit, directly on the
        # block (not inside either stream's ModuleDict entry -- see
        # QuantMLPStream.__init__ for why).
        block.mlp_shared_cfc = shared_cfc

        for name in streams:
            stream_module = QuantMLPStream(
                shared_cfc,
                name,
                act[name],
                c_proj[name],
                c_proj_fp_path=f"{base}.mlp.{name}.mlp.2",
                w_qconfig=w_qconfig,
                a_qconfig=a_qconfig,
            )
            stream_module.to(device)
            mlp_dict[name] = stream_module
        count += 1
    return count

