"""IntLinear -- the deployed replacement for QuantizedLayer(QLinear).

Holds the weight as 4- or 8-bit integer codes plus a per-output-channel float
scale, quantizes its input per token to 4- or 8-bit codes on every call (the
dynamic per-token scheme the fake-quant model uses, clip ratio rho included)
and evaluates the product with an integer GEMM. Several interchangeable
backends compute the same integers:

  reference  float64 matmul of the codes (exact, slow) -- the oracle
  int8       torch._int_mm, cuBLAS INT8 tensor cores on int8-held codes
  triton     kernels/triton_w4a4.py: 4-bit packed or 8-bit weights, INT8
             tensor-core datapath, fused dequant epilogue
  cutlass    kernels/cutlass_int4.py: INT4 x INT4 tensor cores for W4A4 on
             GPUs that have them (sm_80 / sm_86 / sm_89), the INT8 x INT8
             instance for W8A8 / W4A8 and for W4A4 on sm_90 and newer (needs
             the extension to be built; see that module)
  fakequant  the float path the fake-quant model takes (dequantize both
             operands, F.linear) -- for benchmarking what deployment replaces

Activation codes live in int8 as `code - a_store_offset` (128 for the 8-bit
asymmetric range, else 0); every epilogue corrects with
zp_shift = offset - zero_point. The integer results of all backends are
identical; the float epilogue is the same formula in each, so backends agree
to float32 rounding. `IntLinearW4A4` remains as the historical name.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ptq4sam3d.quantization.quantized_module import QLinear, QSparseLinear, QuantizedLayer
from ptq4sam3d.quantization.utils_quant import quant_bounds

from . import qparams as qp

_BACKENDS = ("reference", "int8", "triton", "cutlass", "fakequant")
_INT4_TENSOR_CORES: bool | None = None


def int4_tensor_cores() -> bool:
    """Whether the GPU has INT4 x INT4 tensor-core MMA (sm_80 / sm_86 / sm_89).
    On sm_90 and newer (e.g. the RTX 5090, sm_120) the INT4 instruction is
    lowered to INT8 ones and is slower than CUTLASS's INT8 instance, which W4A4
    then uses instead (the integer results are identical)."""
    global _INT4_TENSOR_CORES
    if _INT4_TENSOR_CORES is None:
        _INT4_TENSOR_CORES = not torch.cuda.is_available() or torch.cuda.get_device_capability(0) < (9, 0)
    return _INT4_TENSOR_CORES


def available_backends() -> list[str]:
    out = ["reference", "fakequant"]
    if torch.cuda.is_available():
        out.append("int8")
        try:
            from .kernels import triton_w4a4  # noqa: F401

            out.append("triton")
        except Exception:  # pragma: no cover
            pass
        try:
            from .kernels.cutlass_int4 import is_available

            if is_available():
                out.append("cutlass")
        except Exception:  # pragma: no cover
            pass
    return out


class InputQuantCache:
    """Shares one per-token quantization of an input tensor among several
    IntLinearW4A4 modules that read the very same tensor (q/k/v projections
    of one attention module, k/v of a cross-attention). Keyed on the tensor's
    identity and version counter; the cached entry holds a reference to the
    tensor so the identity cannot be recycled while the entry is alive."""

    __slots__ = ("key", "value", "strict")

    def __init__(self):
        self.key = None
        self.value = None
        # set by a deployed block that pre-fills the cache with codes it
        # produced itself (quantize-in-producer fusion): a miss is then a bug,
        # never a silent re-quantization of the (uninitialized) key tensor
        self.strict = False

    def get(self, x: torch.Tensor, input_scale, variant):
        k = self.key
        if k is not None and k[0] is x and k[1] is input_scale and k[2] == variant and k[3] == x._version:
            return self.value
        return None

    def put(self, x: torch.Tensor, input_scale, variant, value) -> None:
        self.key = (x, input_scale, variant, x._version)
        self.value = value


class IntLinear(nn.Module):
    """y = per_token_dequant( int_gemm( quant(x * input_scale), W_q ) ) + bias.

    `input_scale` (optional, (K,)) is the live diagonal reparameterization D
    the fake-quant model multiplies into the input before its activation
    quantizer (_apply_linear_with_shared_d); when the model has already
    folded D it is None. `w_bit` / `a_bit` in {4, 8} (W4A4, W4A8, W8A8).
    """

    def __init__(
        self,
        qw: torch.Tensor,
        w_scale: torch.Tensor,
        w_zero_point: torch.Tensor,
        a_bit: int,
        a_symmetric: bool,
        bias: torch.Tensor | None = None,
        input_scale: torch.Tensor | None = None,
        activation: nn.Module | None = None,
        backend: str = "triton",
        a_rho: float = 1.0,
        w_bit: int = 4,
    ):
        super().__init__()
        if qw.dtype != torch.int8 or qw.ndim != 2:
            raise ValueError("qw must be int8 (N, K)")
        if w_bit not in (4, 8) or a_bit not in (4, 8):
            raise ValueError(f"IntLinear supports 4- or 8-bit weights and activations, got W{w_bit}A{a_bit}")
        N, K = qw.shape
        self.in_features = K
        self.out_features = N
        self.a_bit = a_bit
        self.a_symmetric = a_symmetric
        self.a_rho = float(a_rho)  # the activation quantizer's clip ratio (DynamicClipPerTokenFakeQuantize, GPR)
        self.a_qmin, self.a_qmax = quant_bounds(a_bit, a_symmetric)
        self.a_store_offset = qp.store_offset_for(a_bit, a_symmetric)  # int8 code storage: code - offset
        self.w_bit = w_bit
        self.activation = activation
        self._backend = None
        self.fused_epilogue = True  # cutlass backend: dequantize inside the GEMM epilogue
        self.tile_cfg: int | None = None  # cutlass backend: None = choose by shape
        self.input_cache: InputQuantCache | None = None  # set by convert.share_input_quantization
        qw = qw.contiguous()
        w_zero_point = w_zero_point.to(torch.int32).reshape(N)
        self.register_buffer("weight_q", qw)  # (N, K) int8 codes, kept for reference/int8/re-packing
        self.register_buffer("weight_scale", w_scale.float().reshape(N).contiguous())
        self.register_buffer("weight_zero_point", w_zero_point.contiguous())
        # sum_k qw[n, k] (int32): the per-token zero-point correction term
        self.register_buffer("weight_colsum", qw.to(torch.int32).sum(dim=1).to(torch.int32).contiguous())  # torch.sum promotes to int64
        self.register_buffer("bias", bias.detach().float().reshape(N).contiguous() if bias is not None else None)
        # the fused CUTLASS epilogue always adds a bias vector; zeros when there is none
        self.register_buffer("_bias_or_zero", self.bias if self.bias is not None else torch.zeros(N, dtype=torch.float32))
        self.register_buffer("input_scale", input_scale.detach().float().reshape(K).contiguous() if input_scale is not None else None)
        # backend-specific weight layouts, built lazily
        self.register_buffer("weight_packed", None)  # triton: (N, K/2) uint8, halves layout
        self.register_buffer("weight_int8_t", None)  # int8: (K, N) int8
        self.register_buffer("weight_packed_cutlass", None)  # cutlass: (N, K/2) uint8, interleaved
        self.set_backend(backend)

    # ----------------------------------------------------------------- setup
    @classmethod
    def from_quantized_layer(
        cls, layer: QuantizedLayer, input_scale: torch.Tensor | None = None, backend: str = "triton"
    ) -> "IntLinear":
        qlin = layer.module
        if not isinstance(qlin, (QLinear, QSparseLinear)):
            raise TypeError(f"cannot deploy a QuantizedLayer wrapping {type(qlin).__name__}")
        aq = layer.layer_pre_act_fake_quantize
        spec = qp.activation_quantizer_spec(aq)
        weight = qlin.weight.detach()
        if input_scale is not None:
            weight = weight / input_scale.to(dtype=weight.dtype, device=weight.device).unsqueeze(0)
        wq = qlin.weight_fake_quant
        qw, w_scale, w_zp = qp.export_weight(weight, wq)
        return cls(
            qw, w_scale, w_zp, spec["bit"], spec["symmetric"],
            bias=qlin.bias, input_scale=input_scale, activation=layer.activation, backend=backend, a_rho=spec["rho"], w_bit=wq.bit,
        )

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def cutlass_int4(self) -> bool:
        """W4A4 runs CUTLASS's INT4 x INT4 instance on GPUs with INT4 tensor cores;
        every other bit pair, and W4A4 on sm_90 and newer, its INT8 x INT8 instance."""
        return self.w_bit == 4 and self.a_bit == 4 and int4_tensor_cores()

    def supported_backend(self, backend: str) -> str:
        """The kernels have alignment requirements; tiny layers (slat's 8-channel
        io projections, decoder heads) fall back to the next backend that can
        run them. Returns the backend actually usable for this layer."""
        K, N = self.in_features, self.out_features
        order = {"cutlass": ["cutlass", "int8", "reference"], "triton": ["triton", "int8", "reference"], "int8": ["int8", "reference"]}.get(backend, [backend])
        for b in order:
            if b == "cutlass" and ((K % 32 if self.cutlass_int4 else K % 16) or N % 8):
                continue
            if b == "triton" and (K % 32):
                continue
            if b == "int8" and (K % 8 or N % 8):
                continue
            return b
        return "reference"

    def set_backend(self, backend: str) -> None:
        if backend not in _BACKENDS:
            raise ValueError(f"unknown backend {backend!r}; choose from {_BACKENDS}")
        self.requested_backend = backend
        backend = self.supported_backend(backend)
        dev = self.weight_scale.device
        if self.weight_q.device != dev:  # released to the host (release_reference_weights); packing / int8 paths need it here
            self.weight_q = self.weight_q.to(dev)
        if backend == "triton" and self.w_bit == 4 and self.weight_packed is None:
            self.weight_packed = qp.pack_int4_halves(self.weight_q).to(dev)
        if backend == "int8" and self.weight_int8_t is None:
            self.weight_int8_t = self.weight_q.t().contiguous()
        if backend == "cutlass":
            from .kernels.cutlass_int4 import ensure_built

            ensure_built()
            if self.cutlass_int4 and self.weight_packed_cutlass is None:
                self.weight_packed_cutlass = qp.pack_int4_interleaved(self.weight_q).to(dev)
        if backend in ("triton", "cutlass") and bool((self.weight_zero_point != 0).any()):
            raise ValueError(f"the {backend} backend assumes symmetric (zero_point=0) weights")
        self._backend = backend

    @property
    def reference_weights_needed(self) -> bool:
        """Whether the running backend reads `weight_q` itself: the reference
        and int8 paths and CUTLASS's INT8 instance do; the 4-bit packed paths
        (CUTLASS INT4, Triton halves) read only their packed layout."""
        if self._backend == "cutlass":
            return not self.cutlass_int4
        if self._backend == "triton":
            return self.w_bit != 4
        return True

    def release_reference_weights(self) -> int:
        """Move `weight_q` (the N x K int8 codes) to the host when the running
        backend does not read it (W4A4 on CUTLASS's INT4 instance: 1.3 GiB
        over the whole model). Numerics are untouched: the GEMM reads the packed layout. The
        copy stays in the state_dict and comes back to the device the moment
        a backend that needs it is selected (`set_backend`) or the module is
        moved with `.to(device)`. Returns the bytes released (0 if the layer
        needs the copy)."""
        if self.reference_weights_needed or self.weight_q.device.type == "cpu":
            return 0
        n = self.weight_q.numel() * self.weight_q.element_size()
        self.weight_q = self.weight_q.cpu()
        return n

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, w_bit={self.w_bit}, "
            f"a_bit={self.a_bit}, a_symmetric={self.a_symmetric}, a_rho={self.a_rho}, backend={self._backend}, "
            f"input_scale={'yes' if self.input_scale is not None else 'no'}"
        )

    # --------------------------------------------------------------- forward
    def _out_dtype(self, x: torch.Tensor) -> torch.dtype:
        # F.linear under autocast produces the autocast dtype; mirror that so the
        # surrounding (unchanged) model code sees the same dtypes it did before.
        if torch.is_autocast_enabled() and x.is_cuda:
            return torch.get_autocast_dtype("cuda")
        return x.dtype

    def quantize_input(self, x2d: torch.Tensor, pack_signed_offset: int | None = None, cache_key: torch.Tensor | None = None):
        """(codes int8, scale, zero_point, packed, zp_shift) for the (M, K)
        input, after the optional input_scale multiply (done in the input
        dtype exactly as the fake-quant path does). `cache_key` is the
        original (un-reshaped) input tensor for the shared-input cache."""
        cache = self.input_cache
        variant = (self._backend in ("triton", "cutlass", "int8"), pack_signed_offset, self.a_rho, self.a_store_offset)
        if cache is not None and cache_key is not None:
            hit = cache.get(cache_key, self.input_scale, variant)
            if hit is not None:
                return hit
            if cache.strict:
                raise RuntimeError(
                    "IntLinear input cache miss on a producer-quantized input: the deployed block "
                    "pre-fills this cache; key tensor, input_scale or variant do not match"
                )
        result = self._quantize_input_uncached(x2d, pack_signed_offset)
        if cache is not None and cache_key is not None:
            cache.put(cache_key, self.input_scale, variant, result)
        return result

    def _quantize_input_uncached(self, x2d: torch.Tensor, pack_signed_offset: int | None):
        if self.input_scale is not None:
            x2d = x2d * self.input_scale.to(dtype=x2d.dtype)
        if self._backend in ("triton", "cutlass", "int8") and x2d.is_cuda:
            from .kernels.triton_w4a4 import quantize_per_token

            return quantize_per_token(x2d, self.a_qmin, self.a_qmax, self.a_symmetric, pack_signed_offset, rho=self.a_rho, store_offset=self.a_store_offset)
        q, s, z = qp.quantize_per_token(x2d, self.a_bit, self.a_symmetric, self.a_rho, self.a_store_offset)
        packed = None
        if pack_signed_offset is not None:
            packed = qp.pack_int4_interleaved(q.to(torch.int16) + self.a_store_offset - pack_signed_offset)
            zp_shift = (pack_signed_offset - z).to(torch.int32)
        else:
            zp_shift = (self.a_store_offset - z).to(torch.int32)
        return q, s, z, packed, zp_shift

    def _epilogue_torch(self, acc: torch.Tensor, a_scale, a_zp, out_dtype, rowsum_a=None):
        corrected = acc - a_zp[:, None] * self.weight_colsum[None, :]
        if bool((self.weight_zero_point != 0).any()):
            if rowsum_a is None:
                raise RuntimeError("asymmetric weights need the activation row sums")
            corrected = corrected - self.weight_zero_point[None, :] * rowsum_a[:, None] + self.in_features * (
                a_zp[:, None] * self.weight_zero_point[None, :]
            )
        out = corrected.float() * (a_scale[:, None] * self.weight_scale[None, :])
        if self.bias is not None:
            out = out + self.bias[None, :]
        return out.to(out_dtype)

    def input_quant_spec(self) -> tuple[tuple, int | None]:
        """(cache variant key, pack_signed_offset) this layer quantizes its
        input with -- what a producer must use to pre-quantize for it (see
        block.py) and what `forward_prequantized` expects. The variant
        carries the clip ratio: layers reading the same tensor share codes
        only when their rho agrees."""
        if self._backend == "cutlass" and self.cutlass_int4:
            offset = 8 if not self.a_symmetric else 0
        else:
            offset = None
        return (self._backend in ("triton", "cutlass", "int8"), offset, self.a_rho, self.a_store_offset), offset

    def forward_prequantized(self, codes: tuple, lead_shape: tuple, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        """Run the layer on input codes produced elsewhere (the tuple
        quantize_per_token / the fused producer kernels return, with the
        pack offset of `input_quant_spec`). `lead_shape` is the input's shape
        without the feature dim. Integer backends only."""
        if self._backend not in ("triton", "cutlass", "int8"):
            raise RuntimeError(f"forward_prequantized needs an integer backend, this layer runs {self._backend}")
        if out_dtype is None:
            out_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else torch.float32
        out = self._gemm_from_codes(codes, out_dtype)
        out = out.reshape(*lead_shape, self.out_features)
        if self.activation is not None:
            out = self.activation(out)
        return out

    def _forward_2d(self, x2d: torch.Tensor, cache_key: torch.Tensor | None = None) -> torch.Tensor:
        out_dtype = self._out_dtype(x2d)
        backend = self._backend
        ck = cache_key
        S = self.a_store_offset
        if backend == "fakequant":
            # what the fake-quant model computes: dequantize both operands and
            # run the float GEMM (under autocast this is an fp16 GEMM)
            q, s, z, _, _ = self.quantize_input(x2d, cache_key=ck)
            a = qp.dequantize_per_token(q, s, z, S).to(x2d.dtype)
            w = qp.dequantize_weight(self.weight_q, self.weight_scale, self.weight_zero_point).to(x2d.dtype)
            b = self.bias.to(x2d.dtype) if self.bias is not None else None
            return F.linear(a, w, b)
        if backend == "reference":
            q, s, z, _, _ = self.quantize_input(x2d, cache_key=ck)
            q = q.to(torch.int64) + S  # the true codes
            acc = (q.double() @ self.weight_q.double().t()).to(torch.int64)
            rowsum = q.sum(dim=1)
            return self._epilogue_torch(acc, s.double(), z.to(torch.int64), out_dtype, rowsum)
        _, offset = self.input_quant_spec()
        codes = self.quantize_input(x2d, pack_signed_offset=offset, cache_key=ck)
        return self._gemm_from_codes(codes, out_dtype)

    def _gemm_from_codes(self, codes: tuple, out_dtype: torch.dtype) -> torch.Tensor:
        backend = self._backend
        S = self.a_store_offset
        if backend == "int8":
            q, s, z, _, _ = codes
            M = q.shape[0]
            # cuBLASLt's int8 GEMM needs M > 16, and on sm_120 (RTX 5090) also
            # M % 32 == 0 for large M: pad with zero rows (each output row
            # depends only on its own input row, so the result is unchanged)
            pad = (-M) % 32
            if pad:
                q_in = torch.cat([q, q.new_zeros((pad, q.shape[1]))], dim=0)
                acc = torch._int_mm(q_in, self.weight_int8_t)[:M]
            else:
                acc = torch._int_mm(q, self.weight_int8_t)
            from .kernels.triton_w4a4 import dequant_epilogue

            return dequant_epilogue(acc, s, z, self.weight_scale, self.weight_colsum, self.bias, out_dtype, a_offset=S)
        if backend == "triton":
            from .kernels.triton_w4a4 import w4a4_gemm

            q, s, z, _, _ = codes
            w = self.weight_packed if self.w_bit == 4 else self.weight_q
            return w4a4_gemm(q, s, z, w, self.weight_scale, self.weight_colsum, self.bias, out_dtype, a_offset=S)
        if backend == "cutlass":
            from .kernels.cutlass_int4 import int4_gemm_fused, int4_gemm_int32, int8_gemm_fused, int8_gemm_int32
            from .kernels.triton_w4a4 import dequant_epilogue

            q, s, z, packed, zp_shift = codes
            fused = out_dtype in (torch.float16, torch.float32) and self.fused_epilogue
            if self.cutlass_int4:
                offset = 8 if not self.a_symmetric else 0
                if fused:
                    return int4_gemm_fused(packed, self.weight_packed_cutlass, s, zp_shift, self.weight_scale, self.weight_colsum, self._bias_or_zero, out_dtype, self.tile_cfg)
                acc = int4_gemm_int32(packed, self.weight_packed_cutlass)
                return dequant_epilogue(acc, s, z, self.weight_scale, self.weight_colsum, self.bias, out_dtype, a_offset=offset)
            if fused:
                return int8_gemm_fused(q, self.weight_q, s, zp_shift, self.weight_scale, self.weight_colsum, self._bias_or_zero, out_dtype, self.tile_cfg)
            acc = int8_gemm_int32(q, self.weight_q)
            return dequant_epilogue(acc, s, z, self.weight_scale, self.weight_colsum, self.bias, out_dtype, a_offset=S)
        raise RuntimeError(backend)

    def forward(self, x):
        feats = x.feats if hasattr(x, "feats") and hasattr(x, "replace") else x
        shape = feats.shape
        out = self._forward_2d(feats.reshape(-1, shape[-1]), cache_key=feats if self.input_cache is not None else None)
        out = out.reshape(*shape[:-1], self.out_features)
        if self.activation is not None:
            out = self.activation(out)
        if feats is not x:
            return x.replace(out)
        return out


IntLinearW4A4 = IntLinear  # historical name (the class now serves W4A4, W4A8 and W8A8)
