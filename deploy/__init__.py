"""Real (integer-kernel) deployment of the PTQ4SAM3D fake-quantized model.

The fake-quant pipeline (ptq4sam3d.quantization) simulates W4A4 with
round/clamp/dequantize in floating point. This package turns a calibrated /
reconstructed fake-quant model into one that actually stores 4-bit weights,
quantizes activations to 4-bit integers at runtime and runs integer GEMMs,
and provides the tests that show the two agree numerically and the
benchmarks that measure the real speed-up.

Modules
    qparams     exact re-implementation of the fake quantizers' math as
                integer tensors (what to store, how to quantize at runtime)
    int_linear  IntLinearW4A4: drop-in replacement for QuantizedLayer(QLinear)
    kernels     Triton W4A4 GEMM / per-token quantization, optional CUTLASS
                INT4 tensor-core GEMM
    convert     swap every supported QuantizedLayer of a quantized pipeline
                for IntLinearW4A4
    infer/      pack a finished run into one deployed model file, load it,
                run it on a benchmark split (the deployment entry points)
"""

from .int_linear import IntLinearW4A4, available_backends
from .convert import convert_quantized_layers

__all__ = ["IntLinearW4A4", "available_backends", "convert_quantized_layers"]
