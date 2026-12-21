"""GPU kernels for the deployed integer model.

triton_w4a4    per-token activation quantizer and W4A4 GEMM (INT8 tensor-core
               datapath, 4-bit weight storage, fused dequant epilogue)
cutlass_int4   optional CUTLASS INT4 x INT4 tensor-core GEMM (sm80+), built
               on first use with torch.utils.cpp_extension
triton_int8_attn
               flash attention with an exact integer Q K^T on INT8 tensor
               cores (per-token quantized Q/K, float softmax / P / V); the
               deployed attention (slower than fp16 flash on the A6000,
               faster expected on the RTX 5090, see README)
triton_fused   quantize-in-producer kernels: LayerNorm / adaLN modulation /
               GELU emitting the per-token codes of the layer they feed
"""
