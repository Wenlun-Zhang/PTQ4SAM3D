#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

void int4_gemm_int32_cuda(const void* a, const void* b, int32_t* c, int M, int N, int K, cudaStream_t stream);
void int4_gemm_fused_fp16_cuda(int cfg, const void* a, const void* b, void* out,
                               const float* a_scale, const int32_t* zp_shift, const float* w_scale, const int32_t* w_colsum, const float* bias,
                               int M, int N, int K, cudaStream_t stream);
void int4_gemm_fused_fp32_cuda(int cfg, const void* a, const void* b, void* out,
                               const float* a_scale, const int32_t* zp_shift, const float* w_scale, const int32_t* w_colsum, const float* bias,
                               int M, int N, int K, cudaStream_t stream);

static void check_packed(const torch::Tensor& a_packed, const torch::Tensor& w_packed) {
    TORCH_CHECK(a_packed.is_cuda() && w_packed.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(a_packed.dtype() == torch::kUInt8 && w_packed.dtype() == torch::kUInt8, "inputs must be packed uint8");
    TORCH_CHECK(a_packed.dim() == 2 && w_packed.dim() == 2, "inputs must be 2-D");
    TORCH_CHECK(a_packed.is_contiguous() && w_packed.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(a_packed.size(1) == w_packed.size(1), "K mismatch");
    const int K = a_packed.size(1) * 2;
    TORCH_CHECK(K % 32 == 0, "K must be a multiple of 32 for the int4 tensor-core GEMM");
    TORCH_CHECK(w_packed.size(0) % 8 == 0, "N must be a multiple of 8");
}

// a_packed: uint8 [M, K/2] (row-major int4, little-endian within byte)
// w_packed: uint8 [N, K/2] (row-major int4) == B column-major [K, N]
torch::Tensor int4_gemm_int32(torch::Tensor a_packed, torch::Tensor w_packed) {
    check_packed(a_packed, w_packed);
    const int M = a_packed.size(0), N = w_packed.size(0), K = a_packed.size(1) * 2;
    const at::cuda::OptionalCUDAGuard guard(a_packed.device());
    auto c = torch::empty({M, N}, a_packed.options().dtype(torch::kInt32));
    if (M == 0) return c;
    int4_gemm_int32_cuda(a_packed.data_ptr(), w_packed.data_ptr(), c.data_ptr<int32_t>(), M, N, K, at::cuda::getCurrentCUDAStream().stream());
    return c;
}

// out[m, n] = (acc[m, n] + w_colsum[n] * zp_shift[m]) * a_scale[m] * w_scale[n] + bias[n]
torch::Tensor int4_gemm_fused(torch::Tensor a_packed, torch::Tensor w_packed,
                              torch::Tensor a_scale, torch::Tensor zp_shift,
                              torch::Tensor w_scale, torch::Tensor w_colsum, torch::Tensor bias,
                              torch::ScalarType out_dtype, int64_t cfg) {
    check_packed(a_packed, w_packed);
    const int M = a_packed.size(0), N = w_packed.size(0), K = a_packed.size(1) * 2;
    TORCH_CHECK(a_scale.dtype() == torch::kFloat32 && a_scale.numel() == M && a_scale.is_contiguous(), "a_scale must be float32 (M,)");
    TORCH_CHECK(zp_shift.dtype() == torch::kInt32 && zp_shift.numel() == M && zp_shift.is_contiguous(), "zp_shift must be int32 (M,)");
    TORCH_CHECK(w_scale.dtype() == torch::kFloat32 && w_scale.numel() == N && w_scale.is_contiguous(), "w_scale must be float32 (N,)");
    TORCH_CHECK(w_colsum.dtype() == torch::kInt32 && w_colsum.numel() == N && w_colsum.is_contiguous(), "w_colsum must be int32 (N,)");
    TORCH_CHECK(bias.dtype() == torch::kFloat32 && bias.numel() == N && bias.is_contiguous(), "bias must be float32 (N,)");
    TORCH_CHECK(out_dtype == torch::kFloat16 || out_dtype == torch::kFloat32, "out_dtype must be float16 or float32");
    const at::cuda::OptionalCUDAGuard guard(a_packed.device());
    auto out = torch::empty({M, N}, a_packed.options().dtype(out_dtype));
    if (M == 0) return out;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (out_dtype == torch::kFloat16) {
        int4_gemm_fused_fp16_cuda((int)cfg, a_packed.data_ptr(), w_packed.data_ptr(), out.data_ptr(),
                                  a_scale.data_ptr<float>(), zp_shift.data_ptr<int32_t>(), w_scale.data_ptr<float>(), w_colsum.data_ptr<int32_t>(), bias.data_ptr<float>(),
                                  M, N, K, stream);
    } else {
        int4_gemm_fused_fp32_cuda((int)cfg, a_packed.data_ptr(), w_packed.data_ptr(), out.data_ptr(),
                                  a_scale.data_ptr<float>(), zp_shift.data_ptr<int32_t>(), w_scale.data_ptr<float>(), w_colsum.data_ptr<int32_t>(), bias.data_ptr<float>(),
                                  M, N, K, stream);
    }
    return out;
}

// ---------------------------------------------------------------------------- int8 (int8_gemm.cu)
void int8_gemm_int32_cuda(const void* a, const void* b, int32_t* c, int M, int N, int K, cudaStream_t stream);
void int8_gemm_fused_fp16_cuda(int cfg, const void* a, const void* b, void* out,
                               const float* a_scale, const int32_t* zp_shift, const float* w_scale, const int32_t* w_colsum, const float* bias,
                               int M, int N, int K, cudaStream_t stream);
void int8_gemm_fused_fp32_cuda(int cfg, const void* a, const void* b, void* out,
                               const float* a_scale, const int32_t* zp_shift, const float* w_scale, const int32_t* w_colsum, const float* bias,
                               int M, int N, int K, cudaStream_t stream);

static void check_int8(const torch::Tensor& a, const torch::Tensor& w) {
    TORCH_CHECK(a.is_cuda() && w.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(a.dtype() == torch::kInt8 && w.dtype() == torch::kInt8, "inputs must be int8");
    TORCH_CHECK(a.dim() == 2 && w.dim() == 2, "inputs must be 2-D");
    TORCH_CHECK(a.is_contiguous() && w.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(a.size(1) == w.size(1), "K mismatch");
    TORCH_CHECK(a.size(1) % 16 == 0, "K must be a multiple of 16 for the int8 tensor-core GEMM");
    TORCH_CHECK(w.size(0) % 8 == 0, "N must be a multiple of 8");
}

// a: int8 [M, K] codes (minus the store offset), w: int8 [N, K] codes == B column-major [K, N]
torch::Tensor int8_gemm_int32(torch::Tensor a, torch::Tensor w) {
    check_int8(a, w);
    const int M = a.size(0), N = w.size(0), K = a.size(1);
    const at::cuda::OptionalCUDAGuard guard(a.device());
    auto c = torch::empty({M, N}, a.options().dtype(torch::kInt32));
    if (M == 0) return c;
    int8_gemm_int32_cuda(a.data_ptr(), w.data_ptr(), c.data_ptr<int32_t>(), M, N, K, at::cuda::getCurrentCUDAStream().stream());
    return c;
}

torch::Tensor int8_gemm_fused(torch::Tensor a, torch::Tensor w,
                              torch::Tensor a_scale, torch::Tensor zp_shift,
                              torch::Tensor w_scale, torch::Tensor w_colsum, torch::Tensor bias,
                              torch::ScalarType out_dtype, int64_t cfg) {
    check_int8(a, w);
    const int M = a.size(0), N = w.size(0), K = a.size(1);
    TORCH_CHECK(a_scale.dtype() == torch::kFloat32 && a_scale.numel() == M && a_scale.is_contiguous(), "a_scale must be float32 (M,)");
    TORCH_CHECK(zp_shift.dtype() == torch::kInt32 && zp_shift.numel() == M && zp_shift.is_contiguous(), "zp_shift must be int32 (M,)");
    TORCH_CHECK(w_scale.dtype() == torch::kFloat32 && w_scale.numel() == N && w_scale.is_contiguous(), "w_scale must be float32 (N,)");
    TORCH_CHECK(w_colsum.dtype() == torch::kInt32 && w_colsum.numel() == N && w_colsum.is_contiguous(), "w_colsum must be int32 (N,)");
    TORCH_CHECK(bias.dtype() == torch::kFloat32 && bias.numel() == N && bias.is_contiguous(), "bias must be float32 (N,)");
    TORCH_CHECK(out_dtype == torch::kFloat16 || out_dtype == torch::kFloat32, "out_dtype must be float16 or float32");
    const at::cuda::OptionalCUDAGuard guard(a.device());
    auto out = torch::empty({M, N}, a.options().dtype(out_dtype));
    if (M == 0) return out;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (out_dtype == torch::kFloat16) {
        int8_gemm_fused_fp16_cuda((int)cfg, a.data_ptr(), w.data_ptr(), out.data_ptr(),
                                  a_scale.data_ptr<float>(), zp_shift.data_ptr<int32_t>(), w_scale.data_ptr<float>(), w_colsum.data_ptr<int32_t>(), bias.data_ptr<float>(),
                                  M, N, K, stream);
    } else {
        int8_gemm_fused_fp32_cuda((int)cfg, a.data_ptr(), w.data_ptr(), out.data_ptr(),
                                  a_scale.data_ptr<float>(), zp_shift.data_ptr<int32_t>(), w_scale.data_ptr<float>(), w_colsum.data_ptr<int32_t>(), bias.data_ptr<float>(),
                                  M, N, K, stream);
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("int4_gemm_int32", &int4_gemm_int32, "INT4 x INT4 -> INT32 GEMM (CUTLASS, sm80+)");
    m.def("int4_gemm_fused", &int4_gemm_fused, "INT4 x INT4 GEMM with fused per-token/per-channel dequantization epilogue");
    m.def("int8_gemm_int32", &int8_gemm_int32, "INT8 x INT8 -> INT32 GEMM (CUTLASS, sm80+)");
    m.def("int8_gemm_fused", &int8_gemm_fused, "INT8 x INT8 GEMM with fused per-token/per-channel dequantization epilogue");
}
