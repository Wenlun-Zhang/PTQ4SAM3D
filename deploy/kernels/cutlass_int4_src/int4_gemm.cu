// INT4 x INT4 -> INT32 GEMM on Ampere tensor cores via CUTLASS 2.x device API,
// in two flavours:
//   int4_gemm_int32_cuda   raw int32 accumulator out (dequantized by a separate kernel)
//   int4_gemm_fused_cuda   epilogue visitor tree fused into the GEMM:
//        out[m,n] = ( acc[m,n] + colsum[n] * zp_shift[m] ) * a_scale[m] * w_scale[n] + bias[n]
//     stored directly as fp16 / fp32 -- no int32 round trip through HBM.
//
//   C[M, N] = A[M, K] * B[K, N],  A row-major int4b_t, B column-major int4b_t
//   (B column-major [K, N] is exactly a row-major weight matrix W[N, K]).
// include order matters: the 2.x epilogue visitor headers assume the gemm /
// numeric_conversion headers are already in scope (as in CUTLASS example 47)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_types.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/gemm/device/gemm_universal.h>
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>
#include <cutlass/gemm/kernel/default_gemm_universal_with_visitor.h>
#include <cutlass/gemm/device/gemm_universal_adapter.h>

#include <stdexcept>
#include <string>

using ElementA = cutlass::int4b_t;
using ElementB = cutlass::int4b_t;
using ElementAccumulator = int32_t;

static void check(cutlass::Status status, const char* what) {
    if (status != cutlass::Status::kSuccess) {
        throw std::runtime_error(std::string("CUTLASS int4 gemm ") + what + ": " + cutlassGetStatusString(status));
    }
}

// ----------------------------------------------------------------------------
// unfused: int32 out
// ----------------------------------------------------------------------------
template <typename TB, typename WS, int Stages>
using GemmInt32 = cutlass::gemm::device::Gemm<
    ElementA, cutlass::layout::RowMajor,
    ElementB, cutlass::layout::ColumnMajor,
    int32_t, cutlass::layout::RowMajor,
    ElementAccumulator,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    TB, WS,
    cutlass::gemm::GemmShape<16, 8, 64>,
    cutlass::epilogue::thread::LinearCombination<int32_t, 128 / cutlass::sizeof_bits<int32_t>::value, ElementAccumulator, ElementAccumulator>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    Stages>;

template <typename GemmT>
static void run_gemm_int32(const void* a, const void* b, int32_t* c, int M, int N, int K, cudaStream_t stream) {
    typename GemmT::Arguments args({M, N, K}, {reinterpret_cast<const ElementA*>(a), K}, {reinterpret_cast<const ElementB*>(b), K}, {c, N}, {c, N}, {1, 0});
    GemmT gemm;
    check(gemm.can_implement(args), "cannot implement");
    check(gemm.initialize(args, nullptr, stream), "initialize");
    check(gemm(stream), "run");
}

void int4_gemm_int32_cuda(const void* a, const void* b, int32_t* c, int M, int N, int K, cudaStream_t stream) {
    if (M <= 64) {
        run_gemm_int32<GemmInt32<cutlass::gemm::GemmShape<64, 128, 128>, cutlass::gemm::GemmShape<32, 64, 128>, 4>>(a, b, c, M, N, K, stream);
    } else {
        run_gemm_int32<GemmInt32<cutlass::gemm::GemmShape<128, 256, 128>, cutlass::gemm::GemmShape<64, 64, 128>, 3>>(a, b, c, M, N, K, stream);
    }
}

// ----------------------------------------------------------------------------
// fused epilogue (EVT)
// ----------------------------------------------------------------------------
using namespace cute;

template <typename TB, typename WS, int Stages, typename ElementOut>
struct FusedGemm {
    static constexpr int AlignmentAB = 128 / cutlass::sizeof_bits<ElementA>::value;  // 32 int4 per 128-bit access
    using ElementC = int32_t;                                                        // epilogue thread-map element
    static constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;   // 4
    static constexpr int EpilogueStages = 1;
    static constexpr auto RoundStyle = cutlass::FloatRoundStyle::round_to_nearest;

    using ThreadMap = cutlass::epilogue::threadblock::OutputTileThreadLayout<TB, WS, ElementC, AlignmentC, EpilogueStages>;

    using Accum = cutlass::epilogue::threadblock::VisitorAccFetch;
    using RowI32 = cutlass::epilogue::threadblock::VisitorRowBroadcast<ThreadMap, int32_t, Stride<_0, _1, int32_t>>;  // per-N
    using ColI32 = cutlass::epilogue::threadblock::VisitorColBroadcast<ThreadMap, int32_t, Stride<_1, _0, int32_t>>;  // per-M
    using RowF32 = cutlass::epilogue::threadblock::VisitorRowBroadcast<ThreadMap, float, Stride<_0, _1, int32_t>>;
    using ColF32 = cutlass::epilogue::threadblock::VisitorColBroadcast<ThreadMap, float, Stride<_1, _0, int32_t>>;

    using MulI = cutlass::epilogue::threadblock::VisitorCompute<cutlass::multiplies, int32_t, int32_t, RoundStyle>;
    using AddI = cutlass::epilogue::threadblock::VisitorCompute<cutlass::plus, int32_t, int32_t, RoundStyle>;
    using MulF = cutlass::epilogue::threadblock::VisitorCompute<cutlass::multiplies, float, float, RoundStyle>;
    using AddF = cutlass::epilogue::threadblock::VisitorCompute<cutlass::plus, float, float, RoundStyle>;

    using EVTZp = cutlass::epilogue::threadblock::Sm80EVT<MulI, RowI32, ColI32>;        // colsum[n] * zp_shift[m]
    using EVTCorr = cutlass::epilogue::threadblock::Sm80EVT<AddI, Accum, EVTZp>;         // acc + that
    using EVTAs = cutlass::epilogue::threadblock::Sm80EVT<MulF, EVTCorr, ColF32>;        // * a_scale[m]  (int32 -> float)
    using EVTWs = cutlass::epilogue::threadblock::Sm80EVT<MulF, EVTAs, RowF32>;          // * w_scale[n]
    using EVTBias = cutlass::epilogue::threadblock::Sm80EVT<AddF, EVTWs, RowF32>;        // + bias[n]
    using Store = cutlass::epilogue::threadblock::VisitorAuxStore<ThreadMap, ElementOut, RoundStyle, Stride<int64_t, _1, int64_t>>;
    using EVTD = cutlass::epilogue::threadblock::Sm80EVT<Store, EVTBias>;

    using VisitorKernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
        ElementA, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, AlignmentAB,
        ElementB, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, AlignmentAB,
        ElementC, cutlass::layout::RowMajor, AlignmentC,
        ElementAccumulator,
        float,
        cutlass::arch::OpClassTensorOp,
        cutlass::arch::Sm80,
        TB, WS,
        cutlass::gemm::GemmShape<16, 8, 64>,
        EVTD,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
        Stages,
        cutlass::arch::OpMultiplyAddSaturate,
        EpilogueStages>::GemmKernel;

    // GemmWithEpilogueVisitor inherits GemmUniversal PRIVATELY (CUTLASS 3.5.1),
    // so GemmUniversalAdapter / GemmUniversalBase cannot reach the members they
    // need through it. Re-export them via the public `Base` alias.
    struct Kernel : public VisitorKernel {
        using Base = typename VisitorKernel::Base;  // the GemmUniversal<Mma, Epilogue, Swizzle>
        using Mma = typename Base::Mma;
        using Epilogue = typename Base::Epilogue;
        using EpilogueOutputOp = typename Base::EpilogueOutputOp;
        using WarpShape = typename Base::WarpShape;
        using InstructionShape = typename Base::InstructionShape;
        using Operator = typename Base::Operator;
        using Arguments = typename VisitorKernel::Arguments;
        static cutlass::ComplexTransform const kTransformA = Base::kTransformA;
        static cutlass::ComplexTransform const kTransformB = Base::kTransformB;
        static int const kAlignmentA = Base::kAlignmentA;
        static int const kAlignmentB = Base::kAlignmentB;
        static int const kThreadCount = Base::kThreadCount;
        static cutlass::Status can_implement(Arguments const& args) { return Base::can_implement(args); }
        static cutlass::Status can_implement(cutlass::gemm::GemmCoord const& problem_size) { return Base::can_implement(problem_size); }
    };
    using Device = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

    static void run(const void* a, const void* b, ElementOut* out,
                    const float* a_scale, const int32_t* zp_shift,
                    const float* w_scale, const int32_t* w_colsum, const float* bias,
                    int M, int N, int K, cudaStream_t stream) {
        typename EVTD::Arguments callback_args{
            {   // EVTBias
                {   // EVTWs
                    {   // EVTAs
                        {   // EVTCorr
                            {},  // Accum
                            {   // EVTZp
                                {w_colsum, 0, {_0{}, _1{}, int32_t(N)}},   // colsum (per-N)
                                {zp_shift, 0, {_1{}, _0{}, int32_t(M)}},   // zp_shift (per-M)
                                {}                                          // MulI
                            },
                            {}   // AddI
                        },
                        {a_scale, 0.f, {_1{}, _0{}, int32_t(M)}},   // a_scale (per-M)
                        {}                                           // MulF
                    },
                    {w_scale, 0.f, {_0{}, _1{}, int32_t(N)}},   // w_scale (per-N)
                    {}                                           // MulF
                },
                {bias, 0.f, {_0{}, _1{}, int32_t(N)}},   // bias (per-N)
                {}                                        // AddF
            },
            {out, {int64_t(N), _1{}, int64_t(M) * int64_t(N)}}   // Store
        };
        typename Device::Arguments args(
            cutlass::gemm::GemmUniversalMode::kGemm,
            {M, N, K},
            1,
            callback_args,
            reinterpret_cast<const ElementA*>(a),
            reinterpret_cast<const ElementB*>(b),
            nullptr, nullptr,
            int64_t(M) * K, int64_t(N) * K, 0, 0,
            K, K, 0, 0);
        Device gemm;
        check(gemm.can_implement(args), "(fused) cannot implement");
        size_t ws = gemm.get_workspace_size(args);
        if (ws != 0) throw std::runtime_error("CUTLASS int4 fused gemm unexpectedly needs workspace");
        check(gemm.initialize(args, nullptr, stream), "(fused) initialize");
        check(gemm.run(stream), "(fused) run");
    }
};

// tile configurations, selected by `cfg`
//   0: 128x256x128 / 64x64x128, 3 stages  (large M and N)
//   1: 128x128x128 / 64x64x128, 4 stages
//   2:  64x128x128 / 32x64x128, 4 stages  (short M)
template <typename ElementOut>
static void dispatch_fused(int cfg, const void* a, const void* b, ElementOut* out,
                           const float* a_scale, const int32_t* zp_shift, const float* w_scale, const int32_t* w_colsum, const float* bias,
                           int M, int N, int K, cudaStream_t stream) {
    using S = cutlass::gemm::GemmShape<128, 256, 128>; using WS0 = cutlass::gemm::GemmShape<64, 64, 128>;
    using S1 = cutlass::gemm::GemmShape<128, 128, 128>;
    using S2 = cutlass::gemm::GemmShape<64, 128, 128>; using WS2 = cutlass::gemm::GemmShape<32, 64, 128>;
    switch (cfg) {
        case 0: FusedGemm<S, WS0, 3, ElementOut>::run(a, b, out, a_scale, zp_shift, w_scale, w_colsum, bias, M, N, K, stream); break;
        case 1: FusedGemm<S1, WS0, 4, ElementOut>::run(a, b, out, a_scale, zp_shift, w_scale, w_colsum, bias, M, N, K, stream); break;
        case 2: FusedGemm<S2, WS2, 4, ElementOut>::run(a, b, out, a_scale, zp_shift, w_scale, w_colsum, bias, M, N, K, stream); break;
        default: throw std::runtime_error("unknown tile cfg");
    }
}

void int4_gemm_fused_fp16_cuda(int cfg, const void* a, const void* b, void* out,
                               const float* a_scale, const int32_t* zp_shift, const float* w_scale, const int32_t* w_colsum, const float* bias,
                               int M, int N, int K, cudaStream_t stream) {
    dispatch_fused<cutlass::half_t>(cfg, a, b, reinterpret_cast<cutlass::half_t*>(out), a_scale, zp_shift, w_scale, w_colsum, bias, M, N, K, stream);
}

void int4_gemm_fused_fp32_cuda(int cfg, const void* a, const void* b, void* out,
                               const float* a_scale, const int32_t* zp_shift, const float* w_scale, const int32_t* w_colsum, const float* bias,
                               int M, int N, int K, cudaStream_t stream) {
    dispatch_fused<float>(cfg, a, b, reinterpret_cast<float*>(out), a_scale, zp_shift, w_scale, w_colsum, bias, M, N, K, stream);
}
