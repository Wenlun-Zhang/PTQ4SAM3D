"""INT4 x INT4 and INT8 x INT8 tensor-core GEMMs through CUTLASS (sm80+ IMMA),
JIT-built as one torch C++ extension on first use.

    acc[M, N] (int32) = A[M, K] (packed signed int4, row-major)
                      @ W[N, K]^T (packed signed int4, row-major = B column-major)

Packing is CUTLASS's native little-endian layout (qparams.pack_int4_interleaved):
element k of a row sits at bits [4*(k%2), 4*(k%2)+4) of byte k//2.

The int8 instance (int8_gemm.cu) takes plain int8 [M, K] / [N, K] codes; it
serves W8A8, W4A8 (4-bit weight codes held as int8) and W4A4 on GPUs without
INT4 tensor cores. Both share the fused dequantization epilogue.

CUTLASS headers are taken from $CUTLASS_PATH/include, or, failing that, from
the repository's third_party/cutlass checkout.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

_EXT = None
_BUILD_ERROR: Exception | None = None
_SRC_DIR = Path(__file__).resolve().parent / "cutlass_int4_src"


def _cutlass_include() -> Path | None:
    env = os.environ.get("CUTLASS_PATH")
    candidates = []
    if env:
        candidates.append(Path(env) / "include")
    # the project's own checkout: <ptq4sam3d>/third_party/cutlass (or CUTLASS_PATH)
    from ptq4sam3d.utils.paths import CUTLASS_DIR

    candidates.append(CUTLASS_DIR / "include")
    for c in candidates:
        if (c / "cutlass" / "gemm" / "device" / "gemm.h").exists():
            return c
    return None


def is_available() -> bool:
    if _EXT is not None:
        return True
    if _BUILD_ERROR is not None:
        return False
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= (8, 0) and _cutlass_include() is not None


def ensure_built():
    global _EXT, _BUILD_ERROR
    if _EXT is not None:
        return _EXT
    if _BUILD_ERROR is not None:
        raise _BUILD_ERROR
    inc = _cutlass_include()
    if inc is None:
        _BUILD_ERROR = RuntimeError("CUTLASS headers not found; set CUTLASS_PATH to a CUTLASS checkout")
        raise _BUILD_ERROR
    # Pin the toolkit to the one torch was built with: some imports in the
    # pipeline (warp etc.) prepend a different conda bin dir to PATH, and the
    # nvcc found there would silently change the ninja command line, triggering
    # a rebuild with an incompatible compiler.
    want = f"/usr/local/cuda-{torch.version.cuda}"
    if os.path.isdir(want):
        os.environ["CUDA_HOME"] = want
        os.environ["PATH"] = f"{want}/bin:" + os.environ.get("PATH", "")
    import torch.utils.cpp_extension as cpp_ext

    cpp_ext.CUDA_HOME = os.environ.get("CUDA_HOME", cpp_ext.CUDA_HOME)
    from torch.utils.cpp_extension import load

    cap = torch.cuda.get_device_capability(0)
    arch = f"{cap[0]}{cap[1]}"
    build_dir = Path(os.environ.get("PTQ4SAM3D_CUTLASS_BUILD", str(Path.home() / ".cache" / "ptq4sam3d_cutlass_int4")))
    build_dir.mkdir(parents=True, exist_ok=True)
    try:
        _EXT = load(
            name="ptq4sam3d_cutlass_int4",
            sources=[str(_SRC_DIR / "int4_gemm.cu"), str(_SRC_DIR / "int8_gemm.cu"), str(_SRC_DIR / "binding.cpp")],
            extra_include_paths=[str(inc), str(inc.parent / "tools" / "util" / "include")],
            extra_cuda_cflags=[
                "-O3",
                "-std=c++17",
                f"-gencode=arch=compute_{arch},code=sm_{arch}",
                "--expt-relaxed-constexpr",
                "-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1",
            ],
            extra_cflags=["-O3", "-std=c++17"],
            build_directory=str(build_dir),
            verbose=os.environ.get("PTQ4SAM3D_CUTLASS_VERBOSE", "0") == "1",
        )
    except Exception as exc:
        _BUILD_ERROR = exc
        raise
    return _EXT


def int4_gemm_int32(a_packed: torch.Tensor, w_packed: torch.Tensor) -> torch.Tensor:
    """a_packed uint8 (M, K/2), w_packed uint8 (N, K/2) -> int32 (M, N)."""
    ext = ensure_built()
    assert a_packed.dtype == torch.uint8 and w_packed.dtype == torch.uint8
    assert a_packed.shape[1] == w_packed.shape[1]
    return ext.int4_gemm_int32(a_packed.contiguous(), w_packed.contiguous())


def default_tile_cfg(M: int, N: int) -> int:
    """0: 128x256 tiles, 1: 128x128, 2: 64x128 -- chosen so the grid fills the
    84 SMs of an A6000 a few times over (see bench_cutlass_tiles in bench.py)."""
    # measured on an A6000 (device time):
    #   M<=64            cfg2 (64x128)   M=4:   5.3 vs 14.4 (cfg0)
    #   N>=4096          cfg2            4096x1024x4096: 117 vs 139; 2341x1024x4096: 70 vs 75
    #   everything else  cfg0 (128x256)  4096x1024x1024: 37 vs 40 (cfg1); K=4096: 94 vs 97
    if M <= 64 or N >= 4096:
        return 2
    return 0


def default_tile_cfg_int8(M: int, N: int) -> int:
    """INT8 instance (K tile 64): the 128x256 tile wins at every large-M shape
    of the pipeline, including N = 4096 where the INT4 heuristic picks cfg2
    (measured on an A6000, us: 4096x4096x1024 194 vs 213; 12318x4096x1024
    603 vs 747; 12318x1024x4096 582 vs 671); M <= 64 keeps the small tile
    (M=4: 11 vs 33)."""
    return 2 if M <= 64 else 0


def int4_gemm_fused(
    a_packed: torch.Tensor,
    w_packed: torch.Tensor,
    a_scale: torch.Tensor,
    zp_shift: torch.Tensor,
    w_scale: torch.Tensor,
    w_colsum: torch.Tensor,
    bias: torch.Tensor,
    out_dtype: torch.dtype,
    cfg: int | None = None,
) -> torch.Tensor:
    """out[m, n] = (acc[m, n] + w_colsum[n] * zp_shift[m]) * a_scale[m] * w_scale[n] + bias[n]
    with acc = A @ W^T over the packed signed int4 codes; out in fp16 or fp32."""
    ext = ensure_built()
    M, N = a_packed.shape[0], w_packed.shape[0]
    if cfg is None:
        cfg = default_tile_cfg(M, N)
    return ext.int4_gemm_fused(a_packed, w_packed, a_scale, zp_shift, w_scale, w_colsum, bias, out_dtype, cfg)


def int8_gemm_int32(a_q: torch.Tensor, w_q: torch.Tensor) -> torch.Tensor:
    """a_q int8 (M, K) activation codes (minus their store offset), w_q int8 (N, K) weight codes -> int32 (M, N)."""
    ext = ensure_built()
    assert a_q.dtype == torch.int8 and w_q.dtype == torch.int8
    return ext.int8_gemm_int32(a_q.contiguous(), w_q.contiguous())


def int8_gemm_fused(
    a_q: torch.Tensor,
    w_q: torch.Tensor,
    a_scale: torch.Tensor,
    zp_shift: torch.Tensor,
    w_scale: torch.Tensor,
    w_colsum: torch.Tensor,
    bias: torch.Tensor,
    out_dtype: torch.dtype,
    cfg: int | None = None,
) -> torch.Tensor:
    """int8 counterpart of int4_gemm_fused: out[m, n] = (acc[m, n] + w_colsum[n] * zp_shift[m]) * a_scale[m] * w_scale[n] + bias[n]
    with acc over the int8 codes and zp_shift = store_offset - zero_point."""
    ext = ensure_built()
    M, N = a_q.shape[0], w_q.shape[0]
    if cfg is None:
        cfg = default_tile_cfg_int8(M, N)
    return ext.int8_gemm_fused(a_q.contiguous(), w_q.contiguous(), a_scale, zp_shift, w_scale, w_colsum, bias, out_dtype, cfg)
