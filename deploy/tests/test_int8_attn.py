"""Integer-QK^T flash attention (kernels/triton_int8_attn.py) vs the simulated
path (fake-quantized fp Q / K -> torch SDPA flash), both against an fp64
reference of the same quantized attention.

Checks, for 4 / 8 bit, asymmetric / symmetric, fp16 / bf16 / fp32, at the
ss_generator shapes (self-attention 4096 x 4100, cross-attention 4096 x ~1370,
the 4-token pose stream) and a few ragged shapes:

  1. quantize_rows reproduces DynamicPerTokenFakeQuantize bit for bit
     ((code + offset) * scale cast to the input dtype == fake-quant output);
  2. the kernel's output is at least as close to the fp64 reference as the
     simulated path is (it should be closer: exact integer scores, one fp32
     scale application);
  3. timing: FP flash (sdpa) / simulated (fused Q/K fake-quant + sdpa) /
     integer kernel incl. quantization / integer kernel alone.

Run:  CUDA_VISIBLE_DEVICES=0 python ptq4sam3d/deploy/tests/test_int8_attn.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ptq4sam3d.deploy.kernels.triton_int8_attn import int8_qk_attention, int8_qk_attention_from_codes, quantize_rows  # noqa: E402
from ptq4sam3d.deploy.kernels.triton_w4a4 import fake_quantize_per_token  # noqa: E402
from ptq4sam3d.deploy.tests.test_qk_quant import make_fake_quantizer, timeit  # noqa: E402
from ptq4sam3d.quantization.utils_quant import quant_bounds  # noqa: E402

ATOL = {torch.float16: 1e-3, torch.bfloat16: 8e-3, torch.float32: 2e-5}
OUT_TOL = {torch.float16: 2.5e-3, torch.bfloat16: 2e-2, torch.float32: 2e-5}  # output-dtype rounding of values up to ~4


def sdpa_blhd(q, k, v):
    """torch SDPA on the [B, L, H, D] layout, as full_attn does under BACKEND=sdpa."""
    o = F.scaled_dot_product_attention(q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3))
    return o.permute(0, 2, 1, 3)


def reference64(q64, k64, v64):
    """fp64 attention on the CPU. (torch 2.5.1's CUDA fp64 einsum returns
    wrong values for some shapes, e.g. B=2 Lq=300 Lk=517 H=8: max error 3.9
    against the CPU result, while the integer kernel and SDPA agree with the
    CPU result to 1e-5.)"""
    q64, k64, v64 = q64.cpu(), k64.cpu(), v64.cpu()
    s = torch.einsum("blhd,bmhd->bhlm", q64, k64) / (q64.shape[-1] ** 0.5)
    p = torch.softmax(s, dim=-1)
    return torch.einsum("bhlm,bmhd->blhd", p, v64)


def make_inputs(B, Lq, Lk, H, D, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn((B, Lq, H, D), device="cuda", generator=g) * 1.5
    k = torch.randn((B, Lk, H, D), device="cuda", generator=g) * 1.5
    v = torch.randn((B, Lk, H, D), device="cuda", generator=g)
    # heavy-tailed channels, as after qk_rms_norm with a learned gamma
    q[..., ::7] *= 6.0
    k[..., 3::11] *= 6.0
    return q.to(dtype), k.to(dtype), v.to(dtype)


def check_case(B, Lq, Lk, H, D, bit, symmetric, dtype, seed=0, q_rho=1.0, k_rho=1.0):
    qmin, qmax = quant_bounds(bit, symmetric)
    q, k, v = make_inputs(B, Lq, Lk, H, D, dtype, seed)
    q_fq, k_fq = make_fake_quantizer(bit, symmetric, q_rho)(q), make_fake_quantizer(bit, symmetric, k_rho)(k)

    # 1. codes reproduce the fake quantizer
    qc, qs, qo, qsum = quantize_rows(q, qmin, qmax, symmetric, rho=q_rho)
    kc, ks, ko, ksum = quantize_rows(k, qmin, qmax, symmetric, rho=k_rho)
    q_deq = ((qc.int() + qo[..., None]).float() * qs[..., None]).to(dtype)
    k_deq = ((kc.int() + ko[..., None]).float() * ks[..., None]).to(dtype)
    codes_exact = torch.equal(q_deq, q_fq) and torch.equal(k_deq, k_fq)
    sums_exact = torch.equal(qsum, qc.int().sum(-1)) and torch.equal(ksum, kc.int().sum(-1))

    # 2. fp64 reference of the quantized attention (exact dequantized values)
    q64 = (qc.int() + qo[..., None]).double() * qs[..., None].double()
    k64 = (kc.int() + ko[..., None]).double() * ks[..., None].double()
    ref = reference64(q64, k64, v.double())
    out = int8_qk_attention(q, k, v, qmin, qmax, symmetric, q_rho=q_rho, k_rho=k_rho)
    sim = sdpa_blhd(q_fq, k_fq, v)
    err_kernel = (out.double().cpu() - ref).abs().max().item()
    err_sim = (sim.double().cpu() - ref).abs().max().item()
    ok = codes_exact and sums_exact and out.dtype == v.dtype and err_kernel <= max(err_sim, ATOL[dtype])
    tag = "OK  " if ok else "FAIL"
    rho_tag = "" if q_rho == 1.0 and k_rho == 1.0 else f" rho={q_rho}/{k_rho}"
    print(
        f"[{tag}] B={B} Lq={Lq} Lk={Lk} H={H} D={D} bit={bit} {'sym' if symmetric else 'asym'} {str(dtype)[6:]}{rho_tag}: "
        f"codes {'exact' if codes_exact else 'MISMATCH'}, sums {'exact' if sums_exact else 'MISMATCH'}, "
        f"max|err| kernel {err_kernel:.2e} vs simulated {err_sim:.2e}",
        flush=True,
    )
    return ok


def torch_rms_norm(x, gamma, scale):
    """MultiHeadRMSNorm.forward as the model computes it."""
    return (F.normalize(x, dim=-1) * gamma * scale).to(x.dtype)


def rms_case(B, Lq, Lk1, Lk2, H, D, bit, symmetric, dtype=torch.float16, seed=0, q_rho=1.0, k_rhos=(1.0, 1.0)):
    """ss_generator self-attention form: rms-norm fused into the Q / K
    quantization, K / V as (stream, pose) segments vs the torch path
    (rms-norm, fake quantizer, concatenation, SDPA) and an fp64 reference.
    `k_rhos`: the clip ratio of each K segment (the model's own stream and
    the reused protected-stream codes carry different rho under GPR)."""
    from ptq4sam3d.deploy.kernels.triton_int8_attn import int8_qk_attention_rms

    qmin, qmax = quant_bounds(bit, symmetric)
    g = torch.Generator(device="cuda").manual_seed(seed)
    q, k1, v1 = make_inputs(B, Lq, Lk1, H, D, dtype, seed)
    k2 = (torch.randn((B, Lk2, H, D), device="cuda", generator=g) * 1.5).to(dtype)
    v2 = torch.randn((B, Lk2, H, D), device="cuda", generator=g).to(dtype)
    gamma_q = (torch.rand((H, D), device="cuda", generator=g) * 1.5 + 0.25)
    gamma_k1 = (torch.rand((H, D), device="cuda", generator=g) * 1.5 + 0.25)
    gamma_k2 = (torch.rand((H, D), device="cuda", generator=g) * 1.5 + 0.25)
    scale = D ** 0.5
    fq_q, fq_k1, fq_k2 = (make_fake_quantizer(bit, symmetric, r) for r in (q_rho, *k_rhos))
    q_n = torch_rms_norm(q, gamma_q, scale)
    v = torch.cat([v1, v2], dim=1)
    q_fq = fq_q(q_n)
    k_fq = torch.cat([fq_k1(torch_rms_norm(k1, gamma_k1, scale)), fq_k2(torch_rms_norm(k2, gamma_k2, scale))], dim=1)

    # The fused rms-norm recomputes the row norm with its own reduction order;
    # where torch's fp32 norm and ours fall on different sides of an fp16
    # rounding boundary (~5e-4 of the rows) the whole normalized row moves by
    # one fp16 ulp and some of its codes change. So: (a) report that code
    # mismatch rate against torch's path, (b) check the attention arithmetic
    # against an fp64 reference built from the kernel's OWN codes (quantize_rows
    # shares the jit functions the attention kernel applies to Q).
    def own(x, gamma, rho):
        c, s, o, _ = quantize_rows(x, qmin, qmax, symmetric, rms_gamma=gamma, rms_scale=scale, rho=rho)
        return (c.int() + o[..., None]).float() * s[..., None]

    q_own = own(q, gamma_q, q_rho)
    k_own = torch.cat([own(k1, gamma_k1, k_rhos[0]), own(k2, gamma_k2, k_rhos[1])], dim=1)
    q_code_rate = (q_own.to(dtype) != q_fq).float().mean().item()
    k_code_rate = (k_own.to(dtype) != k_fq).float().mean().item()
    ref_own = reference64(q_own.double(), k_own.double(), v.double())
    ref_torch = reference64(q_fq.double(), k_fq.double(), v.double())
    out = int8_qk_attention_rms(q, gamma_q, [(k1, gamma_k1), (k2, gamma_k2)], [v1, v2], scale, qmin, qmax, symmetric, q_rho=q_rho, k_rhos=list(k_rhos))
    sim = sdpa_blhd(q_fq, k_fq, v)
    err_own = (out.double().cpu() - ref_own).abs().max().item()
    err_torch = (out.double().cpu() - ref_torch).abs().max().item()
    err_sim = (sim.double().cpu() - ref_torch).abs().max().item()
    ok = (
        out.dtype == v.dtype and torch.isfinite(out).all().item()
        and q_code_rate <= 1e-3 and k_code_rate <= 1e-3 and err_own <= OUT_TOL[dtype]
    )
    rho_tag = "" if q_rho == 1.0 and tuple(k_rhos) == (1.0, 1.0) else f" rho={q_rho}/{k_rhos[0]},{k_rhos[1]}"
    print(
        f"[{'OK  ' if ok else 'FAIL'}] RMS+segments B={B} Lq={Lq} Lk={Lk1}+{Lk2} H={H} D={D} bit={bit} {'sym' if symmetric else 'asym'} {str(dtype)[6:]}{rho_tag}: "
        f"Q / K codes differ from torch's rms-norm path {q_code_rate:.1e} / {k_code_rate:.1e}; max|err| vs own-code reference {err_own:.2e} "
        f"(vs torch-path reference {err_torch:.2e}; simulated path {err_sim:.2e})",
        flush=True,
    )
    return ok


def bench(B, Lq, Lk, H, D, bit, symmetric, dtype=torch.float16):
    qmin, qmax = quant_bounds(bit, symmetric)
    q, k, v = make_inputs(B, Lq, Lk, H, D, dtype, 1)
    q2, k2 = q.reshape(-1, D), k.reshape(-1, D)

    def simulated():
        qf = fake_quantize_per_token(q2, qmin, qmax, symmetric).view_as(q)
        kf = fake_quantize_per_token(k2, qmin, qmax, symmetric).view_as(k)
        return sdpa_blhd(qf, kf, v)

    k_codes = quantize_rows(k, qmin, qmax, symmetric)
    t_fp = timeit(lambda: sdpa_blhd(q, k, v))
    t_sim = timeit(simulated)
    t_int = timeit(lambda: int8_qk_attention(q, k, v, qmin, qmax, symmetric))
    t_int_only = timeit(lambda: int8_qk_attention_from_codes(q, *k_codes, v, qmin, qmax, symmetric))
    print(
        f"[TIME] B={B} Lq={Lq} Lk={Lk} H={H} D={D} bit={bit} {'sym' if symmetric else 'asym'} {str(dtype)[6:]}: "
        f"FP sdpa {t_fp:.3f} ms | simulated (fused fq x2 + sdpa) {t_sim:.3f} ms | "
        f"int8 kernel incl. K quantize {t_int:.3f} ms | int8 kernel alone (Q quantized in-kernel) {t_int_only:.3f} ms",
        flush=True,
    )


def main() -> int:
    torch.manual_seed(0)
    shapes = [
        (1, 4096, 4100, 16, 64),  # ss_generator self-attention (shape queries, shape + pose keys)
        (1, 4096, 1370, 16, 64),  # ss_generator cross-attention
        (1, 4, 4, 16, 64),  # pose stream
        (2, 300, 517, 8, 64),  # ragged
        (2, 257, 129, 4, 128),  # D = 128
        (3, 65, 2, 2, 32),  # tiny
    ]
    ok = True
    for bit, symmetric in ((4, False), (4, True), (8, False), (8, True)):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for shape in shapes:
                if dtype != torch.float16 and shape[1] > 1000 and bit != 4:
                    continue  # keep the big shapes to the pipeline dtype for the 8-bit sweep
                ok &= check_case(*shape, bit, symmetric, dtype)
    for bit, symmetric in ((4, False), (4, True), (8, False), (8, True)):
        ok &= rms_case(2, 4096, 4096, 4, 16, 64, bit, symmetric)  # ss_generator shape stream: own keys + 4 pose keys
        ok &= rms_case(1, 300, 517, 37, 8, 64, bit, symmetric)
        ok &= rms_case(1, 65, 2, 1, 2, 32, bit, symmetric, dtype=torch.bfloat16)
    # GPR clip ratios: the pose call (own rho = 1) reading the shape stream's codes (rho < 1), and vice versa
    for bit, symmetric in ((4, False), (8, False), (4, True)):
        for dtype in (torch.float16, torch.float32):
            ok &= check_case(1, 4096, 1370, 16, 64, bit, symmetric, dtype, q_rho=0.7, k_rho=0.55)
            ok &= check_case(2, 300, 517, 8, 64, bit, symmetric, dtype, q_rho=0.5, k_rho=1.0)
        ok &= rms_case(2, 4096, 4096, 4, 16, 64, bit, symmetric, q_rho=0.8, k_rhos=(0.6, 1.0))
        ok &= rms_case(1, 4, 4, 4096, 16, 64, bit, symmetric, q_rho=1.0, k_rhos=(1.0, 0.6))  # the pose call
    print()
    for bit, symmetric in ((4, False), (8, False), (8, True)):
        bench(1, 4096, 4100, 16, 64, bit, symmetric)
    bench(1, 4096, 1370, 16, 64, 4, False)
    bench(1, 4, 4, 16, 64, 4, False)
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
