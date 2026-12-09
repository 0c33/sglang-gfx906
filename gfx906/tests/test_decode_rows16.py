"""Decode / speculative-verify kernels at 9-16 rows (3-5 requests x 3 tokens).

* Q8_0 split GEMV (q8_0_gfx906.gemv_rows) and the Q8 hyper-connection mix
  (hc_mix_gfx906_hip.hc_mix_q8) must equal their row-by-row results exactly
  (rows are independent).
* GGUF Q4_K MMVQ at 9 / 16 rows (now used for small matrices on HIP instead of
  MMQ) must be as close to an fp32 dequantized reference as MMQ.
    python gfx906/tests/test_decode_rows16.py
"""

import sys

import torch

import sglang.srt.layers.quantization.gguf as gguf_mod
from sglang.kernels.ops.gemm import hc_mix_gfx906_hip as hcq
from sglang.kernels.ops.gemm import q8_0_gfx906 as q8

torch.manual_seed(0)
dev = "cuda"


def q8_0_rows(n, k):
    blocks = k // 32
    scales = (torch.rand(n, blocks) * 0.02 + 0.001).half().view(torch.uint8).reshape(n, blocks, 2)
    qs = torch.randint(-127, 128, (n, blocks, 32), dtype=torch.int8).view(torch.uint8)
    return torch.cat((scales, qs), dim=2).reshape(n, blocks * 34).to(dev)


def q4_k_rows(n, k):
    blocks = k // 256
    d = (torch.rand(n, blocks, 1) * 0.01 + 0.001).half().view(torch.uint8).reshape(n, blocks, 2)
    dmin = (torch.rand(n, blocks, 1) * 0.005).half().view(torch.uint8).reshape(n, blocks, 2)
    rest = torch.randint(0, 256, (n, blocks, 140), dtype=torch.uint8)
    return torch.cat((d, dmin, rest), dim=2).reshape(n, blocks * 144).to(dev)


def check_q8_gemv():
    ok = True
    for n, k in ((6144, 2048), (2048, 4096), (2048, 512)):
        w = q8.to_split(q8_0_rows(n, k), k)
        for m in (9, 12, 13, 16):
            x = (torch.randn(m, k, device=dev) * 0.5).half()
            y = q8.gemv_rows(x, w, k)
            rows = torch.cat([q8.gemv(x[i : i + 1].contiguous(), w, k) for i in range(m)])
            same = torch.equal(y, rows)
            ok &= same
            print(f"q8 gemv_rows N={n} K={k} M={m}: {'identical to row-by-row' if same else 'DIFFERENT'}")
    return ok


def check_hc_q8():
    hc, hs, r = 4, 2048, 256
    dq, dd = hcq.q8_split(q8_0_rows(r, hc * hs), r)
    uq, ud = hcq.q8_split(q8_0_rows(hc * hs, r), hc * hs)
    ok = True
    for m in (9, 12, 16):
        x = (torch.randn(m, hc * hs, device=dev) * 0.5).half()
        assert hcq.q8_supported(x, hc, hs, r)
        y = hcq.hc_mix_q8(x, dq, dd, uq, ud, hc, hs)
        rows = torch.cat([hcq.hc_mix_q8(x[i : i + 1].contiguous(), dq, dd, uq, ud, hc, hs) for i in range(m)])
        same = torch.equal(y, rows) and bool(torch.isfinite(y).all())
        ok &= same
        print(f"hc_mix_q8 M={m}: {'identical to row-by-row' if same else 'DIFFERENT'}")
    return ok


def check_q4k_mmvq():
    ok = True
    q4k = int(gguf_mod.WeightType.Q4_K)
    for n, k in ((2048, 2048), (512, 2048), (4096, 2048)):
        w = q4_k_rows(n, k)
        wf = gguf_mod.ggml_dequantize(w, q4k, n, k, torch.float16).float()
        for m in (9, 16):
            x = (torch.randn(m, k, device=dev) * 0.5).half()
            ref = x.float() @ wf.T
            vec = gguf_mod.ggml_mul_mat_vec_a8(w, x, q4k, n)
            mmq = gguf_mod.ggml_mul_mat_a8(w, x, q4k, n)
            e_vec = (vec.float() - ref).abs().max().item()
            e_mmq = (mmq.float() - ref).abs().max().item()
            good = e_vec <= 1.25 * e_mmq + 1e-3 and bool(torch.isfinite(vec).all())
            ok &= good
            print(f"Q4_K N={n} K={k} M={m}: max err MMVQ {e_vec:.3e} MMQ {e_mmq:.3e} {'OK' if good else 'WORSE'}")
    return ok


if __name__ == "__main__":
    ok = all([check_q8_gemv(), check_hc_q8(), check_q4k_mmvq()])
    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)
