"""QSA packed sparse decode: split-K kernel vs the unsplit kernel and fp32.

Qwen4-35B-A3B per TP2 rank: 8 query heads, 1 KV head, head_dim 256, topk 2048.
    python gfx906/tests/test_qsa_split_decode.py [--sweep]
Passes when the split kernel is at least as close to the fp32 reference as the
unsplit kernel (up to fp32 summation-order noise) on every row.
"""

import itertools
import os
import sys

import torch

from sglang.srt.layers.attention.qsa import sparse_attn as sa

torch.manual_seed(0)
dev = "cuda"
H, KVH, D, TOPK = 8, 1, 256, 2048
SCALE = D ** -0.5


def make(counts):
    b = len(counts)
    cu_k = torch.tensor([0] + list(itertools.accumulate(counts)), dtype=torch.int32, device=dev)
    total = max(int(cu_k[-1]), 1)
    k = torch.randn(total, KVH, D, device=dev).half()
    v = torch.randn(total, KVH, D, device=dev).half()
    q = torch.randn(b, H, D, device=dev).half()
    cu_q = torch.arange(b + 1, dtype=torch.int32, device=dev)
    lens = torch.tensor(counts, dtype=torch.int32, device=dev)
    rel = torch.arange(TOPK, dtype=torch.int32, device=dev).expand(b, -1)
    rel = rel.masked_fill(rel >= lens[:, None], -1).contiguous()  # as the HIP backend builds it
    return q, k, v, cu_q, cu_k[:-1].contiguous(), lens, rel


def reference(q, k, v, cu_k, counts):
    qc, kc, vc = q.float().cpu(), k.float().cpu(), v.float().cpu()
    out = []
    for b, n in enumerate(counts):
        s0 = int(cu_k[b])
        kk, vv = kc[s0:s0 + n, 0], vc[s0:s0 + n, 0]
        p = torch.softmax((qc[b] @ kk.T) * SCALE, -1)
        out.append(p @ vv)
    return torch.stack(out)


def unsplit(q, k, v, cu_q, cu_k, lens, rel):
    return sa.sparse_gqa_packed_decode_triton(q, k, v, rel, cu_q, cu_k, lens, SCALE)


def split(q, k, v, cu_q, cu_k, lens):
    return sa.sparse_gqa_packed_decode_split_triton(q, k, v, cu_q, cu_k, lens, SCALE, TOPK)


def timed(fn, iters=50):
    fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters * 1e3  # us


def check():
    ok = True
    for counts in ([2048], [1], [37, 2048, 1000], [2047, 2048, 2048, 5], [600, 600, 600]):
        q, k, v, cu_q, cu_k, lens, rel = make(counts)
        ref = reference(q, k, v, cu_k, counts)
        e_old = (unsplit(q, k, v, cu_q, cu_k, lens, rel).float().cpu() - ref).abs().amax(dim=(1, 2))
        e_new = (split(q, k, v, cu_q, cu_k, lens).float().cpu() - ref).abs().amax(dim=(1, 2))
        good = bool(torch.all(e_new <= 1.25 * e_old + 1e-5))
        ok &= good
        print(f"counts {counts}: max err unsplit {e_old.max():.2e} split {e_new.max():.2e} {'OK' if good else 'WORSE'}")
    return ok


def speed():
    for counts in ([2048], [2048] * 3, [2048] * 4):
        q, k, v, cu_q, cu_k, lens, rel = make(counts)
        t_old = timed(lambda: unsplit(q, k, v, cu_q, cu_k, lens, rel))
        t_new = timed(lambda: split(q, k, v, cu_q, cu_k, lens))
        print(f"{len(counts)} rows x 2048 tokens: unsplit {t_old:7.1f} us  split {t_new:6.1f} us  ({t_old / t_new:.1f}x)")


def sweep():
    q, k, v, cu_q, cu_k, lens, rel = make([2048] * 3)
    best = None
    for splits, bn, warps in itertools.product((8, 16, 32, 64), (16, 32, 64), (2, 4, 8)):
        os.environ.update(SGLANG_QSA_SPLIT_NUM=str(splits), SGLANG_QSA_SPLIT_BLOCK_N=str(bn), SGLANG_QSA_SPLIT_WARPS=str(warps))
        try:
            t = timed(lambda: split(q, k, v, cu_q, cu_k, lens), iters=20)
        except Exception as e:
            print((splits, bn, warps), "failed", type(e).__name__)
            continue
        print(f"splits {splits:2d} block_n {bn:2d} warps {warps}: {t:6.1f} us")
        if best is None or t < best[0]:
            best = (t, (splits, bn, warps))
    for key in ("SGLANG_QSA_SPLIT_NUM", "SGLANG_QSA_SPLIT_BLOCK_N", "SGLANG_QSA_SPLIT_WARPS"):
        os.environ.pop(key)
    print("best", best)


if __name__ == "__main__":
    if "--sweep" in sys.argv:
        sweep()
    ok = check()
    speed()
    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)
