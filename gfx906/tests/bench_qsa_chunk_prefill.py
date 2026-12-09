"""QSA sparse chunk-prefill attention on gfx906: launch-config sweep with checks.

One 2048-query chunk at the end of a CTX-token context, Qwen4-35B-A3B geometry
per TP2 rank (8 query heads, 1 KV head, head_dim 256, 2048 selected tokens as
512 blocks of 4). Every config's output is compared with the current config's
and with an fp32 reference on a sample of rows.
    python gfx906/tests/bench_qsa_chunk_prefill.py [CTX]
"""

import itertools
import sys

import torch

from sglang.srt.layers.attention.qsa import sparse_attn as sa

torch.manual_seed(0)
dev = "cuda"
H, KVH, D, TOPK, BLOCK, Q = 8, 1, 256, 2048, 4, 2048
CTX = int(sys.argv[1]) if len(sys.argv) > 1 else 9216


def make_indices(ctx):
    pos = torch.arange(ctx - Q, ctx, device=dev)  # absolute query positions
    nblk = (ctx + BLOCK - 1) // BLOCK
    blk = torch.arange(nblk, device=dev)
    visible_blk = (pos[:, None] // BLOCK) >= blk[None, :]
    scores = torch.rand(Q, nblk, device=dev)
    # recent window always selected, like the indexer's local blocks
    scores = scores + ((pos[:, None] // BLOCK - blk[None, :]) < 16).float() * 10
    scores = torch.where(visible_blk, scores, torch.full_like(scores, -1.0))
    k = min(TOPK // BLOCK, nblk)
    top = scores.topk(k, dim=1)  # score order, not position order
    tok = (top.indices[:, :, None] * BLOCK + torch.arange(BLOCK, device=dev)).flatten(1)
    ok = (tok <= pos[:, None]) & (top.values.repeat_interleave(BLOCK, 1) >= 0)
    tok = torch.where(ok, tok, torch.full_like(tok, -1)).int()
    if tok.shape[1] < TOPK:
        tok = torch.cat([tok, torch.full((Q, TOPK - tok.shape[1]), -1, device=dev, dtype=torch.int32)], 1)
    return tok[:, None, :].contiguous()


def run(q, k, v, idx, cfg):
    sa._get_best_config = lambda total_q: cfg
    cu_q = torch.tensor([0, Q], device=dev, dtype=torch.int32)
    cu_k = torch.tensor([0, CTX], device=dev, dtype=torch.int32)
    kv_lens = torch.tensor([CTX], device=dev, dtype=torch.int32)
    return sa.sparse_gqa_fwd_interface_triton_ck(q, k, v, idx, cu_q, cu_k, kv_lens, D ** -0.5, max_q=Q)


def reference_rows(q, k, v, idx, rows):
    # On the CPU: boolean masking lacks gfx906 kernels in this torch build.
    qc, kc, vc, ic = q.float().cpu(), k.float().cpu(), v.float().cpu(), idx.cpu()
    out = []
    for r in rows.tolist():
        t = ic[r, 0]
        t = t[t >= 0].long()
        s = (qc[r] @ kc[t, 0].T) * D ** -0.5
        out.append(torch.softmax(s, -1) @ vc[t, 0])
    return torch.stack(out)


def timed(fn, iters=5):
    fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters


def main():
    q = torch.randn(Q, H, D, device=dev).half()
    k = torch.randn(CTX, KVH, D, device=dev).half()
    v = torch.randn(CTX, KVH, D, device=dev).half()
    idx = make_indices(CTX)
    rows = torch.randperm(Q, device=dev)[:48]
    base_cfg = (16, 1, 1)  # what _get_best_config returns on HIP for 2048 rows
    base = run(q, k, v, idx, base_cfg)
    ref = reference_rows(q, k, v, idx, rows)
    base_err = (base[rows].float().cpu() - ref).abs().max().item()
    t_base = timed(lambda: run(q, k, v, idx, base_cfg))
    print(f"CTX={CTX} current {base_cfg}: {t_base:.2f} ms, err vs fp32 {base_err:.2e}")
    results = []
    for bn, warps, stages in itertools.product((16, 32, 64), (1, 2, 4, 8), (1, 2)):
        if bn * D * 2 * 2 * stages > 64 * 1024:
            continue
        cfg = (bn, warps, stages)
        try:
            out = run(q, k, v, idx, cfg)
            t = timed(lambda: run(q, k, v, idx, cfg))
        except Exception as e:
            print(cfg, "failed:", type(e).__name__)
            continue
        err = (out[rows].float().cpu() - ref).abs().max().item()
        diff = (out.float() - base.float()).abs().max().item()
        results.append((t, cfg, err, diff))
        print(f"{cfg}: {t:7.2f} ms  err vs fp32 {err:.2e}  max diff vs current {diff:.2e}")
    t, cfg, err, diff = min(results)
    # Same fp32 accumulation, another summation order: allow rounding noise only.
    good = err <= 1.25 * base_err + 1e-5
    print(f"best {cfg}: {t:.2f} ms ({t_base / t:.2f}x), err {err:.2e} -> {'OK' if good else 'WORSE'}")


if __name__ == "__main__":
    main()
