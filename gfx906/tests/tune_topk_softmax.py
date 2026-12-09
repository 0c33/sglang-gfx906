"""Router top-k softmax on gfx906: current Triton kernel vs one-wave and packed-key
variants. Bitwise comparison of ids and weights, graph-captured timing."""
import torch, triton, triton.language as tl
from sglang.kernels.ops import gfx906_ops as O


@triton.jit
def _packed(logits_ptr, bias_ptr, w_ptr, id_ptr, E, stride_l, softcap,
            K: tl.constexpr, BLOCK_E: tl.constexpr, HAS_BIAS: tl.constexpr,
            SOFTCAP: tl.constexpr, RENORM: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_E)
    mask = offs < E
    x = tl.load(logits_ptr + row * stride_l + offs, mask=mask, other=-float("inf")).to(tl.float32)
    if SOFTCAP:
        x = tl.where(mask, softcap * (2.0 * tl.sigmoid(2.0 * x / softcap) - 1.0), -float("inf"))
    if HAS_BIAS:
        x = x + tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.max(x, 0)
    p = tl.exp(x - m)
    p = tl.where(mask, p, 0.0)
    s = tl.sum(p, 0)
    bits = x.to(tl.int32, bitcast=True)
    okey = tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)
    key = (okey.to(tl.int64) << 32) | (BLOCK_E - 1 - offs).to(tl.int64)
    key = tl.where(mask, key, -9223372036854775807 - 1)
    total = 0.0
    for k in tl.static_range(K):
        best = tl.max(key, 0)
        idx = (BLOCK_E - 1 - (best & 0xFFFFFFFF)).to(tl.int32)
        ob = (best >> 32).to(tl.int32)
        xb = tl.where(ob >= 0, ob, ob ^ 0x7FFFFFFF).to(tl.float32, bitcast=True)
        wk = tl.exp(xb - m) / s
        tl.store(id_ptr + row * K + k, idx)
        tl.store(w_ptr + row * K + k, wk)
        total += wk
        key = tl.where(key == best, -9223372036854775807 - 1, key)
    if RENORM:
        for k in tl.static_range(K):
            wk = tl.load(w_ptr + row * K + k)
            tl.store(w_ptr + row * K + k, wk / total)


def bench(fn, it=200):
    for _ in range(3): fn()
    torch.cuda.synchronize()
    st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for _ in range(3): fn()
    torch.cuda.current_stream().wait_stream(st)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(it): fn()
    g.replay(); torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record(); g.replay(); e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / it * 1000


ok = True
E, K = 256, 8
for t in (1, 3, 4, 64):
    for renorm in (False, True):
        for bias in (False, True):
            g = torch.randn(t, E, device="cuda", dtype=torch.float16)
            g[0, 10] = g[0, 20] = g[0].max() + 1  # a tie
            cb = torch.randn(E, device="cuda") * 0.1 if bias else None
            w0 = torch.empty(t, K, device="cuda"); i0 = torch.empty(t, K, device="cuda", dtype=torch.int32)
            O.topk_softmax(w0, i0, g, renorm, 0.0, cb)
            ref_ids = torch.topk(g.float() + (cb if bias else 0), K, dim=-1).indices
            res = {}
            for name, kern, nw in (("cur4", O._topk_softmax_kernel, 4), ("cur1", O._topk_softmax_kernel, 1), ("packed1", _packed, 1), ("packed2", _packed, 2)):
                w = torch.empty(t, K, device="cuda"); i = torch.empty(t, K, device="cuda", dtype=torch.int32)
                f = lambda: kern[(t,)](g, cb if bias else g, w, i, E, g.stride(0), 1.0, K=K, BLOCK_E=256, HAS_BIAS=bias, SOFTCAP=False, RENORM=renorm, num_warps=nw)
                f(); torch.cuda.synchronize()
                same = torch.equal(i, i0) and torch.allclose(w, w0, rtol=2e-6, atol=1e-7)
                ok &= same
                res[name] = (bench(f), same)
            sets_ok = torch.equal(torch.sort(i0.long(), -1).values, torch.sort(ref_ids, -1).values)
            ok &= sets_ok
            print(f"t={t:3d} renorm={renorm:d} bias={bias:d} topk-set {'OK' if sets_ok else 'BAD'} | " + "  ".join(f"{n} {us:5.1f}us{'' if s else ' DIFF'}" for n, (us, s) in res.items()))
print("ALL OK" if ok else "FAILURES")
