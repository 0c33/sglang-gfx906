"""Correctness + timing of the gfx906 skinny GEMV / HC-mix kernels vs the paths they replace."""
import torch, torch.nn.functional as F
from sglang.kernels.ops.gemm import gfx906_gemv as G

torch.manual_seed(0)
dev = "cuda"

def bench(fn, it=200):
    """GPU time per call: `it` calls captured in one graph (the server replays graphs,
    so Python launch cost is not on the critical path)."""
    for _ in range(3): fn()
    torch.cuda.synchronize()
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for _ in range(3): fn()
    torch.cuda.current_stream().wait_stream(st)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(it): fn()
    g.replay(); torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record(); g.replay(); e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / it * 1000  # us

ok = True
for dt in (torch.float16,):
    for (m, n, k) in [(1, 256, 2048), (4, 256, 2048), (1, 256, 8192), (3, 8192, 256), (16, 256, 2048), (1, 2048, 2048), (1, 512, 2048)]:
        x = torch.randn(m, k, device=dev, dtype=dt); w = torch.randn(n, k, device=dev, dtype=dt) * 0.02
        ref = (x.float() @ w.float().T)
        y = G.gemv(x, w)
        err = ((y.float() - ref).abs().max() / ref.abs().max()).item()
        good = err < 2e-3
        ok &= good
        print(f"gemv m={m:2d} n={n:5d} k={k:5d} relmax={err:.2e} {'OK' if good else 'BAD'}  triton {bench(lambda: G.gemv(x, w)):7.1f}us  rocblas {bench(lambda: F.linear(x, w)):7.1f}us")
    hc, hs, L = 4, 2048, 256
    for m in (1, 2, 4, 16):
        x = torch.randn(m, hc * hs, device=dev, dtype=dt)
        wd = torch.randn(L, hc * hs, device=dev, dtype=dt) * 0.02
        wu = torch.randn(hc * hs, L, device=dev, dtype=dt) * 0.05
        a = F.silu((x.float() @ wd.float().T) / hc).to(dt).float()
        g = torch.sigmoid(a @ wu.float().T).unflatten(-1, (hc, hs))
        ref = (g * x.float().unflatten(-1, (hc, hs))).mean(-2)
        y = G.hc_mix(x, wd, wu, hc, hs)
        err = ((y.float() - ref).abs().max() / ref.abs().max()).item()
        good = err < 5e-3
        ok &= good
        line = f"hc_mix m={m:2d} relmax={err:.2e} {'OK' if good else 'BAD'}  new {bench(lambda: G.hc_mix(x, wd, wu, hc, hs)):7.1f}us"
        try:
            from sglang.kernels.ops.gemm.hc_mix import fused_hc_mix
            y2 = fused_hc_mix(x, wd, wu, hc, hs)
            e2 = ((y2.float() - ref).abs().max() / ref.abs().max()).item()
            line += f"  persistent {bench(lambda: fused_hc_mix(x, wd, wu, hc, hs), 50):7.1f}us (relmax {e2:.2e})"
        except Exception as ex:
            line += f"  persistent n/a ({type(ex).__name__})"
        print(line)
print("ALL OK" if ok else "FAILURES")
