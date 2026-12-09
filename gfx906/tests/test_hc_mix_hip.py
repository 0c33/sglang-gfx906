"""Correctness and graph-captured timing of the HIP gfx906 HC mix vs the fp32
reference and the Triton gfx906 kernels.  Usage: test_hc_mix_hip.py [sweep]"""
import itertools, sys, torch, torch.nn.functional as F
from sglang.kernels.ops.gemm import gfx906_gemv as G
from sglang.kernels.ops.gemm import hc_mix_gfx906_hip as H

dev = "cuda"
torch.manual_seed(0)


def bench(fn, it=100):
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


hc, hs, L = 4, 2048, 256
ok = True
sweep = len(sys.argv) > 1 and sys.argv[1] == "sweep"
for m in (1, 2, 3, 4, 5, 8):
    x = torch.randn(m, hc * hs, device=dev, dtype=torch.float16)
    wd = torch.randn(L, hc * hs, device=dev, dtype=torch.float16) * 0.02
    wu = torch.randn(hc * hs, L, device=dev, dtype=torch.float16) * 0.05
    # fp32 reference with the kernels' single fp16 rounding of the low-rank activation
    t = F.silu((x.float() @ wd.float().T) / hc).half().float()
    gate = torch.sigmoid(t @ wu.float().T).unflatten(-1, (hc, hs))
    ref = (gate * x.float().unflatten(-1, (hc, hs))).mean(-2)
    assert H.supported(x, wd, wu, hc, hs)
    y = H.hc_mix(x, wd, wu, hc, hs)
    y_old = G.hc_mix(x, wd, wu, hc, hs)
    err = ((y.float() - ref).abs().max() / ref.abs().max()).item()
    err_old = ((y_old.float() - ref).abs().max() / ref.abs().max()).item()
    good = err < 2e-3 and torch.isfinite(y).all().item()
    ok &= good
    t_old = bench(lambda: G.hc_mix(x, wd, wu, hc, hs))
    t_new = bench(lambda: H.hc_mix(x, wd, wu, hc, hs))
    print(f"m={m}: relmax hip {err:.2e} triton {err_old:.2e} {'OK' if good else 'BAD'}   triton {t_old:6.1f} us  hip {t_new:6.1f} us")
    if sweep:
        res = []
        for dr, uj in itertools.product((1, 2, 4), (1, 2, 4, 8)):
            yy = H.hc_mix(x, wd, wu, hc, hs, dr, uj)
            e = ((yy.float() - ref).abs().max() / ref.abs().max()).item()
            if e >= 2e-3:
                print(f"   BAD config down_rows={dr} up_j={uj}: {e:.2e}"); ok = False; continue
            res.append((bench(lambda: H.hc_mix(x, wd, wu, hc, hs, dr, uj)), dr, uj))
        res.sort()
        print("   best:", ", ".join(f"{us:.1f}us dr={dr} uj={uj}" for us, dr, uj in res[:4]))
print("ALL OK" if ok else "FAILURES")
