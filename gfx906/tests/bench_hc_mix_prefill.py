"""HC input mix at prefill row counts: accuracy vs an fp32 reference, then speed.

Run on one gfx906 GPU (gfx906/tests are run in the rocm102 container):
    python gfx906/tests/bench_hc_mix_prefill.py [--sweep]
The new path must be at least as accurate as the current one (max and mean
absolute error against the fp32 reference, on every row count).
"""

import itertools
import sys

import torch
import torch.nn.functional as F
from sgl_kernel.quantization import _triton_matmul

from sglang.kernels.ops.gemm import hc_mix_prefill_gfx906 as hm

HC, HS, R = 4, 2048, 256
torch.manual_seed(0)
dev = "cuda"


def current(x, down, up):
    # HyperConnection._mix_compute on gfx906 (eager): _hc_linear -> _triton_matmul.
    z = F.silu(_triton_matmul(x, down) / HC)
    g = torch.sigmoid(_triton_matmul(z, up))
    return (g.unflatten(-1, (HC, HS)) * x.unflatten(-1, (HC, HS))).mean(dim=-2)


def reference(x, down, up):
    xf, df, uf = x.float(), down.float(), up.float()
    z = F.silu((xf @ df.T) / HC)
    g = torch.sigmoid(z @ uf.T)
    return (g.unflatten(-1, (HC, HS)) * xf.unflatten(-1, (HC, HS))).mean(dim=-2)


def timed(fn, iters=20):
    fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters


def inputs(m):
    x = torch.randn(m, HC * HS, device=dev).half()
    down = (torch.randn(R, HC * HS, device=dev) * 0.02).half()
    up = (torch.randn(HC * HS, R, device=dev) * 0.05).half()
    return x, down, up


def check(rows=(17, 300, 1024, 2048)):
    ok = True
    for m in rows:
        x, down, up = inputs(m)
        assert hm.hc_mix_prefill_supported(x, down, up, HC, HS)
        ref = reference(x, down, up)
        e_cur = (current(x, down, up).float() - ref).abs()
        e_new = (hm.hc_mix_prefill(x, down, up, HC, HS).float() - ref).abs()
        good = e_new.max() <= e_cur.max() and e_new.mean() <= e_cur.mean()
        ok &= bool(good)
        print(
            f"M={m:5d} err max/mean: current {e_cur.max():.3e}/{e_cur.mean():.3e}"
            f"  new {e_new.max():.3e}/{e_new.mean():.3e}  {'OK' if good else 'WORSE'}"
        )
    return ok


def speed(m=2048):
    x, down, up = inputs(m)
    t_cur = timed(lambda: current(x, down, up))
    t_new = timed(lambda: hm.hc_mix_prefill(x, down, up, HC, HS))
    t_blas = timed(lambda: (x @ down.T, torch.empty(m, R, device=dev).half() @ up.T))
    print(f"M={m}: current {t_cur:.3f} ms  new {t_new:.3f} ms  (rocBLAS GEMMs only {t_blas:.3f} ms)")
    return t_new


def sweep(m=2048):
    x, down, up = inputs(m)
    best_d = None
    for bm, bn, bk, split, warps, stages in itertools.product(
        (32, 64, 128), (64, 128, 256), (32, 64), (1, 2, 4, 8), (4, 8), (1, 2)
    ):
        if (HC * HS) % (split * bk) or bm * bk * 2 + bn * bk * 2 > 64 * 1024 // stages:
            continue
        hm.set_configs(down=(bm, bn, bk, split, warps, stages))
        try:
            t = timed(lambda: hm.hc_mix_prefill(x, down, up, HC, HS), iters=10)
        except Exception as e:  # out of resources, ...
            continue
        if best_d is None or t < best_d[0]:
            best_d = (t, (bm, bn, bk, split, warps, stages))
    hm.set_configs(down=best_d[1])
    print("best down", best_d)
    best_u = None
    for bm, bn, bk, warps, stages in itertools.product(
        (32, 64, 128), (32, 64, 128), (32, 64), (4, 8), (1, 2)
    ):
        if bm * bk * 2 + bn * bk * 2 > 64 * 1024 // stages:
            continue
        hm.set_configs(up=(bm, bn, bk, warps, stages))
        try:
            t = timed(lambda: hm.hc_mix_prefill(x, down, up, HC, HS), iters=10)
        except Exception:
            continue
        if best_u is None or t < best_u[0]:
            best_u = (t, (bm, bn, bk, warps, stages))
    hm.set_configs(up=best_u[1])
    print("best up (total with best down)", best_u)


if __name__ == "__main__":
    if "--sweep" in sys.argv:
        sweep()
    ok = check()
    for m in (512, 2048):
        speed(m)
    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)
