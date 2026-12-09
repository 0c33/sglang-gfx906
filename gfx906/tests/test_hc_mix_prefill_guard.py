"""HC mix prefill kernels: no writes outside their buffers, inputs untouched.

Every tensor the kernels touch is carved out of a larger buffer filled with a
sentinel; after each launch the guard bands must still hold it and x / the
weights must be bit-identical. Repeated many times with async launches, at
several row counts and with each launch config; the shipped configs must not
spill registers.
    python gfx906/tests/test_hc_mix_prefill_guard.py
"""

import sys

import torch

from sglang.kernels.ops.gemm import hc_mix_prefill_gfx906 as hm

HC, HS, R = 4, 2048, 256
GUARD = 1 << 16
dev = "cuda"
torch.manual_seed(0)


def carved(shape, dtype, fill):
    n = 1
    for s in shape:
        n *= s
    buf = torch.full((n + 2 * GUARD,), fill, dtype=dtype, device=dev)
    return buf, buf[GUARD:GUARD + n].view(shape)


def guards_ok(buf, n, fill):
    return bool((buf[:GUARD] == fill).all()) and bool((buf[GUARD + n:] == fill).all())


_orig_empty = torch.empty


def run(m, cfg, reps):
    xb, x = carved((m, HC * HS), torch.float16, 7.0)
    x.copy_(torch.randn(m, HC * HS, device=dev).half())
    db, down = carved((R, HC * HS), torch.float16, 7.0)
    down.copy_((torch.randn(R, HC * HS, device=dev) * 0.02).half())
    ub, up = carved((HC * HS, R), torch.float16, 7.0)
    up.copy_((torch.randn(HC * HS, R, device=dev) * 0.05).half())
    ob, out = carved((m, HS), torch.float16, 7.0)
    x0, d0, u0 = x.clone(), down.clone(), up.clone()
    hm.set_configs(*cfg)
    # partials / z are allocated inside: guard them by allocating from a pool
    # surrounded with sentinels.
    pools = []

    def guarded_empty(*shape, dtype=None, device=None, **kw):
        shape = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        b, t = carved(tuple(shape), dtype or torch.float32, -12345.0)
        pools.append((b, t.numel()))
        return t

    torch.empty = guarded_empty
    try:
        for _ in range(reps):
            hm.hc_mix_prefill(x, down, up, HC, HS, out=out)
    finally:
        torch.empty = _orig_empty
    torch.cuda.synchronize()
    ok = guards_ok(xb, x.numel(), 7.0) and guards_ok(db, down.numel(), 7.0)
    ok &= guards_ok(ub, up.numel(), 7.0) and guards_ok(ob, out.numel(), 7.0)
    ok &= all(guards_ok(b, n, -12345.0) for b, n in pools)
    ok &= torch.equal(x, x0) and torch.equal(down, d0) and torch.equal(up, u0)
    ok &= bool(torch.isfinite(out).all())
    return ok


def spills(kernel):
    found = []
    for cache in kernel.device_caches.values():
        cache = cache[0] if isinstance(cache, tuple) else cache
        found += [compiled.n_spills for compiled in cache.values()]
    return found


if __name__ == "__main__":
    # The shipped configs must not spill (runtime scratch memory outside the
    # PyTorch pool ran out at long context in the server).
    hm._hc_down.device_caches.clear()
    hm._hc_up_mix.device_caches.clear()
    run(2048, (hm._DOWN_CFG, hm._UP_CFG), reps=1)
    no_spill = spills(hm._hc_down) == [0] and spills(hm._hc_up_mix) == [0]
    print(f"spills down {spills(hm._hc_down)} up {spills(hm._hc_up_mix)}: {'OK' if no_spill else 'SPILLS'}")
    cfgs = {
        "shipped": (hm._DOWN_CFG, hm._UP_CFG),
        "conservative": ((64, 64, 32, 4, 4, 1), (64, 64, 32, 4, 1)),
    }
    all_ok = no_spill
    for name, cfg in cfgs.items():
        for m in (17, 35, 130, 1000, 2047, 2048):
            ok = run(m, cfg, reps=20)
            all_ok &= ok
            print(f"{name:12s} M={m:5d}: {'OK' if ok else 'CORRUPTION'}")
    print("ALL OK" if all_ok else "FAILED")
    sys.exit(0 if all_ok else 1)
