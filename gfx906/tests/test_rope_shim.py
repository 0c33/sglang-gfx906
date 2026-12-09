"""sgl_kernel shim rotary_embedding vs RotaryEmbedding.forward_native (neox and interleaved)."""
import torch
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
import sgl_kernel
ok = True
for neox in (True, False):
    for dtype in (torch.float16, torch.float32):
        rope = RotaryEmbedding(128, 128, 4096, 10_000_000, neox, dtype).cuda()
        pos = torch.randint(0, 4096, (37,), device="cuda")
        q = torch.randn(37, 16 * 128, device="cuda", dtype=dtype); k = torch.randn(37, 2 * 128, device="cuda", dtype=dtype)
        rq, rk = rope.forward_native(pos, q.clone(), k.clone())
        q2, k2 = q.clone(), k.clone()
        sgl_kernel.rotary_embedding(pos, q2, k2, 128, rope.cos_sin_cache, neox)
        e = max(((q2.float() - rq.float()).abs().max() / rq.float().abs().max()).item(), ((k2.float() - rk.float()).abs().max() / rk.float().abs().max()).item())
        tol = 2e-3 if dtype == torch.float16 else 1e-5
        ok &= e < tol
        print(f"neox={neox} {dtype}: relmax {e:.1e} {'OK' if e < tol else 'BAD'}")
print("ALL OK" if ok else "FAILURES")
