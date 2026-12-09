"""gfx906_ops Triton kernels vs the torch reference chains they replace."""
import torch, torch.nn.functional as F
from sglang.kernels.ops import gfx906_ops as O
torch.manual_seed(0); dev = "cuda"; ok = True
def rel(a, b): return ((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-6)).item()
for shape in [(1, 1024), (8, 1024), (3, 2 * 5120), (16, 512)]:
    x = torch.randn(*shape, device=dev, dtype=torch.float16) * 3
    d = shape[-1] // 2
    ref = (F.silu(x[..., :d].float()) * x[..., d:].float())
    e = rel(O.act_and_mul(x), ref); ok &= e < 1e-3; print(f"silu_and_mul {shape} rel {e:.1e}")
    refg = (F.gelu(x[..., :d].float()) * x[..., d:].float())
    e = rel(O.act_and_mul(x, gelu=True), refg); ok &= e < 1e-3; print(f"gelu_and_mul {shape} rel {e:.1e}")
for t, e_, k, ren in [(1, 256, 8, True), (4, 256, 8, False), (16, 256, 8, True), (3, 60, 4, True)]:
    for bias in (False, True):
        g = torch.randn(t, e_, device=dev, dtype=torch.float16) * 2
        b = torch.randn(e_, device=dev) * 0.1 if bias else None
        w = torch.empty(t, k, device=dev, dtype=torch.float32); ids = torch.empty(t, k, device=dev, dtype=torch.int32)
        O.topk_softmax(w, ids, g, ren, 0.0, b)
        x = g.float() + (b if bias else 0)
        ridx = torch.topk(x, k, dim=-1).indices
        rw = torch.gather(torch.softmax(x, -1), -1, ridx)
        if ren: rw = rw / rw.sum(-1, keepdim=True)
        same = all(set(ids[i].tolist()) == set(ridx[i].tolist()) for i in range(t))
        # compare weights by id
        wmap = torch.zeros(t, e_, device=dev); wmap.scatter_(1, ids.long(), w)
        rmap = torch.zeros(t, e_, device=dev); rmap.scatter_(1, ridx, rw)
        err = (wmap - rmap).abs().max().item()
        good = same and err < 1e-5; ok &= good
        print(f"topk_softmax t={t} e={e_} k={k} renorm={ren} bias={bias} ids_match={same} werr={err:.1e}")
for t, k, h in [(1, 8, 2048), (5, 8, 2048), (2, 4, 1000)]:
    xo = torch.randn(t * k, h, device=dev, dtype=torch.float16)
    w = torch.rand(t, k, device=dev); ids = torch.randint(0, 64, (t, k), device=dev, dtype=torch.int32)
    ids[0, 1] = -1
    out = torch.empty(t, h, device=dev, dtype=torch.float16)
    O.moe_weighted_sum(xo, w, ids, out)
    wm = w.masked_fill(ids < 0, 0)
    ref = (xo.float().view(t, k, h) * wm.unsqueeze(-1)).sum(1)
    e = rel(out, ref); ok &= e < 1e-3; print(f"moe_weighted_sum t={t} k={k} h={h} rel {e:.1e}")
print("ALL OK" if ok else "FAILURES")
