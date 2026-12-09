"""GGUF dense matmul + MoE kernels (vLLM gfx906 _C via sgl_kernel shim) vs a
dequantized fp32 reference, on real tensors from a GGUF file.
usage: check_gguf_kernels.py <gguf> <block>   (e.g. 40 = Qwen4 MTP block)"""
import sys
import numpy as np, torch, gguf
from gguf.quants import dequantize
from sglang.srt.layers.quantization.gguf import fused_mul_mat_gguf, fused_moe_gguf

path, blk = sys.argv[1], int(sys.argv[2])
r = gguf.GGUFReader(path)
T = {t.name: t for t in r.tensors if t.name.startswith(f"blk.{blk}.")}
torch.manual_seed(0)

def raw(t):
    return torch.from_numpy(np.array(t.data)).cuda()

def ref(t):
    return torch.from_numpy(np.array(dequantize(t.data, t.tensor_type), dtype=np.float32)).cuda()

def cos(a, b):
    return torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()

for suf in (() if len(sys.argv) > 3 else ("attn_q.weight", "attn_output.weight", "ffn_gate_shexp.weight", "ffn_down_shexp.weight")):
    t = T[f"blk.{blk}.{suf}"]
    w = ref(t); q = raw(t)
    for m in (1, 2, 3, 4, 8, 16, 17, 64, 296):
        x = torch.randn(m, w.shape[1], device="cuda", dtype=torch.float16)
        y = fused_mul_mat_gguf(x, q, int(t.tensor_type)).float()
        print(f"dense {suf:24s} {t.tensor_type.name:6s} M={m:3d}: cos {cos(y, x.float() @ w.T):.5f}", flush=True)

if len(sys.argv) <= 3:
    # LM head (Q6_K, > 5120 rows): a row slice keeps the fp32 reference small.
    t = next(t for t in r.tensors if t.name == "output.weight")
    q = raw(t)[:16384]
    w = torch.from_numpy(np.array(dequantize(np.array(t.data)[:16384], t.tensor_type), dtype=np.float32)).cuda()
    for m in (1, 3, 4, 8, 16):
        x = torch.randn(m, w.shape[1], device="cuda", dtype=torch.float16)
        y = fused_mul_mat_gguf(x, q, int(t.tensor_type)).float()
        print(f"dense output.weight[:16384]  {t.tensor_type.name:6s} M={m:3d}: cos {cos(y, x.float() @ w.T):.5f}", flush=True)

g, u, d = (T[f"blk.{blk}.ffn_{p}_exps.weight"] for p in ("gate", "up", "down"))
E = 256
gq, uq, dq = raw(g), raw(u), raw(d)
w13 = torch.cat([gq.view(E, gq.shape[-2], -1), uq.view(E, uq.shape[-2], -1)], dim=1).contiguous()
w2 = dq.view(E, dq.shape[-2], -1).contiguous()
_cache = {}
def expert(t, e):
    key = (t.name, e)
    if key not in _cache:
        _cache[key] = torch.from_numpy(np.array(dequantize(np.array(t.data)[e], t.tensor_type), dtype=np.float32))
    return _cache[key]
for m in (1, 3, 8, 96):
    x = torch.randn(m, expert(g, 0).shape[-1], device="cuda", dtype=torch.float16) * 0.5
    ids = torch.stack([torch.randperm(E, device="cuda")[:8] for _ in range(m)]).to(torch.int32)
    wts = torch.softmax(torch.randn(m, 8, device="cuda"), -1)
    y = fused_moe_gguf(x, w13, w2, wts, ids, int(g.tensor_type), int(d.tensor_type), "silu").float()
    xc, idc, wc = x.float().cpu(), ids.cpu(), wts.cpu()
    yr = None
    for i in range(m):
        for k in range(8):
            e = int(idc[i, k]); xf = xc[i]
            h = torch.nn.functional.silu(expert(g, e) @ xf) * (expert(u, e) @ xf)
            o = wc[i, k] * (expert(d, e) @ h)
            if yr is None:
                yr = torch.zeros(m, o.shape[0])
            yr[i] += o
    yr = yr.cuda()
    print(f"moe   gate/up {g.tensor_type.name} down {d.tensor_type.name} M={m:3d}: cos {cos(y, yr):.5f}", flush=True)
