"""Per-stage error of the gfx906 grouped MMQ MoE vs the vector MoE kernel, against fp32."""
import sys, numpy as np, torch, gguf
from sglang.srt.layers.quantization import gguf as G
from sgl_kernel.quantization import ggml_moe_a8_vec

r = gguf.GGUFReader(sys.argv[1]); T = {t.name: t for t in r.tensors}
torch.manual_seed(0)
layer = int(sys.argv[2]) if len(sys.argv) > 2 else 0
tg = T[f"blk.{layer}.ffn_gate_exps.weight"]; td = T[f"blk.{layer}.ffn_down_exps.weight"]
g = torch.from_numpy(np.array(tg.data)); u = torch.from_numpy(np.array(T[f"blk.{layer}.ffn_up_exps.weight"].data))
w1 = torch.cat((g, u), dim=1).cuda().contiguous(); w2 = torch.from_numpy(np.array(td.data)).cuda().contiguous()
t1, t2 = int(tg.tensor_type), int(td.tensor_type); E, N2 = w1.shape[:2]; H = w2.shape[1]


def errs(y, ref):
    y = y.float(); d = y - ref
    return f"max {(d.abs().max() / ref.abs().max()).item():.2e} rms {(d.norm() / ref.norm()).item():.2e}"


for ntok in (512, 2048):
    x = (torch.randn(ntok, H, device="cuda") * 0.5).half()
    wts, ids = torch.topk(torch.softmax(torch.randn(ntok, E, device="cuda"), -1), 8, dim=-1)
    ids = ids.to(torch.int32); K = 8; routed = ids.numel()
    W1 = {e: G.dequantize_gguf_weight(w1[e], t1, torch.float32) for e in ids.unique().tolist()}
    W2 = {e: G.dequantize_gguf_weight(w2[e], t2, torch.float32) for e in ids.unique().tolist()}
    flat = ids.reshape(-1).long(); tok = torch.arange(routed, device="cuda") // K
    # stage 1: gate/up per routed slot
    ref1 = torch.empty(routed, N2, device="cuda")
    for e, W in W1.items():
        m = flat == e; ref1[m] = x[tok[m]].float() @ W.T
    from sglang.kernels.ops.gfx906_ops import quantize_q8_1
    EXACT = len(sys.argv) > 3 and sys.argv[3] == "exact"
    def mmq(inp, w, wt, k, tokens):
        tile = G._hip_moe_token_tile(inp, wt, routed, E, w.shape[1]); blk = tile or G.ggml_moe_get_block_size(wt)
        al = G._moe_align_block_size_torch(ids, blk, E)
        qx = quantize_q8_1(inp) if EXACT else None
        return G.ggml_moe_a8(inp, w, *al, wt, w.shape[1], k, tokens, block_size=tile, quant_x=qx), tile, blk
    y1m, tile1, b1 = mmq(x, w1, t1, K, ntok)
    y1v = ggml_moe_a8_vec(x, w1, ids, K, t1, N2, ntok)
    print(f"tokens {ntok} stage1 ({tg.tensor_type.name}, tile {tile1}/{b1}): mmq {errs(y1m, ref1)} | vec {errs(y1v, ref1)}", flush=True)
    # stage 2: down, from the same fp16 activation
    a = G.silu_and_mul(ref1.half()) if hasattr(G, "silu_and_mul") else None
    ref2 = torch.empty(routed, H, device="cuda")
    for e, W in W2.items():
        m = flat == e; ref2[m] = a[m].float() @ W.T
    y2m, tile2, b2 = mmq(a, w2, t2, 1, routed)
    y2v = ggml_moe_a8_vec(a, w2, ids, 1, t2, H, routed)
    print(f"tokens {ntok} stage2 ({td.tensor_type.name}, tile {tile2}/{b2}): mmq {errs(y2m, ref2)} | vec {errs(y2v, ref2)}", flush=True)
    # where is the max error: rows / cols
    d = (y2m.float() - ref2).abs(); i = d.argmax().item(); rr, cc = divmod(i, H)
    print(f"   stage2 worst slot {rr} (token {rr // K}, expert {flat[rr].item()}) col {cc}: mmq {y2m[rr, cc].item():.4f} vec {y2v[rr, cc].item():.4f} ref {ref2[rr, cc].item():.4f}; |ref| max {ref2.abs().max().item():.3f}")
