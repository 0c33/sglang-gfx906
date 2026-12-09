"""gfx906 grouped MMQ MoE prefill vs the per-token vector path and an fp32 dequant
reference, on this model's experts.  Usage: test_moe_mmq_prefill.py model.gguf"""
import os, sys, time, numpy as np, torch, torch.nn.functional as F, gguf
from sglang.srt.layers.quantization import gguf as G

t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
r = gguf.GGUFReader(sys.argv[1]); T = {t.name: t for t in r.tensors}
log("reader ready", len(T))
torch.manual_seed(0)


def timed(fn, n=3):
    fn(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / n * 1e3


ok = True
seen = set()
for layer in range(40):
    tg = T[f"blk.{layer}.ffn_gate_exps.weight"]; td = T[f"blk.{layer}.ffn_down_exps.weight"]
    key = (tg.tensor_type.name, td.tensor_type.name)
    if key in seen: continue
    seen.add(key)
    g = torch.from_numpy(np.array(tg.data)); u = torch.from_numpy(np.array(T[f"blk.{layer}.ffn_up_exps.weight"].data))
    w1 = torch.cat((g, u), dim=1).cuda().contiguous(); w2 = torch.from_numpy(np.array(td.data)).cuda().contiguous()
    t1, t2 = int(tg.tensor_type), int(td.tensor_type)
    E, N2 = w1.shape[0], w1.shape[1]; H = w2.shape[1]
    log("loaded")
    print(f"blk.{layer}: gate/up {key[0]} {list(w1.shape)}, down {key[1]} {list(w2.shape)}", flush=True)
    for ntok in (512, 2048):
        x = (torch.randn(ntok, H, device="cuda") * 0.5).half()
        logits = torch.randn(ntok, E, device="cuda")
        wts, ids = torch.topk(torch.softmax(logits, -1), 8, dim=-1)
        wts = (wts / wts.sum(-1, keepdim=True)).float(); ids = ids.to(torch.int32)
        os.environ["SGLANG_GFX906_MOE_MMQ_PREFILL"] = "1"
        y_mmq = G.fused_moe_gguf(x, w1, w2, wts, ids, t1, t2, "silu"); torch.cuda.synchronize(); log("mmq done")
        os.environ["SGLANG_GFX906_MOE_MMQ_PREFILL"] = "0"
        y_vec = G.fused_moe_gguf(x, w1, w2, wts, ids, t1, t2, "silu"); torch.cuda.synchronize(); log("vec done")
        # fp32 reference over the experts actually routed
        ref = torch.zeros(ntok, H, device="cuda")
        for e in ids.unique().tolist():
            rows, slot = (ids == e).nonzero(as_tuple=True)
            W1 = G.dequantize_gguf_weight(w1[e], t1, torch.float32); W2 = G.dequantize_gguf_weight(w2[e], t2, torch.float32)
            h = x[rows].float() @ W1.T
            h = F.silu(h[:, : N2 // 2]) * h[:, N2 // 2 :]
            ref.index_add_(0, rows, (h @ W2.T) * wts[rows, slot, None])
        log("ref done"); den = ref.abs().max()
        e_m = ((y_mmq.float() - ref).abs().max() / den).item(); e_v = ((y_vec.float() - ref).abs().max() / den).item()
        e_mv = ((y_mmq.float() - y_vec.float()).abs().max() / den).item()
        good = torch.isfinite(y_mmq).all().item() and e_m < max(2 * e_v, 1e-2)
        ok &= good
        os.environ["SGLANG_GFX906_MOE_MMQ_PREFILL"] = "1"; tm = timed(lambda: G.fused_moe_gguf(x, w1, w2, wts, ids, t1, t2, "silu"))
        os.environ["SGLANG_GFX906_MOE_MMQ_PREFILL"] = "0"; tv = timed(lambda: G.fused_moe_gguf(x, w1, w2, wts, ids, t1, t2, "silu"))
        print(f"  tokens {ntok}: relmax mmq {e_m:.2e} vec {e_v:.2e} (mmq-vec {e_mv:.2e}) {'OK' if good else 'BAD'}   vec {tv:7.1f} ms  mmq {tm:6.1f} ms", flush=True)
    del w1, w2; torch.cuda.empty_cache()
print("ALL OK" if ok else "FAILURES")
