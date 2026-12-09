"""Grouped MMQ vs vector MoE time by token count (where the prefill switch pays)."""
import os, sys, time, numpy as np, torch, gguf
from sglang.srt.layers.quantization import gguf as G

r = gguf.GGUFReader(sys.argv[1]); T = {t.name: t for t in r.tensors}
for layer in (0, 24):
    tg = T[f"blk.{layer}.ffn_gate_exps.weight"]; td = T[f"blk.{layer}.ffn_down_exps.weight"]
    w1 = torch.cat((torch.from_numpy(np.array(tg.data)), torch.from_numpy(np.array(T[f"blk.{layer}.ffn_up_exps.weight"].data))), 1).cuda()
    w2 = torch.from_numpy(np.array(td.data)).cuda(); t1, t2 = int(tg.tensor_type), int(td.tensor_type)
    E, H = w1.shape[0], w2.shape[1]
    print(f"blk.{layer} {tg.tensor_type.name}/{td.tensor_type.name}", flush=True)
    for n in (32, 48, 64, 96, 128, 160, 192, 256, 384):
        x = (torch.randn(n, H, device="cuda") * 0.5).half()
        wts, ids = torch.topk(torch.softmax(torch.randn(n, E, device="cuda"), -1), 8, dim=-1); ids = ids.int()
        def run(f):
            for _ in range(3): f()
            torch.cuda.synchronize(); t = time.perf_counter()
            for _ in range(20): f()
            torch.cuda.synchronize(); return (time.perf_counter() - t) / 20 * 1e3
        os.environ["SGLANG_GFX906_MOE_MMQ_PREFILL"] = "0"
        tv = run(lambda: G.fused_moe_gguf(x, w1, w2, wts, ids, t1, t2, "silu"))
        tm = run(lambda: G._hip_fused_moe_mmq(x, w1, w2, wts, ids, t1, t2, "silu"))
        print(f"  {n:4d} tokens: vec {tv:6.2f} ms  mmq {tm:6.2f} ms  {'mmq' if tm < tv else 'vec'}", flush=True)
    del w1, w2; torch.cuda.empty_cache()
