"""HIP Q8_0 hyper-connection mix vs an fp32 reference on the model's own Q8_0 HC
weights; the prefill dequant must equal the GGUF fp16 dequantizer bit for bit.
Usage: test_hc_mix_q8.py model.gguf [sweep]"""
import itertools, sys, numpy as np, torch, torch.nn.functional as F, gguf
from sglang.kernels.ops.gemm import hc_mix_gfx906_hip as H
from sglang.srt.layers.quantization.gguf import dequantize_gguf_weight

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


r = gguf.GGUFReader(sys.argv[1]); T = {t.name: t for t in r.tensors}
sweep = len(sys.argv) > 2 and sys.argv[2] == "sweep"
hc, hs, L = 4, 2048, 256
ok = True
for layer, kind in ((0, "attn"), (3, "ffn"), (39, "attn")):
    td, tu = T[f"blk.{layer}.hc_{kind}_down_inject.weight"], T[f"blk.{layer}.hc_{kind}_up.weight"]
    raw_d = torch.from_numpy(np.array(td.data)).cuda(); raw_u = torch.from_numpy(np.array(tu.data)).cuda()
    dq, dd = H.q8_split(raw_d, L); uq, ud = H.q8_split(raw_u, raw_u.shape[0])
    # prefill fallback == the fp16 weights the model loads today
    wd16 = dequantize_gguf_weight(raw_d, int(td.tensor_type), torch.float16)[:L]
    wu16 = dequantize_gguf_weight(raw_u, int(tu.tensor_type), torch.float16)
    same = torch.equal(H.q8_dequant(dq, dd, torch.float16), wd16) and torch.equal(H.q8_dequant(uq, ud, torch.float16), wu16)
    ok &= same
    wd32 = dq.float() * dd.float().repeat_interleave(32, 1); wu32 = uq.float() * ud.float().repeat_interleave(32, 1)
    print(f"blk.{layer}.hc_{kind}: dequant {'bit-identical' if same else 'DIFFERENT'}")
    for m in (1, 2, 3, 4, 6, 8):
        x = torch.randn(m, hc * hs, device="cuda", dtype=torch.float16)
        t = F.silu((x.float() @ wd32.T) / hc).half().float()
        ref = (torch.sigmoid(t @ wu32.T).unflatten(-1, (hc, hs)) * x.float().unflatten(-1, (hc, hs))).mean(-2)
        assert H.q8_supported(x, hc, hs, L)
        y = H.hc_mix_q8(x, dq, dd, uq, ud, hc, hs)
        y16 = H.hc_mix(x, wd16, wu16, hc, hs)
        den = ref.abs().max()
        e8 = ((y.float() - ref).abs().max() / den).item(); e16 = ((y16.float() - ref).abs().max() / den).item()
        good = e8 < 2e-3 and torch.isfinite(y).all().item()
        ok &= good
        t8 = bench(lambda: H.hc_mix_q8(x, dq, dd, uq, ud, hc, hs)); t16 = bench(lambda: H.hc_mix(x, wd16, wu16, hc, hs))
        line = f"  m={m}: relmax q8 {e8:.2e} fp16 {e16:.2e} {'OK' if good else 'BAD'}   fp16 {t16:6.1f} us  q8 {t8:6.1f} us"
        if sweep and layer == 0:
            res = []
            for dr, uj in itertools.product((1, 2, 4), (1, 2, 4)):
                yy = H.hc_mix_q8(x, dq, dd, uq, ud, hc, hs, dr, uj)
                ee = ((yy.float() - ref).abs().max() / den).item()
                if ee >= 2e-3: print(f"   BAD dr={dr} uj={uj}: {ee:.2e}"); ok = False; continue
                res.append((bench(lambda: H.hc_mix_q8(x, dq, dd, uq, ud, hc, hs, dr, uj)), dr, uj))
            res.sort(); line += "   best: " + ", ".join(f"{us:.1f} dr={dr} uj={uj}" for us, dr, uj in res[:3])
        print(line, flush=True)
print("ALL OK" if ok else "FAILURES")
