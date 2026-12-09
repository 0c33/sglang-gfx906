"""Split-Q8_0 HIP GEMV vs an fp32 dequant reference and the q8_1 MMVQ path, on this
model's Q8_0 shards (TP=2 slices); lossless split <-> GGUF round trip."""
import sys, time, numpy as np, torch, gguf
from sglang.srt.layers.quantization.gguf import fused_mul_mat_gguf
from sglang.kernels.ops.gemm import q8_0_gfx906 as Q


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
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 0.2:
        g.replay(); torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record(); g.replay(); e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / it * 1000


r = gguf.GGUFReader(sys.argv[1])
T = {t.name: t for t in r.tensors}
ok = True
cases = [("blk.0.attn_qkv_gate.weight", "rows"), ("blk.0.ssm_out.weight", "cols"),
         ("blk.3.attn_q.weight", "rows"), ("blk.0.ffn_up_shexp.weight", "rows"),
         ("blk.0.ffn_down_shexp.weight", "cols"), ("blk.0.ssm_beta_alpha.weight", "rows")]
for name, split in cases:
    t = T[name]
    raw = np.array(t.data)
    raw = raw[: raw.shape[0] // 2] if split == "rows" else raw[:, : raw.shape[1] // 2]
    wg = torch.from_numpy(np.ascontiguousarray(raw)).cuda()
    k = Q.k_of(wg)
    ws = Q.to_split(wg, k).contiguous()
    rt = torch.equal(Q.to_gguf(ws, k), wg)
    ok &= rt
    wf = torch.from_numpy(gguf.dequantize(raw, t.tensor_type)).cuda().float()  # exact d*q in fp32
    line = f"{name:30s} [{wg.shape[0]:5d} x {k:4d}] roundtrip {'OK' if rt else 'BAD'} |"
    for m in (1, 2, 3, 4, 6, 8):
        x = (torch.randn(m, k, device="cuda") * 0.5).half()
        ref = x.float() @ wf.T
        y = Q.gemv(x, ws, k)
        y_old = fused_mul_mat_gguf(x, wg, int(t.tensor_type))
        den = ref.abs().max().item()
        e_new = (y.float() - ref).abs().max().item() / den
        e_old = (y_old.float() - ref).abs().max().item() / den
        good = e_new < 2e-3 and torch.isfinite(y).all().item()
        ok &= good
        t_new = bench(lambda: Q.gemv(x, ws, k)); t_old = bench(lambda: fused_mul_mat_gguf(x, wg, int(t.tensor_type)))
        line += f" M={m} err {e_new:.1e}/{e_old:.1e} {t_new:5.1f}/{t_old:5.1f}us{'' if good else ' BAD'}"
    print(line, flush=True)
print("ALL OK" if ok else "FAILURES")
