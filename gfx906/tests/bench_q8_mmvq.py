"""Graph-captured time of fused_mul_mat_gguf on this model's Q8_0 shards (TP=2) at 1-4 rows."""
import sys, numpy as np, torch, gguf
from sglang.srt.layers.quantization.gguf import fused_mul_mat_gguf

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
    # ~300 ms of back-to-back replays first: an idle GPU runs at low clocks
    import time
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 0.3:
        g.replay(); torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(5): g.replay()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / it / 5 * 1000

r = gguf.GGUFReader(sys.argv[1])
T = {t.name: t for t in r.tensors}
cases = [("blk.0.attn_qkv_gate.weight", "rows", 2), ("blk.0.ssm_out.weight", "cols", 2),
         ("blk.3.attn_q.weight", "rows", 2), ("blk.0.ffn_up_shexp.weight", "rows", 2),
         ("blk.0.ffn_down_shexp.weight", "cols", 2), ("output.weight", "rows", 2)]
for name, split, tp in cases:
    t = T[name]
    raw = np.array(t.data)  # [rows, row_bytes]
    rows = raw.shape[0]
    qtype = int(t.tensor_type)
    if split == "rows":
        raw = raw[: rows // tp]
    else:  # input-dim split: the first half of each row's blocks
        raw = raw[:, : raw.shape[1] // tp]
    w = torch.from_numpy(np.ascontiguousarray(raw)).cuda()
    bs, ts = gguf.GGML_QUANT_SIZES[t.tensor_type]
    k = w.shape[1] // ts * bs
    mb = w.numel() / 2**20
    line = f"{name:30s} {t.tensor_type.name:5s} [{w.shape[0]:6d} x {k:5d}] {mb:6.2f} MiB |"
    for m in (1, 2, 3, 4):
        x = torch.randn(m, k, device="cuda", dtype=torch.float16)
        us = bench(lambda: fused_mul_mat_gguf(x, w, qtype))
        line += f" M={m} {us:6.1f}us ({mb*2**20/us/1e3:4.0f} GB/s)"
    print(line, flush=True)
