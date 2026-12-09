"""QSA indexer prefill scoring where TileLang is unavailable (ROCm): the fused
Triton kernel and the per-head in-place torch fallback vs the original einsum.

Qwen4-35B-A3B: 4 indexer heads x 128, compress ratio 4. One 2048-row prefill
chunk at 32k / 64k context (8192 / 16384 compressed keys).
    python gfx906/tests/test_qsa_indexer_prefill_mem.py
    python gfx906/tests/test_qsa_indexer_prefill_mem.py --sweep   # Triton configs
Passes when, for each version, the -inf masks are identical, it is as close to an
fp64 reference as the original (up to fp32 summation-order noise) and its peak
memory is lower.
"""

import math
import sys

import torch

from sglang.srt.layers.attention.qsa.mqa import torch_qsa_mqa_prefill, triton_qsa_mqa_prefill

dev = "cuda"
torch.manual_seed(0)
HEADS, DIM, RATIO = 4, 128, 4


def original(q, k, row_starts, row_ends):
    scores = torch.einsum("mhd,nd->mnh", q.float(), k[:, 0].float())
    logits = torch.relu(scores).sum(dim=-1) / math.sqrt(q.shape[-1])
    columns = torch.arange(k.shape[0], device=q.device).unsqueeze(0)
    valid = (columns >= row_starts.reshape(-1, 1)) & (columns < row_ends.reshape(-1, 1))
    return logits.masked_fill(~valid, -float("inf"))


def measure(fn):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(5):
        fn()
    b.record()
    torch.cuda.synchronize()
    return out, peak / 2**20, a.elapsed_time(b) / 5


def case(context, rows=2048):
    keys = context // RATIO
    q = torch.randn(rows, HEADS, DIM, device=dev).half()
    k = torch.randn(keys, 1, DIM, device=dev).half()
    # the chunk's last `rows` positions of a `context`-token prompt, causal
    positions = torch.arange(context - rows, context, device=dev)
    row_starts = torch.zeros(rows, dtype=torch.int32, device=dev)
    row_ends = ((positions + 1) // RATIO).to(torch.int32)
    old, old_mb, old_ms = measure(lambda: original(q, k, row_starts, row_ends))
    finite = torch.isfinite(old)
    scores = torch.einsum("mhd,nd->mnh", q.double(), k[:, 0].double())
    ref = torch.relu(scores).sum(dim=-1) / math.sqrt(DIM)
    del scores
    err_old = (old.double() - ref)[finite].abs().max().item()
    print(f"context {context:6d} original: peak {old_mb:7.1f} MB, {old_ms:6.2f} ms, max err vs fp64 {err_old:.1e}")
    ok = True
    versions = {
        "torch per-head": lambda: torch_qsa_mqa_prefill(q, k, row_starts, row_ends),
        "triton": lambda: triton_qsa_mqa_prefill(q, k, row_starts, row_ends),
        "triton ieee": lambda: triton_qsa_mqa_prefill(q, k, row_starts, row_ends, ieee=True),
    }
    for name, fn in versions.items():
        new, new_mb, new_ms = measure(fn)
        same_mask = torch.equal(torch.isinf(old), torch.isinf(new))
        err_new = (new.double() - ref)[finite].abs().max().item()
        good = same_mask and err_new <= 1.25 * err_old + 1e-6 and new_mb < old_mb
        ok &= good
        print(
            f"   {name:15s}: peak {new_mb:7.1f} MB, {new_ms:6.2f} ms, max err vs fp64 {err_new:.1e}, "
            f"mask {'same' if same_mask else 'DIFFERENT'}: {'OK' if good else 'FAIL'}"
        )
    return ok


def sweep():
    context, rows = 32768, 2048
    keys = context // RATIO
    q = torch.randn(rows, HEADS, DIM, device=dev).half()
    k = torch.randn(keys, 1, DIM, device=dev).half()
    starts = torch.zeros(rows, dtype=torch.int32, device=dev)
    ends = ((torch.arange(context - rows, context, device=dev) + 1) // RATIO).to(torch.int32)
    for cfg in ((64, 64, 32, 4), (64, 64, 16, 4), (128, 64, 32, 4), (64, 128, 32, 4), (128, 128, 32, 8),
                (128, 64, 32, 8), (64, 128, 32, 8), (32, 128, 32, 4), (128, 128, 16, 8), (64, 64, 64, 4)):
        try:
            _, mb, ms = measure(lambda: triton_qsa_mqa_prefill(q, k, starts, ends, config=cfg))
            print(f"config {cfg}: {ms:6.2f} ms")
        except Exception as e:
            print(f"config {cfg}: failed {type(e).__name__}")


if __name__ == "__main__":
    if "--sweep" in sys.argv:
        sweep()
    ok = all([case(4096, rows=1000), case(32768), case(65536)])
    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)
