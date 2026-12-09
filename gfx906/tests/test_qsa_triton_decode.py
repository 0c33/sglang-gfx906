"""Triton QSA decode scoring vs the torch reference (sglang qsa/mqa.py)."""
import math, time, torch
from sglang.srt.layers.attention.qsa import mqa

torch.manual_seed(0)
ok = True
for dtype in (torch.float16, torch.float32):
    for page_size in (64, 16):
        for heads in (4, 2):
            pages, D, batch, width = 512, 128, 6, 256            # 256 pages per row
            max_len = width * page_size
            k = torch.randn(pages, page_size, 1, D, device="cuda").to(dtype)
            q = torch.randn(batch, heads, D, device="cuda").to(dtype)
            pt = torch.randint(0, pages, (batch, width), device="cuda", dtype=torch.int32)
            pt[:, -3:] = -1                                     # unused tail slots
            lens = torch.tensor([0, 1, 37, 513, 2000, (width - 3) * page_size], device="cuda", dtype=torch.int32)[:batch]
            ref = mqa.torch_qsa_mqa_decode(q, k, pt, lens, max_len)
            for min_scored in (0, 512):
                out = mqa.triton_qsa_mqa_decode(q, k, pt, lens, max_len, min_scored_len=min_scored)
                o, r, L = out.cpu(), ref.cpu(), lens.cpu()
                rows = L > min_scored
                same_mask = torch.equal(torch.isinf(o[rows]), torch.isinf(r[rows]))
                fin = torch.isfinite(r[rows])
                err = ((o[rows][fin] - r[rows][fin]).abs().max() / r[rows][fin].abs().max()).item() if fin.any() else 0.0
                skipped = bool(torch.isinf(o[~rows]).all())
                good = same_mask and err < 1e-5 and skipped
                ok &= good
                print(f"{str(dtype)[6:]:8s} page {page_size:2d} heads {heads} min_scored {min_scored:3d}: mask {same_mask} relmax {err:.1e} skipped-rows -inf {skipped} {'OK' if good else 'BAD'}")

# graph-like case: one row, 16384-wide compressed table, short real length
for real in (600, 4000, 16000):
    width, page_size, D = 256, 64, 128
    k = torch.randn(width + 8, page_size, 1, D, device="cuda").half()
    q = torch.randn(3, 4, D, device="cuda").half()
    pt = torch.arange(width, device="cuda", dtype=torch.int32).repeat(3, 1)
    lens = torch.full((3,), real, device="cuda", dtype=torch.int32)
    def t(f):
        f(); torch.cuda.synchronize(); s = time.perf_counter()
        for _ in range(50): f()
        torch.cuda.synchronize(); return (time.perf_counter() - s) / 50 * 1e6
    tr = t(lambda: mqa.torch_qsa_mqa_decode(q, k, pt, lens, width * page_size))
    tt = t(lambda: mqa.triton_qsa_mqa_decode(q, k, pt, lens, width * page_size, min_scored_len=512))
    print(f"3 rows x 16384 slots, real length {real:5d}: torch {tr:7.1f} us  triton {tt:6.1f} us")
print("ALL OK" if ok else "FAILURES")
