"""gfx906 sgl_kernel.kvcacheio shim: HiCache direct-io copies round-trip exactly.
    python gfx906/tests/test_kvcacheio_shim.py"""
import sys

import torch
import sgl_kernel.kvcacheio as io

dev = "cuda"
torch.manual_seed(0)
ok = True
for page_size, heads, dim, layers, pages in ((64, 1, 256, 3, 6), (1, 4, 32, 2, 40)):
    tokens = pages * page_size
    src = [torch.randn(tokens + 8, heads, dim, device=dev).half() for _ in range(2 * layers)]  # k layers, v layers
    host = torch.full((2, pages, layers, page_size, heads, dim), 7.0).half().pin_memory()
    # whole pages in shuffled order (device and host page numbers differ)
    dev_pages = torch.randperm(pages)[: pages // 2]
    host_pages = torch.randperm(pages)[: pages // 2]
    offs = torch.arange(page_size)
    d_idx = (dev_pages[:, None] * page_size + offs).reshape(-1).to(dev)
    h_idx = (host_pages[:, None] * page_size + offs).reshape(-1)
    io.transfer_kv_all_layer_direct_lf_pf(src, [host[0], host[1]], d_idx, h_idx, page_size)
    back = [torch.zeros_like(t) for t in src]
    for layer in range(layers):
        io.transfer_kv_per_layer_direct_pf_lf([host[0], host[1]], [back[layer], back[layers + layer]], h_idx, d_idx, layer, page_size)
    for i, (a, b) in enumerate(zip(src, back)):
        sel = d_idx.long()
        ok &= torch.equal(a[sel], b[sel])
        mask = torch.ones(a.shape[0], dtype=torch.bool, device=dev); mask[sel] = False
        ok &= bool((b[mask] == 0).all())
    untouched = torch.ones(pages, dtype=torch.bool); untouched[host_pages] = False
    ok &= bool((host[:, untouched] == 7.0).all())
    # layer-first rows
    dst = [torch.zeros(tokens, heads, dim).half().pin_memory() for _ in src]
    io.transfer_kv_direct(src, dst, d_idx, h_idx, page_size)
    ok &= all(torch.equal(s[d_idx.long()].cpu(), t[h_idx]) for s, t in zip(src, dst))
    print(f"page_size {page_size}: {'OK' if ok else 'MISMATCH'}")
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
