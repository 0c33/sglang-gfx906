"""Two-rank test of the gfx906 host-staged all-reduce: bitwise vs fp32 reference,
protocol stress with mixed sizes, graph capture/replay, and timing vs RCCL."""
import os, sys, time, torch, torch.distributed as dist, torch.multiprocessing as mp


def run(rank):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=os.environ.get("PORT", "29541"))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, device_id=torch.device("cuda", rank))
    cpu = dist.new_group(backend="gloo")
    from sglang.srt.distributed.device_communicators.host_staged_all_reduce import HostStagedAllReduce
    ar = HostStagedAllReduce(cpu, torch.device("cuda", rank))
    ok = True
    g = torch.Generator(device="cuda").manual_seed(1234)  # same stream of tensors on both ranks
    sizes = [2048 * m for m in (1, 2, 3, 4, 5, 8, 16, 32)] + [4096 * 16]
    for it in range(2000):
        n = sizes[it % len(sizes)]
        for dt in (torch.float16, torch.float32):
            both = torch.randn(2, n, generator=g, device="cuda").to(dt)
            x = both[rank].contiguous()
            y = ar.custom_all_reduce(x)
            ref = (both[0].float() + both[1].float()).to(dt)
            if x.numel() * x.element_size() > 128 * 1024:
                if y is not None:  # above the limit it must decline (RCCL takes it)
                    ok = False; print(f"rank {rank} took an oversized tensor", flush=True); break
                continue
            if y is None or not torch.equal(y, ref):
                ok = False
                print(f"rank {rank} MISMATCH it={it} n={n} {dt}", flush=True)
                break
        if not ok:
            break
    torch.cuda.synchronize()
    print(f"rank {rank} stress {'OK' if ok else 'FAIL'}", flush=True)
    stress_ok, ok = ok, True
    # graph capture: 3 different sizes interleaved, replayed 20 times with new inputs
    xs = [torch.empty(2048 * m, dtype=torch.float16, device="cuda") for m in (1, 3, 4)]
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for x in xs: ar.custom_all_reduce(x)
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ys = [ar.custom_all_reduce(x) for x in xs for _ in range(3)]
    for rep in range(20):
        refs = []
        for x in xs:
            both = torch.randn(2, x.numel(), generator=g, device="cuda").half()
            x.copy_(both[rank]); refs.append((both[0].float() + both[1].float()).half())
        graph.replay(); torch.cuda.synchronize()
        for i, r in enumerate(refs):
            for k in range(3):
                if not torch.equal(ys[3 * i + k], r):
                    ok = False
    print(f"rank {rank} graph {'OK' if ok else 'FAIL'}", flush=True)
    ok = ok and stress_ok
    # timing: 200 calls of [3, 2048] fp16 in one graph, host-staged vs RCCL
    x = torch.randn(3 * 2048, dtype=torch.float16, device="cuda")
    for name, fn in (("host", lambda: ar.custom_all_reduce(x)), ("rccl", lambda: dist.all_reduce(x))):
        for m in (1, 3, 8):
            x = torch.randn(m * 2048, dtype=torch.float16, device="cuda")
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3): fn()
            torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                for _ in range(200): fn()
            dist.barrier(cpu); gr.replay(); torch.cuda.synchronize(); dist.barrier(cpu)
            t0 = time.perf_counter(); gr.replay(); torch.cuda.synchronize(); dt = time.perf_counter() - t0
            if rank == 0:
                print(f"{name} m={m}: {dt / 200 * 1e6:6.1f} us per all-reduce", flush=True)
    ar.close()
    dist.destroy_process_group()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    mp.spawn(run, nprocs=2)
