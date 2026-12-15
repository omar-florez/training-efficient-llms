# bench_collectives.py
# run with: torchrun --nproc_per_node=8 bench_collectives.py
import os, time, torch, torch.distributed as dist

dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
dev = torch.device("cuda", rank % torch.cuda.device_count())
torch.cuda.set_device(dev)

def bench(name, fn, nbytes, iters=20):
    for _ in range(5): fn()                 # warm-up: builds channels, picks algo
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize(); dt = (time.perf_counter() - t0) / iters
    # "bus bandwidth": bytes each rank must move for a bandwidth-optimal algorithm
    factor = {"all_reduce": 2*(world-1)/world, "reduce_scatter": (world-1)/world,
              "all_gather": (world-1)/world, "all_to_all": (world-1)/world}[name]
    if rank == 0:
        print(f"{name:15s} {nbytes/2**20:8.0f} MiB  {dt*1e3:8.2f} ms  "
              f"{factor*nbytes/dt/1e9:7.1f} GB/s bus bw")

for mib in (1, 16, 256, 1024):
    n = mib * 2**20 // 2                          # bf16 elements
    x = torch.randn(n, dtype=torch.bfloat16, device=dev)
    shard = torch.empty(n // world, dtype=torch.bfloat16, device=dev)
    out = torch.empty_like(x)
    bench("all_reduce",     lambda: dist.all_reduce(x), 2*n)
    bench("reduce_scatter", lambda: dist.reduce_scatter_tensor(shard, x), 2*n)
    bench("all_gather",     lambda: dist.all_gather_into_tensor(out, shard), 2*n)
    bench("all_to_all",     lambda: dist.all_to_all_single(out, x), 2*n)
dist.destroy_process_group()

