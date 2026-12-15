# Appendix C — NCCL micro-benchmarks

`bench_collectives.py` measures all-reduce, reduce-scatter, all-gather and all-to-all
bus bandwidth with the exact process-group settings of your training job:

    torchrun --nproc_per_node=8 bench_collectives.py                 # one node
    torchrun --nnodes=2 --nproc_per_node=8 --rdzv_backend=c10d \
             --rdzv_endpoint=$MASTER:29500 bench_collectives.py      # two nodes

The 1 MiB rows give the latency (α), the 1 GiB rows the bandwidth (β) of §C.1.
`moe_dispatch.py` is the variable-size expert-parallel dispatch of §C.10.
