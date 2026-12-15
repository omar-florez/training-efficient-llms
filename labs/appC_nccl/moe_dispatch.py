import torch, torch.distributed as dist

# MoE dispatch with uneven buckets: counts first, then tokens.
# ep_group is the expert-parallel communicator.
def dispatch(tokens, expert_idx, ep_group, experts_per_rank):
    e = dist.get_world_size(ep_group)
    dest = expert_idx // experts_per_rank     # rank owning each token's expert
    order = torch.argsort(dest)               # bucket tokens by destination rank
    send_counts = torch.bincount(dest, minlength=e)      # tokens for each rank
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts, group=ep_group)  # e ints
    recv = torch.empty(int(recv_counts.sum()), tokens.shape[1],
                       dtype=tokens.dtype, device=tokens.device)
    dist.all_to_all_single(recv, tokens[order],
                           output_split_sizes=recv_counts.tolist(),
                           input_split_sizes=send_counts.tolist(), group=ep_group)
    return recv, recv_counts, order   # experts run on `recv`; combine = reverse

