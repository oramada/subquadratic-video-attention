import torch
import triton
import triton.language as tl


@triton.jit
def _grouped_partial_merge_kernel(
    global_output_ptr,
    global_lse_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    slot_to_edge_ptr,
    output_ptr,
    tokens: tl.constexpr,
    head_dim: tl.constexpr,
    probes,
    query_tile: tl.constexpr,
):
    query_block = tl.program_id(0)
    head = tl.program_id(1)
    queries = query_block * query_tile + tl.arange(0, query_tile)
    query_mask = queries < tokens
    dimensions = tl.arange(0, head_dim)
    global_lse = tl.load(
        global_lse_ptr + head * tokens + queries,
        mask=query_mask,
        other=-float("inf"),
    ).to(tl.float32)
    global_value = tl.load(
        global_output_ptr
        + head * tokens * head_dim
        + queries[:, None] * head_dim
        + dimensions[None, :],
        mask=query_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    running_max = global_lse
    running_sum = tl.full((query_tile,), 1.0, tl.float32)
    accumulator = global_value
    slot_base = (head * tokens + queries) * probes

    probe = 0
    while probe < probes:
        edge = tl.load(
            slot_to_edge_ptr + slot_base + probe,
            mask=query_mask,
            other=-1,
        ).to(tl.int64)
        valid = query_mask & (edge >= 0)
        partial_partition = tl.load(
            partial_lse_ptr + edge,
            mask=valid,
            other=-float("inf"),
        ).to(tl.float32)
        next_max = tl.maximum(running_max, partial_partition)
        safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        previous_scale = tl.exp(running_max - safe_max)
        partial_scale = tl.exp(partial_partition - safe_max)
        partial_value = tl.load(
            partial_output_ptr + edge[:, None] * head_dim + dimensions[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        accumulator = (
            accumulator * previous_scale[:, None] + partial_value * partial_scale[:, None]
        )
        running_sum = running_sum * previous_scale + partial_scale
        running_max = next_max
        probe += 1

    merged = accumulator / tl.maximum(running_sum[:, None], 1.0)
    tl.store(
        output_ptr
        + head * tokens * head_dim
        + queries[:, None] * head_dim
        + dimensions[None, :],
        merged,
        mask=query_mask[:, None],
    )


def grouped_partial_merge(
    global_output: torch.Tensor,
    global_lse: torch.Tensor,
    partial_output: torch.Tensor,
    partial_lse: torch.Tensor,
    slot_to_edge: torch.Tensor,
    *,
    probes: int,
    query_tile: int = 8,
    num_warps: int = 4,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Merge a counted global tail with exact per-centroid partial streams."""
    if global_output.ndim != 4 or int(global_output.shape[0]) != 1:
        raise ValueError("global output must have shape [1,H,N,D]")
    heads, tokens, head_dim = map(int, global_output.shape[1:])
    if tuple(global_lse.shape) != (heads, tokens):
        raise ValueError("global LSE must have shape [H,N]")
    if partial_output.ndim != 2 or int(partial_output.shape[1]) != head_dim:
        raise ValueError("partial output must have shape [E,D]")
    if tuple(partial_lse.shape) != (int(partial_output.shape[0]),):
        raise ValueError("partial LSE must have shape [E]")
    if int(slot_to_edge.numel()) != heads * tokens * int(probes):
        raise ValueError("slot map must contain H*N*probes entries")
    if output is None:
        output = torch.empty_like(global_output)
    slot_to_edge = slot_to_edge.to(device=global_output.device, dtype=torch.int32).contiguous()
    _grouped_partial_merge_kernel[(triton.cdiv(tokens, int(query_tile)), heads)](
        global_output,
        global_lse,
        partial_output,
        partial_lse,
        slot_to_edge,
        output,
        tokens=tokens,
        head_dim=head_dim,
        probes=int(probes),
        query_tile=int(query_tile),
        num_warps=int(num_warps),
    )
    return output


def inverse_edge_slots(edge_slots: torch.Tensor, total_slots: int) -> torch.Tensor:
    mapping = torch.full(
        (int(total_slots),),
        -1,
        device=edge_slots.device,
        dtype=torch.int32,
    )
    mapping[edge_slots.long()] = torch.arange(
        int(edge_slots.numel()), device=edge_slots.device, dtype=torch.int32
    )
    return mapping
