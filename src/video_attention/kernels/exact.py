import torch
import triton
import triton.language as tl


@triton.jit
def _grouped_centroid_flash_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    edge_query_ptr,
    edge_key_count_ptr,
    program_hc_ptr,
    program_edge_start_ptr,
    program_edge_stop_ptr,
    centroid_offsets_ptr,
    output_ptr,
    lse_ptr,
    query_tokens: tl.constexpr,
    key_tokens: tl.constexpr,
    centroids: tl.constexpr,
    head_dim: tl.constexpr,
    query_tile: tl.constexpr,
    block_n: tl.constexpr,
    scale: tl.constexpr,
    bounded_edges: tl.constexpr,
):
    program = tl.program_id(0)
    hc = tl.load(program_hc_ptr + program).to(tl.int64)
    head = hc // centroids
    centroid = hc - head * centroids
    edge_start = tl.load(program_edge_start_ptr + program).to(tl.int64)
    edge_stop = tl.load(program_edge_stop_ptr + program).to(tl.int64)
    edge_offsets = edge_start + tl.arange(0, query_tile)
    edge_mask = edge_offsets < edge_stop
    query_indices = tl.load(edge_query_ptr + edge_offsets, mask=edge_mask, other=0).to(tl.int64)
    dimensions = tl.arange(0, head_dim)
    query = tl.load(
        q_ptr
        + head * query_tokens * head_dim
        + query_indices[:, None] * head_dim
        + dimensions[None, :],
        mask=edge_mask[:, None],
        other=0.0,
    )

    offset_index = head * (centroids + 1) + centroid
    key_start = tl.load(centroid_offsets_ptr + offset_index).to(tl.int64)
    key_stop = tl.load(centroid_offsets_ptr + offset_index + 1).to(tl.int64)
    if bounded_edges:
        edge_key_count = tl.load(edge_key_count_ptr + edge_offsets, mask=edge_mask, other=0).to(
            tl.int64
        )
        maximum_key_count = tl.max(edge_key_count, axis=0)
    else:
        edge_key_count = tl.full((query_tile,), 0, tl.int64) + key_stop - key_start
        maximum_key_count = key_stop - key_start
    running_max = tl.full((query_tile,), -float("inf"), tl.float32)
    running_sum = tl.zeros((query_tile,), tl.float32)
    accumulator = tl.zeros((query_tile, head_dim), tl.float32)
    key_lanes = tl.arange(0, block_n)

    block_start = 0
    while block_start < maximum_key_count:
        key_indices = key_start + block_start + key_lanes
        storage_key_mask = (key_indices < key_stop) & (
            key_lanes + block_start < maximum_key_count
        )
        edge_key_mask = key_lanes[None, :] + block_start < edge_key_count[:, None]
        key = tl.load(
            k_ptr
            + head * key_tokens * head_dim
            + key_indices[None, :] * head_dim
            + dimensions[:, None],
            mask=storage_key_mask[None, :],
            other=0.0,
        )
        logits = tl.dot(query, key) * scale
        logits = tl.where(
            edge_mask[:, None] & edge_key_mask,
            logits,
            -float("inf"),
        )
        tile_max = tl.max(logits, axis=1)
        next_max = tl.maximum(running_max, tile_max)
        safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        previous_scale = tl.exp(running_max - safe_max)
        probability = tl.exp(logits - safe_max[:, None])
        running_sum = running_sum * previous_scale + tl.sum(probability, axis=1)
        value = tl.load(
            v_ptr
            + head * key_tokens * head_dim
            + key_indices[:, None] * head_dim
            + dimensions[None, :],
            mask=storage_key_mask[:, None],
            other=0.0,
        )
        accumulator = accumulator * previous_scale[:, None] + tl.dot(
            probability.to(value.dtype), value
        )
        running_max = next_max
        block_start += block_n

    output = accumulator / tl.maximum(running_sum[:, None], 1.0)
    tl.store(
        output_ptr + edge_offsets[:, None] * head_dim + dimensions[None, :],
        output,
        mask=edge_mask[:, None],
    )
    tl.store(
        lse_ptr + edge_offsets,
        running_max + tl.log(tl.maximum(running_sum, 1.0)),
        mask=edge_mask,
    )


def grouped_centroid_flash(
    queries: torch.Tensor,
    packed_keys: torch.Tensor,
    packed_values: torch.Tensor,
    edge_queries: torch.Tensor,
    centroid_offsets: torch.Tensor,
    program_groups: list[dict[str, torch.Tensor | int]],
    *,
    centroids: int,
    query_tile: int,
    edge_key_counts: torch.Tensor | None = None,
    block_n: int = 128,
    num_warps: int = 8,
    output: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact per-centroid partial attention for query edges grouped by centroid."""
    if queries.ndim != 4 or int(queries.shape[0]) != 1:
        raise ValueError("queries must have shape [1,H,N,D]")
    if packed_keys.ndim != 4 or int(packed_keys.shape[0]) != 1:
        raise ValueError("packed keys must have shape [1,H,N,D]")
    if packed_keys.shape != packed_values.shape:
        raise ValueError("packed K/V must share shape")
    heads, query_tokens, head_dim = map(int, queries.shape[1:])
    key_heads, key_tokens, key_head_dim = map(int, packed_keys.shape[1:])
    if key_heads != heads or key_head_dim != head_dim:
        raise ValueError("Q and packed K/V must share heads and head dimension")
    if tuple(centroid_offsets.shape) != (heads * (int(centroids) + 1),):
        raise ValueError("centroid_offsets must flatten every head-centroid partition")
    edge_queries = edge_queries.to(device=queries.device, dtype=torch.int32).contiguous()
    bounded_edges = edge_key_counts is not None
    if edge_key_counts is None:
        edge_key_counts = edge_queries
    else:
        edge_key_counts = edge_key_counts.to(
            device=queries.device, dtype=torch.int32
        ).contiguous()
        if tuple(edge_key_counts.shape) != tuple(edge_queries.shape):
            raise ValueError("edge key counts must match edge queries")
    centroid_offsets = centroid_offsets.to(
        device=queries.device, dtype=torch.int64
    ).contiguous()
    edge_count = int(edge_queries.numel())
    if output is None:
        output = torch.empty(edge_count, head_dim, device=queries.device, dtype=queries.dtype)
    if lse is None:
        lse = torch.empty(edge_count, device=queries.device, dtype=torch.float32)
    if tuple(output.shape) != (edge_count, head_dim):
        raise ValueError("output must have shape [edges, head_dim]")
    if tuple(lse.shape) != (edge_count,):
        raise ValueError("lse must have shape [edges]")

    for group in program_groups:
        program_hc = group["program_hc"]
        program_edge_start = group["program_edge_start"]
        program_edge_stop = group["program_edge_stop"]
        if not isinstance(program_hc, torch.Tensor):
            raise TypeError("program_hc must be a tensor")
        if not isinstance(program_edge_start, torch.Tensor):
            raise TypeError("program_edge_start must be a tensor")
        if not isinstance(program_edge_stop, torch.Tensor):
            raise TypeError("program_edge_stop must be a tensor")
        programs = int(program_hc.numel())
        if programs == 0:
            continue
        program_hc = program_hc.to(device=queries.device, dtype=torch.int32).contiguous()
        program_edge_start = program_edge_start.to(
            device=queries.device, dtype=torch.int64
        ).contiguous()
        program_edge_stop = program_edge_stop.to(
            device=queries.device, dtype=torch.int64
        ).contiguous()
        _grouped_centroid_flash_kernel[(programs,)](
            queries,
            packed_keys,
            packed_values,
            edge_queries,
            edge_key_counts,
            program_hc,
            program_edge_start,
            program_edge_stop,
            centroid_offsets,
            output,
            lse,
            query_tokens=query_tokens,
            key_tokens=key_tokens,
            centroids=int(centroids),
            head_dim=head_dim,
            query_tile=int(query_tile),
            block_n=int(block_n),
            scale=head_dim**-0.5,
            bounded_edges=bounded_edges,
            num_warps=int(num_warps),
        )
    return output, lse
