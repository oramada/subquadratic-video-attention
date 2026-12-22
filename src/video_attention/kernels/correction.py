import torch
import triton
import triton.language as tl


@triton.jit
def _counted_centroid_flash_kernel(
    query_ptr,
    centroid_key_ptr,
    centroid_value_ptr,
    count_ptr,
    output_ptr,
    tokens: tl.constexpr,
    centroids: tl.constexpr,
    head_dim: tl.constexpr,
    query_tile: tl.constexpr,
    centroid_tile: tl.constexpr,
    scale: tl.constexpr,
):
    query_block = tl.program_id(0)
    head = tl.program_id(1)
    query_offsets = query_block * query_tile + tl.arange(0, query_tile)
    query_mask = query_offsets < tokens
    dimensions = tl.arange(0, head_dim)
    query = tl.load(
        query_ptr
        + head * tokens * head_dim
        + query_offsets[:, None] * head_dim
        + dimensions[None, :],
        mask=query_mask[:, None],
        other=0.0,
    )
    running_max = tl.full((query_tile,), -float("inf"), tl.float32)
    running_sum = tl.zeros((query_tile,), tl.float32)
    accumulator = tl.zeros((query_tile, head_dim), tl.float32)

    for centroid_start in tl.static_range(0, centroids, centroid_tile):
        centroid_offsets = centroid_start + tl.arange(0, centroid_tile)
        centroid_mask = centroid_offsets < centroids
        count = tl.load(
            count_ptr + head * centroids + centroid_offsets,
            mask=centroid_mask,
            other=0,
        ).to(tl.float32)
        occupied = centroid_mask & (count > 0)
        key = tl.load(
            centroid_key_ptr
            + head * centroids * head_dim
            + centroid_offsets[None, :] * head_dim
            + dimensions[:, None],
            mask=centroid_mask[None, :],
            other=0.0,
        ).to(query.dtype)
        logits = tl.dot(query, key) * scale + tl.log(tl.maximum(count, 1.0))[None, :]
        logits = tl.where(query_mask[:, None] & occupied[None, :], logits, -float("inf"))
        tile_max = tl.max(logits, axis=1)
        next_max = tl.maximum(running_max, tile_max)
        # A short clip may have no occupied centroid in the first tile.
        safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        previous_scale = tl.exp(running_max - safe_max)
        probability = tl.exp(logits - safe_max[:, None])
        running_sum = running_sum * previous_scale + tl.sum(probability, axis=1)
        value = tl.load(
            centroid_value_ptr
            + head * centroids * head_dim
            + centroid_offsets[:, None] * head_dim
            + dimensions[None, :],
            mask=centroid_mask[:, None],
            other=0.0,
        ).to(query.dtype)
        accumulator = accumulator * previous_scale[:, None] + tl.dot(
            probability.to(value.dtype), value
        )
        running_max = next_max

    output = accumulator / tl.maximum(running_sum[:, None], 1.0)
    tl.store(
        output_ptr
        + head * tokens * head_dim
        + query_offsets[:, None] * head_dim
        + dimensions[None, :],
        output,
        mask=query_mask[:, None],
    )


def counted_centroid_flash(
    queries: torch.Tensor,
    centroid_keys: torch.Tensor,
    centroid_values: torch.Tensor,
    counts: torch.Tensor,
    *,
    query_tile: int = 16,
    centroid_tile: int = 64,
    num_warps: int = 8,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate counted-centroid attention with O(H*N*D) output workspace."""
    if queries.ndim != 4 or int(queries.shape[0]) != 1:
        raise ValueError("queries must have shape [1,H,N,D]")
    if centroid_keys.ndim != 3 or centroid_keys.shape != centroid_values.shape:
        raise ValueError("centroid K/V must have matching [H,C,D] shapes")
    heads, tokens, head_dim = map(int, queries.shape[1:])
    key_heads, centroids, key_dim = map(int, centroid_keys.shape)
    if key_heads != heads or key_dim != head_dim:
        raise ValueError("queries and centroid K/V must share heads and head dimension")
    if tuple(counts.shape) != (heads, centroids):
        raise ValueError("counts must have shape [H,C]")
    if not counts.gt(0).any(dim=1).all():
        raise ValueError("every attention head must have at least one occupied centroid")
    if head_dim not in (64, 128):
        raise ValueError("counted-centroid kernel supports head dimensions 64 and 128")
    if query_tile not in (8, 16, 32) or centroid_tile not in (32, 64, 128):
        raise ValueError("unsupported counted-centroid kernel tile geometry")
    queries = queries.contiguous()
    centroid_keys = centroid_keys.contiguous()
    centroid_values = centroid_values.contiguous()
    counts = counts.to(device=queries.device, dtype=torch.int32).contiguous()
    if output is None:
        output = torch.empty_like(queries)
    if output.shape != queries.shape or output.device != queries.device:
        raise ValueError("output must match the query shape and device")
    _counted_centroid_flash_kernel[(triton.cdiv(tokens, query_tile), heads)](
        queries,
        centroid_keys,
        centroid_values,
        counts,
        output,
        tokens=tokens,
        centroids=centroids,
        head_dim=head_dim,
        query_tile=query_tile,
        centroid_tile=centroid_tile,
        scale=head_dim**-0.5,
        num_warps=num_warps,
    )
    return output
