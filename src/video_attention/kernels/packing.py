import torch
import triton
import triton.language as tl


@triton.jit
def _count_query_centroid_edges_kernel(
    selected_ptr,
    valid_ptr,
    counts_ptr,
    tokens: tl.constexpr,
    centroids: tl.constexpr,
    probes,
    query_tile: tl.constexpr,
):
    query_block = tl.program_id(0)
    head = tl.program_id(1)
    queries = query_block * query_tile + tl.arange(0, query_tile)
    query_mask = queries < tokens
    base = (head * tokens + queries) * probes
    probe = 0
    while probe < probes:
        valid = tl.load(valid_ptr + base + probe, mask=query_mask, other=0).to(tl.int1)
        centroid = tl.load(selected_ptr + base + probe, mask=query_mask, other=0).to(tl.int64)
        tl.atomic_add(
            counts_ptr + head * centroids + centroid,
            1,
            mask=query_mask & valid,
        )
        probe += 1


@triton.jit
def _scatter_query_centroid_edges_kernel(
    selected_ptr,
    valid_ptr,
    offsets_ptr,
    cursors_ptr,
    edge_query_ptr,
    edge_slot_ptr,
    tokens: tl.constexpr,
    centroids: tl.constexpr,
    probes,
    query_tile: tl.constexpr,
):
    query_block = tl.program_id(0)
    head = tl.program_id(1)
    queries = query_block * query_tile + tl.arange(0, query_tile)
    query_mask = queries < tokens
    base = (head * tokens + queries) * probes
    probe = 0
    while probe < probes:
        valid = tl.load(valid_ptr + base + probe, mask=query_mask, other=0).to(tl.int1)
        centroid = tl.load(selected_ptr + base + probe, mask=query_mask, other=0).to(tl.int64)
        hc = head * centroids + centroid
        rank = tl.atomic_add(cursors_ptr + hc, 1, mask=query_mask & valid)
        destination = tl.load(offsets_ptr + hc, mask=query_mask & valid, other=0) + rank
        tl.store(edge_query_ptr + destination, queries, mask=query_mask & valid)
        tl.store(edge_slot_ptr + destination, base + probe, mask=query_mask & valid)
        probe += 1


def _program_descriptors(
    edge_counts: torch.Tensor,
    edge_offsets: torch.Tensor,
    *,
    query_tile: int,
) -> list[dict[str, torch.Tensor | int]]:
    members = torch.nonzero(edge_counts > 0, as_tuple=False).flatten()
    program_counts = (edge_counts.index_select(0, members).long() + int(query_tile) - 1) // int(
        query_tile
    )
    program_hc = torch.repeat_interleave(members, program_counts)
    program_base = torch.repeat_interleave(
        edge_offsets[:-1].index_select(0, members), program_counts
    )
    program_offsets = torch.cat(
        [
            torch.zeros(1, device=members.device, dtype=torch.long),
            program_counts.cumsum(0),
        ]
    )
    local = torch.arange(
        int(program_hc.numel()), device=members.device, dtype=torch.long
    ) - torch.repeat_interleave(program_offsets[:-1], program_counts)
    starts = program_base + local * int(query_tile)
    stops = torch.minimum(
        starts + int(query_tile),
        torch.repeat_interleave(edge_offsets[1:].index_select(0, members), program_counts),
    )
    return [
        {
            "program_hc": program_hc.to(torch.int32),
            "program_edge_start": starts,
            "program_edge_stop": stops,
        }
    ]


def histogram_grouped_edges(
    selected: torch.Tensor,
    valid: torch.Tensor,
    *,
    centroids: int,
    query_tile: int,
    scan_tile: int = 8,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    list[dict[str, torch.Tensor | int]],
    torch.Tensor,
]:
    """Group query-centroid edges using bounded histogram atomics, never sorting."""
    if selected.shape != valid.shape or selected.ndim != 3:
        raise ValueError("selected and valid must share [H,N,P] shape")
    heads, tokens, probes = map(int, selected.shape)
    selected = selected.to(device=valid.device, dtype=torch.int32).contiguous()
    valid = valid.to(device=selected.device, dtype=torch.bool).contiguous()
    counts = torch.zeros(heads * int(centroids), device=selected.device, dtype=torch.int32)
    grid = (triton.cdiv(tokens, int(scan_tile)), heads)
    _count_query_centroid_edges_kernel[grid](
        selected,
        valid,
        counts,
        tokens=tokens,
        centroids=int(centroids),
        probes=probes,
        query_tile=int(scan_tile),
        num_warps=4,
    )
    offsets = torch.cat(
        [
            torch.zeros(1, device=counts.device, dtype=torch.long),
            counts.long().cumsum(0),
        ]
    )
    edge_count = int(offsets[-1])
    edge_queries = torch.empty(edge_count, device=selected.device, dtype=torch.int32)
    edge_slots = torch.empty(edge_count, device=selected.device, dtype=torch.int32)
    cursors = torch.zeros_like(counts)
    _scatter_query_centroid_edges_kernel[grid](
        selected,
        valid,
        offsets,
        cursors,
        edge_queries,
        edge_slots,
        tokens=tokens,
        centroids=int(centroids),
        probes=probes,
        query_tile=int(scan_tile),
        num_warps=4,
    )
    return (
        edge_queries,
        edge_slots,
        _program_descriptors(counts, offsets, query_tile=int(query_tile)),
        counts,
    )


def histogram_pack_key_values(
    keys: torch.Tensor,
    values: torch.Tensor,
    assignments: torch.Tensor,
    counts: torch.Tensor,
    *,
    cub: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Materialize deterministic centroid-contiguous K/V with stable per-head ordering."""
    if keys.shape != values.shape or keys.ndim != 4 or int(keys.shape[0]) != 1:
        raise ValueError("K/V must share [1,H,N,D] shape")
    heads, tokens, head_dim = map(int, keys.shape[1:])
    centroids = int(counts.shape[1])
    if tuple(assignments.shape) != (heads, tokens):
        raise ValueError("assignments must have shape [H,N]")
    offsets = torch.cat(
        [
            torch.zeros(heads, 1, device=counts.device, dtype=torch.long),
            counts.long().cumsum(1),
        ],
        dim=1,
    )
    if cub:
        from .radix import segmented_assignment_sort

        _, token_ids = segmented_assignment_sort(assignments, centroids=centroids)
    else:
        token_ids = assignments.int().argsort(dim=1, stable=True)
    gather_index = (
        token_ids.view(1, heads, tokens, 1).expand(1, heads, tokens, head_dim).to(torch.long)
    )
    packed_keys = torch.gather(keys, 2, gather_index)
    packed_values = torch.gather(values, 2, gather_index)
    return packed_keys, packed_values, offsets.reshape(-1)
