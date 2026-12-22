"""Algorithm 2. Exact selected terms plus disjoint geometric summaries."""

import math

import torch
from torch import Tensor

from ._checks import Grid, check_inputs
from .geometry import Refinement, VideoTree
from .index import ContentIndex, SearchConfig


def _statistics(tree: VideoTree, k: Tensor, v: Tensor) -> list[Tensor]:
    """Accumulate [count, sum(k), sum(k²), sum(v)] from leaves to root."""
    rows = torch.cat((k.new_ones(len(k), 1), k, k.square(), v), dim=-1)
    sums = k.new_zeros(tree.sizes[-1], rows.size(1)).index_add_(0, tree.leaves, rows)
    levels = [sums]
    for depth in reversed(range(len(tree.parents))):
        sums = k.new_zeros(tree.sizes[depth], rows.size(1)).index_add_(
            0, tree.parents[depth], sums
        )
        levels.append(sums)
    return levels[::-1]


def _subtract(total: Tensor, active: Tensor, homes: Tensor, terms: Tensor) -> Tensor:
    """Look up only active cells. Contributions to finalized cells are ignored."""
    positions = torch.searchsorted(active, homes).clamp_max(active.size(1) - 1)
    match = active.gather(1, positions) == homes
    cells = total[active]
    changes = torch.zeros_like(cells)
    changes.scatter_add_(1, positions[..., None].expand_as(terms), terms * match[..., None])
    return cells - changes


def _reduce(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    selected: Tensor,
    tree: VideoTree,
    levels: list[Tensor],
    policy: Refinement,
    triton: bool = False,
) -> Tensor:
    d = q.size(-1)
    scaled = q / math.sqrt(d)
    # The fused reducer uses a common partition for all queries in a tile.
    # Adaptive frontiers continue to use the general reduction below.
    depth = min(policy.start_depth, len(levels) - 1)
    if (
        triton
        and (policy.start_depth == policy.max_depth or not policy.splits)
        and d == v.size(-1) == 128
        and 0 < selected.size(1) <= 512
        and len(levels[depth]) <= 256
    ):
        from .kernels.hierarchy import unified_implicit_hierarchy

        homes = tree.ancestors(selected)[depth]
        totals = levels[depth]
        sums = totals[None, :, : d + 1].expand(len(q), -1, -1).clone()
        terms = torch.cat((q.new_ones(*selected.shape, 1), k[selected]), dim=-1)
        sums.scatter_add_(1, homes[..., None].expand_as(terms), -terms)
        counts = sums[..., 0]
        means = sums[..., 1:] / counts.clamp_min(1)[..., None]
        mass = torch.einsum("qd,qrd->qr", scaled, means) + counts.log()
        return unified_implicit_hierarchy(
            q[None, None],
            k[None, None],
            v[None, None],
            selected[None, None],
            homes[None, None],
            mass[None, None],
            totals[None, None, :, -d:],
            counts[None, None],
            q.new_ones(1, d),
            q.new_zeros(1, d),
        )[0, 0]

    keys, values = k[selected], v[selected]
    if triton and selected.size(1):
        from .kernels.hierarchy import indirect_logits

        logits = [
            indirect_logits(scaled[None, None], k[None, None], selected[None, None])[0, 0]
        ]
    else:
        logits = [torch.einsum("qd,qkd->qk", scaled, keys)]
    vectors = [values]
    if selected.size(1) == len(k):
        return torch.einsum("qk,qkd->qd", logits[0].softmax(1), values)

    terms = torch.cat((keys.new_ones(*selected.shape, 1), keys, keys.square(), values), dim=-1)
    path = tree.ancestors(selected)
    stop = min(policy.max_depth, len(levels) - 1)
    start = min(policy.start_depth, stop)
    active = torch.arange(tree.sizes[start], device=q.device).expand(len(q), -1).contiguous()
    for depth in range(start, stop + 1):
        residual = _subtract(levels[depth], active, path[depth], terms)
        counts = residual[..., 0]
        means = residual[..., 1:] / counts.clamp_min(1)[..., None]
        mean_k, moment, mean_v = means.split((d, d, v.size(-1)), dim=-1)
        mass = torch.einsum("qd,qrd->qr", scaled, mean_k) + counts.clamp_min(1).log()
        mass = mass.masked_fill((active < 0) | (counts <= 0), -torch.inf)

        # Finalize each term once. Only selected parents are replaced.
        vectors.append(mean_v)
        if depth == stop or not policy.splits:
            logits.append(mass)
            break
        priority = mass
        if policy.use_variance:
            variance = (moment - mean_k.square()).clamp_min(0)
            spread = torch.einsum("qd,qrd->qr", scaled.square(), variance)
            priority = mass + (spread + 1e-8).log()
        priority = priority.masked_fill(counts <= 1, -torch.inf)
        scores, which = priority.topk(min(policy.splits, active.size(1)))
        chosen = scores.isfinite()
        split = torch.zeros_like(mass, dtype=torch.bool).scatter_(1, which, chosen)
        logits.append(mass.masked_fill(split, -torch.inf))
        if not chosen.any():
            break
        children = tree.children[depth][active.gather(1, which)]
        active = children.masked_fill(~chosen[..., None], -1).flatten(1).sort().values

    weights = torch.cat(logits, dim=1).softmax(1)
    return torch.einsum("qr,qrd->qd", weights, torch.cat(vectors, dim=1))


def hierarchical_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    grid: Grid | VideoTree,
    *,
    search: SearchConfig = SearchConfig(),
    refinement: Refinement = Refinement(),
    selected: Tensor | None = None,
    chunk_size: int = 32,
    triton: bool = False,
) -> Tensor:
    """Attend over a full key grid, optionally using a fixed selection for ablations.

    Inputs have shape [batch, heads, tokens, channels]. Q can be a sample of
    queries. K and V span the entire grid. A supplied [batch, heads, queries, K]
    int64 tensor bypasses search and must contain unique indices in each row.
    The last dimension of the output matches V.
    """
    shape = grid.grid if isinstance(grid, VideoTree) else grid
    check_inputs(q, k, v, shape, chunk_size)
    tree = (
        grid
        if isinstance(grid, VideoTree)
        else VideoTree(grid, refinement.max_depth, device=k.device)
    )
    if tree.leaves.device != k.device or tree.max_depth < refinement.max_depth:
        raise ValueError("the tree must be on the key device and cover the requested depth")
    if selected is not None:
        if selected.ndim != 4 or selected.shape[:3] != q.shape[:3]:
            raise ValueError("selected must have shape [batch, heads, queries, K]")
        if selected.dtype != torch.long or selected.device != k.device:
            raise ValueError("selected must contain int64 indices on the key device")
        if ((selected < 0) | (selected >= k.size(2))).any():
            raise ValueError("selected index outside the key field")
        if (selected.sort().values.diff(dim=-1) == 0).any():
            raise ValueError("selected indices must be distinct within each row")

    if triton:
        from .kernels import require_triton

        require_triton(q)
        if q.dtype == torch.float64:
            raise ValueError("Triton retrieval supports up to FP32")
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    outputs = []
    for batch in range(q.size(0)):
        for head in range(q.size(1)):
            keys = k[batch, head].to(dtype)
            values = v[batch, head].to(dtype)
            index = ContentIndex(keys, search) if selected is None else None
            levels = _statistics(tree, keys, values)
            pieces = []
            for offset in range(0, q.size(2), chunk_size):
                rows = slice(offset, offset + chunk_size)
                queries = q[batch, head, rows].to(dtype)
                ids = (
                    index.select(queries, triton=triton)
                    if index is not None
                    else selected[batch, head, rows]
                )
                pieces.append(
                    _reduce(queries, keys, values, ids, tree, levels, refinement, triton)
                )
            outputs.append(torch.cat(pieces))
    return torch.stack(outputs).view(*q.shape[:3], v.size(-1)).to(v.dtype)
