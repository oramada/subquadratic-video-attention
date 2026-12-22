"""Two balanced content tables and bounded per-list beam search, for one head."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True)
class SearchConfig:
    """Budgets for the content index. Each query probes both tables."""

    topk: int = 512
    prototypes: int = 512
    probes: int = 12
    leaf_capacity: int = 64
    fanout: int = 4
    beam: int = 4
    iterations: int = 2
    preferences: int = 8

    def __post_init__(self) -> None:
        if any(type(x) is not int or x < 1 for x in vars(self).values()):
            raise ValueError("search budgets must be positive integers")
        if self.prototypes < 2 or self.fanout < 2:
            raise ValueError("two tables require at least two prototypes and fanout >= 2")
        if self.probes > self.prototypes:
            raise ValueError("probes cannot exceed prototypes")

    @property
    def candidate_bound(self) -> int:
        """Maximum padded entries per query before removing duplicates."""
        return 2 * self.probes * self.beam * self.leaf_capacity


def _rank_in_group(ordered: Tensor) -> Tensor:
    """Zero-based offset within each run of equal IDs, independently per row."""
    positions = torch.arange(ordered.size(1), device=ordered.device)
    starts = torch.ones_like(ordered, dtype=torch.bool)
    starts[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
    return positions - torch.where(starts, positions, 0).cummax(1).values


def _assign(scores: Tensor, preferences: int) -> Tensor:
    """Match [lists, keys, centers] by preference rounds with a hard upper quota."""
    lists, n, p = scores.shape
    cap = math.ceil(n / p)
    choices = scores.topk(min(preferences, p), dim=-1).indices
    result = scores.new_full((lists, n), -1, dtype=torch.long)
    free = result.new_full((lists, p), cap)
    for choice in choices.unbind(-1):
        if (result >= 0).all():
            break
        score = scores.gather(2, choice.unsqueeze(-1)).squeeze(-1)
        # Stable sorts preserve the score order inside each destination list.
        by_score = score.argsort(dim=1, descending=True, stable=True)
        dest = choice.masked_fill(result >= 0, p)
        by_list = dest.gather(1, by_score).argsort(dim=1, stable=True)
        order = by_score.gather(1, by_list)
        ordered = dest.gather(1, order)
        ids = ordered.clamp_max(p - 1)
        take = (ordered < p) & (_rank_in_group(ordered) < free.gather(1, ids))
        result.scatter_(1, order, torch.where(take, ids, result.gather(1, order)))
        free.scatter_add_(1, ids, -take.long())

    # Fill keys left over after the limited preference rounds in token order.
    missing = result < 0
    ordinal = missing.long().cumsum(1).clamp_min(1)
    return torch.where(missing, torch.searchsorted(free.cumsum(1), ordinal), result)


def _balance_primary(homes: Tensor, scores: Tensor) -> None:
    """Repair lower-quota deficits with least-penalty moves."""
    n, p = scores.shape
    counts = homes.bincount(minlength=p)
    minimum = n // p
    for target in (counts < minimum).nonzero().flatten().tolist():
        for _ in range(minimum - int(counts[target])):
            movable = (counts[homes] > minimum).nonzero().flatten()
            loss = scores[movable, homes[movable]] - scores[movable, target]
            key = movable[loss.argmin()]
            counts[homes[key]] -= 1
            homes[key] = target
            counts[target] += 1


def _separate_homes(primary: Tensor, secondary: Tensor) -> None:
    """Repair forbidden fallback matches by swaps that preserve list capacities."""
    bad = (primary == secondary).nonzero().flatten()
    if not bad.numel():
        return
    # Rotating conflicts fixes all but a possible majority of one prototype.
    ordered = bad[primary[bad].argsort(stable=True)]
    shift = int(primary[bad].bincount().max())
    secondary[ordered] = secondary[ordered].roll(shift)
    remaining = bad[primary[bad] == secondary[bad]]
    if remaining.numel():
        home = primary[remaining[0]]
        donors = ((primary != home) & (secondary != home)).nonzero().flatten()
        donors = donors[: remaining.numel()]
        secondary[remaining] = secondary[donors]
        secondary[donors] = home


def _pack(ids: Tensor, homes: Tensor, p: int) -> Tensor:
    """Pack each list into p sublists with -1 padding."""
    lists, n = homes.shape
    cap = math.ceil(n / p)
    order = homes.argsort(dim=1, stable=True)
    ordered = homes.gather(1, order)
    dst = ordered * cap + _rank_in_group(ordered)
    result = ids.new_full((lists, p * cap), -1)
    result.scatter_(1, dst, ids.gather(1, order))
    return result.view(lists * p, cap)


def _subdivide(keys: Tensor, lists: Tensor, fanout: int) -> tuple[Tensor, Tensor, Tensor]:
    """Assign keys by preference, using prefix counts to enforce child capacities.

    Only the fixed number of child scores per key are sorted. Within a round,
    earlier keys in the parent list take available slots first. Visiting every
    child preference guarantees placement since the children have enough space.
    """
    parents, n = lists.shape
    cap = math.ceil(n / fanout)
    child = torch.arange(fanout, device=keys.device)
    valid = lists >= 0
    vectors = keys[lists.clamp_min(0)]
    # Lists are packed, so sample child seeds within their occupied prefix.
    sizes = valid.sum(1, keepdim=True)
    seeds = ((2 * child + 1) * sizes) // (2 * fanout)
    centers = vectors.gather(1, seeds[..., None].expand(-1, -1, keys.size(1)))
    preferences = (vectors @ centers.transpose(1, 2)).argsort(
        dim=-1, descending=True, stable=True
    )
    used = lists.new_zeros(parents, fanout)
    destination = torch.full_like(lists, -1)
    for choice in preferences.unbind(-1):
        pending = valid & (destination < 0)
        requests = pending[..., None] & (choice[..., None] == child)
        position = requests.long().cumsum(1) - 1 + used[:, None]
        accepted = requests & (position < cap)
        slots = (position + child * cap).masked_fill(~accepted, -1)
        destination = torch.maximum(destination, slots.amax(-1))
        used += accepted.sum(1)

    packed = lists.new_full((parents, fanout * cap), -1)
    parent, column = valid.nonzero(as_tuple=True)
    packed[parent, destination[parent, column]] = lists[parent, column]
    children = packed.view(-1, cap)
    sums = (keys[children.clamp_min(0)] * (children >= 0)[..., None]).sum(1)
    return children, F.normalize(sums, dim=-1), used.flatten() > 0


class ContentIndex:
    """Reusable per-head index. Keep the key field unchanged until the last search."""

    @torch.no_grad()
    def __init__(self, keys: Tensor, config: SearchConfig = SearchConfig()):
        if keys.ndim != 2 or not keys.is_floating_point() or not keys.size(-1):
            raise ValueError("keys must be a floating point [tokens, channels] tensor")
        n, d = keys.shape
        p = config.prototypes
        if n < max(p, config.topk):
            raise ValueError("reduce prototypes and topk to fit the key count")
        self.config = config
        self.keys = keys if keys.dtype == torch.float64 else keys.float()
        unit = F.normalize(self.keys, dim=-1)
        seeds = torch.linspace(0, n - 1, p, device=keys.device).round().long()
        centers = unit[seeds]
        for _ in range(config.iterations):
            nearest = (unit @ centers.T).argmax(-1)
            sums = unit.new_zeros(p, d).index_add_(0, nearest, unit)
            centers = F.normalize(sums, dim=-1)
        self.centers = centers

        scores = unit @ centers.T
        primary = _assign(scores[None], config.preferences)[0]
        _balance_primary(primary, scores)
        if p == 2:
            secondary = 1 - primary
        else:
            scores.scatter_(1, primary[:, None], -torch.inf)
            secondary = _assign(scores[None], min(p - 1, config.preferences))[0]
            _separate_homes(primary, secondary)
        ids = torch.arange(n, device=keys.device).expand(2, n)
        lists = _pack(ids, torch.stack((primary, secondary)), p)
        self.levels: list[tuple[Tensor, Tensor]] = []
        while lists.size(1) > config.leaf_capacity:
            lists, centers, occupied = _subdivide(unit, lists, config.fanout)
            self.levels.append((centers, occupied))
        self.leaves = lists

    @torch.no_grad()
    def select(self, queries: Tensor, *, triton: bool = False) -> Tensor:
        """Return [queries, topk] distinct token IDs ranked by original dot product."""
        if queries.ndim != 2 or queries.size(1) != self.keys.size(1):
            raise ValueError("queries must have shape [queries, key channels]")
        cfg = self.config
        q = queries.to(self.keys.dtype)
        unit = F.normalize(q, dim=-1)
        roots = (unit @ self.centers.T).topk(cfg.probes).indices
        nodes = torch.cat((roots, roots + cfg.prototypes), dim=1).unsqueeze(-1)
        offsets = torch.arange(cfg.fanout, device=q.device)
        for centers, occupied in self.levels:
            children = (nodes[..., None] * cfg.fanout + offsets).flatten(-2)
            score = torch.einsum("qd,qrcd->qrc", unit, centers[children])
            score.masked_fill_(~occupied[children], -torch.inf)
            best = score.topk(min(cfg.beam, children.size(-1))).indices
            nodes = children.gather(-1, best)

        ids = self.leaves[nodes].flatten(1).sort().values
        valid = ids >= 0
        valid[:, 1:] &= ids[:, 1:] != ids[:, :-1]
        if (valid.sum(1) < cfg.topk).any():
            raise ValueError(
                "too few distinct candidates; increase probes or beam, or reduce topk"
            )
        if triton:
            from .kernels import require_triton

            require_triton(q)
            from .kernels.hierarchy import indirect_logits

            logits = indirect_logits(
                q[None, None], self.keys[None, None], ids.clamp_min(0)[None, None]
            )[0, 0]
        else:
            logits = torch.einsum("qd,qkd->qk", q, self.keys[ids.clamp_min(0)])
        ranks = logits.masked_fill(~valid, -torch.inf).topk(cfg.topk).indices
        return ids.gather(1, ranks)
