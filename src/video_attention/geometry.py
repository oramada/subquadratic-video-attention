"""Grid topology shared by heads, layers and denoising steps at one resolution."""

from dataclasses import dataclass

import torch
from torch import Tensor

from ._checks import Grid, grid_size


@dataclass(frozen=True)
class Refinement:
    """Set start_depth = max_depth for a uniform partition."""

    start_depth: int = 6
    max_depth: int = 16
    splits: int = 256
    use_variance: bool = True

    def __post_init__(self) -> None:
        if any(type(x) is not int for x in (self.start_depth, self.max_depth, self.splits)):
            raise ValueError("depths and splits must be integers")
        if not 0 <= self.start_depth <= self.max_depth or self.splits < 0:
            raise ValueError("require 0 <= start_depth <= max_depth and splits >= 0")

    @property
    def summary_bound(self) -> int:
        """Upper bound on final terms outside the individually scored support."""
        return 2**self.start_depth + sum(
            min(self.splits, 2**depth) for depth in range(self.start_depth, self.max_depth)
        )


class VideoTree:
    """Compact binary partitions of a time-major grid with x varying fastest.

    Each level stores child-to-parent and parent-to-child maps. A singleton
    continues as one child, with -1 in place of a second child. Only the last
    level needs a token-to-cell map.
    """

    def __init__(self, grid: Grid, max_depth: int = 16, *, device: torch.device | str = "cpu"):
        n = grid_size(grid)
        if type(max_depth) is not int or max_depth < 0:
            raise ValueError("max_depth must be a nonnegative integer")
        self.grid = grid
        self.max_depth = max_depth
        self.parents: list[Tensor] = []
        self.children: list[Tensor] = []
        self.sizes = [1]
        # Construct integer maps once on the CPU, independent of model precision.
        extent = torch.tensor(grid, dtype=torch.long, device="cpu")
        coords = torch.stack(torch.unravel_index(torch.arange(n, device="cpu"), grid), dim=1)
        ids = torch.zeros(n, dtype=torch.long, device="cpu")
        lo = torch.zeros_like(extent)[None]
        hi = extent[None]
        for _ in range(max_depth):
            if len(lo) == n:
                break
            widths = hi - lo
            relative = (widths.double() / extent).masked_fill(widths == 1, -1)
            axis = relative.argmax(1, keepdim=True)
            middle = ((lo + hi) // 2).gather(1, axis)
            split = (widths > 1).any(1)
            first = torch.arange(len(lo), device="cpu") + split.long().cumsum(0) - split.long()
            children = torch.stack((first, torch.where(split, first + 1, -1)), dim=1)
            parents = torch.arange(len(lo), device="cpu").repeat_interleave(1 + split.long())
            right = coords.gather(1, axis[ids]) >= middle[ids]
            ids = first[ids] + (right.flatten() & split[ids]).long()

            lower, upper = lo[parents], hi[parents]
            lower[first[split] + 1] = lo.scatter(1, axis, middle)[split]
            upper[first[split]] = hi.scatter(1, axis, middle)[split]
            lo, hi = lower, upper
            self.parents.append(parents.to(device))
            self.children.append(children.to(device))
            self.sizes.append(len(lo))
        self.leaves = ids.to(device)

    def ancestors(self, selected: Tensor) -> list[Tensor]:
        """Cell IDs of a query's selected tokens at each level, root first."""
        path = [self.leaves[selected]]
        for parent in reversed(self.parents):
            path.append(parent[path[-1]])
        return path[::-1]
