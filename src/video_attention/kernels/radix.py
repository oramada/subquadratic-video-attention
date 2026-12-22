from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def _extension():
    from torch.utils.cpp_extension import load

    source = Path(__file__).with_name("segmented_assignment_sort.cu")
    return load(name="sva_segmented_sort_v1", sources=[str(source)], extra_cuda_cflags=["-O3"])


def segmented_assignment_sort(
    assignments: torch.Tensor,
    *,
    centroids: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return stable centroid order and ascending token IDs for every head."""

    if not assignments.is_cuda:
        raise ValueError("segmented assignment sorting requires CUDA")
    if assignments.ndim != 2:
        raise ValueError("assignments must have shape [H,N]")
    assignments = assignments.to(dtype=torch.int32).contiguous()
    return tuple(_extension().segmented_assignment_sort(assignments, int(centroids)))
