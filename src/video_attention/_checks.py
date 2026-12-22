"""Shape conventions shared by the two video attention operators."""

import math

import torch
from torch import Tensor

Grid = tuple[int, int, int]


def grid_size(grid: Grid) -> int:
    if len(grid) != 3 or any(type(x) is not int or x <= 0 for x in grid):
        raise ValueError("grid must contain three positive integers (time, height, width)")
    return math.prod(grid)


def check_inputs(q: Tensor, k: Tensor, v: Tensor, grid: Grid, chunk_size: int) -> None:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("expected [batch, heads, tokens, channels] tensors")
    if min(*q.shape, *k.shape, *v.shape, chunk_size) <= 0:
        raise ValueError("all dimensions and chunk_size must be positive")
    if k.shape[2] != grid_size(grid):
        raise ValueError("the grid must contain exactly one position per key")
    if q.shape[:2] != k.shape[:2] or q.size(-1) != k.size(-1) or k.shape[:3] != v.shape[:3]:
        raise ValueError("incompatible batch, head, token count or feature dimensions")
    if not (q.device == k.device == v.device and q.dtype == k.dtype == v.dtype):
        raise ValueError("q, k and v must have the same device and dtype")
    if q.dtype not in {torch.float16, torch.bfloat16, torch.float32, torch.float64}:
        raise TypeError("expected floating point tensors")
