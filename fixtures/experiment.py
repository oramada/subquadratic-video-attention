"""Verify portable tensors, or regenerate them by directly enumerating residual cells."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from video_attention import Refinement, hierarchical_attention

from .reference import slow_partition

SAMPLE = Path(__file__).with_name("attention.npz")
POLICIES = {"uniform": Refinement(7, 7), "adaptive": Refinement(3, 9, 24)}


def generate(path: Path):
    """A deterministic, small field with a moving high-contrast region."""
    rng = np.random.default_rng(2026)
    grid = (16, 8, 8)
    time, y, x = np.indices(grid).reshape(3, -1)
    moving = (np.abs(x - time * 7 / 15) <= 1) & (np.abs(y - 3) <= 1)
    features = np.stack((np.cos(time / 4), np.sin(x / 3), np.cos(y / 3), moving * 2), axis=1)
    k, v = (
        torch.from_numpy(
            features @ rng.normal(size=(4, 16)) * 0.5 + rng.normal(size=(len(x), 16)) * 0.5
        )
        for _ in range(2)
    )
    q = torch.from_numpy(rng.normal(size=(12, 16)))
    logits = q @ k.T / math.sqrt(q.size(-1))
    ids = logits.topk(32).indices
    data = dict(q=q, k=k, v=v, selected=ids, dense=logits.softmax(1) @ v)
    for name, policy in POLICIES.items():
        data[name] = torch.stack(
            [
                slow_partition(row, k, v, chosen, grid, policy)
                for row, chosen in zip(q, ids, strict=True)
            ]
        )
    np.savez_compressed(
        path, grid=np.asarray(grid), **{name: x.numpy() for name, x in data.items()}
    )


def verify(path: Path):
    with np.load(path, allow_pickle=False) as archive:
        grid = tuple(archive["grid"].tolist())
        tensors = {name: torch.from_numpy(archive[name]) for name in archive.files}
    q, k, v, ids = [tensors[name] for name in ("q", "k", "v", "selected")]
    dense = F.scaled_dot_product_attention(q[None, None], k[None, None], v[None, None])[0, 0]
    torch.testing.assert_close(dense, tensors["dense"], rtol=1e-10, atol=1e-10)
    if len({p.summary_bound for p in POLICIES.values()}) != 1:
        raise ValueError("The two policies must use the same terminal width bound")
    for name, policy in POLICIES.items():
        output = hierarchical_attention(
            q[None, None],
            k[None, None],
            v[None, None],
            grid,
            selected=ids[None, None],
            refinement=policy,
        )[0, 0]
        torch.testing.assert_close(output, tensors[name], rtol=1e-10, atol=1e-10)
        cosine = F.cosine_similarity(output, dense).mean()
        nmse = (output - dense).square().sum() / dense.square().sum()
        print(
            f"{name:8}  terms ≤ {policy.summary_bound + ids.size(1)}  cosine {cosine:.6f}  NMSE {nmse:.6f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--generate", type=Path, help="write a fresh .npz to this path, then verify it"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.generate:
        if args.generate.suffix != ".npz":
            parser.error("expected an .npz path")
        generate(args.generate)
    verify(args.generate or SAMPLE)
