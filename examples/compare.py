"""Compare approximations on identical synthetic inputs and fixed selected keys."""

import argparse
import math

import torch
import torch.nn.functional as F

from video_attention import (
    ContentIndex,
    Refinement,
    SearchConfig,
    VideoTree,
    hierarchical_attention,
)


@torch.inference_mode()
def compare(profile: str) -> None:
    torch.manual_seed(2026)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    if profile == "small":
        grid, width = (16, 8, 8), 32
        search = SearchConfig(topk=32, prototypes=16, probes=3, leaf_capacity=16)
        uniform = Refinement(7, 7)
        adaptive = Refinement(3, 9, 24)
    else:
        grid, width = ((181 if profile == "minute" else 361), 12, 20), 128
        search = SearchConfig()
        uniform = Refinement(11, 11)
        adaptive = Refinement()

    n = math.prod(grid)
    k, v = torch.randn(2, n, width)
    q = torch.randn(12, width)
    print(f"Synthetic field · 1 head · {len(q)} queries · {n:,} keys · width {width}")
    index = ContentIndex(k, search)
    ids = index.select(q)
    print(f"{len(index.levels)} subdivision level(s) · {index.leaves.size(1)} slots per leaf")
    # Only the dense reference needs the matrix of sampled queries against all keys.
    logits = q @ k.T / math.sqrt(width)
    dense = logits.softmax(1) @ v
    chosen = torch.einsum("qk,qkd->qd", logits.gather(1, ids).softmax(1), v[ids])
    tree = VideoTree(grid, adaptive.max_depth)
    print(f"{'method':<20} {'max terms':>10} {'cosine':>10} {'NMSE':>10}")

    def report(name: str, y: torch.Tensor, terms: int) -> None:
        nmse = (y - dense).square().sum() / dense.square().sum()
        cosine = F.cosine_similarity(y, dense).mean()
        print(f"{name:<20} {terms:>10,} {cosine:>10.5f} {nmse:>10.5f}")

    report("selected only", chosen, search.topk)
    for name, policy in [("uniform", uniform), ("adaptive", adaptive)]:
        y = hierarchical_attention(
            q[None, None],
            k[None, None],
            v[None, None],
            tree,
            refinement=policy,
            selected=ids[None, None],
        )
        report(name, y[0, 0], search.topk + policy.summary_bound)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", choices=["small", "minute", "two-minutes"], default="small"
    )
    compare(parser.parse_args().profile)
