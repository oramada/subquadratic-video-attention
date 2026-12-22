"""Run one video attention head with an LTX-2.5 codebook on CPU."""

from __future__ import annotations

import argparse

import torch
from torch import Tensor
from torch.nn.functional import normalize

from video_attention.checkpoints import load_head


def attend(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    centers: Tensor,
    probes: int,
    correction: tuple[Tensor, Tensor] | None = None,
    *,
    support: int = 5000,
) -> Tensor:
    """Small FP32 reference for [queries, width] and [keys, width] inputs.

    Scores use the current field's bucket means. The trained centers are only
    used to decide where keys go. The final selected bucket is kept whole.
    """
    if k.shape != v.shape or k.ndim != 2 or not len(k):
        raise ValueError("Expected matching nonempty key and value matrices")
    if not 0 < probes <= len(centers) or support < 1:
        raise ValueError("Invalid probe count or support target")
    group = (normalize(k, dim=-1) @ centers.T).argmax(dim=-1)
    counts = group.bincount(minlength=len(centers))

    def means(x: Tensor) -> Tensor:
        sums = torch.zeros_like(centers).index_add_(0, group, x)
        return sums / counts.clamp_min(1)[:, None]

    mean_k, mean_v = means(k), means(v)
    scale = k.size(1) ** -0.5
    scores = (q @ mean_k.T) * scale + counts.float().log()
    result = []
    for query, logits in zip(q, scores, strict=True):
        choices = logits.topk(probes).indices
        sizes = counts[choices]
        expand = (sizes.cumsum(0) - sizes < support) & (sizes > 0)
        chosen = torch.zeros_like(counts, dtype=torch.bool)
        chosen[choices[expand]] = True
        exact = chosen[group]
        tail = (counts > 0) & ~chosen
        # Each expanded bucket gives up its mean in the same softmax.
        terms = torch.cat(((k[exact] @ query) * scale, logits[tail]))
        values = torch.cat((v[exact], mean_v[tail]))
        result.append(terms.softmax(0) @ values)

    output = torch.stack(result)
    if correction is not None:
        gain, bias = correction
        output = output + (scores.softmax(-1) @ mean_v) * (q * gain + bias)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", help="p128, p60, or the local path to a video codebook")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--head", type=int, default=0)
    args = parser.parse_args()
    centers, probes, correction = load_head(args.weights, args.layer, args.head)
    generator = torch.Generator().manual_seed(7)
    q = torch.randn(4, 128, generator=generator)
    k, v = torch.randn(2, 2048, 128, generator=generator)
    output = attend(q, k, v, centers, probes, correction)
    if output.shape != q.shape or not torch.isfinite(output).all():
        raise RuntimeError("Invalid attention output")
    print(
        f"P{probes} layer {args.layer} head {args.head} | synthetic output {tuple(output.shape)}"
    )


if __name__ == "__main__":
    main()
