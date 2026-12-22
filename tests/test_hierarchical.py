import math

import pytest
import torch
from torch.testing import assert_close

from video_attention import Refinement, SearchConfig, VideoTree, hierarchical_attention


def dense(q, k, v):
    return (q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))).softmax(-1) @ v


def test_appendix_split():
    # Two equal-logit pairs and an individually selected fifth key.
    q = torch.ones(1, 1, 1, 1, dtype=torch.float64)
    k = q.new_tensor([-1, -1, 1, 1, 2]).view(1, 1, 5, 1)
    v = q.new_tensor([0, 0, 2, 2, 1]).view_as(k)
    args = (q, k, v, (1, 1, 5))
    ids = torch.tensor([[[[4]]]])
    coarse = hierarchical_attention(*args, selected=ids, refinement=Refinement(0, 0))
    fine = hierarchical_attention(*args, selected=ids, refinement=Refinement(0, 1))
    assert_close(coarse, q)
    assert_close(fine, dense(q, k, v))


@pytest.mark.parametrize("support", [[], [0], [1], [0, 1]])
def test_equal_logits_preserve_multiplicity(support):
    q = torch.ones(1, 1, 1, 1)
    k = torch.full((1, 1, 2, 1), 1000.0)
    v = torch.tensor([2.0, 4.0]).view_as(k)
    ids = torch.tensor(support, dtype=torch.long).view(1, 1, 1, -1)
    y = hierarchical_attention(q, k, v, (1, 1, 2), selected=ids, refinement=Refinement(0, 0))
    assert_close(y, 3 * q)


@pytest.mark.parametrize("size", [0, 3, 38, 44, 45])
def test_singletons_recover_dense_attention_and_gradients(size):
    q, k, v = [
        torch.randn(2, 2, n, d, dtype=torch.float64, requires_grad=True)
        for n, d in [(6, 4), (45, 4), (45, 7)]
    ]
    ids = torch.rand(2, 2, 6, 45).argsort()[..., :size]
    actual = hierarchical_attention(
        q, k, v, (3, 3, 5), selected=ids, refinement=Refinement(0, 12, 45), chunk_size=4
    )
    target = dense(q, k, v)
    assert_close(actual, target)
    grad = torch.randn_like(actual)
    g1 = torch.autograd.grad(actual, (q, k, v), grad)
    g2 = torch.autograd.grad(target, (q, k, v), grad)
    assert_close(g1, g2)


def slow_partition(q, k, v, ids, grid, policy):
    """Independent direct enumeration, rescanning residual tokens after every split."""
    coords = torch.stack(torch.unravel_index(torch.arange(len(k)), grid), dim=1)
    mask = torch.ones(len(k), dtype=torch.bool)
    mask[ids] = False
    cells = [(torch.zeros(3, dtype=torch.long), torch.tensor(grid))]
    finals = []
    scaled = q / math.sqrt(len(q))
    for depth in range(policy.max_depth + 1):
        candidates = []
        for lo, hi in cells:
            use = mask & ((coords >= lo) & (coords < hi)).all(1)
            count = int(use.sum())
            if count == 0:
                continue
            log_mass = math.log(count) + k[use].mean(0) @ scaled
            pair = (log_mass, v[use].mean(0))
            if count == 1 or depth == policy.max_depth:
                finals.append(pair)
                continue
            score = float(log_mass)
            if policy.use_variance:
                score += math.log(float(k[use].var(0, unbiased=False) @ scaled.square()) + 1e-8)
            candidates.append((score, pair, lo, hi))
        cells = []
        for rank, (_, pair, lo, hi) in enumerate(
            sorted(candidates, reverse=True, key=lambda x: x[0])
        ):
            if depth >= policy.start_depth and rank >= policy.splits:
                finals.append(pair)
                continue
            axis = max(
                (i for i in range(3) if hi[i] - lo[i] > 1),
                key=lambda i: int(hi[i] - lo[i]) / grid[i],
            )
            lower, upper = lo.clone(), hi.clone()
            lower[axis] = upper[axis] = (lo[axis] + hi[axis]) // 2
            cells.extend([(lo, upper), (lower, hi)])
    logits = torch.cat((k[ids] @ scaled, torch.stack([x[0] for x in finals])))
    values = torch.cat((v[ids], torch.stack([x[1] for x in finals])))
    return logits.softmax(0) @ values


@pytest.mark.parametrize("variance", [False, True])
def test_corrected_active_cells_match_direct_enumeration(variance):
    grid = (5, 4, 7)
    k, v = torch.randn(2, 140, 5, dtype=torch.float64)
    q = torch.randn(7, 5, dtype=torch.float64)
    ids = torch.rand(7, 140).argsort()[:, :21]
    policy = Refinement(2, 7, 3, variance)
    actual = hierarchical_attention(
        q[None, None],
        k[None, None],
        v[None, None],
        grid,
        selected=ids[None, None],
        refinement=policy,
        chunk_size=3,
    )
    expected = torch.stack(
        [slow_partition(x, k, v, s, grid, policy) for x, s in zip(q, ids, strict=True)]
    )
    assert_close(actual[0, 0], expected)


def test_chunking_and_tree_reuse_with_per_head_search():
    q = torch.randn(2, 2, 7, 8)
    k, v = torch.randn(2, 2, 2, 240, 8)
    grid = (5, 6, 8)
    cfg = SearchConfig(topk=12, prototypes=8, probes=3, leaf_capacity=8)
    policy = Refinement(2, 6, 3)
    tree = VideoTree(grid, 6)
    y = hierarchical_attention(q, k, v, tree, search=cfg, refinement=policy, chunk_size=4)
    for i in range(2):
        for j in range(2):
            z = hierarchical_attention(
                q[i : i + 1, j : j + 1],
                k[i : i + 1, j : j + 1],
                v[i : i + 1, j : j + 1],
                grid,
                search=cfg,
                refinement=policy,
                chunk_size=1,
            )
            assert_close(y[i, j], z[0, 0])


@pytest.mark.parametrize("ids", [[2, 2], [-1, 3], [1, 6]])
def test_invalid_support(ids):
    k = torch.randn(1, 1, 6, 2)
    with pytest.raises(ValueError, match="selected"):
        hierarchical_attention(
            k[:, :, :1], k, k, (1, 2, 3), selected=torch.tensor(ids).view(1, 1, 1, -1)
        )


def test_paper_geometry_and_widths():
    tree = VideoTree((361, 12, 20), 16)
    assert tree.sizes[16] == 58288
    assert tree.leaves.bincount().min() == 1
    assert [Refinement(splits=b).summary_bound for b in (128, 256, 512)] == [1280, 2304, 4096]
    assert (
        1536 + Refinement(12, 12).summary_bound
        == 1536 + Refinement(splits=512).summary_bound
        == 5632
    )
