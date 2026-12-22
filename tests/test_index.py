from dataclasses import replace

import pytest
import torch
from torch.testing import assert_close

from video_attention import ContentIndex, SearchConfig


@pytest.mark.parametrize("n,p", [(5, 2), (36, 6), (43, 7), (127, 8), (1024, 17)])
@pytest.mark.parametrize("tied", [True, False])
def test_capacity_coverage_and_distinct_homes(n, p, tied):
    keys = torch.ones(n, 8) if tied else torch.randn(n, 8)
    cfg = SearchConfig(topk=2, prototypes=p, probes=p, leaf_capacity=3, preferences=1)
    index = ContentIndex(keys, cfg)
    assert index.leaves.size(1) <= 3
    tables = index.leaves.view(2, p, -1)
    homes = []
    for lists in tables:
        valid = lists >= 0
        ids = lists[valid]
        assert_close(ids.sort().values, torch.arange(n))
        assert valid.sum(1).max() <= (n + p - 1) // p
        homes.append(torch.empty(n, dtype=torch.long).scatter_(0, ids, valid.nonzero()[:, 0]))
    assert (homes[0] != homes[1]).all()
    assert (tables[0] >= 0).sum(1).min() >= n // p


def test_recursive_beam_and_shortfall():
    keys = torch.randn(1024, 12)
    cfg = SearchConfig(topk=7, prototypes=8, probes=3, leaf_capacity=8, beam=2)
    index = ContentIndex(keys, cfg)
    assert len(index.levels) == 2
    selected = index.select(torch.randn(12, 12))
    assert selected.shape == (12, 7)
    assert (selected.sort().values.diff(dim=-1) > 0).all()
    impossible = ContentIndex(keys, replace(cfg, topk=97))
    with pytest.raises(ValueError, match="distinct"):
        impossible.select(keys[:3])


def test_full_first_level_preserves_flat_candidates():
    keys = torch.randn(363, 16)
    q = torch.randn(20, 16)
    cfg = SearchConfig(topk=17, prototypes=8, probes=3, leaf_capacity=12)
    recursive = ContentIndex(keys, cfg)
    assert len(recursive.levels) == 1
    flat = ContentIndex(keys, replace(cfg, leaf_capacity=64))
    assert_close(recursive.select(q), flat.select(q))


def test_reranking_keeps_key_magnitude():
    keys = torch.tensor([[1.0, 0.0], [100.0, 25.0], [-1.0, 0.0], [2.0, 1.0]])
    q = torch.tensor([[1.0, 0.0]])
    cfg = SearchConfig(topk=2, prototypes=2, probes=2)
    assert_close(ContentIndex(keys, cfg).select(q), torch.tensor([[1, 3]]))


@pytest.mark.parametrize(
    "tokens,depth,width",
    [
        (32768, 0, 64),
        (32769, 1, 17),
        (43440, 1, 22),
        (86640, 1, 43),
        (131072, 1, 64),
        (131073, 2, 17),
    ],
)
def test_paper_index_boundaries(tokens, depth, width):
    # Same padded per-list occupancy as the paper, with fewer prototypes for CI.
    p = 8
    per_list = (tokens + 511) // 512
    cfg = SearchConfig(topk=8, prototypes=p, probes=3)
    keys = torch.randn(p * per_list, 8)
    index = ContentIndex(keys, cfg)
    assert len(index.levels) == depth
    assert index.leaves.size(1) == width
    assert SearchConfig().candidate_bound == 6144
