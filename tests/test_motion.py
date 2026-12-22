from dataclasses import replace

import pytest
import torch
from torch.testing import assert_close

from video_attention import MotionAttention, MotionConfig
from video_attention.motion import _local_ids, _pool

GRID = (5, 3, 4)
CONFIG = MotionConfig(identity_dim=16, hidden_dim=8, rank=4, routed_keys=13, cap=17)


def test_motion_state_and_filter_limits():
    model = MotionAttention(8, CONFIG)
    keys = torch.randn(3, 60, 8)
    state = model.prepare(keys, GRID)
    assert state.assignment.shape == (60, 2)
    assert_close(state.assignment.sum(1), torch.ones(60))
    assert state.position.shape == (5, 2, 2)
    assert state.velocity.abs().max() <= CONFIG.max_speed
    assert state.group_width == 8
    assert_close(state.velocity[0], state.velocity[1])
    # The initial acceleration head is zero and the observation gate is 1/2.
    delta = state.position[1] - state.position[0]
    assert_close(state.velocity[0], delta.clamp(-CONFIG.max_speed, CONFIG.max_speed))
    assert_close(state.position[2], state.position[1] + state.velocity[2])
    assert_close(state.velocity.diff(dim=0), torch.zeros_like(state.velocity[1:]))
    assert_close(model.prepare(keys.flip(0), GRID).position, state.position)


def test_short_last_group_has_no_duplicate_keys():
    model = MotionAttention(8, CONFIG)
    state = model.prepare(torch.randn(3, 60, 8), GRID)
    # The highest-ranked group contains only four positions, 56 through 59.
    state.query = state.groups[-1:].repeat(60, 1)
    ids = state.select(slice(0, 3), max_groups=3, topk=13)
    assert_close(ids[:, :4], torch.arange(56, 60).expand(3, -1))
    assert (ids >= 0).all()
    assert (ids.sort().values.diff(dim=-1) > 0).all()
    single = state.select(slice(0, 3), max_groups=1, topk=13)
    assert (single[:, 4:] == -1).all()


def test_no_grid_wrap_and_fixed_pool_boundaries():
    ids = _local_ids(GRID, 1, torch.device("cpu"))
    assert set(ids[0].tolist()) == {-1, 0, 1, 4, 12}
    assert set(ids[3].tolist()) == {-1, 2, 3, 7, 15}
    field = torch.arange(10.0).reshape(1, 10, 1)
    assert_close(_pool(field, 3).flatten(), torch.tensor([1.5, 5.0, 8.0]))


def test_shared_routes_chunking_and_batch_separation():
    model = MotionAttention(8, CONFIG)
    q, k = torch.randn(2, 2, 3, 60, 8)
    v = torch.randn(2, 3, 60, 5)
    full = model(q, k, v, GRID, chunk_size=60)
    chunked = model(q, k, v, GRID, chunk_size=7)
    assert_close(full, chunked)
    assert_close(model(q[:1], k[:1], v[:1], GRID), full[:1])
    assert_close(model(q, k, torch.ones_like(v), GRID), torch.ones_like(v))
    # Quantization may change the winning group. Compare at identical input values.
    half = model(q.half(), k.half(), v.half(), GRID)
    fp32 = model(q.half().float(), k.half().float(), v.half().float(), GRID)
    assert_close(half, fp32.half())


def test_each_family_can_control_the_result():
    # Make the first local neighbor the only possible local term.
    cfg = replace(CONFIG, radius=0, cap=1, object_slots=2, memory_slots=1)
    model = MotionAttention(8, cfg)
    q, k = torch.randn(2, 1, 1, 60, 8)
    v = torch.randn(1, 1, 60, 3)
    with torch.no_grad():
        model.family_bias[0] = 100
        assert_close(model(q, k, v, GRID), v)
        model.family_bias[2] = 200
        assert_close(model(q, k, v, GRID), v.mean(2, keepdim=True).expand_as(v))


def test_track_and_routing_supervision_are_isolated():
    model = MotionAttention(8, CONFIG)
    state = model.prepare(torch.randn(3, 60, 8), GRID)
    state.position.square().mean().backward()
    assert model.motion.motion_head[-1].bias.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.identity.parameters())
    model.zero_grad(set_to_none=True)
    state.scores(slice(0, 4)).sum().backward()
    assert model.router.query.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.motion.parameters())
    assert all(p.grad is None for p in model.identity.parameters())


def test_one_time_has_no_velocity():
    x = torch.randn(1, 1, 12, 8)
    with pytest.raises(ValueError, match="two latent times"):
        MotionAttention(8, CONFIG)(x, x, x, (1, 3, 4))
