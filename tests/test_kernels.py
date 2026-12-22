"""Run with TRITON_INTERPRET=1 on Linux CPU, or normally on a CUDA host."""

import os

import pytest
import torch

from video_attention import (
    MotionAttention,
    MotionConfig,
    Refinement,
    SearchConfig,
    hierarchical_attention,
    kernels,
)
from video_attention.ltx25 import grouped_attention as reference

interpret = os.environ.get("TRITON_INTERPRET") == "1"
device = torch.device("cpu" if interpret else "cuda")


@pytest.fixture
def runtime(monkeypatch):
    pytest.importorskip("triton")
    if interpret:
        # Only bypass the hardware guard. Execute the original @triton.jit bodies.
        monkeypatch.setattr(kernels, "require_triton", lambda q: None)
    elif kernels.resolve_backend(device) != "triton":
        pytest.skip("requires SM80+ CUDA or the Triton interpreter")
    torch.manual_seed(43)
    return device


def test_explicit_backend():
    assert kernels.resolve_backend(torch.device("mps")) == "torch"
    assert kernels.resolve_backend(torch.device("cpu")) == "torch"
    with pytest.raises(RuntimeError, match="CUDA"):
        kernels.resolve_backend(torch.device("cpu"), "triton")
    with pytest.raises(ValueError):
        kernels.resolve_backend(torch.device("cpu"), "unknown")


@pytest.mark.parametrize("support", [2, 5000])
@torch.inference_mode()
def test_packed_attention(runtime, support):
    from video_attention.kernels.grouped import grouped_attention
    from video_attention.kernels.packing import histogram_pack_key_values

    # The first centroid tile is empty. The last query chunk is short.
    q, k, v = torch.randn(3, 2, 11, 64, device=runtime)
    k[..., 0] = 4
    centers = torch.randn(2, 133, 64, device=runtime)
    centers[:, :128, 0] = -1000
    gain, bias = torch.randn(2, 2, 64, device=runtime)
    args = (q, k, v, centers, gain, bias)
    expected = reference(*args, probes=6, support=support)
    actual = grouped_attention(*args, probes=6, support=support, chunk=7)
    torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.01)
    ids = torch.arange(11, device=runtime).remainder(3).expand(2, -1)
    counts = torch.tensor([[4, 4, 3], [4, 4, 3]], device=runtime)
    pk, pv, offsets = histogram_pack_key_values(k[None], v[None], ids, counts)
    assert offsets.tolist() == [0, 4, 8, 11] * 2
    assert torch.equal(pk[0], k[:, [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8]])
    assert torch.equal(pv[0], v[:, [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8]])


@torch.inference_mode()
def test_motion(runtime):
    cfg = MotionConfig(
        identity_dim=8,
        hidden_dim=8,
        rank=4,
        routed_keys=6,
        radius=1,
        object_slots=3,
        object_topk=2,
        memory_slots=2,
        cap=14,
    )
    model = MotionAttention(16, cfg).to(runtime).eval()
    x = torch.randn(3, 1, 2, 12, 16, device=runtime)
    expected = model(*x, (2, 2, 3), chunk_size=7)
    actual = model(*x, (2, 2, 3), chunk_size=7, triton=True)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("depth", [2, 4])
@torch.inference_mode()
def test_hierarchy(runtime, depth):
    q = torch.randn(1, 1, 5, 128, device=runtime)
    k, v = torch.randn(2, 1, 1, 16, 128, device=runtime)
    options = dict(
        search=SearchConfig(topk=5, prototypes=4, probes=4),
        refinement=Refinement(start_depth=2, max_depth=depth, splits=1),
        chunk_size=3,
    )
    expected = hierarchical_attention(q, k, v, (2, 2, 4), **options)
    actual = hierarchical_attention(q, k, v, (2, 2, 4), **options, triton=True)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


@pytest.mark.skipif(interpret or not torch.cuda.is_available(), reason="real BF16 GPU required")
def test_generation_preflight(runtime):
    from video_attention.kernels.grouped import check_backend

    check_backend(runtime, cub=os.environ.get("SVA_TEST_CUB") == "1")


def test_short_motion_group(runtime):
    from video_attention.kernels.motion import expand_groups

    groups = torch.tensor([[2, 0], [1, 2], [1, 0]], device=runtime)
    assert expand_groups(groups, 10, 4, 7).tolist() == [
        [8, 9, 0, 1, 2, 3, -1],
        [4, 5, 6, 7, 8, 9, -1],
        [4, 5, 6, 7, 0, 1, 2],
    ]


def test_auto_backend_selection(monkeypatch):
    monkeypatch.setattr(kernels.sys, "platform", "linux")
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(kernels, "find_spec", lambda name: object())
    gpu = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 0))
    assert kernels.resolve_backend(gpu) == "triton"
    assert kernels.resolve_backend(gpu, "torch") == "torch"
    assert kernels.resolve_backend(gpu, "triton-cub") == "triton-cub"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (7, 5))
    assert kernels.resolve_backend(gpu) == "torch"


@pytest.mark.skipif(os.environ.get("SVA_TEST_CUB") != "1", reason="requires CUDA toolkit")
def test_radix_sort(runtime):
    from video_attention.kernels.radix import segmented_assignment_sort

    for tokens in (1, 37, 1025):
        ids = torch.randint(0, 512, (8, tokens), device=runtime, dtype=torch.int32)
        keys, order = segmented_assignment_sort(ids, centroids=512)
        sorted_ids, expected_order = ids.sort(dim=1, stable=True)
        assert torch.equal(keys, sorted_ids) and torch.equal(order.long(), expected_order)
