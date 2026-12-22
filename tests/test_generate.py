from types import SimpleNamespace

import pytest
import torch

from examples.ltx25_codebook import attend
from video_attention import generate
from video_attention.ltx25 import P128, grouped_attention


@pytest.mark.parametrize(("probes", "support"), [(3, 5000), (5, 4), (5, 1)])
def test_grouped_attention_matches_single_head(probes, support):
    rng = torch.Generator().manual_seed(17)
    q = torch.randn(3, 7, 8, generator=rng)
    k, v = torch.randn(2, 3, 23, 8, generator=rng)
    centers = torch.randn(3, 5, 8, generator=rng)
    centers[:, -1] = centers[:, 0]  # Always leave a bucket empty.
    gain, bias = torch.randn(2, 3, 8, generator=rng)
    result = grouped_attention(
        q, k, v, centers, gain, bias, probes=probes, support=support, chunk=3
    )
    for i in range(len(q)):
        expected = attend(
            q[i], k[i], v[i], centers[i], probes, (gain[i], bias[i]), support=support
        )
        torch.testing.assert_close(result[i], expected)


def test_replaces_only_video_self_and_requires_every_pass():
    class SmallP128(P128):
        layers, heads, width, passes = 2, 2, 4, 2

    rng = torch.Generator().manual_seed(123)
    q, k, v = torch.randn(3, 1, 7, 8, generator=rng).bfloat16()
    weights = {}
    blocks = []
    for i in range(2):
        weights[f"layer_{i:02d}.codebook"] = torch.randn(2, 512, 4, generator=rng)
        weights[f"layer_{i:02d}.compression_query_scale"] = torch.full((2, 4), float(i))
        weights[f"layer_{i:02d}.compression_query_bias"] = torch.zeros(2, 4)
        blocks.append(SimpleNamespace(attn1=SimpleNamespace(heads=2), audio_attn1="original"))
    hooks = SmallP128(weights)
    model = SimpleNamespace(transformer_blocks=blocks)
    assert hooks.apply(model) is model
    with pytest.raises(RuntimeError, match="P128 calls"):
        hooks.verify()
    outputs = []
    for block in blocks:
        assert block.audio_attn1 == "original"
        with pytest.raises(ValueError, match="unmasked"):
            block.attn1.masked_attention_function(q, k, v, 2, torch.ones(7, 7))
        for _ in range(2):
            out = block.attn1.attention_function(q, k, v, 2)
            assert out.shape == q.shape and out.dtype == q.dtype and torch.isfinite(out).all()
        outputs.append(out)
    hooks.verify()
    assert not torch.equal(*outputs)


def test_default_render_and_bounds():
    args = generate.parse_args(["--prompt", "Jellyfish"])
    assert (args.frames, args.width, args.height, args.offload) == (121, 640, 384, "disk")
    assert generate.parse_args(["--prompt", "Ocean", "--frames", "481"]).frames == 481


@pytest.mark.parametrize(
    "options",
    [
        [],
        ["--prompt", " "],
        ["--prompt", "sea", "--frames", "24"],
        ["--prompt", "sea", "--frames", "489"],
        ["--prompt", "sea", "--width", "641"],
        ["--prompt", "sea", "--width", "4096", "--height", "4096"],
        ["--prompt", "sea", "--output", "out.mov"],
    ],
)
def test_reject_invalid_request_before_download(options):
    with pytest.raises(SystemExit, match="2"):
        generate.main(options)


def test_preserve_existing_video(tmp_path):
    movie = tmp_path / "keep.mp4"
    movie.write_bytes(b"original")
    with pytest.raises(SystemExit, match="2"):
        generate.main(["--prompt", "sea", "--output", str(movie)])
    assert movie.read_bytes() == b"original"


def test_download_only_uses_pinned_files_without_gpu(monkeypatch, tmp_path):
    import huggingface_hub

    seen = []

    def fetch(repo, filename, revision):
        assert repo == generate.BASE_MODEL and revision == generate.BASE_REVISION
        seen.append(filename)
        return str(tmp_path / filename)

    (tmp_path / "first").write_bytes(b"1")
    (tmp_path / "second").write_bytes(b"22")
    monkeypatch.setattr(generate, "COMPONENTS", {"a": ("first", 1), "b": ("second", 2)})
    monkeypatch.setattr(generate, "device", lambda: pytest.fail("GPU check"))
    monkeypatch.setattr(generate, "load_checkpoint", lambda name: (seen.append(name), {}))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    generate.main(["--download-only"])
    assert seen == ["p128", "first", "second"]
    (tmp_path / "first").write_bytes(b"")
    with pytest.raises(SystemExit, match="Incomplete cached file"):
        generate.main(["--download-only"])


def test_gated_base_model_access(monkeypatch):
    import httpx
    import huggingface_hub
    from huggingface_hub.errors import GatedRepoError

    def denied(*args, **kwargs):
        raise GatedRepoError(
            "Access required",
            response=httpx.Response(403, request=httpx.Request("GET", "https://example.org")),
        )

    monkeypatch.setattr(generate, "load_checkpoint", lambda name: ({}, {}))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", denied)
    with pytest.raises(SystemExit, match="Lightricks/LTX-2.5.*hf auth login"):
        generate.main(["--download-only"])
