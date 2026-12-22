"""Offline integration with the pinned LTX runtime, installed by the generate extra."""

from types import SimpleNamespace

import pytest
import torch

from video_attention.generate import save_video
from video_attention.ltx25 import P128

pytest.importorskip("ltx_pipelines")


@pytest.mark.parametrize("mode", ["disk", "cpu", "none"])
@torch.inference_mode()
def test_ltx_lazy_builder_and_native_attention(mode):
    from ltx_core.model.transformer.attention import Attention
    from ltx_pipelines.utils.blocks import DiffusionStage
    from ltx_pipelines.utils.types import OffloadMode

    class TinyP128(P128):
        layers, heads, width, passes = 1, 2, 8, 1

    pipeline = SimpleNamespace(
        stage=DiffusionStage.from_checkpoint(
            "unused", torch.float32, torch.device("cpu"), offload_mode=OffloadMode(mode)
        )
    )
    hooks = TinyP128(
        {
            "layer_00.codebook": torch.randn(2, 512, 8),
            "layer_00.compression_query_scale": torch.randn(2, 8),
            "layer_00.compression_query_bias": torch.randn(2, 8),
        }
    )
    hooks.install(pipeline)
    attention = Attention(16, heads=2, dim_head=8, apply_gated_attention=True)
    model = SimpleNamespace(transformer_blocks=[SimpleNamespace(attn1=attention)])
    operation = pipeline.stage._prepared_builder().module_ops[-1]
    assert operation.matcher(model)
    operation.mutator(model)
    output = attention(torch.randn(1, 9, 16))
    assert output.shape == (1, 9, 16) and torch.isfinite(output).all()
    hooks.verify()


def test_ltx_audio_video_mux(tmp_path):
    import av
    from ltx_core.types import Audio

    path = tmp_path / "codec.mp4"
    audio = Audio(torch.zeros(2, 18_000), 48_000)
    save_video(torch.zeros(9, 192, 256, 3), audio, 9, None, path)
    with av.open(str(path)) as movie:
        assert len(list(movie.decode(video=0))) == 9
        assert movie.streams.audio[0].duration > 0


def test_gemma_processor_dependencies():
    # Transformers imports torchvision lazily, even for a text-only prompt.
    from transformers import Gemma4UnifiedProcessor

    assert callable(Gemma4UnifiedProcessor)


def test_mps_tiling_uses_unified_memory_budget(monkeypatch):
    from ltx_core.model.video_vae import AUTO_TILING
    from ltx_pipelines.utils import helpers

    from video_attention.generate import decode_tiling

    args = SimpleNamespace(height=384, width=640, frames=121)
    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: 8 * 1024**3)
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 2 * 1024**3)
    monkeypatch.setattr(helpers, "tiling_config_for_vae", lambda path, **kwargs: kwargs)
    config = decode_tiling(torch.device("mps"), "vae", args)
    assert config["free_bytes"] == 6 * 1024**3
    assert config["num_frames"] == 121
    assert decode_tiling(torch.device("cuda"), "vae", args) is AUTO_TILING
