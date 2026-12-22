"""Swap video self-attention in a small Diffusers LTX-2 model, entirely offline."""

from contextlib import contextmanager
from functools import partial

import torch
import torch.nn.functional as F
from diffusers import LTX2VideoTransformer3DModel
from diffusers.models.transformers.transformer_ltx2 import (
    apply_interleaved_rotary_emb,
    apply_split_rotary_emb,
)

from video_attention import (
    MotionAttention,
    MotionConfig,
    Refinement,
    SearchConfig,
    hierarchical_attention,
)


class VideoProcessor:
    """Replace the attention reduction while preserving the host layer's projections."""

    def __init__(self, reduce):
        self.reduce = reduce

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        query_rotary_emb=None,
        key_rotary_emb=None,
    ):
        if encoder_hidden_states is not None or attention_mask is not None:
            raise ValueError("This example supports unmasked video self-attention only")
        q = attn.norm_q(attn.to_q(hidden_states))
        k = attn.norm_k(attn.to_k(hidden_states))
        v = attn.to_v(hidden_states)
        if query_rotary_emb is not None:
            rotate = {
                "interleaved": apply_interleaved_rotary_emb,
                "split": apply_split_rotary_emb,
            }
            rope = rotate[attn.rope_type]
            q = rope(q, query_rotary_emb)
            k = rope(k, query_rotary_emb if key_rotary_emb is None else key_rotary_emb)

        def heads(x):
            return x.unflatten(-1, (attn.heads, -1)).transpose(1, 2)

        result = self.reduce(heads(q), heads(k), heads(v)).transpose(1, 2)
        if attn.to_gate_logits is not None:
            gates = 2 * attn.to_gate_logits(hidden_states).sigmoid()
            result = result * gates.unsqueeze(-1)
        return attn.to_out[1](attn.to_out[0](result.flatten(2).to(q.dtype)))


@contextmanager
def replace_video_attention(model, reduce):
    """Temporarily change only attn1. Restore the original processors on exit."""
    if model.config.perturbed_attn:
        raise ValueError("Perturbed attention requires a separate processor")
    original = [
        (block.attn1, block.attn1.get_processor()) for block in model.transformer_blocks
    ]
    try:
        for layer, _ in original:
            layer.set_processor(VideoProcessor(reduce))
        yield
    finally:
        for layer, processor in original:
            layer.set_processor(processor)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    grid = (4, 8, 8)
    model = LTX2VideoTransformer3DModel(
        num_layers=1,
        in_channels=8,
        out_channels=8,
        num_attention_heads=2,
        attention_head_dim=16,
        cross_attention_dim=32,
        caption_channels=32,
        gated_attn=True,
        audio_in_channels=8,
        audio_out_channels=8,
        audio_num_attention_heads=2,
        audio_attention_head_dim=16,
        audio_cross_attention_dim=32,
    ).eval()
    inputs = dict(
        hidden_states=torch.randn(1, 256, 8),
        audio_hidden_states=torch.randn(1, 12, 8),
        encoder_hidden_states=torch.randn(1, 6, 32),
        audio_encoder_hidden_states=torch.randn(1, 6, 32),
        timestep=torch.tensor([1]),
        num_frames=grid[0],
        height=grid[1],
        width=grid[2],
        audio_num_frames=12,
        return_dict=False,
    )
    baseline = model(**inputs)
    # Check layout, normalization, positional encoding, head gates and output projection.
    with replace_video_attention(model, F.scaled_dot_product_attention):
        torch.testing.assert_close(model(**inputs), baseline, rtol=1e-4, atol=1e-5)

    motion = MotionAttention(
        16, MotionConfig(identity_dim=32, hidden_dim=16, rank=8, routed_keys=32, cap=48)
    ).eval()
    hierarchical = partial(
        hierarchical_attention,
        grid=grid,
        search=SearchConfig(topk=16, prototypes=8, probes=2, leaf_capacity=8),
        refinement=Refinement(2, 7, 8),
    )
    for label, op in [("Motion", partial(motion, grid=grid)), ("Hierarchical", hierarchical)]:
        with replace_video_attention(model, op):
            video, audio = model(**inputs)
        if video.shape != baseline[0].shape or audio.shape != baseline[1].shape:
            raise AssertionError("unexpected model output shape")
        if not torch.isfinite(video).all() or not torch.isfinite(audio).all():
            raise ArithmeticError("non-finite output")
        print(f"{label}  video {tuple(video.shape)}  audio {tuple(audio.shape)}")
    torch.testing.assert_close(model(**inputs), baseline)
    print("Native dense parity and processor restoration passed.")


if __name__ == "__main__":
    main()
