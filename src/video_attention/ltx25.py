"""P128 video self-attention for the two-stage LTX-2.5 distilled model."""

from __future__ import annotations

from functools import partial

import torch
from torch import Tensor
from torch.nn.functional import normalize

from .kernels import resolve_backend


def grouped_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    centers: Tensor,
    gain: Tensor,
    bias: Tensor,
    *,
    probes: int = 128,
    support: int = 5000,
    chunk: int = 128,
) -> Tensor:
    """Batched FP32 version of examples/ltx25_codebook.py, with heads first.

    Tile the queries to bound scratch space. This portable implementation scores
    all keys in a tile before masking, so the arithmetic is still quadratic.
    """
    groups = (normalize(k, dim=-1) @ centers.transpose(1, 2)).argmax(-1)
    counts = centers.new_zeros(centers.shape[:2])
    counts.scatter_add_(1, groups, torch.ones_like(groups, dtype=counts.dtype))
    denominator = counts.clamp_min(1).unsqueeze(-1)

    def means(x: Tensor) -> Tensor:
        indices = groups.unsqueeze(-1).expand_as(x)
        return torch.zeros_like(centers).scatter_add_(1, indices, x) / denominator

    mean_k, mean_v = means(k), means(v)
    values = torch.cat((v, mean_v), dim=1)
    scale = k.size(-1) ** -0.5
    log_counts = counts.log().unsqueeze(1)
    result = []
    for query in q.split(chunk, dim=1):
        scores = (query @ mean_k.transpose(1, 2)) * scale + log_counts
        choices = scores.topk(probes).indices
        sizes = counts.unsqueeze(1).expand_as(scores).gather(-1, choices)
        # Keep the entire last bucket crossing the support target.
        expand = (sizes.cumsum(-1) - sizes < support) & (sizes > 0)
        selected = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, choices, expand)
        exact = selected.gather(-1, groups.unsqueeze(1).expand(-1, query.size(1), -1))
        logits = (query @ k.transpose(1, 2)) * scale
        logits.masked_fill_(~exact, -torch.inf)
        # Each bucket contributes its keys or its counted mean, exactly once.
        joint = torch.cat((logits, scores.masked_fill(selected, -torch.inf)), dim=-1)
        correction = (scores.softmax(-1) @ mean_v) * (query * gain[:, None] + bias[:, None])
        result.append(joint.softmax(-1) @ values + correction)
    return torch.cat(result, dim=1)


class P128:
    """Install layer-specific callbacks on each lazy transformer build."""

    layers = 48
    heads = 32
    width = 128
    passes = 11

    def __init__(self, weights: dict[str, Tensor], backend: str = "auto"):
        self.backend = backend
        self.weights = weights
        self.calls = [0] * self.layers

    def apply(self, model):
        blocks = model.transformer_blocks
        if len(blocks) != self.layers:
            raise ValueError(f"Expected {self.layers} LTX-2.5 transformer blocks")
        for layer, block in enumerate(blocks):
            attention = block.attn1
            if attention.heads != self.heads:
                raise ValueError(f"Unexpected video head count in layer {layer}")
            callback = partial(self.attend, layer)
            attention.attention_function = callback
            attention.masked_attention_function = callback
        return model

    def install(self, pipeline) -> None:
        from ltx_core.loader.module_ops import ModuleOps

        builder = pipeline.stage._transformer_builder
        op = ModuleOps("p128_video_self", lambda model: True, self.apply)
        pipeline.stage = pipeline.stage.with_builder(
            builder.with_module_ops((*builder.module_ops, op))
        )

    def attend(self, layer, q, k, v, heads, mask=None):
        if mask is not None or q.shape != k.shape or q.shape != v.shape:
            raise ValueError("P128 requires unmasked video self-attention")
        if heads != self.heads or q.shape != (1, q.size(1), heads * self.width):
            raise ValueError(f"Unexpected LTX-2.5 video attention shape {q.shape}")

        backend = resolve_backend(q.device, self.backend)
        operator = grouped_attention
        if backend != "torch":
            from .kernels.grouped import grouped_attention as triton_grouped

            operator = partial(triton_grouped, cub=backend == "triton-cub")

        def split(x):
            field = x[0].reshape(-1, heads, self.width).transpose(0, 1)
            return field.float() if backend == "torch" else field.contiguous()

        def weight(name):
            return self.weights[f"layer_{layer:02d}.{name}"].to(
                device=q.device, dtype=torch.float32
            )

        output = operator(
            split(q),
            split(k),
            split(v),
            weight("codebook"),
            weight("compression_query_scale"),
            weight("compression_query_bias"),
        )
        self.calls[layer] += 1
        return output.transpose(0, 1).reshape_as(q).to(q.dtype)

    def verify(self) -> None:
        if self.calls != [self.passes] * self.layers:
            raise RuntimeError(
                f"Expected {self.passes} P128 calls per layer, observed {self.calls}. "
                "Aborting before saving video."
            )
