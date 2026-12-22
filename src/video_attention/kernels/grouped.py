"""P128 video attention. The largest routing matrix is query tile by codebook size."""

import torch
from torch import Tensor
from torch.nn.functional import normalize

from .correction import counted_centroid_flash
from .exact import grouped_centroid_flash
from .merge import grouped_partial_merge, inverse_edge_slots
from .packing import histogram_grouped_edges, histogram_pack_key_values


def _pool(k, v, centers):
    ids = torch.cat(
        [
            (normalize(tile.float(), dim=-1) @ centers.transpose(1, 2)).argmax(-1)
            for tile in k.split(4096, dim=1)
        ],
        dim=1,
    )
    counts = ids.new_zeros(centers.shape[:2]).scatter_add_(1, ids, torch.ones_like(ids))
    divisor = counts.clamp_min(1).unsqueeze(-1)

    def mean(x):
        sums = torch.zeros_like(centers).scatter_add_(
            1, ids.unsqueeze(-1).expand_as(x), x.float()
        )
        return sums / divisor

    return ids, counts, mean(k), mean(v)


def _route(q, mean_k, mean_v, counts, probes, support):
    logits = (q.float() @ mean_k.transpose(1, 2)) * q.size(-1) ** -0.5
    logits += counts.float().log().unsqueeze(1)
    selected = logits.topk(probes).indices
    sizes = counts[:, None].expand_as(logits).gather(-1, selected)
    expand = (sizes.cumsum(-1) - sizes < support) & (sizes > 0)
    # An occupied bucket past the support target still contributes its mean.
    chosen = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, selected, expand)
    logits.masked_fill_(chosen, -torch.inf)
    partition = logits.logsumexp(-1)
    # All occupied buckets can be selected on short clips.
    weights = (logits - partition.nan_to_num(neginf=0.0).unsqueeze(-1)).exp()
    tail = (weights @ mean_v).to(q.dtype)
    return selected, expand, tail.unsqueeze(0), partition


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
    chunk: int = 512,
    cub: bool = False,
) -> Tensor:
    """Compute [heads, tokens, channels] self-attention in bounded query chunks."""
    if q.ndim != 3 or q.shape != k.shape or k.shape != v.shape or q.numel() == 0:
        raise ValueError("Expected matching nonempty [H,N,D] inputs")
    heads, _, width = q.shape
    if width not in (64, 128) or q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("Use matching Q/K/V dtypes and head width 64 or 128")
    if (
        centers.ndim != 3
        or centers.shape[::2] != (heads, width)
        or not 0 < probes <= centers.size(1)
    ):
        raise ValueError("Invalid codebook or probe count")
    if gain.shape != (heads, width) or bias.shape != gain.shape or min(chunk, support) < 1:
        raise ValueError("Invalid P128 corrections or support")
    if any(x.device != q.device for x in (k, v, centers, gain, bias)):
        raise ValueError("All tensors must share a device")
    if q.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("Use BF16, FP16 or FP32 activations")
    if q.size(0) * min(chunk, q.size(1)) * probes >= 2**31:
        raise ValueError("Reduce the query chunk to keep edge IDs within int32")
    ids, counts, mean_k, mean_v = _pool(k, v, centers.float())
    pk, pv, offsets = histogram_pack_key_values(k[None], v[None], ids, counts, cub=cub)
    correction = counted_centroid_flash(
        q[None], mean_k, mean_v, counts, query_tile=32, centroid_tile=128
    )[0]
    outputs = []
    for tile in q.split(chunk, dim=1):
        selected, valid, tail, lse = _route(tile, mean_k, mean_v, counts, probes, support)
        edges, slots, programs, _ = histogram_grouped_edges(
            selected, valid, centroids=centers.size(1), query_tile=64
        )
        inverse = inverse_edge_slots(slots, selected.numel())
        partial, exact_lse = grouped_centroid_flash(
            tile[None].contiguous(),
            pk,
            pv,
            edges,
            offsets,
            programs,
            centroids=centers.size(1),
            query_tile=64,
        )
        outputs.append(
            grouped_partial_merge(
                tail.contiguous(), lse.contiguous(), partial, exact_lse, inverse, probes=probes
            )[0]
        )
    return torch.cat(outputs, dim=1) + correction * (
        q * gain.to(q.dtype)[:, None] + bias.to(q.dtype)[:, None]
    )


@torch.inference_mode()
def check_backend(device: torch.device, *, cub: bool = False) -> None:
    """Validate the real BF16 kernels on this GPU before downloading the backbone."""
    from ..ltx25 import grouped_attention as reference

    rng = torch.Generator(device=device).manual_seed(441)

    def sample(*shape):
        return torch.randn(*shape, device=device, generator=rng, dtype=torch.bfloat16)

    q, k, v = sample(3, 1, 193, 128)
    centers = sample(1, 512, 128).float()
    gain, bias = sample(2, 1, 128).float() * 0.05
    expected = reference(q.float(), k.float(), v.float(), centers, gain, bias)
    actual = grouped_attention(q, k, v, centers, gain, bias, cub=cub)
    if (
        not torch.isfinite(actual).all()
        or (actual.float() - expected).square().mean().sqrt() > 0.01
    ):
        raise RuntimeError(
            "P128 GPU parity check failed. Use --backend torch for the reference implementation."
        )
    print("P128 BF16 kernel check passed.", flush=True)
