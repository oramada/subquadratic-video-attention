import torch
import triton
import triton.language as tl


@triton.jit
def _motion_kernel(
    token_idx_ptr,
    q_ptr,
    k_ptr,
    token_values_ptr,
    local_idx_ptr,
    local_valid_ptr,
    object_scores_ptr,
    object_idx_ptr,
    object_values_ptr,
    memory_scores_ptr,
    memory_idx_ptr,
    memory_values_ptr,
    scale_ptr,
    bias_ptr,
    out_ptr,
    score_scale,
    rows: tl.constexpr,
    query_tokens: tl.constexpr,
    key_tokens: tl.constexpr,
    drop_k: tl.constexpr,
    token_k: tl.constexpr,
    local_k: tl.constexpr,
    object_k: tl.constexpr,
    object_slots: tl.constexpr,
    memory_k: tl.constexpr,
    memory_slots: tl.constexpr,
    d_count: tl.constexpr,
    BLOCK_TOKEN: tl.constexpr,
    BLOCK_LOCAL: tl.constexpr,
    BLOCK_OBJECT: tl.constexpr,
    BLOCK_MEMORY: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_SCORE_D: tl.constexpr,
):
    row = tl.program_id(0)
    d_block = tl.program_id(1)
    bh = row // query_tokens
    query = row - bh * query_tokens
    offs_token = tl.arange(0, BLOCK_TOKEN)
    offs_local = tl.arange(0, BLOCK_LOCAL)
    offs_object = tl.arange(0, BLOCK_OBJECT)
    offs_memory = tl.arange(0, BLOCK_MEMORY)
    offs_d = d_block * BLOCK_D + tl.arange(0, BLOCK_D)
    offs_score_d = tl.arange(0, BLOCK_SCORE_D)

    local_scale = tl.load(scale_ptr + 0)
    object_scale = tl.load(scale_ptr + 1)
    memory_scale = tl.load(scale_ptr + 2)
    token_scale = tl.load(scale_ptr + 3)
    local_bias = tl.load(bias_ptr + 0)
    object_bias = tl.load(bias_ptr + 1)
    memory_bias = tl.load(bias_ptr + 2)
    token_bias = tl.load(bias_ptr + 3)

    q_values = tl.load(
        q_ptr + row * d_count + offs_score_d,
        mask=offs_score_d < d_count,
        other=0.0,
    ).to(tl.float32)

    token_idx = tl.load(
        token_idx_ptr + query * token_k + offs_token, mask=offs_token < token_k, other=0
    )
    # Accumulate wide routed panels in channel tiles to bound register pressure.
    token_scores = tl.zeros((BLOCK_TOKEN,), tl.float32)
    for base in tl.range(0, d_count, 16, loop_unroll_factor=1):
        dims = base + tl.arange(0, 16)
        features = tl.load(q_ptr + row * d_count + dims, mask=dims < d_count, other=0.0)
        offsets = (bh * key_tokens + tl.maximum(token_idx, 0))[:, None] * d_count + dims[
            None, :
        ]
        keys = tl.load(
            k_ptr + offsets,
            mask=(offs_token[:, None] < token_k) & (dims[None, :] < d_count),
            other=0.0,
        )
        token_scores += tl.sum(keys.to(tl.float32) * features[None, :].to(tl.float32), axis=1)
    token_scores *= score_scale
    token_scores = tl.where(offs_token < token_k, token_scores, -float("inf"))

    object_scores = tl.load(
        object_scores_ptr + row * object_k + offs_object,
        mask=offs_object < object_k,
        other=-float("inf"),
    ).to(tl.float32)
    memory_scores = tl.load(
        memory_scores_ptr + row * memory_k + offs_memory,
        mask=offs_memory < memory_k,
        other=-float("inf"),
    ).to(tl.float32)

    local_token_idx = tl.load(
        local_idx_ptr + query * local_k + offs_local, mask=offs_local < local_k, other=0
    )
    local_valid = (
        tl.load(
            local_valid_ptr + query * local_k + offs_local, mask=offs_local < local_k, other=0
        )
        != 0
    )
    local_k_offsets = (
        bh * key_tokens * d_count
        + tl.maximum(local_token_idx, 0)[:, None] * d_count
        + offs_score_d[None, :]
    )
    local_k_values = tl.load(
        k_ptr + local_k_offsets,
        mask=(offs_local[:, None] < local_k) & (offs_score_d[None, :] < d_count),
        other=0.0,
    ).to(tl.float32)
    local_scores = tl.sum(local_k_values * q_values[None, :], axis=1) * score_scale
    local_scores = tl.where((offs_local < local_k) & local_valid, local_scores, -float("inf"))

    token_scores = token_scores * token_scale + token_bias
    local_scores = local_scores * local_scale + local_bias
    object_scores = object_scores * object_scale + object_bias
    memory_scores = memory_scores * memory_scale + memory_bias

    token_keep = (offs_token < token_k) & (token_idx >= 0)
    local_keep = (offs_local < local_k) & local_valid
    object_keep = offs_object < object_k
    memory_keep = offs_memory < memory_k
    finite_count = (
        tl.sum(token_keep.to(tl.int32), axis=0)
        + object_k
        + memory_k
        + tl.sum(tl.where(local_keep, 1, 0), axis=0)
    )
    cap_k = token_k + local_k + object_k + memory_k - drop_k
    row_drop_k = tl.maximum(0, finite_count - cap_k)

    # Drop only one entry at a time, including when several logits tie.
    for i in range(0, drop_k):
        active_drop = i < row_drop_k
        token_min = tl.min(tl.where(token_keep, token_scores, float("inf")), axis=0)
        local_min = tl.min(tl.where(local_keep, local_scores, float("inf")), axis=0)
        object_min = tl.min(tl.where(object_keep, object_scores, float("inf")), axis=0)
        memory_min = tl.min(tl.where(memory_keep, memory_scores, float("inf")), axis=0)
        min_score = tl.minimum(
            tl.minimum(token_min, local_min), tl.minimum(object_min, memory_min)
        )
        has_token_min = token_min <= min_score
        has_local_min = (local_min <= min_score) & (~has_token_min)
        has_object_min = (object_min <= min_score) & (~has_token_min) & (~has_local_min)
        has_memory_min = (
            (memory_min <= min_score) & (~has_token_min) & (~has_local_min) & (~has_object_min)
        )
        token_keep = token_keep & ~(
            active_drop
            & has_token_min
            & (
                offs_token
                == tl.argmin(tl.where(token_keep, token_scores, float("inf")), axis=0)
            )
        )
        local_keep = local_keep & ~(
            active_drop
            & has_local_min
            & (
                offs_local
                == tl.argmin(tl.where(local_keep, local_scores, float("inf")), axis=0)
            )
        )
        object_keep = object_keep & ~(
            active_drop
            & has_object_min
            & (
                offs_object
                == tl.argmin(tl.where(object_keep, object_scores, float("inf")), axis=0)
            )
        )
        memory_keep = memory_keep & ~(
            active_drop
            & has_memory_min
            & (
                offs_memory
                == tl.argmin(tl.where(memory_keep, memory_scores, float("inf")), axis=0)
            )
        )

    max_score = tl.max(tl.where(token_keep, token_scores, -float("inf")), axis=0)
    max_score = tl.maximum(
        max_score, tl.max(tl.where(local_keep, local_scores, -float("inf")), axis=0)
    )
    max_score = tl.maximum(
        max_score, tl.max(tl.where(object_keep, object_scores, -float("inf")), axis=0)
    )
    max_score = tl.maximum(
        max_score, tl.max(tl.where(memory_keep, memory_scores, -float("inf")), axis=0)
    )

    token_weights = tl.where(token_keep, tl.exp(token_scores - max_score), 0.0)
    local_weights = tl.where(local_keep, tl.exp(local_scores - max_score), 0.0)
    object_weights = tl.where(object_keep, tl.exp(object_scores - max_score), 0.0)
    memory_weights = tl.where(memory_keep, tl.exp(memory_scores - max_score), 0.0)
    denom = tl.sum(token_weights, axis=0)
    denom += tl.sum(local_weights, axis=0)
    denom += tl.sum(object_weights, axis=0)
    denom += tl.sum(memory_weights, axis=0)

    token_offsets = (
        bh * key_tokens * d_count
        + tl.maximum(token_idx, 0)[:, None] * d_count
        + offs_d[None, :]
    )
    token_values = tl.load(
        token_values_ptr + token_offsets,
        mask=(offs_token[:, None] < token_k) & (offs_d[None, :] < d_count),
        other=0.0,
    ).to(tl.float32)
    local_offsets = (
        bh * key_tokens * d_count
        + tl.maximum(local_token_idx, 0)[:, None] * d_count
        + offs_d[None, :]
    )
    local_values = tl.load(
        token_values_ptr + local_offsets,
        mask=(offs_local[:, None] < local_k) & (offs_d[None, :] < d_count),
        other=0.0,
    ).to(tl.float32)

    object_idx = tl.load(
        object_idx_ptr + row * object_k + offs_object, mask=offs_object < object_k, other=0
    )
    object_offsets = (
        bh * object_slots * d_count + object_idx[:, None] * d_count + offs_d[None, :]
    )
    object_values = tl.load(
        object_values_ptr + object_offsets,
        mask=(offs_object[:, None] < object_k) & (offs_d[None, :] < d_count),
        other=0.0,
    ).to(tl.float32)

    memory_idx = tl.load(
        memory_idx_ptr + row * memory_k + offs_memory, mask=offs_memory < memory_k, other=0
    )
    memory_offsets = (
        bh * memory_slots * d_count + memory_idx[:, None] * d_count + offs_d[None, :]
    )
    memory_values = tl.load(
        memory_values_ptr + memory_offsets,
        mask=(offs_memory[:, None] < memory_k) & (offs_d[None, :] < d_count),
        other=0.0,
    ).to(tl.float32)

    acc = tl.sum(token_values * token_weights[:, None], axis=0)
    acc += tl.sum(local_values * local_weights[:, None], axis=0)
    acc += tl.sum(object_values * object_weights[:, None], axis=0)
    acc += tl.sum(memory_values * memory_weights[:, None], axis=0)
    acc = acc / denom
    tl.store(out_ptr + row * d_count + offs_d, acc, mask=offs_d < d_count)


def motion_reduce(
    token_indices: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    token_values: torch.Tensor,
    local_indices: torch.Tensor,
    local_valid: torch.Tensor,
    object_scores: torch.Tensor,
    object_indices: torch.Tensor,
    object_values: torch.Tensor,
    memory_scores: torch.Tensor,
    memory_indices: torch.Tensor,
    memory_values: torch.Tensor,
    family_scales: torch.Tensor,
    family_bias: torch.Tensor,
    score_scale: float,
    cap_k: int | None = None,
) -> torch.Tensor:
    """Fused motion reducer for query-dependent token candidate indices.

    This avoids materializing token scores/values for the common high-cap case
    where each query uses a fixed-width sequence window such as K=1024 while
    the full key length is larger than K.
    """

    if family_scales.numel() < 4 or family_bias.numel() < 4:
        raise ValueError("family_scales and family_bias must contain four entries")
    if q.ndim != 4 or k.ndim != 4 or token_values.ndim != 4:
        raise ValueError("q/k/token_values must have shape [B,H,T,D]")
    b, h, tq, d_count = [int(x) for x in q.shape]
    key_tokens = int(k.shape[2])
    if k.shape != token_values.shape or k.shape[:2] != (b, h) or int(k.shape[-1]) != d_count:
        raise ValueError(
            "k and token_values must both have shape [B,H,Tk,D] matching q prefix/head dim"
        )
    if token_indices.ndim != 2 or int(token_indices.shape[0]) != tq:
        raise ValueError("token_indices must have shape [Tq, token_k]")
    token_k = int(token_indices.shape[-1])
    local_k = int(local_indices.shape[-1])
    object_k = int(object_scores.shape[-1])
    memory_k = int(memory_scores.shape[-1])
    object_slots = int(object_values.shape[-2])
    memory_slots = int(memory_values.shape[-2])
    if local_indices.shape != (tq, local_k) or local_valid.shape != (tq, local_k):
        raise ValueError("local_indices and local_valid must have shape [Tq, local_k]")
    if (
        object_indices.shape != object_scores.shape
        or memory_indices.shape != memory_scores.shape
    ):
        raise ValueError("object_indices/memory_indices must match their score shapes")
    if object_values.shape != (b, h, object_slots, d_count):
        raise ValueError("object_values must have shape [B,H,object_slots,D]")
    if memory_values.shape != (b, h, memory_slots, d_count):
        raise ValueError("memory_values must have shape [B,H,memory_slots,D]")
    if token_k > 2048 or local_k > 128 or object_k > 128 or memory_k > 128 or d_count > 256:
        raise ValueError(
            f"Unsupported token/local/object/memory/D sizes: {token_k}/{local_k}/{object_k}/{memory_k}/{d_count}"
        )
    raw_k = token_k + local_k + object_k + memory_k
    cap_count = raw_k if cap_k is None else min(max(1, int(cap_k)), raw_k)
    drop_count = raw_k - cap_count
    if drop_count > 64:
        raise ValueError(
            f"token-index capped Triton reducer supports at most 64 dropped candidates, got {drop_count}"
        )
    token_indices_2d = token_indices.contiguous()
    q_2d = q.contiguous().view(-1, d_count)
    k_3d = k.contiguous().view(b * h, key_tokens, d_count)
    token_values_3d = token_values.contiguous().view(b * h, key_tokens, d_count)
    local_indices_2d = local_indices.contiguous()
    local_valid_2d = local_valid.contiguous()
    object_scores_2d = object_scores.contiguous().view(-1, object_k)
    object_indices_2d = object_indices.contiguous().view(-1, object_k)
    object_values_3d = object_values.contiguous().view(b * h, object_slots, d_count)
    memory_scores_2d = memory_scores.contiguous().view(-1, memory_k)
    memory_indices_2d = memory_indices.contiguous().view(-1, memory_k)
    memory_values_3d = memory_values.contiguous().view(b * h, memory_slots, d_count)
    scales = family_scales.to(device=q.device).contiguous()
    bias = family_bias.to(device=q.device).contiguous()
    rows = int(q_2d.shape[0])
    out = torch.empty((rows, d_count), device=q.device, dtype=token_values.dtype)

    block_token = triton.next_power_of_2(token_k)
    block_local = triton.next_power_of_2(local_k)
    block_object = triton.next_power_of_2(object_k)
    block_memory = triton.next_power_of_2(memory_k)
    block_d = 16 if token_k > 512 else 32
    block_score_d = triton.next_power_of_2(d_count)
    grid = (rows, triton.cdiv(d_count, block_d))
    _motion_kernel[grid](
        token_indices_2d,
        q_2d,
        k_3d,
        token_values_3d,
        local_indices_2d,
        local_valid_2d,
        object_scores_2d,
        object_indices_2d,
        object_values_3d,
        memory_scores_2d,
        memory_indices_2d,
        memory_values_3d,
        scales,
        bias,
        out,
        float(score_scale),
        rows,
        tq,
        key_tokens,
        drop_count,
        token_k,
        local_k,
        object_k,
        object_slots,
        memory_k,
        memory_slots,
        d_count,
        BLOCK_TOKEN=block_token,
        BLOCK_LOCAL=block_local,
        BLOCK_OBJECT=block_object,
        BLOCK_MEMORY=block_memory,
        BLOCK_D=block_d,
        BLOCK_SCORE_D=block_score_d,
        num_warps=8 if block_token > 512 else 4,
    )
    return out.view(b, h, tq, d_count)


@triton.jit
def _expand_groups_kernel(
    groups,
    output,
    tokens: tl.constexpr,
    width: tl.constexpr,
    count: tl.constexpr,
    size: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    BLOCK_KEYS: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK_KEYS)
    position = lane
    if tokens % width != 0:
        # Only the last group can be short. Top-k group IDs are distinct.
        group_slot = tl.arange(0, BLOCK_GROUPS)
        ids = tl.load(groups + row * count + group_slot, mask=group_slot < count, other=-1)
        last = tl.min(tl.where(ids == tokens // width, group_slot, count), axis=0)
        valid_end = last * width + tokens % width
        position = tl.where(lane < valid_end, lane, lane + width - tokens % width)
    slot = position // width
    group = tl.load(groups + row * count + slot, mask=slot < count, other=-1)
    key = tl.where(slot < count, group * width + position % width, -1)
    tl.store(output + row * size + lane, key, mask=lane < size)


def expand_groups(groups, tokens, width, topk):
    """Expand ranked, shared groups into token IDs without per-head candidate tensors."""
    rows, count = groups.shape
    size = min(topk, tokens, count * width)
    if size > 2048 or count > 2048:
        raise ValueError("Triton motion routing supports up to 2048 groups and routed keys")
    output = groups.new_empty(rows, size)
    _expand_groups_kernel[(rows,)](
        groups.contiguous(),
        output,
        tokens,
        width,
        count,
        size,
        triton.next_power_of_2(count),
        triton.next_power_of_2(size),
    )
    return output
