import torch
import triton
import triton.language as tl


@triton.jit
def _indirect_qk_kernel(
    q_ptr,
    k_ptr,
    index_ptr,
    output_ptr,
    stride_qb: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qq: tl.constexpr,
    stride_qd: tl.constexpr,
    stride_kb: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kn: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_ib: tl.constexpr,
    stride_ih: tl.constexpr,
    stride_iq: tl.constexpr,
    stride_if: tl.constexpr,
    stride_ob: tl.constexpr,
    stride_oh: tl.constexpr,
    stride_oq: tl.constexpr,
    stride_of: tl.constexpr,
    heads: tl.constexpr,
    queries: tl.constexpr,
    frontier: tl.constexpr,
    width: tl.constexpr,
    inverse_width,
    BLOCK_FRONTIER: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
):
    row = tl.program_id(0)
    block = tl.program_id(1)
    query = row % queries
    head = (row // queries) % heads
    batch = row // (queries * heads)
    offsets_f = block * BLOCK_FRONTIER + tl.arange(0, BLOCK_FRONTIER)
    offsets_d = tl.arange(0, BLOCK_WIDTH)
    mask_f = offsets_f < frontier
    mask_d = offsets_d < width
    q = tl.load(
        q_ptr
        + batch * stride_qb
        + head * stride_qh
        + query * stride_qq
        + offsets_d * stride_qd,
        mask=mask_d,
        other=0.0,
    ).to(tl.float32)
    key_index = tl.load(
        index_ptr
        + batch * stride_ib
        + head * stride_ih
        + query * stride_iq
        + offsets_f * stride_if,
        mask=mask_f,
        other=0,
    )
    keys = tl.load(
        k_ptr
        + batch * stride_kb
        + head * stride_kh
        + key_index[:, None] * stride_kn
        + offsets_d[None, :] * stride_kd,
        mask=mask_f[:, None] & mask_d[None, :],
        other=0.0,
    ).to(tl.float32)
    logits = tl.sum(keys * q[None, :], axis=1) * inverse_width
    tl.store(
        output_ptr
        + batch * stride_ob
        + head * stride_oh
        + query * stride_oq
        + offsets_f * stride_of,
        logits,
        mask=mask_f,
    )


def indirect_logits(qh: torch.Tensor, kh: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Indirect bounded QK without materializing [B,H,Q,F,D] keys."""

    if qh.ndim != 4 or kh.ndim != 4 or indices.ndim != 4:
        raise ValueError("expected Q/K [B,H,T,D] and indices [B,H,Q,F]")
    if qh.shape[:2] != kh.shape[:2] or indices.shape[:3] != qh.shape[:3]:
        raise ValueError("frontier Q/K/index geometry mismatch")
    if qh.shape[-1] != kh.shape[-1]:
        raise ValueError("frontier Q/K widths differ")
    batch, heads, queries, width = map(int, qh.shape)
    frontier = int(indices.shape[-1])
    output = torch.empty(
        batch,
        heads,
        queries,
        frontier,
        device=qh.device,
        dtype=torch.float32,
    )
    block_frontier = 64
    block_width = triton.next_power_of_2(width)
    grid = (batch * heads * queries, triton.cdiv(frontier, block_frontier))
    _indirect_qk_kernel[grid](
        qh,
        kh,
        indices,
        output,
        *qh.stride(),
        *kh.stride(),
        *indices.stride(),
        *output.stride(),
        heads=heads,
        queries=queries,
        frontier=frontier,
        width=width,
        inverse_width=1.0,
        BLOCK_FRONTIER=block_frontier,
        BLOCK_WIDTH=block_width,
        num_warps=4,
    )
    return output


@triton.jit
def _unified_implicit_hierarchy_kernel(
    q,
    k,
    v,
    indices,
    selected_blocks,
    tail_logits,
    value_sum,
    residual_count,
    value_scale,
    value_bias,
    out,
    sqb: tl.constexpr,
    sqh: tl.constexpr,
    sqq: tl.constexpr,
    sqd: tl.constexpr,
    skb: tl.constexpr,
    skh: tl.constexpr,
    skn: tl.constexpr,
    skd: tl.constexpr,
    svb: tl.constexpr,
    svh: tl.constexpr,
    svn: tl.constexpr,
    svd: tl.constexpr,
    query_tokens: tl.constexpr,
    key_tokens: tl.constexpr,
    heads: tl.constexpr,
    selected: tl.constexpr,
    blocks: tl.constexpr,
    width: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_SCORE_D: tl.constexpr,
):
    row = tl.program_id(0)
    d_block = tl.program_id(1)
    bh = row // query_tokens
    head = bh % heads
    batch = bh // heads
    query = row % query_tokens
    ok = tl.arange(0, BLOCK_K)
    rr = tl.arange(0, BLOCK_R)
    dd = d_block * BLOCK_D + tl.arange(0, BLOCK_D)
    sd = tl.arange(0, BLOCK_SCORE_D)
    qv = tl.load(
        q + batch * sqb + head * sqh + query * sqq + sd * sqd,
        mask=sd < width,
        other=0.0,
    ).to(tl.float32)
    idx = tl.load(indices + row * selected + ok, mask=ok < selected, other=0)
    kval = tl.load(
        k + batch * skb + head * skh + idx[:, None] * skn + sd[None, :] * skd,
        mask=(ok[:, None] < selected) & (sd[None, :] < width),
        other=0.0,
    ).to(tl.float32)
    ks = tl.sum(kval * qv[None, :], axis=1) / tl.sqrt(float(width))
    ks = tl.where(ok < selected, ks, -float("inf"))
    rs = tl.load(tail_logits + row * blocks + rr, mask=rr < blocks, other=-float("inf")).to(
        tl.float32
    )
    maximum = tl.maximum(tl.max(ks, axis=0), tl.max(rs, axis=0))
    kw = tl.where(ok < selected, tl.exp(ks - maximum), 0.0)
    rw = tl.where(rr < blocks, tl.exp(rs - maximum), 0.0)
    denom = tl.sum(kw, axis=0) + tl.sum(rw, axis=0)
    kw /= denom
    rw /= denom

    vv = tl.load(
        v + batch * svb + head * svh + idx[:, None] * svn + dd[None, :] * svd,
        mask=(ok[:, None] < selected) & (dd[None, :] < width),
        other=0.0,
    ).to(tl.float32)
    selected_out = tl.sum(vv * kw[:, None], axis=0)
    count = tl.load(residual_count + row * blocks + rr, mask=rr < blocks, other=1.0).to(
        tl.float32
    )
    coeff = tl.where((rr < blocks) & (count > 0), rw / tl.maximum(count, 1.0), 0.0)
    block_values = tl.load(
        value_sum + bh * blocks * width + rr[:, None] * width + dd[None, :],
        mask=(rr[:, None] < blocks) & (dd[None, :] < width),
        other=0.0,
    ).to(tl.float32)
    residual_base = tl.sum(block_values * coeff[:, None], axis=0)
    sb = tl.load(selected_blocks + row * selected + ok, mask=ok < selected, other=0)
    correction_coeff = tl.load(
        residual_count + row * blocks + sb,
        mask=ok < selected,
        other=1.0,
    ).to(tl.float32)
    block_weight = tl.load(
        tail_logits + row * blocks + sb,
        mask=ok < selected,
        other=-float("inf"),
    ).to(tl.float32)
    correction_coeff = (
        tl.exp(block_weight - maximum) / denom / tl.maximum(correction_coeff, 1.0)
    )
    residual = residual_base - tl.sum(vv * correction_coeff[:, None], axis=0)
    scale = tl.load(value_scale + head * width + dd, mask=dd < width, other=1.0).to(tl.float32)
    bias = tl.load(value_bias + head * width + dd, mask=dd < width, other=0.0).to(tl.float32)
    tail_mass = tl.sum(rw, axis=0)
    result = selected_out + residual * scale + tail_mass * bias
    tl.store(out + row * width + dd, result, mask=dd < width)


def unified_implicit_hierarchy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    selected_blocks: torch.Tensor,
    tail_logits: torch.Tensor,
    value_sum: torch.Tensor,
    residual_count: torch.Tensor,
    value_scale: torch.Tensor,
    value_bias: torch.Tensor,
) -> torch.Tensor:
    b, h, queries, width = map(int, q.shape)
    selected = int(indices.shape[-1])
    blocks = int(tail_logits.shape[-1])
    if width != 128 or not 1 <= selected <= 512 or not 1 <= blocks <= 256:
        raise ValueError(
            "hierarchy reduction requires D=128, 1..512 selected keys, 1..256 regions"
        )
    block_d, warps = 64, 8
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    grid = (b * h * queries, triton.cdiv(width, block_d))
    _unified_implicit_hierarchy_kernel[grid](
        q,
        k,
        v,
        indices.contiguous(),
        selected_blocks.contiguous(),
        tail_logits.contiguous(),
        value_sum.contiguous(),
        residual_count.contiguous(),
        value_scale.contiguous(),
        value_bias.contiguous(),
        out,
        *q.stride(),
        *k.stride(),
        *v.stride(),
        query_tokens=queries,
        key_tokens=int(k.shape[2]),
        heads=h,
        selected=selected,
        blocks=blocks,
        width=width,
        BLOCK_K=triton.next_power_of_2(selected),
        BLOCK_R=triton.next_power_of_2(blocks),
        BLOCK_D=block_d,
        BLOCK_SCORE_D=128,
        num_warps=warps,
    )
    return out
