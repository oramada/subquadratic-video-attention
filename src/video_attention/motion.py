"""Algorithm 1. Shared two-object motion routing on a full latent grid."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ._checks import Grid, check_inputs


@dataclass(frozen=True)
class MotionConfig:
    """Widths, clipping limits in normalized coordinates and per-query budgets."""

    identity_dim: int = 256
    hidden_dim: int = 128
    rank: int = 32
    iterations: int = 3
    max_speed: float = 0.2
    max_acceleration: float = 0.05
    max_groups: int = 32
    routed_keys: int = 1536
    radius: int = 3
    object_slots: int = 12
    object_topk: int = 8
    memory_slots: int = 8
    cap: int = 1536

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if name in {"max_speed", "max_acceleration"}:
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"{name} must be finite and positive")
            elif type(value) is not int or value < (0 if name == "radius" else 1):
                raise ValueError(f"invalid motion budget {name}={value}")
        if min(self.object_slots, self.identity_dim) < 2:
            raise ValueError("two objects require at least two slots and identity channels")


class _Identity(nn.Module):
    """The active sequence-clustering branch, without unused training heads."""

    def __init__(self, head_dim: int, config: MotionConfig):
        super().__init__()
        dim = config.identity_dim
        hidden = max(16, dim // 4)
        self.iterations = config.iterations
        self.identity_projection = nn.Parameter(torch.empty(head_dim, dim))
        self.cluster_queries = nn.Parameter(torch.empty(2, dim))
        nn.init.orthogonal_(self.identity_projection)
        nn.init.orthogonal_(self.cluster_queries)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.state_update_logit = nn.Parameter(torch.tensor(-4.0))
        self.foreground_network = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )
        nn.init.zeros_(self.foreground_network[-1].weight)
        nn.init.zeros_(self.foreground_network[-1].bias)

    def forward(self, mean_keys: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        identity = F.normalize(mean_keys @ self.identity_projection, dim=-1, eps=1e-6)
        foreground = self.foreground_network(identity.detach()).sigmoid()
        anchor = F.normalize(self.cluster_queries, dim=-1, eps=1e-6)
        scale = self.logit_scale.exp().clamp(1, 100)
        gate = self.state_update_logit.sigmoid()
        state = anchor
        for _ in range(self.iterations):
            weights = (identity @ state.T * scale).softmax(-1) * foreground
            weights = weights / (weights.sum(0, keepdim=True) + 1e-6)
            state = F.normalize(
                (1 - gate) * anchor + gate * (weights.T @ identity), dim=-1, eps=1e-6
            )
        assignment = (identity @ state.T * scale).softmax(-1)
        return identity, assignment, foreground


class _MotionFilter(nn.Module):
    def __init__(self, config: MotionConfig):
        super().__init__()
        self.config = config
        h = config.hidden_dim
        self.identity_projection = nn.Linear(config.identity_dim, h)
        self.cell = nn.GRUCell(h + 11, h)
        self.motion_head = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, 3))
        nn.init.zeros_(self.motion_head[-1].weight)
        nn.init.zeros_(self.motion_head[-1].bias)

    def forward(
        self, identity: Tensor, observed: Tensor, confidence: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Initialize with two observed positions, then roll the filter forward."""
        cfg = self.config
        frames, slots, _ = identity.shape
        hidden = identity.new_zeros(slots, cfg.hidden_dim)
        position = observed[1]
        velocity = (position - observed[0]).clamp(-cfg.max_speed, cfg.max_speed)
        acceleration = torch.zeros_like(velocity)
        positions = [observed[0], position]
        velocities = [velocity, velocity]
        appearance = self.identity_projection(identity)
        for t in range(1, frames - 1):
            angle = math.tau * t / (frames - 1)
            phase = identity.new_tensor([math.sin(angle), math.cos(angle)]).expand(slots, -1)
            delta = observed[t] - position
            features = torch.cat(
                (appearance[t], delta, confidence[t], position, velocity, acceleration, phase),
                dim=-1,
            )
            hidden = self.cell(features, hidden)
            update = self.motion_head(hidden)
            dv = update[:, :2].tanh() * cfg.max_acceleration
            new_velocity = (velocity + dv).clamp(-cfg.max_speed, cfg.max_speed)
            position = position + update[:, 2:].sigmoid() * delta + new_velocity
            acceleration = new_velocity - velocity
            velocity = new_velocity
            positions.append(position)
            velocities.append(velocity)
        return torch.stack(positions), torch.stack(velocities)


@dataclass
class MotionState:
    """One clip's predictions and routing embeddings, shared across heads."""

    assignment: Tensor
    foreground: Tensor
    position: Tensor
    velocity: Tensor
    query: Tensor
    key: Tensor
    groups: Tensor
    scale: Tensor
    group_width: int

    def scores(self, rows: slice | Tensor) -> Tensor:
        """Differentiable scores for sampled queries against all groups."""
        return (self.query[rows] @ self.groups.T) * self.scale

    def select(
        self, rows: slice | Tensor, max_groups: int, topk: int, *, triton: bool = False
    ) -> Tensor:
        """Rank groups, expand in order, and use -1 for any short final group."""
        width = self.group_width
        # One extra group can fill a short last group if the budget permits.
        count = min(len(self.groups), max_groups, math.ceil(topk / width) + 1)
        groups = self.scores(rows).topk(count).indices
        if triton:
            from .kernels import require_triton

            require_triton(self.query)
            from .kernels.motion import expand_groups

            return expand_groups(groups, len(self.key), width, topk)
        offsets = torch.arange(width, device=groups.device)
        ids = (groups[..., None] * width + offsets).flatten(1)
        valid = ids < len(self.key)
        # Compact without reordering valid positions. Padding goes in a spare column.
        size = min(ids.size(1), topk, len(self.key))
        dst = (valid.long().cumsum(1) - 1).clamp_max(size).masked_fill(~valid, size)
        result = ids.new_full((len(ids), size + 1), -1)
        return result.scatter_(1, dst, ids)[:, :size]


class _Router(nn.Module):
    def __init__(self, config: MotionConfig):
        super().__init__()
        width = config.identity_dim + 10
        self.query = nn.Linear(width, config.rank, bias=False)
        self.key = nn.Linear(width, config.rank, bias=False)
        nn.init.orthogonal_(self.query.weight)
        with torch.no_grad():
            self.key.weight.copy_(self.query.weight)
        self.logit_scale = nn.Parameter(torch.zeros(()))

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return (
            F.normalize(self.query(features), dim=-1, eps=1e-6),
            F.normalize(self.key(features), dim=-1, eps=1e-6),
            self.logit_scale.exp().clamp(1, 100),
        )


def _local_ids(grid: Grid, radius: int, device: torch.device) -> Tensor:
    """Axis-aligned neighbors, with no wrapping at row or frame boundaries."""
    axes = torch.eye(3, dtype=torch.long, device=device)
    offsets = [axes.new_zeros(1, 3)]
    for step in range(1, radius + 1):
        offsets.extend((axes * step, -axes * step))
    coords = torch.stack(
        torch.unravel_index(torch.arange(math.prod(grid), device=device), grid), 1
    )
    points = coords[:, None] + torch.cat(offsets)
    valid = ((points >= 0) & (points < axes.new_tensor(grid))).all(-1)
    t, y, x = points.unbind(-1)
    return ((t * grid[1] + y) * grid[2] + x).masked_fill(~valid, -1)


def _pool(field: Tensor, slots: int) -> Tensor:
    """Mean of each contiguous flattened interval, per head."""
    n = field.size(1)
    slots = min(n, slots)
    ids = torch.arange(n, device=field.device) * slots // n
    sums = field.new_zeros(field.size(0), slots, field.size(-1)).index_add_(1, ids, field)
    return sums / ids.bincount(minlength=slots)[:, None]


class MotionAttention(nn.Module):
    """Full-grid self-attention using one shared route and per-head slot pools.

    Parameters are initialized from scratch. The hard selection is discrete.
    Use prepare() to supervise assignments, tracks and route scores separately.
    """

    def __init__(self, head_dim: int = 128, config: MotionConfig = MotionConfig()):
        super().__init__()
        self.config = config
        self.head_dim = head_dim
        self.identity = _Identity(head_dim, config)
        self.motion = _MotionFilter(config)
        self.router = _Router(config)
        # Local, object, memory and routed candidates, in that order.
        self.family_log_scales = nn.Parameter(torch.full((4,), math.log(math.expm1(1.0))))
        self.family_bias = nn.Parameter(torch.zeros(4))

    def prepare(self, keys: Tensor, grid: Grid) -> MotionState:
        """Encode one [heads, tokens, channels] field and predict two tracks."""
        if keys.ndim != 3 or keys.shape[1:] != (math.prod(grid), self.head_dim):
            raise ValueError("expected [heads, grid size, head_dim] keys")
        frames, height, width = grid
        if frames < 2:
            raise ValueError("motion routing needs at least two latent times")
        spatial = height * width
        mean = keys.to(self.family_bias.dtype).mean(0)
        identity, assignment, foreground = self.identity(mean)
        axes = [
            torch.linspace(-1, 1, size, device=mean.device, dtype=mean.dtype) for size in grid
        ]
        coords = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
        weights = (assignment * foreground).detach().view(frames, spatial, 2).transpose(1, 2)
        mass = weights.sum(-1, keepdim=True).clamp_min(1e-6)
        observed = (weights @ coords[:spatial, 1:]) / mass
        appearance = (weights @ identity.detach().view(frames, spatial, -1)) / mass
        position, velocity = self.motion(
            F.normalize(appearance, dim=-1, eps=1e-6), observed, mass / spatial
        )
        tracks = assignment.view(frames, spatial, 2) @ torch.cat((position, velocity), -1)
        features = torch.cat(
            (identity, assignment, coords, tracks.reshape(-1, 4), foreground), dim=-1
        )
        query, key, scale = self.router(features.detach())
        group_width = math.ceil(math.sqrt(len(key)))
        padded = F.pad(key, (0, 0, 0, -len(key) % group_width))
        groups = padded.view(-1, group_width, key.size(1)).sum(1)
        return MotionState(
            assignment,
            foreground,
            position,
            velocity,
            query,
            key,
            F.normalize(groups, dim=-1, eps=1e-6),
            scale,
            group_width,
        )

    def _clip(
        self, q: Tensor, k: Tensor, v: Tensor, grid: Grid, chunk_size: int, triton: bool
    ) -> Tensor:
        cfg = self.config
        state = self.prepare(k, grid)
        local = _local_ids(grid, cfg.radius, q.device)
        weights = (state.assignment * state.foreground).T.to(q.dtype)
        weights = weights / (weights.sum(1, keepdim=True) + 1e-6)
        field = torch.cat((k, v), dim=-1)
        fixed = _pool(field, cfg.object_slots)
        objects = torch.cat((weights @ field, fixed[:, :-2]), dim=1)
        memory = _pool(field, cfg.memory_slots)
        scales = F.softplus(self.family_log_scales)
        output = []
        for start in range(0, q.size(1), chunk_size):
            rows = slice(start, start + chunk_size)
            query = q[:, rows] / math.sqrt(self.head_dim)
            routed = state.select(rows, cfg.max_groups, cfg.routed_keys, triton=triton)
            if triton:
                from .kernels.motion import motion_reduce

                def pool_args(slots, count, query=query):
                    scores = query @ slots[..., : self.head_dim].transpose(1, 2)
                    best, ids = scores.topk(min(count, slots.size(1)))
                    return best[None], ids[None], slots[None, ..., self.head_dim :]

                output.append(
                    motion_reduce(
                        routed,
                        q[None, :, rows],
                        k[None],
                        v[None],
                        local[rows].clamp_min(0),
                        local[rows] >= 0,
                        *pool_args(objects, cfg.object_topk),
                        *pool_args(memory, cfg.memory_slots),
                        scales,
                        self.family_bias,
                        self.head_dim**-0.5,
                        cfg.cap,
                    )[0]
                )
                continue
            scores, values = [], []
            for family, ids in ((0, local[rows]), (3, routed)):
                safe = ids.clamp_min(0)
                raw = torch.einsum("hqd,hqkd->hqk", query, k[:, safe])
                logits = raw * scales[family] + self.family_bias[family]
                scores.append(logits.masked_fill(ids < 0, -torch.inf))
                values.append(v[:, safe])
            for family, slots, count in (
                (1, objects, cfg.object_topk),
                (2, memory, cfg.memory_slots),
            ):
                keys = slots[..., : self.head_dim]
                raw = query @ keys.transpose(1, 2)
                best, ids = raw.topk(min(count, slots.size(1)))
                scores.append(best * scales[family] + self.family_bias[family])
                heads = torch.arange(len(q), device=q.device)[:, None, None]
                values.append(slots[heads, ids, self.head_dim :])
            logits = torch.cat(scores, dim=2)
            candidates = torch.cat(values, dim=2)
            if logits.size(2) > cfg.cap:
                logits, keep = logits.topk(cfg.cap)
                candidates = candidates.gather(
                    2, keep[..., None].expand(-1, -1, -1, v.size(-1))
                )
            output.append(torch.einsum("hqk,hqkd->hqd", logits.softmax(-1), candidates))
        return torch.cat(output, dim=1)

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        grid: Grid,
        *,
        chunk_size: int = 32,
        triton: bool = False,
    ) -> Tensor:
        """Apply the motion route to [batch, heads, tokens, channels] tensors."""
        check_inputs(q, k, v, grid, chunk_size)
        if q.shape != k.shape or k.size(-1) != self.head_dim:
            raise ValueError("motion attention requires matching full-grid q and k at head_dim")
        if self.family_bias.device != k.device:
            raise ValueError("move the motion module to the input device first")
        if triton:
            from .kernels import require_triton

            require_triton(q)
            if v.shape != k.shape or q.dtype == torch.float64:
                raise ValueError(
                    "Motion Triton reduction requires matching K/V and at most FP32"
                )
        dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        results = [
            self._clip(qi.to(dtype), ki.to(dtype), vi.to(dtype), grid, chunk_size, triton)
            for qi, ki, vi in zip(q, k, v, strict=True)
        ]
        return torch.stack(results).to(v.dtype)
