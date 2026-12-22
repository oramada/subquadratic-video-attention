"""Train the three branches on one synthetic crossing and apply the attention layer."""

import torch
import torch.nn.functional as F

from video_attention import MotionAttention, MotionConfig


def crossing(grid: tuple[int, int, int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build two objects with distinct features and known normalized positions."""
    frames, height, width = grid
    t, y, x = (torch.linspace(-1, 1, n) for n in grid)
    a = torch.stack((torch.full_like(t, -0.25), 0.75 * t), -1)
    b = -a
    tracks = torch.stack((a, b), dim=1)
    coords = torch.stack(torch.meshgrid(y, x, indexing="ij"), -1).flatten(0, 1)
    distance, label = torch.cdist(coords, tracks).min(-1)
    label = label.masked_fill(distance > 0.32, 2).flatten()
    # Class 2 denotes background. Use feature channels, never labels, at inference.
    features = torch.randn(3, 16)[label]
    keys = features[None] + 0.1 * torch.randn(2, len(label), 16)
    return keys, label, tracks


def main() -> None:
    torch.manual_seed(2026)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    grid = (9, 7, 9)
    keys, label, tracks = crossing(grid)
    cfg = MotionConfig(identity_dim=32, hidden_dim=16, rank=8, routed_keys=48, cap=64)
    model = MotionAttention(16, cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    visible = label != 2
    queries = visible.nonzero().flatten()[::3]
    for step in range(31):
        state = model.prepare(keys, grid)
        identity = F.nll_loss(state.assignment[visible].clamp_min(1e-8).log(), label[visible])
        foreground = F.binary_cross_entropy(state.foreground[:, 0], visible.float())
        motion = F.mse_loss(state.position, tracks)
        # This toy teacher rewards groups in proportion to same-object occupancy.
        matches = (label[queries, None] == label).float()
        width = state.group_width
        counts = F.pad(matches, (0, -len(label) % width)).view(len(queries), -1, width).sum(2)
        routing = F.cross_entropy(state.scores(queries), F.normalize(counts, p=1))
        optimizer.zero_grad(set_to_none=True)
        (identity + foreground + motion + routing).backward()
        optimizer.step()
        if step % 10 == 0:
            print(
                f"Step {step:2d}  assignment loss {identity.item():.4f}  "
                f"position MSE {motion.item():.4f}  routing loss {routing.item():.4f}"
            )
    with torch.inference_mode():
        q = torch.randn_like(keys)
        v = torch.randn_like(keys)
        output = model(q[None], keys[None], v[None], grid)
        print(f"Attention output shape {tuple(output.shape)}")


if __name__ == "__main__":
    main()
