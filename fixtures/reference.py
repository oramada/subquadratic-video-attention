"""Slow, direct enumeration used to compute expected values independently."""

import math

import torch


def slow_partition(q, k, v, ids, grid, policy):
    """Independent direct enumeration, rescanning residual tokens after every split."""
    coords = torch.stack(torch.unravel_index(torch.arange(len(k)), grid), dim=1)
    mask = torch.ones(len(k), dtype=torch.bool)
    mask[ids] = False
    cells = [(torch.zeros(3, dtype=torch.long), torch.tensor(grid))]
    finals = []
    scaled = q / math.sqrt(len(q))
    for depth in range(policy.max_depth + 1):
        candidates = []
        for lo, hi in cells:
            use = mask & ((coords >= lo) & (coords < hi)).all(1)
            count = int(use.sum())
            if count == 0:
                continue
            log_mass = math.log(count) + k[use].mean(0) @ scaled
            pair = (log_mass, v[use].mean(0))
            if count == 1 or depth == policy.max_depth:
                finals.append(pair)
                continue
            score = float(log_mass)
            if policy.use_variance:
                score += math.log(float(k[use].var(0, unbiased=False) @ scaled.square()) + 1e-8)
            candidates.append((score, pair, lo, hi))
        cells = []
        for rank, (_, pair, lo, hi) in enumerate(
            sorted(candidates, reverse=True, key=lambda x: x[0])
        ):
            if depth >= policy.start_depth and rank >= policy.splits:
                finals.append(pair)
                continue
            axis = max(
                (i for i in range(3) if hi[i] - lo[i] > 1),
                key=lambda i: int(hi[i] - lo[i]) / grid[i],
            )
            lower, upper = lo.clone(), hi.clone()
            lower[axis] = upper[axis] = (lo[axis] + hi[axis]) // 2
            cells.extend([(lo, upper), (lower, hi)])
    logits = torch.cat((k[ids] @ scaled, torch.stack([x[0] for x in finals])))
    values = torch.cat((v[ids], torch.stack([x[1] for x in finals])))
    return logits.softmax(0) @ values
