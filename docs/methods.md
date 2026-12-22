# Implementation notes

The input grid contains latent positions. For the paper's 640 × 384 video, each full-resolution
latent time contains 12 × 20 positions. The 60-second grid is (181, 12, 20) and the 120-second
grid is (361, 12, 20). Both operators are bidirectional. Neither implements causal masking.

## Algorithm 1 · Motion routing

[MotionAttention](../src/video_attention/motion.py) computes a route for each clip independently.
Keys averaged across heads supply identity features and foreground probabilities. Two learned
anchors are updated three times over all tokens. The foreground-weighted assignments produce
both per-time observations and two appearance pools spanning the shot.

The first two observations initialize each trajectory. At later times a GRU predicts a velocity
increment and a gate on the position error. Each token interpolates the two predicted tracks
using its assignments. The routing descriptor has 256 identity channels, two assignments,
three coordinates, two positions, two velocities and one foreground probability.

The two rank-32 projections score groups of $\lceil\sqrt n\rceil$ consecutive keys. Up to 32
groups supply up to 1,536 positions. Padding in the final group is excluded. Each head separately
scores the routed keys, local neighbors along the three grid axes, object slots and memory
slots. A learned scale and offset per source precede the final cap and joint softmax. A token
can contribute through a route and a pool.

The reference reducer starts with unit scales and zero offsets. Its default local radius is
three, with up to eight of twelve object slots and eight memory slots. The remaining object
pools and the memory pools average contiguous intervals. The reference implements the active
sequence-clustering path and omits unused training heads and checkpoint-loading code.

### Training signals

`model.prepare(keys, grid)` accepts one clip shaped `[heads, tokens, channels]`.
It returns a [MotionState](../src/video_attention/motion.py) with assignments, foreground
probabilities, predicted positions and velocities, and routing features. Use
`state.scores(rows)` for differentiable query-to-group scores. Hard group selection returns
indices, so the attention output alone cannot train the routing projections through this choice.
Motion consumes detached identity observations. The router consumes detached descriptors.

[The crossing example](../examples/motion.py) uses known labels, position targets and a teacher
based on same-object counts. This small teaching example omits the paper's staged training on
controlled scenes and its later calibration on two-minute segments.

## Algorithm 2 · Hierarchical attention

[ContentIndex](../src/video_attention/index.py) operates on one head. It clusters normalized
keys, assigns two distinct prototype addresses per key, and subdivides oversized lists. Each
query visits the best prototypes in both tables. A separate beam is retained below each
visited address. Duplicate indices and padding are removed from consideration before ranking
by the original dot products.

| Parameter | Paper setting | Meaning |
| --- | ---: | --- |
| `prototypes` | 512 | Coarse lists per table |
| `probes` | 12 | Coarse lists visited per table |
| `fanout` | 4 | Children per subdivided list |
| `beam` | 4 | Paths retained per visited list per table |
| `leaf_capacity` | 64 | Maximum keys per leaf |
| `topk` | 512 | Keys scored individually in the final sum |
| `start_depth` | 6 | Initial geometric partition depth |
| `max_depth` | 16 | Last refinement depth |
| `splits` | 256 | Maximum parents split at each depth |

The padded candidate bound is $2\times12\times4\times64=6{,}144$. It is an upper bound.
On a small grid, reduce `prototypes` and `topk` or increase `probes`. The reference keeps
the specified probe budget and raises an error when a query cannot reach enough distinct keys.
It never fills the gap with a dense search.

[VideoTree](../src/video_attention/geometry.py) bisects the largest normalized extent in
time, height or width. Reuse a tree by passing it in place of the grid to
`hierarchical_attention`. Construct it with `device=k.device` and a depth covering every
planned policy. The index and regional statistics must be rebuilt when the field changes.

Each cell stores a count and sums of keys, squared keys and values. The
[reduction](../src/video_attention/hierarchical.py) subtracts only selected terms belonging to
the active cells. For a nonempty residual cell with count $c$, mean key $\bar k$ and mean
value $\bar v$, the log mass is $\log c + q^\top\bar k/\sqrt d$. Its contribution to the
numerator is the mass times $\bar v$. The diagonal variance of the logits guides splitting
and leaves the centroid formula unchanged. Set `use_variance=False` for a mass-only priority.
Set `start_depth=max_depth` for a uniform partition.

At most 2,304 terminal cells and 512 individual scores enter the sum under the generation
settings. This excludes work spent scoring intermediate cells. The twelve-query experiment
uses a different selector with 1,536 individual scores and a split budget of 512 in its
equal-width comparison.

### One split

The appendix uses a single selected term with logit 2 and value 1. The other four keys
start in one cell. Its mass is 4 and its mean value is 1. A split separates the two
equal-logit pairs and recovers the dense output.

```python
import torch
from video_attention import Refinement, hierarchical_attention

q = torch.ones(1, 1, 1, 1)
k = torch.tensor([-1.0, -1.0, 1.0, 1.0, 2.0]).view(1, 1, 5, 1)
v = torch.tensor([0.0, 0.0, 2.0, 2.0, 1.0]).view_as(k)
selected = torch.tensor([[[[4]]]])
for depth in (0, 1):
    y = hierarchical_attention(
        q, k, v, (1, 1, 5), selected=selected, refinement=Refinement(0, depth)
    )
    print(round(y.item(), 3))  # 1.0, then 1.347
```

## Cost and numerical behavior

Motion scores about $\sqrt n$ groups per query. The hierarchical design bounds leaf occupancy,
per-list paths and the number of active cells. The coarse tables use a fixed number of stable sorting passes.
At each recursive level, every key ranks a fixed number of children. Prefix counts allocate
the available slots in parent-list order. This keeps subdivision work linear per level and
the full construction $O(n\log n)$ at fixed budgets. The public implementation uses ordinary
PyTorch operations. It can choose different descendants from the research implementation
when a beam prunes a list. At the two reported video lengths all four children are visited.

The operators process queries in chunks. Reduce `chunk_size` to limit temporary storage.
Use `torch.inference_mode()` to avoid retaining gradients across chunks. Inputs can be FP16,
BF16, FP32 or FP64. Keep the motion module in FP32 for ordinary use. The output uses the value
dtype. Rounding near a score tie can change which indices survive a hard selection.
