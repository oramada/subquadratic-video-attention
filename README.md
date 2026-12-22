# Subquadratic Attention for Minute-Scale Video Generation

[![Tests](https://github.com/oramada/subquadratic-video-attention/actions/workflows/test.yml/badge.svg)](https://github.com/oramada/subquadratic-video-attention/actions/workflows/test.yml)

**Omar Ramadan** · December 2026

PyTorch reference implementations of two ways to attend across a full video in one layer.
Both accept projected queries, keys and values, and return vectors ready for the output projection.

| Method | How a query uses the clip | Start here |
| --- | --- | --- |
| Motion routing | Two object tracks guide retrieval across time. The same assignments pool appearance for each head. | [Operator](src/video_attention/motion.py) · [Synthetic crossing](examples/motion.py) |
| Hierarchical attention | A content index retrieves individual keys. A separate space–time tree summarizes the rest and refines different regions for each query. | [Index](src/video_attention/index.py) · [Reduction](src/video_attention/hierarchical.py) · [Comparison](examples/compare.py) |

This release covers the two video self-attention algorithms. It runs on CPU without model
downloads. The motion module starts with untrained parameters. The private checkpoints,
activation banks, training clips, GPU kernels and full diffusion pipeline are outside this release.

## Run the examples

Use Python 3.10 or newer and PyTorch 2.4 or newer.

```bash
git clone https://github.com/oramada/subquadratic-video-attention.git
cd subquadratic-video-attention
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python examples/compare.py
python examples/motion.py
```

The comparison holds the selected keys fixed and evaluates three approximations against dense
attention on 12 synthetic queries. The small example gives uniform and adaptive refinement the
same upper bound of 160 final terms. The motion example trains the three branches on a single
synthetic crossing, then runs a complete attention layer.

To exercise the paper's full key counts on one synthetic head, run either command below.
Each samples 12 queries and uses every key. These runs test dimensions and routing behavior.

```bash
python examples/compare.py --profile minute       # 43,440 keys
python examples/compare.py --profile two-minutes  # 86,640 keys
```

## Use the operators

The tensor layout is `[batch, heads, tokens, channels]`. Flatten the latent grid in
`(time, height, width)` order with width varying fastest. This example uses small budgets.
[Method notes](docs/methods.md) give the paper settings and the meaning of each budget.

```python
import torch
from video_attention import (
    MotionAttention,
    MotionConfig,
    Refinement,
    SearchConfig,
    hierarchical_attention,
)

torch.manual_seed(7)
grid = (8, 4, 8)
q, k, v = torch.randn(3, 1, 2, 256, 32)
motion = MotionAttention(head_dim=32, config=MotionConfig(routed_keys=32, cap=48))

with torch.inference_mode():
    routed = motion(q, k, v, grid)
    hierarchical = hierarchical_attention(
        q,
        k,
        v,
        grid,
        search=SearchConfig(topk=16, prototypes=8, probes=2, leaf_capacity=8),
        refinement=Refinement(start_depth=2, max_depth=7, splits=8),
    )

assert routed.shape == hierarchical.shape == v.shape
```

For a fixed-support experiment, pass `selected=` with distinct key indices per query.
This bypasses content search so you can change refinement alone. See the
[worked example](docs/methods.md#one-split) and [tests](tests/test_hierarchical.py).

## Check the paper's numbers

```bash
python results/check.py
python -m pytest -q
```

The first command reads a subset of the [14 archived measurement tables](results/README.md) and recomputes
selected quantities. The tests exercise the operators on synthetic tensors, including exact
agreement with dense attention when every residual cell is a singleton.

| Recorded comparison | Result | Scope |
| --- | --- | --- |
| [Two-minute train shot](results/renders.csv) | 8,676.41 s → 5,860.16 s | One matched sparse control. Routing and two object pools changed together. Subject motion was limited. |
| [Adaptive vs. uniform summaries](results/refinement.csv) | NMSE 0.04807 → 0.01425 | Twelve recorded queries, the same 1,536 individual keys and at most 5,632 final terms. |
| [Six-layer time profile](results/temporal.csv) | 11 of 12 intervals had NMSE ≤ 0.02 | 1,536 queries grouped by time, each attending to 86,640 keys. |

The one-minute lighthouse generation used the hierarchical method on a different scene.
These measurements come from the original experiments. Running the examples does not
regenerate either video.

## Citation

```bibtex
@misc{ramadan2026subquadratic,
  author = {Omar Ramadan},
  title  = {Subquadratic Attention for Minute-Scale Video Generation},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/oramada/subquadratic-video-attention}
}
```
