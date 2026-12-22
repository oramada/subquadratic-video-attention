# Subquadratic Attention for Minute-Scale Video Generation

**Omar Ramadan · Sam Siavoshian** &nbsp; · &nbsp; December 2026

| Lighthouse | Cherry blossoms | Jellyfish |
| :---: | :---: | :---: |
| <picture><source type="image/avif" srcset="docs/assets/lighthouse.avif"><img src="docs/assets/lighthouse.webp" alt="A walker approaches a lighthouse on the coast" width="400"></picture> | <picture><source type="image/avif" srcset="docs/assets/blossoms.avif"><img src="docs/assets/blossoms.webp" alt="A walk under cherry blossoms with a mountain in the distance" width="400"></picture> | <picture><source type="image/avif" srcset="docs/assets/jellyfish.avif"><img src="docs/assets/jellyfish.webp" alt="A jellyfish drifts past stone arches and over the water" width="400"></picture> |

[**Download the synchronized 60-second MP4**](https://github.com/oramada/subquadratic-video-attention/releases/download/v0.2.0/synchronized.mp4) · [About the clips](docs/demo.md) · [Quickstart](#quickstart) · [CPU benchmarks](#cpu-scaling) · [Citation](#citation)

A one-minute shot at 640 × 384 produces 43,440 latent tokens in the paper's transformer.
How can each query use the entire shot without scoring all 1.89 billion pairs per head?
This repository implements two approaches in PyTorch. The three one-minute loops above are
qualitative examples. The measurements below come from separate experiments.

## Two ways to use the full shot

![Motion routing shares assignments between tracking and pooling. Hierarchical attention removes selected keys from a space–time tree before refining it.](docs/assets/architecture.svg)

**[Motion routing](src/video_attention/motion.py)** uses two inferred object tracks to find
individual observations and to pool appearance across frames. Every head shares the route.

**[Hierarchical attention](src/video_attention/hierarchical.py)** retrieves keys with a
[content index](src/video_attention/index.py). After those keys are removed from the
[space–time tree](src/video_attention/geometry.py), each query chooses which remaining
regions to refine. Every key contributes exactly once.

## Results from the paper

| Experiment | Result | What was held fixed |
| --- | --- | --- |
| [Two-minute train shot](results/renders.csv) | **32.5% less time** · 8,676 s → 5,860 s | Same sparse checkpoint, prompt and seed. Routing and two object pools changed together. Subject motion was limited. |
| [Adaptive refinement](results/refinement.csv) | **70.4% lower NMSE** · 0.04807 → 0.01425 | Same 12 recorded queries, 1,536 individual keys and at most 5,632 final terms. Intermediate work can differ. |
| [Exact ranking](results/oracle.csv) | **19.5× lower NMSE** · 0.15878 → 0.00816 | Same 3,072 highest-scoring keys per head. The second run added 256 summaries. |

The hierarchical model also completed a one-minute lighthouse shot on a different scene.
The two generations do not provide a head-to-head timing comparison. NMSE is total squared
output error divided by total squared reference magnitude.

[Method and equations](docs/methods.md) · [14 measurement tables](results/README.md) · [Software release](https://github.com/oramada/subquadratic-video-attention/releases/tag/v0.2.0)

## Quickstart

Use Python 3.10 or newer and PyTorch 2.4 or newer. No pretrained weights or GPU are required.

```bash
git clone https://github.com/oramada/subquadratic-video-attention.git
cd subquadratic-video-attention
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m fixtures.experiment
```

The [portable tensor sample](fixtures/README.md) includes synthetic queries, keys, values,
fixed selections and independently computed outputs. The check should report NMSE **0.003614**
for uniform summaries and **0.001161** for adaptive refinement. Both use at most 160 terms.
The sample checks the method on public inputs. It is independent of the private 12-query study.

```bash
python examples/compare.py                        # Hold the selected keys fixed
python examples/compare.py --profile minute       # 12 synthetic queries, 43,440 keys
python examples/compare.py --profile two-minutes  # 12 synthetic queries, 86,640 keys
python examples/motion.py                         # Fit a toy two-object crossing
python results/check.py                           # Recompute ratios from recorded tables
python -m pytest -q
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

## LTX-2 integration

```bash
python -m pip install -e ".[integration]"
python examples/ltx2.py
```

The [offline example](examples/ltx2.py) swaps the video self-attention processor in a small,
randomly initialized Diffusers LTX-2 transformer. It keeps the original projections, rotary
encoding, head gates, audio attention and cross-attention. It checks dense parity, runs each
operator, then restores the original processor. The example supports unmasked, unperturbed
video self-attention. It tests the model interface without generating a video.

The motion adapter starts untrained. The private checkpoints, full activation banks, training
clips, optimized GPU kernels and diffusion pipeline are outside this code release.

## CPU scaling

![Median forward time and peak resident memory for dense, motion and hierarchical attention](docs/assets/scaling.png)

Each point uses **all queries** on a synthetic, single-head field with 32 channels.
At 65,536 tokens on an Apple M4 Pro, motion took 604 ms, dense PyTorch attention took
747 ms and hierarchical attention took 4,459 ms. Dense attention was faster at every
smaller size tested and used less peak process memory throughout. These CPU measurements
use reduced budgets and do not compare output quality.

[Protocol and commands](benchmarks/README.md) · [All 120 timed samples](benchmarks/cpu.json) · [Benchmark script](benchmarks/scale.py)

## Citation

```bibtex
@misc{ramadanSiavoshian2026subquadratic,
  author = {Omar Ramadan and Sam Siavoshian},
  title  = {Subquadratic Attention for Minute-Scale Video Generation},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/oramada/subquadratic-video-attention}
}
```

[![Tests](https://github.com/oramada/subquadratic-video-attention/actions/workflows/test.yml/badge.svg)](https://github.com/oramada/subquadratic-video-attention/actions/workflows/test.yml)
