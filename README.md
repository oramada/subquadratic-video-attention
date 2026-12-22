<p align="center">
  <img src="docs/assets/banner.png" width="100%" alt="Subquadratic Video Attention — a jellyfish swims through a spiral of video frames">
</p>

<p align="center">
  <strong>Beyond Top-K: Adaptive Spatiotemporal Summaries for Long-Video Attention</strong><br>
  Omar Ramadan (<a href="https://x.com/cordobasunset" title="@cordobasunset on X">X</a> · <a href="https://orcid.org/0009-0005-7446-7062" title="ORCID iD 0009-0005-7446-7062">ORCID</a>) · Sam Siavoshian · December 2026
</p>

<p align="center">
  <a href="https://github.com/oramada/subquadratic-video-attention/blob/main/paper/beyond-top-k.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b45309" alt="Read the paper (PDF)"></a>
  <a href="https://github.com/oramada/subquadratic-video-attention/releases/tag/v0.4.0"><img src="https://img.shields.io/badge/version-0.4.0-075985" alt="Release v0.4.0"></a>
  <a href="https://huggingface.co/SunsetOnCordoba/subquadratic-video-attention-ltx-2.5"><img src="https://img.shields.io/badge/Hugging%20Face-weights-007e80" alt="Hugging Face weights"></a>
  <a href="https://github.com/oramada/subquadratic-video-attention/actions/workflows/test.yml"><img src="https://github.com/oramada/subquadratic-video-attention/actions/workflows/test.yml/badge.svg" alt="Tests"></a>
</p>

**What does top‑K attention leave out?** In the lighthouse clip, a query on the
walker’s coat near the end might find a strong match in the first frame. Thousands
of weaker matches along the coast could also shape the answer.

Our method keeps individual matches and lets each query decide how much detail to
preserve elsewhere in space and time. In a two-minute video experiment, we held
the top 3,072 matches fixed. Summarizing the remaining keys instead of dropping
them **reduced attention error by a factor of 19.5**.

[Results](#results-from-the-paper) · [How it works](#how-it-works) · [Try the hierarchy](#quickstart) · [Generate a video](#generate-a-video) · [Research kernels](docs/kernels.md) · [Citation](#citation)

| Lighthouse | Cherry blossoms | Jellyfish |
| :---: | :---: | :---: |
| <picture><source type="image/avif" srcset="docs/assets/lighthouse.avif"><img src="docs/assets/lighthouse.webp" alt="A walker recedes along a coastal path as the shoreline comes into view" width="400"></picture> | <picture><source type="image/avif" srcset="docs/assets/blossoms.avif"><img src="docs/assets/blossoms.webp" alt="A walk under cherry blossoms with a mountain in the distance" width="400"></picture> | <picture><source type="image/avif" srcset="docs/assets/jellyfish.avif"><img src="docs/assets/jellyfish.webp" alt="A jellyfish drifts past stone arches and over the water" width="400"></picture> |

[**Watch the synchronized 60-second MP4**](https://github.com/oramada/subquadratic-video-attention/releases/download/v0.2.0/synchronized.mp4) · [About the clips](docs/demo.md)

These are the three one-minute scenes in Figure 1. The measurements below come from separate experiments.

## Results from the paper

In the frozen **LTX-2.3** transformer at 640 × 384, extending a shot from one minute
to two increases the number of query–key pairs per head per layer from 1.89 billion
to 7.51 billion. Of those, 3.75 billion connect the two minutes.

For Figure 4, we [ranked all 86,640 keys](results/oracle.csv) in each head at
2,304 sampled query positions across 48 layers.
Keeping only the top 3,072 gave a normalized mean squared error (NMSE) of **0.15878**
against dense attention. Adding 256 block summaries for the other 83,568 keys
brought it down to **0.00816**.

![Exact ranking on two-minute video. With 256 summaries, attention NMSE is 0.00816 for 3,072 keys, 0.01475 for 1,536 and 0.03058 for 512. Omitting all summaries at 3,072 keys gives 0.15878.](docs/assets/top-k-error.svg)

Even **512 keys and 256 summaries** gave 5.2× lower error than 3,072 keys alone,
using a quarter as many terms in the final sum. All four rows used exhaustive search.
The errors pool matches at all distances, so they cannot tell us how much the
cross-minute pairs contributed. Run [`python results/check.py`](results/check.py)
to recompute both ratios from the released table.

## How it works

Each query makes two decisions. A [content index](src/video_attention/index.py)
finds individual matches anywhere in the shot. A [space–time tree](src/video_attention/geometry.py)
lets the query choose how finely to summarize the rest. It prioritizes regions
where the estimated attention weight is large and match scores vary widely.

![One query retrieves keys 2 and 9 from twelve keys. Region A splits into groups {1, 3} and {4, 5, 6}. Region B keeps {7, 8, 10, 11, 12} together.](docs/assets/one-query.svg)

In Figure 3, the query keeps keys 2 and 9 individually and removes them from the
regional sums. It splits region A and leaves B together. Each group contributes
its mean value and its mean score plus the log of its size. [One softmax](src/video_attention/hierarchical.py)
combines the five terms. Every key contributes exactly once.

With a fixed partition, these weights minimize reverse KL divergence to dense attention
among distributions that assign equal weight within each group. With balanced construction,
fixed budgets and fixed head width, the **recursive** method takes **O(N log N)** work
per layer. At those fixed budgets, synthetic NMSE rose from **0.04162** at one
minute to **0.14777** at four minutes (Table 8).

## From attention outputs to generated video

| Experiment | Finding |
| --- | --- |
| Two-minute recording across 48 layers | A flat, balanced index retrieved 512 keys per query. At most 2,304 summaries represented the other 86,128 keys. Across 12,288 queries, NMSE was **0.01138** and cosine similarity was **0.99338**. |
| [Adaptive refinement](results/README.md#table-10-correction) | On 12 development queries with the same 1,536 selected keys and a cap of 5,632 terms, NMSE was **0.04807** for uniform grouping, **0.01603** for mass alone and **0.01425** for mass times variance. |
| [97-frame generation](results/regional.csv) | Changing the summary rule and budget in 120 of 528 calls raised frame SSIM from **0.90788 to 0.98404** against a fully dense run with the same initial noise. |
| One-minute generation | The **1,441-frame** run was configured to include all 181 latent time steps at each update. It demonstrates feasibility. No per-call trace or matched dense video was available. |

**Runtime depends on the workload.** On 48 sampled CPU queries at four minutes,
the hierarchy took 5.574 s including index construction, versus 0.100 s for dense
attention (Table 6). On an H200, fusing the refinement kernel reduced its time
from 809.9 to 250.2 ms for 512 queries (Table 7). Both GPU timings use the hierarchy.
The paper reports no matched full-layer speedup over FlashAttention.
The [motion-routing experiment](results/renders.csv) in Appendix E compares a
separate model with its sparse control.

[Method and equations](docs/methods.md) · [Measurement tables](results/README.md) · [Documentation](docs/README.md)

## Quickstart

Compare uniform and adaptive summaries on a [synthetic input](fixtures/README.md)
with Python 3.10 or newer. This runs on CPU without model downloads.

```bash
git clone https://github.com/oramada/subquadratic-video-attention.git
cd subquadratic-video-attention
python -m pip install -e ".[dev]"
python -m fixtures.experiment
```

With at most 160 terms, the uniform summaries should give NMSE **0.003614** and adaptive
refinement **0.001161**. The fixture includes its own inputs and expected outputs.

[More examples](docs/GETTING_STARTED.md) · [Python API](docs/API.md) · [CPU benchmarks](benchmarks/README.md)

## Generate a video

The public weights are for the [audiovisual experiment](results/audiovisual.csv)
in Appendix C.6 using **P128 grouped attention in LTX-2.5**. For the paper’s
adaptive hierarchy, use the [CPU example](#quickstart). The study’s LTX-2.3
model states and recorded activations remain private.

Run this from any directory with [uv](https://docs.astral.sh/uv/) and a BF16 CUDA GPU
or Apple Silicon. It writes **jellyfish.mp4** with audio, about five seconds at 640 × 384.

**One-time setup** — Accept the terms for [LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5)
and [our P128 weights](https://huggingface.co/SunsetOnCordoba/subquadratic-video-attention-ltx-2.5).
Sign in with `uvx --from huggingface_hub hf auth login` or set `HF_TOKEN`.

```bash
uvx --no-sources --python 3.12 --from 'subquadratic-video-attention[generate] @ git+https://github.com/oramada/subquadratic-video-attention.git' sva-generate --prompt "A translucent jellyfish pulses in deep blue water. Sunlight ripples overhead. Quiet underwater ambience." --output jellyfish.mp4
```

The first run downloads about **71.3 GB** of weights. Later runs reuse the Hugging Face
cache. The generator verifies that P128 ran in all 48 video layers on all 11 passes.
For a shorter test, add `--frames 25 --width 384 --height 256`.

[Generation options, hardware and limits](docs/generate.md) · [P128 implementation](src/video_attention/ltx25.py)

## Research kernels

On supported Linux NVIDIA GPUs, the generator automatically uses Triton for P128.
It checks the kernels against PyTorch before downloading the backbone. Apple Silicon
uses the portable PyTorch path. Select `--backend triton-cub` for the optional CUDA
radix sorter or `--backend torch` to run the reference.

[Kernel and experiment guide](docs/kernels.md) · [Triton and CUDA source](src/video_attention/kernels) · [GPU benchmark](docs/kernels.md#measure-runtime-and-peak-memory) · [Parity tests](tests/test_kernels.py)

## LTX-2.5 checkpoints

[**Get the weights on Hugging Face**](https://huggingface.co/SunsetOnCordoba/subquadratic-video-attention-ltx-2.5) · [All files](https://huggingface.co/SunsetOnCordoba/subquadratic-video-attention-ltx-2.5/tree/6ad52e390c44017c6bd71608c4a1e3ea6901d9be) · [Loader](src/video_attention/checkpoints.py)

<details>
<summary>Checkpoint guide and single-head CPU example</summary>

These checkpoints use a different layout from the hierarchical and motion operators.

| Loader name | Contents |
| --- | --- |
| [`p128`](https://huggingface.co/SunsetOnCordoba/subquadratic-video-attention-ltx-2.5/resolve/6ad52e390c44017c6bd71608c4a1e3ea6901d9be/video-p128.safetensors) | 128-probe video codebooks and query corrections used in the five- and twenty-second comparisons |
| [`p60`](https://huggingface.co/SunsetOnCordoba/subquadratic-video-attention-ltx-2.5/resolve/6ad52e390c44017c6bd71608c4a1e3ea6901d9be/video-p60.safetensors) | 60-probe video baseline |
| [Site adapters](https://huggingface.co/SunsetOnCordoba/subquadratic-video-attention-ltx-2.5/tree/6ad52e390c44017c6bd71608c4a1e3ea6901d9be/sites) | `audio_self`, `audio_text`, `video_text`, `audio_to_video`, `video_to_audio` |
| [`stage1-rank8`](https://huggingface.co/SunsetOnCordoba/subquadratic-video-attention-ltx-2.5/resolve/6ad52e390c44017c6bd71608c4a1e3ea6901d9be/stage1-rank8.safetensors) | Optional LoRA from a separate five-call experiment that failed its automated fidelity test |

Run one pretrained head on CPU from this checkout.

```bash
python -m pip install -e ".[weights]"
hf auth login
python examples/ltx25_codebook.py p128 --layer 0 --head 0
```

The [example](examples/ltx25_codebook.py) downloads only the selected video checkpoint
and checks its SHA-256. Four synthetic queries against 2,048 keys produce an output of shape
`(4, 128)`. Substitute `p60` or a local video Safetensors path to try another file.

The [Python loader](docs/API.md#pretrained-weights) also reads local snapshots. For a complete MP4,
use the [generation command](#generate-a-video) above.

</details>

## Citation

[Download the paper (PDF, 26 pages)](https://raw.githubusercontent.com/oramada/subquadratic-video-attention/main/paper/beyond-top-k.pdf)

```bibtex
@misc{ramadanSiavoshian2026beyondtopk,
  author = {Omar Ramadan and Sam Siavoshian},
  title  = {Beyond {Top-K}: Adaptive Spatiotemporal Summaries for Long-Video Attention},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/oramada/subquadratic-video-attention/blob/main/paper/beyond-top-k.pdf}
}
```

[Documentation](docs/README.md) · [Examples](examples/) · [Changelog](CHANGELOG.md) · [Report an issue](https://github.com/oramada/subquadratic-video-attention/issues)
