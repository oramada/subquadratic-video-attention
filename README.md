<p align="center">
  <img src="docs/assets/banner.png" width="100%" alt="Subquadratic Video Attention — a jellyfish swims through a spiral of video frames">
</p>

<p align="center">
  <strong>Subquadratic Attention for Minute-Scale Video Generation</strong><br>
  Omar Ramadan · Sam Siavoshian · December 2026
</p>

<p align="center">
  <a href="https://github.com/oramada/subquadratic-video-attention/releases/tag/v0.4.0"><img src="https://img.shields.io/badge/version-0.4.0-075985" alt="Release v0.4.0"></a>
  <a href="https://huggingface.co/SunsetOnCordoba/subquadratic-video-attention-ltx-2.5"><img src="https://img.shields.io/badge/Hugging%20Face-weights-007e80" alt="Hugging Face weights"></a>
  <a href="https://github.com/oramada/subquadratic-video-attention/actions/workflows/test.yml"><img src="https://github.com/oramada/subquadratic-video-attention/actions/workflows/test.yml/badge.svg" alt="Tests"></a>
</p>

**How can a video model look back across an entire minute?** At 640 × 384, the transformer
processes 43,440 tokens per shot. Dense attention scores 1.89 billion pairs per head.
These PyTorch examples explore two ways to keep the whole shot in view while scoring fewer pairs.

[Generate a video](#generate-a-video) · [Research kernels](docs/kernels.md) · [Try it on CPU](#quickstart) · [Load pretrained weights](#ltx-25-checkpoints) · [Results](#results-from-the-paper) · [Documentation](docs/README.md) · [Citation](#citation)

| Lighthouse | Cherry blossoms | Jellyfish |
| :---: | :---: | :---: |
| <picture><source type="image/avif" srcset="docs/assets/lighthouse.avif"><img src="docs/assets/lighthouse.webp" alt="A walker approaches a lighthouse on the coast" width="400"></picture> | <picture><source type="image/avif" srcset="docs/assets/blossoms.avif"><img src="docs/assets/blossoms.webp" alt="A walk under cherry blossoms with a mountain in the distance" width="400"></picture> | <picture><source type="image/avif" srcset="docs/assets/jellyfish.avif"><img src="docs/assets/jellyfish.webp" alt="A jellyfish drifts past stone arches and over the water" width="400"></picture> |

[**Watch the synchronized 60-second MP4**](https://github.com/oramada/subquadratic-video-attention/releases/download/v0.2.0/synchronized.mp4) · [About the clips](docs/demo.md)

The three loops illustrate continuous shots. The measurements below come from separate experiments.

## Generate a video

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

## Results from the paper

| Experiment | Result | What was held fixed |
| --- | --- | --- |
| [Two-minute train shot](results/renders.csv) | **32.5% less time** · 8,676 s → 5,860 s | Same sparse checkpoint, prompt and seed. Routing and two object pools changed together. Subject motion was limited. |
| [Adaptive refinement](results/refinement.csv) | **70.4% lower NMSE** · 0.04807 → 0.01425 | Same 12 recorded queries, 1,536 individual keys and at most 5,632 final terms. Intermediate work can differ. |
| [Exact ranking](results/oracle.csv) | **19.5× lower NMSE** · 0.15878 → 0.00816 | Same 3,072 highest-scoring keys per head. The second run added 256 summaries. |

The hierarchical model completed a separate one-minute lighthouse shot. The scenes differ,
so their timings cannot be compared directly. NMSE divides the total squared output error
by the total squared magnitude of the reference.

[Method and equations](docs/methods.md) · [14 measurement tables](results/README.md) · [Release v0.4.0](https://github.com/oramada/subquadratic-video-attention/releases/tag/v0.4.0)

## Quickstart

Run the [synthetic comparison](fixtures/README.md) on CPU with Python 3.10 or newer.

```bash
git clone https://github.com/oramada/subquadratic-video-attention.git
cd subquadratic-video-attention
python -m pip install -e ".[dev]"
python -m fixtures.experiment
```

With at most 160 terms, the uniform summaries should give NMSE **0.003614** and adaptive
refinement **0.001161**. The fixture includes its own inputs and expected outputs.

[More examples](docs/GETTING_STARTED.md) · [Python API](docs/API.md) · [CPU benchmarks](#cpu-scaling)

## LTX-2.5 checkpoints

[**Get the weights on Hugging Face**](https://huggingface.co/SunsetOnCordoba/subquadratic-video-attention-ltx-2.5) · [All files](https://huggingface.co/SunsetOnCordoba/subquadratic-video-attention-ltx-2.5/tree/6ad52e390c44017c6bd71608c4a1e3ea6901d9be) · [Loader](src/video_attention/checkpoints.py)

The [audiovisual study](results/audiovisual.csv) uses grouped attention inside a frozen
LTX-2.5 transformer. The checkpoints below have a different layout from the motion and
hierarchical operators. Sign in and accept the terms on the model page before downloading.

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

## Two ways to use the full shot

![Motion routing shares assignments between tracking and pooling. Hierarchical attention removes selected keys from a space–time tree before refining it.](docs/assets/architecture.svg)

**[Motion routing](src/video_attention/motion.py)** uses two inferred object tracks to find
individual observations and to pool appearance across frames. Every head shares the route.

**[Hierarchical attention](src/video_attention/hierarchical.py)** retrieves keys with a
[content index](src/video_attention/index.py). After those keys are removed from the
[space–time tree](src/video_attention/geometry.py), each query chooses which remaining
regions to refine. Every key contributes exactly once.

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

[Documentation](docs/README.md) · [Examples](examples/) · [Changelog](CHANGELOG.md) · [Report an issue](https://github.com/oramada/subquadratic-video-attention/issues)
