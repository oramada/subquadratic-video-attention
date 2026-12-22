# Generate a video with P128

Use the [one-command example](../README.md#generate-a-video) from any directory.
It installs a Python 3.12 environment through [uv](https://docs.astral.sh/uv/),
fetches the models and writes an MP4 with audio to the current directory.

## First run

1. Sign in to Hugging Face and review the access terms for
   [LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) and
   [P128](https://huggingface.co/SunsetOnCordoba/subquadratic-video-attention-ltx-2.5).
   Accept both before starting the download.
2. Run `uvx --from huggingface_hub hf auth login` once, or provide a read token via
   `HF_TOKEN`. A fine-grained token needs read access to both gated models.
3. Use a BF16-capable CUDA GPU or Apple Silicon with MPS. Allow at least 72 GB for
   model files, plus space for Python packages, temporary downloads and the output.
   An SSD helps because the default streams weights from disk on every pass.

The default Hugging Face cache is under `~/.cache/huggingface`. To move the model files
to a larger disk, set `HF_HUB_CACHE` before the first run. Reuse that setting for later
runs. The command checks access to P128 first and verifies its SHA-256. It fetches
only the five required LTX files from a pinned revision and checks their sizes.
Run the same command again after a network interruption to reuse completed downloads.

## From a checkout

If you already cloned this repository, run this at its root.

```bash
uvx --no-sources --python 3.12 --from '.[generate]' sva-generate --prompt "A moon jellyfish pulses in clear blue water. Soft underwater ambience." --output jellyfish.mp4
```

For a persistent Python 3.12 environment, install once with
`python -m pip install -e ".[generate]"`. You can then run the shorter commands below.
The uvx examples use `--no-sources` so the upstream development CUDA index does
not override the standard PyTorch wheels on macOS.

```bash
sva-generate --download-only
sva-generate --prompt "A brass pocket watch ticks in the morning light." --seed 7 --output watch.mp4
```

| Option | Default | How to use it |
| --- | --- | --- |
| `--prompt` | Required for rendering | Describe a scene, motion and sounds. |
| `--output` | `video.mp4` | Choose a new filename ending in `.mp4`. Existing files are protected. |
| `--frames` | 121 | Use 8n + 1 frames at 24 fps, from 9 through 481. Try 25 for a short test. |
| `--width`, `--height` | 640, 384 | Use multiples of 64, at least 192 pixels per side. |
| `--seed` | 42 | Fix the initial noise. Results may vary across devices. |
| `--backend` | `auto` | [Select PyTorch, Triton or Triton with CUDA radix sorting](kernels.md). |
| `--offload` | `disk` | Use `cpu` with ample system RAM or `none` when the full transformer and activations fit on the GPU. |
| `--download-only` | Off | Cache the required files and exit. Works without a GPU. |

If the GPU runs out of memory, keep disk offloading and try
`--frames 25 --width 384 --height 256`. If access is denied, check that both model
pages and the token belong to the same account. Use `hf auth whoami` to check the account.

## What runs

The [generator](../src/video_attention/generate.py) uses Lightricks'
[distilled pipeline](https://github.com/Lightricks/LTX-2/blob/fd4ded7f2d88d3da713abcdd4ad41ecc4a9314ca/packages/ltx-pipelines/src/ltx_pipelines/distilled.py).
It loads the [BF16 transformer, Gemma text encoder, spatial upsampler and two VAEs](https://huggingface.co/Lightricks/LTX-2.5/tree/69ecadd4932572caf956135d41cbcdbd697aa442),
plus [video-p128.safetensors and weights.json](https://huggingface.co/SunsetOnCordoba/subquadratic-video-attention-ltx-2.5/tree/6ad52e390c44017c6bd71608c4a1e3ea6901d9be).

[Grouped attention](../src/video_attention/ltx25.py) replaces video self-attention after
rotary embeddings and before gating. It uses each head's trained codebook and query
correction. The generator checks for 11 calls in each of 48 layers across both stages
before saving. It also checks the MP4 frame count and audio stream.

The other five attention sites use LTX's exact attention. The frame limit keeps audio
within 512 latent tokens. The video limit is
`(width / 32) × (height / 32) × (1 + (frames − 1) / 8) ≤ 24,576`.
These limits keep cross-modal attention inside the measured short-clip regime.
The overflow adapters, P60 baseline and experimental five-call LoRA are unused.

Linux NVIDIA GPUs with compute capability 8.0 or higher use [Triton kernels](kernels.md)
when available. The portable PyTorch path scores all keys in each tile before masking,
so its arithmetic remains quadratic. The paper's recorded timings and the separate
[minute-long demo clips](demo.md) describe different experiments.
