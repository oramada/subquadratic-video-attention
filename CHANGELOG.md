# Changelog

## [v0.4.0 · Research kernels](https://github.com/oramada/subquadratic-video-attention/releases/tag/v0.4.0)

- Run P128 with Triton histogram grouping, exact grouped attention, partition merging and counted-centroid correction. The CUDA segmented radix sorter is optional.
- Choose the [backend](docs/kernels.md) automatically or explicitly. Check BF16 parity on the target GPU before rendering.
- Run motion routing and hierarchical retrieval with Triton and compare runtime, peak allocation and numerical error with the [GPU benchmark](benchmarks/gpu_attention.py).

- [Generate an MP4 with audio](docs/generate.md) using the `sva-generate` command. It downloads the distilled LTX-2.5 components and P128 weights from Hugging Face, then checks all 528 video self-attention calls.

## [v0.3.0](https://github.com/oramada/subquadratic-video-attention/releases/tag/v0.3.0)

- Load eight [LTX-2.5 research checkpoints](https://huggingface.co/SunsetOnCordoba/subquadratic-video-attention-ltx-2.5) from a pinned Hub revision or a local snapshot. The loader verifies SHA-256 before reading the tensors.
- Run one video attention head with the P60 baseline or the P128 correction on CPU.
- Find the [getting started guide](docs/GETTING_STARTED.md), [Python API](docs/API.md) and [recorded measurements](results/README.md) in the [documentation index](docs/README.md).

## [v0.2.0](https://github.com/oramada/subquadratic-video-attention/releases/tag/v0.2.0)

- Added the synchronized 60-second demo, architecture diagram, CPU benchmarks, reproducible tensor experiment and offline Diffusers integration.
