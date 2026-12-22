# Changelog

## [v0.3.0](https://github.com/oramada/subquadratic-video-attention/releases/tag/v0.3.0)

- Load eight [LTX-2.5 research checkpoints](https://huggingface.co/SunsetOnCordoba/subquadratic-video-attention-ltx-2.5) from a pinned Hub revision or a local snapshot. The loader verifies SHA-256 before reading the tensors.
- Run one video attention head with the P60 baseline or the P128 correction on CPU.
- Find the [getting started guide](docs/GETTING_STARTED.md), [Python API](docs/API.md) and [recorded measurements](results/README.md) in the [documentation index](docs/README.md).

## [v0.2.0](https://github.com/oramada/subquadratic-video-attention/releases/tag/v0.2.0)

- Added the synchronized 60-second demo, architecture diagram, CPU benchmarks, reproducible tensor experiment and offline Diffusers integration.
