# Attention benchmarks

[Run the GPU benchmark](../docs/kernels.md#measure-runtime-and-peak-memory) for P128, motion, hierarchy and dense SDPA.

## CPU scaling

The [recorded run](cpu.json) measures the public PyTorch implementations on synthetic inputs.
Every operator receives the same full query, key and value tensors at a given length.
The plot shows the median of five timed calls after one warm-up. Shading spans the fastest
and slowest call. The memory panel shows each process's maximum resident set size (RSS).

![Time and peak resident memory for three attention operators at eight sequence lengths](../docs/assets/scaling.png)

### Protocol

- Apple M4 Pro, four PyTorch CPU threads, Python 3.12.12 and PyTorch 2.16.0.
- One clip, one head, 32 channels, FP32, grid `(N / 64, 8, 8)`, seed 2026.
- Each of the 24 size and operator pairs runs in a fresh process. The timer covers a full
  forward call, including index construction, tree construction, routing and reduction as
  applicable. Imports, model initialization and random input allocation are outside the timer.
- RSS includes Python, PyTorch, inputs, model parameters, warm-up and allocator caches.
  The script converts macOS bytes or Linux KiB to MiB. It does not measure GPU memory.
- **Dense** uses PyTorch's scaled dot-product attention with its default CPU backend.
- **Motion** uses an untrained adapter, 32 identity channels, 32 hidden channels,
  rank 16, at most four groups, 64 routed keys and a final cap of 64.
- **Hierarchical** uses 32 prototypes, four probes, 32 keys per leaf, a four-path beam,
  32 individual keys, depths 3–9 and up to 16 splits per level.
- Both reference operators process 128 queries per chunk. Their budgets stay fixed as
  the number of latent times grows.

These are reduced settings for full-query CPU runs. The benchmark compares computation
at the listed budgets. It does not match output quality or reproduce the paper's generation
times. Run-to-run variation, hardware, thread scheduling and library versions affect results.

## Repeat on macOS or Linux

From the repository root, with a virtual environment active, run

```bash
python -m pip install -e ".[plots]"
python benchmarks/scale.py --output scaling.json
python benchmarks/plot.py scaling.json scaling.png
```

The first script records every timed sample, including the slowest, and the environment.
The second can also redraw the stored measurements with `benchmarks/cpu.json` as input.
