# Research kernels

The [video generator](generate.md) runs P128 video self-attention. Motion routing
and hierarchical retrieval are separate experiments with their own entry points.
The public kernels adapt the research code to the reference operators in this repository.

## Choose a backend

| Generator option | Execution |
| --- | --- |
| `--backend auto` | Triton on Linux NVIDIA GPUs with compute capability 8.0 or higher and Triton installed. PyTorch elsewhere, including Apple Silicon. |
| `--backend torch` | Portable PyTorch, with query tiles and a mask over all keys. |
| `--backend triton` | Pack keys by centroid with stable per-head PyTorch sorting. Score the selected groups with Triton. |
| `--backend triton-cub` | Use the same Triton kernels and build the segmented CUDA radix sorter from source. Requires Ninja, a C++ compiler and a matching CUDA toolkit with `nvcc`. |

The generation extra installs the Linux kernel dependencies. Before downloading the
backbone, a GPU render checks a small synthetic BF16 field against the PyTorch
reference. It requires finite results and root mean square error at most 0.01.
Compilation or numerical failures stop the render. Use `--backend torch` explicitly
to run the portable implementation. The first GPU run includes JIT compilation.

## What executes

| Experiment | Implementation | Scope |
| --- | --- | --- |
| [P128 audiovisual study](../results/audiovisual.csv) | [Grouped attention](../src/video_attention/kernels/grouped.py) | Video self-attention in all 48 layers and 11 denoising passes. Other sites retain exact attention inside the generator's length limits. |
| [Grouped execution](../results/execution.csv) | [Histogram grouping and packing](../src/video_attention/kernels/packing.py), [CUDA radix sort](../src/video_attention/kernels/segmented_assignment_sort.cu), [exact attention](../src/video_attention/kernels/exact.py), [partition merge](../src/video_attention/kernels/merge.py), [counted correction](../src/video_attention/kernels/correction.py) | The component table contains recorded research timings. Use the benchmark below to measure the public implementation on your device. |
| [Motion routing](../results/renders.csv) | [Shared group expansion and fused reduction](../src/video_attention/kernels/motion.py) | The PyTorch router ranks groups. Triton expands the IDs and combines routed keys, local neighbors, object slots and memory under one cap. The public benchmark initializes the motion adapter randomly. |
| [Hierarchy and refinement](../results/refinement.csv) | [Indirect scoring and residual reduction](../src/video_attention/kernels/hierarchy.py) | Triton ranks candidate keys without gathering full key vectors for each candidate. The fused reducer handles a common partition with 128 channels, up to 512 selected keys and up to 256 regions. Adaptive splitting and larger reductions use PyTorch. |

P128 assigns keys to 512 centroids per head. A query expands up to 128 groups,
keeping the last group whole when it crosses the 5,000-key target. Unselected
groups contribute their population-weighted means. The merge uses each group's
log partition to normalize individual keys and residual summaries together. A
second attention over all counted means supplies the learned query correction.

The exact kernel reads packed keys for selected groups. Work depends on group
occupancy. An oversized group can exceed the target, so the target alone gives
no worst-case bound on the number of individual scores. The portable operator
evaluates all keys before masking. Neither path guarantees a speedup over dense SDPA.

## Run the operators

From a checkout on Linux with a CUDA build of PyTorch, install
`python -m pip install -e ".[kernels,dev]"`. The following example uses synthetic
inputs and needs no model download.

```python
import torch
from video_attention import MotionAttention, Refinement, SearchConfig, hierarchical_attention

grid = (8, 8, 8)
q, k, v = torch.randn(3, 1, 1, 512, 128, device="cuda")
motion = MotionAttention(128).cuda().eval()
with torch.inference_mode():
    routed = motion(q, k, v, grid, triton=True)
    tree = hierarchical_attention(
        q,
        k,
        v,
        grid,
        triton=True,
        search=SearchConfig(prototypes=16, probes=16, topk=128),
        refinement=Refinement(start_depth=6, max_depth=6),
    )
```

## Measure runtime and peak memory

```bash
python -m pytest -q tests/test_kernels.py
python benchmarks/gpu_attention.py --lengths 512 2048 4096 --repeats 5 --output gpu.json
```

The [benchmark](../benchmarks/gpu_attention.py) runs dense SDPA, P128, motion
and hierarchical retrieval on the same synthetic BF16 field at each length.
It compares each Triton operator with its own PyTorch reference. Each call uses
one head of width 128. The grid is `(N / 64, 8, 8)`. The motion cap is
`min(N, 1536)`. The hierarchy uses 16 prototypes, 16 probes per table, 128
selected keys and a uniform depth-six partition. Both structured operators
include routing and index or state construction in the timed calls.

The JSON records the seed, software versions, GPU, synchronized wall times,
median milliseconds, peak PyTorch allocation, additional bytes above the
pre-call baseline and normalized squared error against each reference.
One warm-up excludes first-use compilation. Memory figures exclude allocations
outside PyTorch. The benchmark covers attention calls only. It cannot recreate
the paper's full renders or establish a hardware-independent speedup.

Use `--pretrained` with the weights extra and Hub access to use P128 layer 0,
head 0 on synthetic activations. Add `--cub` to measure the optional sorter.
To test that extension, run `SVA_TEST_CUB=1 python -m pytest -q tests/test_kernels.py`.

## Validation

Linux CPU CI runs `TRITON_INTERPRET=1 python -m pytest -q tests/test_kernels.py`
for synthetic reference comparisons. The interpreter uses FP32 for these tests.
Triton 3.9's CPU interpreter stores BF16 as unsigned words and its dot product
can operate on those words directly. Use a real NVIDIA GPU for BF16 checks.
Offline compilation checks code generation only. It cannot validate native
execution, the optional CUDA extension, timings or memory use.
