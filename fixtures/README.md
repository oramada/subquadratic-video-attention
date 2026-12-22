# Fixed-support attention experiment

[attention.npz](attention.npz) contains synthetic arrays generated from smooth spatial and
temporal features, a moving region and noise. The file contains no model weights, recorded
activations or video frames. Load it with `numpy.load(path, allow_pickle=False)`.

| Array | Shape | Meaning |
| --- | --- | --- |
| `grid` | 3 | 16 latent times × 8 rows × 8 columns, flattened with x varying fastest |
| `q` | 12 × 16 | Sampled queries for a single head |
| `k`, `v` | 1,024 × 16 each | Keys and values for the full grid |
| `selected` | 12 × 32 | Zero-based indices of the largest 32 dense logits per query |
| `dense`, `uniform`, `adaptive` | 12 × 16 each | Expected outputs in float64 |

Run `python -m fixtures.experiment` from the repository root after installing the development
dependencies. The script checks the dense output against PyTorch SDPA, then compares the
public reduction to [direct enumeration](reference.py) with absolute and relative tolerances
of 1e-10. The latter explicitly rescans residual tokens instead of subtracting stored statistics.

| Policy | Maximum terms | Mean cosine | NMSE |
| --- | ---: | ---: | ---: |
| Uniform, depth 7 | 160 | 0.998893 | 0.003614 |
| Adaptive, depths 3–9, 24 splits per level | 160 | 0.999546 | 0.001161 |

Both use the same 32 selected keys and at most 128 summaries. The exact ranking deliberately
isolates the approximation of the remaining keys. This test exercises a small synthetic
case. The paper's [recorded comparison](../results/refinement.csv) used a learned selector
with 1,536 individual keys on different, private inputs.

To generate and check a fresh file, run `python -m fixtures.experiment --generate sample.npz`.
The distributed arrays are the reference for cross-platform comparison.
