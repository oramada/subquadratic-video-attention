# Measurements from the paper

These 14 tables contain selected measurements from the December 2026 paper. Run
`python results/check.py` from the repository root to recompute selected comparisons. The script
uses the Python standard library. It reads recorded measurements and performs arithmetic only.

| Table | Population or comparison |
| --- | --- |
| [renders](renders.csv) | Three 120-second train generations with seed 7777. Control and motion use the same sparse base checkpoint. The third row uses the expanded adapter after 100 updates. |
| [refinement](refinement.csv) | Two queries in each of six layers. All rows reuse 1,536 selected keys per query from the learned selector. Width includes the selected keys and terminal summaries. |
| [layers](layers.csv) | 256 sampled queries per layer in six layers, each against all 86,640 keys. |
| [temporal](temporal.csv) | The same 1,536 queries grouped by query time. The 40–50 second interval exceeds 0.02 before rounding. |
| [layout](layout.csv) | Flat and video-grid partitions at three fixed support sizes with 2,048 cells. |
| [controlled](controlled.csv) | Two-object assignment accuracy on five held-out synthetic crossings at each noise level. |
| [calibration](calibration.csv) | Expanded adapter before and after 100 optimization steps. |
| [descriptors](descriptors.csv) | Routing features on 16 fields with two sampled queries per field. |
| [oracle](oracle.csv) | Exact ranking, alternative support policies and estimates of the residual. A dash marks an unavailable measurement. |
| [ladder](ladder.csv) | Matched dense and oracle runs at three clip lengths. |
| [support](support.csv) | Twelve support and residual budgets at 97 frames, plus two 241-frame checks. |
| [regional](regional.csv) | 97-frame denoising runs with an intervention in layers 0–39 of the last three passes. |
| [execution](execution.csv) | Component medians for grouped execution in layer 5, in seconds. |
| [audiovisual](audiovisual.csv) | Separate five- and twenty-second audiovisual experiments. |

## Table 10 correction

The paper notes that the public CSV omitted the mass-only result at 5,632 terms.
The [original CSV at v0.4.0](https://github.com/oramada/subquadratic-video-attention/blob/v0.4.0/results/refinement.csv)
has seven rows. The [current CSV](refinement.csv) includes all eight. We recovered
the missing aggregate from the recorded experiment at depth 16 with up to 512 splits per
level. It rounds to cosine **0.99298** and NMSE **0.01603**.

On the same 12 development queries at that width, ranking regions by attention
mass alone accounts for **94.7%** of the total NMSE decrease from uniform grouping
to mass times variance. Adding variance reduces the remaining error by **11.1%**
relative to mass alone. The larger panels evaluated only one policy each.

## Interpreting the comparisons

The train comparison changes routing and two appearance slots together. It is one matched pair.
The one-minute lighthouse generation used the hierarchical operator on a different scene. The
12-query refinement comparison holds the final width fixed while intermediate work can differ.
The two-minute attention panels measure sampled layer outputs. None of the tables establish
end-to-end speed relative to dense attention on the minute-scale shots.

NMSE is the ratio of total squared error to total squared reference magnitude. Pooling rows
requires the reference energies. Averaging the per-row ratios does not in general recover the
pooled result. The public tables contain aggregate measurements and omit the underlying activations.
