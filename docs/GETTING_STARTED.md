# Getting started

Run these commands in a terminal. On Windows, use `.venv\Scripts\activate` to activate the environment.

[Generate a video with P128](generate.md) or run the CPU examples below.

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

The [portable tensor sample](../fixtures/README.md) includes synthetic queries, keys, values,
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

## Run a pretrained video head

See the [model downloads and instructions](../README.md#ltx-25-checkpoints). For the offline path, use the [checkpoint API](API.md#pretrained-weights).

## LTX-2 integration

```bash
python -m pip install -e ".[integration]"
python examples/ltx2.py
```

The [offline example](../examples/ltx2.py) swaps the video self-attention processor in a small,
randomly initialized Diffusers LTX-2 transformer. It keeps the original projections, rotary
encoding, head gates, audio attention and cross-attention. It checks dense parity, runs each
operator, then restores the original processor. The example supports unmasked, unperturbed
video self-attention. It tests the model interface without generating a video.

The motion adapter in this example starts untrained.
