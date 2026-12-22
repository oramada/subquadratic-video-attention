# Python API

## Pretrained weights

Install the optional dependencies with `python -m pip install -e ".[weights]"` and follow
the [access instructions](../README.md#ltx-25-checkpoints). The loader uses a pinned
Hugging Face revision and checks each file against its SHA-256 digest.

```python
from video_attention.checkpoints import load_checkpoint, load_head

state, settings = load_checkpoint("p128")
assert state["layer_00.codebook"].shape == (32, 512, 128)
assert settings["probes"] == 128

centers, probes, correction = load_head("p128", layer=0, head=0)
assert centers.shape == (512, 128)
```

`load_checkpoint` returns a CPU state dictionary and the settings for one file.
Choose `p60`, `p128`, `stage1-rank8`, `audio_self`, `audio_text`, `video_text`,
`audio_to_video` or `video_to_audio`. The five site adapters and stage-one LoRA
require their matching inference modules. The public example exercises video attention only.

`load_head` reads one head as FP32. Layers run from 0 to 47 and heads from 0 to 31.
The third return value holds the query scale and bias for P128 and is `None` for P60.

### Local files

For a snapshot, preserve the [Hub directory layout](https://huggingface.co/SunsetOnCordoba/subquadratic-video-attention-ltx-2.5/tree/main) with `weights.json` at the root
and site files in `sites/`. For one video head, the Safetensors file alone suffices.

```python
from pathlib import Path
from video_attention.checkpoints import load_checkpoint, load_head

state, settings = load_checkpoint("audio_self", directory=Path("weights"))
centers, probes, correction = load_head(Path("weights/video-p60.safetensors"))
```

## Use the operators

The tensor layout is `[batch, heads, tokens, channels]`. Flatten the latent grid in
`(time, height, width)` order with width varying fastest. This example uses small budgets.
[Method notes](methods.md) give the paper settings and the meaning of each budget.

```python
import torch
from video_attention import (
    MotionAttention,
    MotionConfig,
    Refinement,
    SearchConfig,
    hierarchical_attention,
)

torch.manual_seed(7)
grid = (8, 4, 8)
q, k, v = torch.randn(3, 1, 2, 256, 32)
motion = MotionAttention(head_dim=32, config=MotionConfig(routed_keys=32, cap=48))

with torch.inference_mode():
    routed = motion(q, k, v, grid)
    hierarchical = hierarchical_attention(
        q,
        k,
        v,
        grid,
        search=SearchConfig(topk=16, prototypes=8, probes=2, leaf_capacity=8),
        refinement=Refinement(start_depth=2, max_depth=7, splits=8),
    )

assert routed.shape == hierarchical.shape == v.shape
```

For a fixed-support experiment, pass `selected=` with distinct key indices per query.
This bypasses content search so you can change refinement alone. See the
[worked example](methods.md#one-split) and [tests](../tests/test_hierarchical.py).
