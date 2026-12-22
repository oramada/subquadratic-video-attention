"""Verified LTX-2.5 research weights. Install the optional weights extra for Hub access."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from torch import Tensor

REPO_ID = "SunsetOnCordoba/subquadratic-video-attention-ltx-2.5"
REVISION = "6ad52e390c44017c6bd71608c4a1e3ea6901d9be"
SHA256 = {
    "sites/audio_self.safetensors": "d223f56d288c68586d6e5235dc1660dd52e4436bf3d8efd520be9d6f2f27ac93",
    "sites/audio_text.safetensors": "023fd378f2f5e982b42b23322163553327193d44936a8d576f50b0f2e8ec518c",
    "sites/audio_to_video.safetensors": "6edc78e1bd8f595e3541e948344fbba2d6bd2e9882f6ef4920a98b1fdb22ebbd",
    "sites/video_text.safetensors": "a733715b2e69dd522622a2c6ba66675dfa8b269a79239f63c8ba23c63dc76e41",
    "sites/video_to_audio.safetensors": "9bf7de916b62e065dfd9965f24933e3f4e6218031078542c4bd9f071254c364f",
    "stage1-rank8.safetensors": "5832361b74a73882fdee0772d9ae409a068c23c615537522efadbc4bc46e8651",
    "video-p128.safetensors": "1b2cef649f10fc47ff4a59e8ed60028779f09473d0d17e90ddf6f5d39deb05f7",
    "video-p60.safetensors": "9ea26d7f94d6d1bf5d0433def077e842083ee54f5013979f62a616a8d9b3565f",
    "weights.json": "34fa0d218e9a9770854b5a8ad7fc22fdaf52fff0c56b99f09240d359d6f4ad08",
}
VIDEO_FILES = {"p128": "video-p128.safetensors", "p60": "video-p60.safetensors"}
CHECKPOINTS = {
    **VIDEO_FILES,
    "stage1-rank8": "stage1-rank8.safetensors",
    **{Path(name).stem: name for name in SHA256 if name.startswith("sites/")},
}


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _resolve(filename: str, directory: Path | None) -> Path:
    if directory is not None:
        return directory / filename
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError

    try:
        return Path(hf_hub_download(repo_id=REPO_ID, filename=filename, revision=REVISION))
    except GatedRepoError as exc:
        raise PermissionError(
            f"Accept the terms at https://huggingface.co/{REPO_ID} and run 'hf auth login'."
        ) from exc


def load_checkpoint(
    name: str = "p128", *, directory: Path | None = None
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """Load one CPU state dictionary and its settings from the Hub or a local snapshot.

    The local layout matches the model repository, including weights.json and sites/.
    This function only reads the selected weights. It never loads a pipeline or runs Hub code.
    """
    if name not in CHECKPOINTS:
        raise ValueError(f"Choose a checkpoint from {', '.join(CHECKPOINTS)}")
    from safetensors.torch import load_file

    filename = CHECKPOINTS[name]
    settings = _resolve("weights.json", directory)
    if _digest(settings) != SHA256["weights.json"]:
        raise ValueError("SHA-256 mismatch for weights.json")
    config = json.loads(settings.read_text(encoding="utf-8"))["weights"][filename]
    path = _resolve(filename, directory)
    if _digest(path) != SHA256[filename]:
        raise ValueError(f"SHA-256 mismatch for {filename}")
    return load_file(path, device="cpu"), config


def load_head(
    source: str | Path = "p128", layer: int = 0, head: int = 0
) -> tuple[Tensor, int, tuple[Tensor, Tensor] | None]:
    """Read one FP32 head from p60, p128, or a local video Safetensors file."""
    if layer not in range(48) or head not in range(32):
        raise ValueError("Choose a layer in 0..47 and a head in 0..31")
    from safetensors import safe_open

    if source in VIDEO_FILES:
        filename = VIDEO_FILES[str(source)]
        path = _resolve(filename, None)
        digest = _digest(path)
        if digest != SHA256[filename]:
            raise ValueError(f"SHA-256 mismatch for {filename}")
    else:
        path = Path(source)
        digest = _digest(path)
    if digest == SHA256[VIDEO_FILES["p128"]]:
        probes = 128
    elif digest == SHA256[VIDEO_FILES["p60"]]:
        probes = 60
    else:
        raise ValueError("SHA-256 does not match either released LTX-2.5 video codebook")

    with safe_open(path, framework="pt", device="cpu") as weights:
        prefix = f"layer_{layer:02d}."
        centers = weights.get_slice(prefix + "codebook")[head].float()
        correction = None
        if probes == 128:
            correction = (
                weights.get_slice(prefix + "compression_query_scale")[head].float(),
                weights.get_slice(prefix + "compression_query_bias")[head].float(),
            )
    return centers, probes, correction
