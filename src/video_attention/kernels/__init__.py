"""Optional research kernels. Importing the reference operators never imports Triton."""

import sys
from importlib.util import find_spec

import torch

BACKENDS = ("auto", "torch", "triton", "triton-cub")


def resolve_backend(device: torch.device, backend: str = "auto") -> str:
    """Prefer Triton on Linux NVIDIA GPUs with native BF16 tensor cores."""
    if backend not in BACKENDS:
        raise ValueError(f"Choose a backend from {BACKENDS}")
    if backend == "torch":
        return backend
    supported = (
        device.type == "cuda"
        and sys.platform == "linux"
        and torch.version.cuda is not None
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability(device)[0] >= 8
        and find_spec("triton") is not None
    )
    if backend == "auto":
        return "triton" if supported else "torch"
    if not supported:
        raise RuntimeError("Triton requires Linux, CUDA, SM80 or newer and the kernels extra")
    return backend


def require_triton(query: torch.Tensor) -> None:
    resolve_backend(query.device, "triton")
    if torch.is_grad_enabled():
        raise ValueError("Research kernels require inference mode")
