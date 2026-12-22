"""Generate a short MP4 with LTX-2.5 distilled and P128 video self-attention."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import torch

from .checkpoints import load_checkpoint
from .kernels import BACKENDS, resolve_backend
from .ltx25 import P128

BASE_MODEL = "Lightricks/LTX-2.5"
BASE_REVISION = "69ecadd4932572caf956135d41cbcdbd697aa442"
# Only the five split BF16 components needed by the distilled pipeline.
COMPONENTS = {
    "transformer_path": (
        "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
        42018190584,
    ),
    "text_encoder_path": (
        "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
        26263858182,
    ),
    "video_vae_path": ("vae/ltx-2.5-video-vae-bf16.safetensors", 1472223346),
    "audio_vae_path": ("vae/ltx-2.5-audio-vae-bf16.safetensors", 364866540),
    "spatial_upsampler_path": (
        "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
        995778752,
    ),
}
FPS = 24


def download():
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError

    print("Loading verified P128 weights from Hugging Face…", flush=True)
    weights, _ = load_checkpoint("p128")
    paths = {}
    for key, (name, size) in COMPONENTS.items():
        print(f"Loading {name} ({size / 1e9:.2f} GB)…", flush=True)
        try:
            path = hf_hub_download(BASE_MODEL, name, revision=BASE_REVISION)
        except GatedRepoError as exc:
            raise PermissionError(
                f"Request access at https://huggingface.co/{BASE_MODEL} and run 'hf auth login'."
            ) from exc
        if Path(path).stat().st_size != size:
            raise ValueError(
                f"Incomplete cached file {name}. Re-download it with 'hf download --force-download {BASE_MODEL} {name} --revision {BASE_REVISION}'."
            )
        paths[key] = path
    return weights, paths


def device() -> torch.device:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    raise RuntimeError(
        "Rendering requires BF16 CUDA or Apple Silicon MPS. Use --download-only to cache the models without a GPU."
    )


def save_video(video, audio, frames, tiling, output: Path):
    import av
    from ltx_core.model.video_vae import get_video_chunks_number
    from ltx_pipelines.utils.media_io import encode_video

    # Decoding is lazy. Keep incomplete output away from the requested filename.
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        temp = Path(directory) / "render.mp4"
        encode_video(
            video=video,
            audio=audio,
            fps=FPS,
            output_path=str(temp),
            video_chunks_number=get_video_chunks_number(frames, tiling),
        )
        with av.open(str(temp)) as movie:
            if (
                not movie.streams.video
                or movie.streams.video[0].frames != frames
                or not movie.streams.audio
            ):
                raise RuntimeError("Encoded MP4 is missing frames or audio")
        temp.replace(output)


def decode_tiling(target, vae_path, args):
    from ltx_core.model.video_vae import AUTO_TILING
    from ltx_pipelines.utils.helpers import tiling_config_for_vae

    if target.type != "mps":
        return AUTO_TILING
    # The upstream auto planner reports zero available bytes outside CUDA.
    # Limit the tile size so the decoder shares unified memory with the OS.
    available = torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory()
    return tiling_config_for_vae(
        vae_path,
        height=args.height,
        width=args.width,
        num_frames=args.frames,
        device=target,
        free_bytes=max(0, min(available, 8 * 1024**3)),
    )


@torch.inference_mode()
def render(args, target, weights, paths):
    from ltx_pipelines.distilled import DistilledPipeline
    from ltx_pipelines.utils.model_paths import ModelPaths
    from ltx_pipelines.utils.types import OffloadMode

    upsampler = paths["spatial_upsampler_path"]
    model_paths = ModelPaths.from_split(
        **{k: v for k, v in paths.items() if k != "spatial_upsampler_path"}
    )
    pipeline = DistilledPipeline(
        model_paths=model_paths,
        spatial_upsampler_path=upsampler,
        loras=[],
        device=target,
        offload_mode=OffloadMode(args.offload),
    )
    p128 = P128(weights, backend=args.backend)
    p128.install(pipeline)
    print(
        f"Rendering {args.frames} frames at {args.width}x{args.height} on {target} with P128 ({args.backend})…",
        flush=True,
    )
    video, audio, frames, tiling = pipeline(
        prompt=args.prompt,
        seed=args.seed,
        width=args.width,
        height=args.height,
        num_frames=args.frames,
        frame_rate=float(FPS),
        images=[],
        tiling_config=decode_tiling(target, model_paths.video_vae(), args),
    )
    p128.verify()
    if frames != args.frames:
        raise RuntimeError(f"Expected {args.frames} frames, got {frames}")
    print(f"Verified {sum(p128.calls)} P128 calls. Encoding MP4…", flush=True)
    save_video(video, audio, frames, tiling, args.output)
    print(f"Saved {args.output.resolve()}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--backend",
        choices=BACKENDS,
        default="auto",
        help="P128 implementation. Auto prefers Triton on supported NVIDIA GPUs",
    )
    parser.add_argument("--prompt", help="Scene, camera motion and sound")
    parser.add_argument(
        "--output", type=Path, default=Path("video.mp4"), help="Destination MP4"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--width", type=int, default=640, help="Width in pixels, multiple of 64"
    )
    parser.add_argument(
        "--height", type=int, default=384, help="Height in pixels, multiple of 64"
    )
    parser.add_argument("--frames", type=int, default=121, help="Frame count at 24 fps, 8n + 1")
    parser.add_argument(
        "--offload",
        choices=("disk", "cpu", "none"),
        default="disk",
        help="Where to keep inactive transformer blocks",
    )
    parser.add_argument(
        "--download-only", action="store_true", help="Cache all weights and exit"
    )
    args = parser.parse_args(argv)
    if args.download_only:
        return args
    if not args.prompt or not args.prompt.strip():
        parser.error("provide --prompt or use --download-only")
    if args.output.suffix.lower() != ".mp4" or args.output.exists():
        parser.error("choose a new .mp4 filename with --output")
    if any(n < 192 or n % 64 for n in (args.width, args.height)):
        parser.error("width and height must be multiples of 64 and at least 192 pixels")
    if not 9 <= args.frames <= 481 or (args.frames - 1) % 8:
        parser.error("use 8n + 1 frames from 9 to 481, e.g. 25, 121 or 481")
    # Stay inside the exact audio and cross-modal domains of the P128 run.
    if (args.width // 32) * (args.height // 32) * (1 + args.frames // 8) > 24576:
        parser.error("reduce resolution or frame count to fit 24,576 video tokens")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        if not args.download_only:
            target = device()
            args.backend = resolve_backend(target, args.backend)
            if args.backend.startswith("triton"):
                from .kernels.grouped import check_backend

                check_backend(target, cub=args.backend == "triton-cub")
            args.output.parent.mkdir(parents=True, exist_ok=True)
        weights, paths = download()
        if args.download_only:
            print("P128 and LTX-2.5 are cached.")
            return
        render(args, target, weights, paths)
    except ImportError as exc:
        raise SystemExit(
            f"Missing generation dependency ({exc}). Install '.[generate]' or use the uvx command in the README."
        ) from exc
    except (PermissionError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
