"""Compare GPU attention operators on the same synthetic video fields."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from torch.nn.functional import scaled_dot_product_attention

from video_attention import (
    MotionAttention,
    MotionConfig,
    Refinement,
    SearchConfig,
    hierarchical_attention,
)
from video_attention.kernels import resolve_backend
from video_attention.ltx25 import grouped_attention as portable


def measure(fn, repeats):
    # Compile, load extensions and initialize allocator pools outside the timer.
    output = fn()
    if not torch.isfinite(output).all():
        raise RuntimeError("Non-finite warmup output")
    sample = output.float().cpu()
    del output
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        output = fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
        del output
    peak = torch.cuda.max_memory_allocated()
    return sample, {
        "median_ms": statistics.median(times),
        "times_ms": times,
        "peak_allocated_bytes": peak,
        "extra_peak_bytes": peak - baseline,
    }


def cases(length, device, cub, weights):
    from video_attention.kernels.grouped import grouped_attention

    grid = (length // 64, 8, 8)
    q, k, v = torch.randn(3, 1, 1, length, 128, dtype=torch.bfloat16, device=device)
    fields = [t[0] for t in (q, k, v)]
    inputs = [t.float() for t in fields]
    config = MotionConfig(routed_keys=min(1536, length), cap=min(1536, length))
    model = MotionAttention(128, config).to(device).eval()
    search = SearchConfig(prototypes=16, probes=16, topk=128, leaf_capacity=256)
    partition = Refinement(start_depth=6, max_depth=6)

    def motion(fused):
        return model(q, k, v, grid, triton=fused)

    def hierarchy(fused):
        return hierarchical_attention(
            q, k, v, grid, search=search, refinement=partition, triton=fused
        )

    return {
        "dense_sdpa": lambda: scaled_dot_product_attention(q, k, v),
        "p128_torch": lambda: portable(*inputs, *weights).to(q.dtype),
        "p128_triton": lambda: grouped_attention(*fields, *weights, cub=cub),
        "motion_torch": lambda: motion(False),
        "motion_triton": lambda: motion(True),
        "hierarchy_torch": lambda: hierarchy(False),
        "hierarchy_triton": lambda: hierarchy(True),
    }


def codebook(pretrained, device):
    if pretrained:
        from video_attention.checkpoints import load_head

        centers, _, (gain, bias) = load_head("p128", layer=0, head=0)
        return [x[None].to(device) for x in (centers, gain, bias)]
    centers = torch.nn.functional.normalize(torch.randn(1, 512, 128, device=device), dim=-1)
    gain, bias = torch.randn(2, 1, 128, device=device) * 0.05
    return [centers, gain, bias]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=[512, 2048, 4096])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cub", action="store_true", help="Use the optional CUDA radix sorter")
    parser.add_argument("--pretrained", action="store_true", help="Load P128 layer 0, head 0")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or any(n < 512 or n % 64 for n in args.lengths):
        parser.error("use positive repeats and multiples of 64 starting at 512")
    device = torch.device("cuda")
    backend = resolve_backend(device, "triton-cub" if args.cub else "triton")
    import triton

    from video_attention.kernels.grouped import check_backend

    check_backend(device, cub=args.cub)
    torch.manual_seed(args.seed)
    info = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "backend": backend,
        "seed": args.seed,
        "p128": "pretrained layer 0 head 0" if args.pretrained else "synthetic",
        "results": [],
    }
    weights = codebook(args.pretrained, device)
    for length in args.lengths:
        torch.manual_seed(args.seed + length)
        references = {}
        for name, fn in cases(length, device, args.cub, weights).items():
            output, result = measure(fn, args.repeats)
            family, implementation = name.split("_")
            if implementation == "triton":
                ref = references[family]
                result["nmse_vs_torch"] = (
                    (ref - output).square().sum() / ref.square().sum().clamp_min(1e-30)
                ).item()
            else:
                references[family] = output
            row = {"tokens": length, "operator": name, **result}
            info["results"].append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
    if args.output:
        args.output.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
