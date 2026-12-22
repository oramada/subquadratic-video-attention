"""Measure full-query CPU inference. One fresh process per operator and size."""

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

METHODS = ("Dense SDPA", "Motion", "Hierarchical")
LENGTHS = (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536)
THREADS = 4
REPEATS = 5


def measure(method: str, n: int) -> dict:
    import resource

    import torch
    from torch.nn.functional import scaled_dot_product_attention

    from video_attention import (
        MotionAttention,
        MotionConfig,
        Refinement,
        SearchConfig,
        hierarchical_attention,
    )

    torch.set_num_threads(THREADS)
    torch.manual_seed(2026)
    grid = (n // 64, 8, 8)
    q, k, v = torch.randn(3, 1, 1, n, 32)

    if method == "Dense SDPA":

        def run():
            return scaled_dot_product_attention(q, k, v)
    elif method == "Motion":
        model = MotionAttention(
            32,
            MotionConfig(
                identity_dim=32, hidden_dim=32, rank=16, routed_keys=64, max_groups=4, cap=64
            ),
        ).eval()

        def run():
            return model(q, k, v, grid, chunk_size=128)
    else:
        search = SearchConfig(topk=32, prototypes=32, probes=4, leaf_capacity=32)
        refinement = Refinement(start_depth=3, max_depth=9, splits=16)

        def run():
            return hierarchical_attention(
                q, k, v, grid, search=search, refinement=refinement, chunk_size=128
            )

    samples = []
    with torch.inference_mode():
        warm = run()
        if warm.shape != v.shape or not torch.isfinite(warm).all():
            raise ArithmeticError(f"Invalid {method} output")
        del warm
        for _ in range(REPEATS):
            start = time.perf_counter_ns()
            output = run()
            samples.append((time.perf_counter_ns() - start) / 1e6)
            del output
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mib = rss / (2**20 if sys.platform == "darwin" else 2**10)
    return dict(
        operator=method,
        tokens=n,
        median_ms=statistics.median(samples),
        samples_ms=samples,
        peak_rss_mib=mib,
        torch=torch.__version__,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("scaling.json"))
    parser.add_argument("--worker", choices=METHODS, help=argparse.SUPPRESS)
    parser.add_argument("--n", type=int, choices=LENGTHS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not sys.platform.startswith(("linux", "darwin")):
        parser.error("peak RSS measurement requires Linux or macOS")
    if args.worker:
        print(json.dumps(measure(args.worker, args.n)))
        return
    cpu = platform.processor()
    if sys.platform == "darwin":
        cpu = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    report = dict(
        cpu=cpu,
        platform=platform.platform(),
        python=platform.python_version(),
        threads=THREADS,
        warmups=1,
        repeats=REPEATS,
        seed=2026,
        shape="[1, 1, N, 32]",
        dtype="float32",
        measurements=[],
    )
    for n in LENGTHS:
        for method in METHODS:
            cmd = [sys.executable, __file__, "--worker", method, "--n", str(n)]
            row = json.loads(subprocess.check_output(cmd, text=True))
            report["measurements"].append(row)
            print(
                f"{method:14} {n:6} {row['median_ms']:10.2f} ms  {row['peak_rss_mib']:7.1f} MiB",
                flush=True,
            )
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
