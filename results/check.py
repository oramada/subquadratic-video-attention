"""Recalculate selected figures from the paper's tables with standard Python."""

import csv
import math
from pathlib import Path

ROOT = Path(__file__).parent


def read(name: str) -> list[dict[str, str]]:
    with (ROOT / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def reduction(before: str, after: str) -> float:
    return 100 * (1 - float(after) / float(before))


def report(label: str, observed: float, expected: float, decimals: int = 1) -> None:
    if round(observed, decimals) != expected:
        raise ValueError(f"{label} differs from {expected}, got {observed}")
    print(f"{label}  {observed:,.{decimals}f}")


def check() -> None:
    nmse = {row["method"]: float(row["nmse"]) for row in read("oracle")}
    top_only = nmse["per-head selected only K=3072"]
    report(
        "Top-3072 NMSE / NMSE with 3072 keys and 256 summaries",
        top_only / nmse["centroid K=3072"],
        19.5,
    )
    report(
        "Top-3072 NMSE / NMSE with 512 keys and 256 summaries",
        top_only / nmse["centroid K=512"],
        5.2,
    )

    renders = {row["variant"]: row for row in read("renders")}
    seconds = reduction(renders["control"]["seconds"], renders["motion"]["seconds"])
    report("Elapsed time reduction vs. sparse control (%)", seconds, 32.5)
    for row in renders.values():
        if int(row["video_self_calls"]) != 48 * 11 or any(
            int(row[key]) for key in ("dense_fallbacks", "dense_blends")
        ):
            raise ValueError(f"unexpected call counts for {row['variant']}")

    refinement = {(r["rule"], int(r["depth"]), int(r["beam"])): r for r in read("refinement")}
    uniform = refinement["uniform", 12, 0]
    mass = refinement["mass", 16, 512]
    adaptive = refinement["mass_variance", 16, 512]
    if any(int(row["width"]) != 5632 for row in (uniform, mass, adaptive)):
        raise ValueError("unequal or unexpected refinement budgets")
    report("Equal-width NMSE reduction (%)", reduction(uniform["nmse"], adaptive["nmse"]), 70.4)
    u, m, a = (float(row["nmse"]) for row in (uniform, mass, adaptive))
    report("Share of total NMSE decrease from mass alone (%)", 100 * (u - m) / (u - a), 94.7)
    report("NMSE reduction vs. mass alone (%)", reduction(mass["nmse"], adaptive["nmse"]), 11.1)
    for (rule, depth, beam), row in refinement.items():
        if rule != "uniform":
            bound = 64 + sum(min(beam, 2**j) for j in range(6, depth))
            if int(row["width"]) != 1536 + bound:
                raise ValueError(f"unexpected width for {rule}, B={beam}")

    bins = read("temporal")
    report("Queries in the six-layer panel", sum(int(r["samples"]) for r in bins), 1536, 0)
    passed = sum(float(r["nmse"]) <= 0.02 for r in bins)
    report("Ten-second bins meeting the NMSE criterion", passed, 11, 0)
    worst = max(bins, key=lambda r: float(r["nmse"]))
    report("Start of highest-error interval (s)", int(worst["start_s"]), 40, 0)
    report("Highest interval NMSE", float(worst["nmse"]), 0.020001214, 9)

    for times, local, occupancy in [(181, 17.1, 18.6), (361, 8.6, 37.4)]:
        tokens = times * 12 * 20
        report(f"Local coverage at {tokens:,} keys (%)", 100 * 31 / times, local)
        report(f"Keys per summary at {tokens:,} keys", (tokens - 512) / 2304, occupancy)
    for n, leaf in [(131072, 64), (131073, 65)]:
        report(f"Capacity after one split at {n:,} keys", math.ceil(n / 512 / 4), leaf, 0)


if __name__ == "__main__":
    check()
