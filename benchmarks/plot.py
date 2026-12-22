"""Plot the recorded CPU medians, sample ranges and process high-water marks."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter

COLORS = {"Dense SDPA": "#225580", "Motion": "#b04b10", "Hierarchical": "#007b70"}
MARKERS = {"Dense SDPA": "o", "Motion": "s", "Hierarchical": "^"}


def plot(source: Path, output: Path):
    report = json.loads(source.read_text(encoding="utf-8"))
    measurements = report["measurements"]
    sizes = sorted({r["tokens"] for r in measurements})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.3), dpi=170)
    fig.subplots_adjust(left=0.068, right=0.98, top=0.77, bottom=0.19, wspace=0.22)
    for method, color in COLORS.items():
        rows = sorted(
            [r for r in measurements if r["operator"] == method], key=lambda r: r["tokens"]
        )
        if [r["tokens"] for r in rows] != sizes:
            raise ValueError(f"Missing or duplicate observations for {method}")
        axes[0].fill_between(
            sizes,
            [min(r["samples_ms"]) for r in rows],
            [max(r["samples_ms"]) for r in rows],
            color=color,
            alpha=0.14,
        )
        for ax, key in zip(axes, ["median_ms", "peak_rss_mib"], strict=True):
            ax.plot(
                sizes,
                [r[key] for r in rows],
                label=method,
                color=color,
                marker=MARKERS[method],
                lw=2.3,
                ms=7,
                mec="white",
                mew=0.9,
            )
    axes[0].set_yscale("log")
    axes[0].yaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100, 1000, 10000]))
    axes[0].yaxis.set_major_formatter(
        FuncFormatter(lambda x, _: f"{x:,.1f}" if x < 1 else f"{x:,.0f}")
    )
    axes[1].set_ylim(bottom=0)
    for ax, title in zip(
        axes, ["Median time (ms, log scale)", "Peak process memory (MiB)"], strict=True
    ):
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes, [str(n) if n < 1024 else f"{n // 1024}k" for n in sizes])
        ax.set_title(title, loc="left", size=15, weight="bold", color="#163c57", pad=14)
        ax.grid(axis="y", color="#dae4ec", lw=1)
        ax.spines[:].set_visible(False)
        ax.tick_params(which="both", length=0, pad=7, labelsize=11, colors="#365368")
        ax.set_axisbelow(True)
        ax.set_xlabel("Tokens per head  (1k = 1,024)", color="#365368", size=11, labelpad=12)
    labels = axes[0].get_legend_handles_labels()
    fig.legend(
        *labels,
        loc="upper left",
        bbox_to_anchor=(0.052, 1),
        ncol=3,
        frameon=False,
        fontsize=13,
        labelcolor="#163c57",
    )
    fig.text(
        0.98,
        0.934,
        f"{report['cpu']}   /   {report['threads']} CPU threads   /   FP32",
        ha="right",
        color="#365368",
        size=12,
    )
    fig.savefig(output, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.input, args.output)
