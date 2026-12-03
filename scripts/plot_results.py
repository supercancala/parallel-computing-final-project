"""
Benchmark Visualization Script for CDA 4125 Parallel Image Processing
=====================================================================

Reads results/raw_timings.csv and generates OpenMP runtime, speedup, and
static-vs-dynamic scheduling charts in results/figures/.

Usage:
    python scripts/plot_results.py
"""

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def plot_omp_scaling(df: pd.DataFrame, out_dir: Path) -> None:
    """Generate runtime & speedup plots for each workload and resolution."""
    out_dir.mkdir(parents=True, exist_ok=True)
    omp_df = df[df["mode"] == "omp"].copy()
    seq_df = df[df["mode"] == "seq"].copy()

    workloads = [
        ("blur", 1.0, "3x3 Gaussian Blur"),
        ("scale", 0.5, "Nearest-Neighbor Downsampling (0.5x)"),
        ("scale", 2.0, "Nearest-Neighbor Upsampling (2.0x)"),
    ]

    for op, scale, title in workloads:
        sub_omp = omp_df[(omp_df["operation"] == op) & (omp_df["scale"] == scale)]
        sub_seq = seq_df[(seq_df["operation"] == op) & (seq_df["scale"] == scale)]
        if sub_omp.empty:
            continue

        # Average across portrait & landscape classes per resolution
        grouped_omp = (
            sub_omp.groupby(["resolution", "schedule", "threads"], as_index=False)
            .agg({"median_ms": "mean", "speedup": "mean", "efficiency": "mean"})
        )
        grouped_seq = (
            sub_seq.groupby(["resolution"], as_index=False)
            .agg({"median_ms": "mean"})
        )

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        fig.suptitle(f"OpenMP Performance: {title}", fontsize=13, fontweight="bold")

        colors = {"512x512": "#1f77b4", "1024x1024": "#ff7f0e"}
        styles = {"static": "-", "dynamic": "--"}
        markers = {"static": "o", "dynamic": "s"}

        # Panel 1: Execution Time (ms) vs Threads
        for res in ["512x512", "1024x1024"]:
            seq_val = grouped_seq.loc[grouped_seq["resolution"] == res, "median_ms"].values
            if len(seq_val):
                axes[0].axhline(
                    seq_val[0],
                    color=colors[res],
                    linestyle=":",
                    alpha=0.8,
                    label=f"Seq Baseline ({res})",
                )
            for sched in ["static", "dynamic"]:
                slice_df = grouped_omp[
                    (grouped_omp["resolution"] == res) & (grouped_omp["schedule"] == sched)
                ].sort_values("threads")
                axes[0].plot(
                    slice_df["threads"],
                    slice_df["median_ms"],
                    color=colors[res],
                    linestyle=styles[sched],
                    marker=markers[sched],
                    linewidth=2,
                    label=f"OMP {res} ({sched})",
                )

        axes[0].set_title("Median Execution Time vs. Threads")
        axes[0].set_xlabel("Thread Count (p)")
        axes[0].set_ylabel("Median Time (ms)")
        axes[0].set_xticks([1, 2, 4, 8])
        axes[0].grid(True, linestyle="--", alpha=0.5)
        axes[0].legend(fontsize=8)

        # Panel 2: Speedup vs Threads
        axes[1].axhline(1.0, color="gray", linestyle=":", linewidth=1.5, label="Sequential Break-Even (1.0x)")
        for res in ["512x512", "1024x1024"]:
            for sched in ["static", "dynamic"]:
                slice_df = grouped_omp[
                    (grouped_omp["resolution"] == res) & (grouped_omp["schedule"] == sched)
                ].sort_values("threads")
                axes[1].plot(
                    slice_df["threads"],
                    slice_df["speedup"],
                    color=colors[res],
                    linestyle=styles[sched],
                    marker=markers[sched],
                    linewidth=2,
                    label=f"{res} ({sched})",
                )

        axes[1].set_title("Speedup over Sequential Baseline")
        axes[1].set_xlabel("Thread Count (p)")
        axes[1].set_ylabel("Speedup (T_seq / T_omp)")
        axes[1].set_xticks([1, 2, 4, 8])
        axes[1].grid(True, linestyle="--", alpha=0.5)
        axes[1].legend(fontsize=8)

        plt.tight_layout()
        filename = out_dir / f"omp_{op}_{str(scale).replace('.', 'p')}x.png"
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[SAVED] {filename}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark figures from raw_timings.csv.")
    parser.add_argument("--csv", type=Path, default=Path("results/raw_timings.csv"), help="Input CSV path")
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures"), help="Output directory for PNG plots")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    plot_omp_scaling(df, args.out_dir)


if __name__ == "__main__":
    main()