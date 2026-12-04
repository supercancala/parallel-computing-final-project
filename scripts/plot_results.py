"""
Generates Report Figures from results/cpu_timings.csv and results/cuda_timings.csv
==================================================================================

Usage:
    python scripts/plot_results.py --cpu-csv results/cpu_timings.csv --cuda-csv results/cuda_timings.csv
"""

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

WORKLOADS = [
    ("blur", 1.0, "3x3 Gaussian Blur"),
    ("scale", 0.5, "Nearest-Neighbor Downsampling (0.5x)"),
    ("scale", 2.0, "Nearest-Neighbor Upsampling (2.0x)"),
]


def plot_omp(cpu_df: pd.DataFrame, out_dir: Path) -> None:
    omp_df = cpu_df[cpu_df["mode"] == "omp"]
    seq_df = cpu_df[cpu_df["mode"] == "seq"]

    for op, scale, title in WORKLOADS:
        sub_omp = omp_df[(omp_df["operation"] == op) & (omp_df["scale"] == scale)]
        sub_seq = seq_df[(seq_df["operation"] == op) & (seq_df["scale"] == scale)]
        if sub_omp.empty:
            continue

        g_omp = sub_omp.groupby(["resolution", "schedule", "threads"], as_index=False).agg(
            {"median_ms": "mean", "speedup": "mean"}
        )
        g_seq = sub_seq.groupby(["resolution"], as_index=False).agg({"median_ms": "mean"})

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        fig.suptitle(f"OpenMP Scalability: {title}", fontsize=13, fontweight="bold")
        colors = {"512x512": "#1f77b4", "1024x1024": "#ff7f0e"}
        styles = {"static": "-", "dynamic": "--"}
        markers = {"static": "o", "dynamic": "s"}

        for res in ["512x512", "1024x1024"]:
            seq_val = g_seq.loc[g_seq["resolution"] == res, "median_ms"].values[0]
            axes[0].axhline(seq_val, color=colors[res], linestyle=":", label=f"Seq ({res})")
            for sched in ["static", "dynamic"]:
                sl = g_omp[(g_omp["resolution"] == res) & (g_omp["schedule"] == sched)].sort_values("threads")
                axes[0].plot(sl["threads"], sl["median_ms"], color=colors[res], linestyle=styles[sched],
                             marker=markers[sched], linewidth=2, label=f"OMP {res} ({sched})")
                axes[1].plot(sl["threads"], sl["speedup"], color=colors[res], linestyle=styles[sched],
                             marker=markers[sched], linewidth=2, label=f"{res} ({sched})")

        axes[0].set(title="Median Runtime vs. Threads", xlabel="Threads (p)", ylabel="Time (ms)", xticks=[1, 2, 4, 8])
        axes[1].axhline(1.0, color="gray", linestyle=":", label="Break-even (1.0x)")
        axes[1].set(title="Speedup vs. Threads", xlabel="Threads (p)", ylabel="Speedup (T_seq / T_omp)", xticks=[1, 2, 4, 8])
        for ax in axes:
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(fontsize=8)

        plt.tight_layout()
        p = out_dir / f"omp_{op}_{str(scale).replace('.', 'p')}x.png"
        plt.savefig(p, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[SAVED] {p}")


def plot_cross_platform(cpu_df: pd.DataFrame, cuda_df: pd.DataFrame, out_dir: Path) -> None:
    """Compare Sequential vs Best OpenMP vs CUDA (Kernel-only & Transfer-inclusive)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    fig.suptitle("Cross-Platform Runtime Comparison at 1024x1024 (Log Scale)", fontsize=13, fontweight="bold")

    for idx, (op, scale, title) in enumerate(WORKLOADS):
        ax = axes[idx]
        seq_ms = cpu_df[(cpu_df["resolution"] == "1024x1024") & (cpu_df["mode"] == "seq") &
                        (cpu_df["operation"] == op) & (cpu_df["scale"] == scale)]["median_ms"].mean()
        omp_best = cpu_df[(cpu_df["resolution"] == "1024x1024") & (cpu_df["mode"] == "omp") &
                          (cpu_df["operation"] == op) & (cpu_df["scale"] == scale)].groupby(
            ["threads", "schedule"])["median_ms"].mean().min()

        c_sub = cuda_df[(cuda_df["resolution"] == "1024x1024") &
                        (cuda_df["operation"] == op) & (cuda_df["scale"] == scale)]
        c16 = c_sub[c_sub["block_size"] == "16x16"]
        c32 = c_sub[c_sub["block_size"] == "32x32"]

        labels = ["Seq\n(1T)", "Best\nOMP", "CUDA 16x16\n(Kernel)", "CUDA 16x16\n(Total)", "CUDA 32x32\n(Kernel)", "CUDA 32x32\n(Total)"]
        vals = [
            seq_ms, omp_best,
            c16["kernel_median_ms"].mean(), c16["total_median_ms"].mean(),
            c32["kernel_median_ms"].mean(), c32["total_median_ms"].mean(),
        ]
        bar_colors = ["#4c72b0", "#55a868", "#dd8452", "#c44e52", "#8172b3", "#937860"]

        bars = ax.bar(np.arange(len(labels)), vals, color=bar_colors)
        ax.set_yscale("log")
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(title, fontsize=10)
        if idx == 0:
            ax.set_ylabel("Median Time (ms, log scale)")
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)

        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v * 1.12, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    p = out_dir / "cross_platform_1024.png"
    plt.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {p}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-csv", type=Path, default=Path("results/cpu_timings.csv"))
    parser.add_argument("--cuda-csv", type=Path, default=Path("results/cuda_timings.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cpu_df = pd.read_csv(args.cpu_csv)
    plot_omp(cpu_df, args.out_dir)

    if args.cuda_csv.exists():
        cuda_df = pd.read_csv(args.cuda_csv)
        plot_cross_platform(cpu_df, cuda_df, args.out_dir)


if __name__ == "__main__":
    main()