"""
Automated Benchmark Runner for CDA 4125 Parallel Image Processing
===============================================================

Executes the compiled C/OpenMP benchmark binary across:
  - Image classes: portrait, landscape
  - Resolutions:   512x512, 1024x1024
  - Operations:    Gaussian blur (scale=1.0), Nearest-Neighbor scale (0.5x, 2.0x)
  - Modes:         Sequential (p=1) and OpenMP (p={1, 2, 4, 8}, static vs. dynamic)

Usage (from repository root):
    python scripts/run_benchmarks.py
    python scripts/run_benchmarks.py --binary ./bench_cpu --out results/raw_timings.csv
"""

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

IMAGE_CLASSES = ["portrait", "landscape"]
RESOLUTIONS = [512, 1024]
THREAD_COUNTS = [1, 2, 4, 8]
SCHEDULES = ["static", "dynamic"]

# (operation, scale_factor)
WORKLOADS = [
    ("blur", 1.0),
    ("scale", 0.5),
    ("scale", 2.0),
]

OUTPUT_PATTERN = re.compile(
    r"op=(?P<op>\w+)\s*\|\s*"
    r"mode=(?P<mode>\w+)\s*\|\s*"
    r"p=(?P<p>\d+)\s*\|\s*"
    r"sched=(?P<sched>\w+)\s*\|\s*"
    r"scale=(?P<scale>[\d.]+)\s*\|\s*"
    r"median=(?P<median>[\d.]+)\s*ms\s*\|\s*"
    r"range=(?P<range>[\d.]+)\s*ms\s*\|\s*"
    r"max_diff=(?P<max_diff>-?\d+)"
)


def run_single(
    binary: str,
    pgm_path: Path,
    op: str,
    mode: str,
    threads: int,
    sched: str,
    scale: float,
) -> dict:
    """Invoke the benchmark binary once and parse its timing summary line."""
    cmd = [
        binary,
        str(pgm_path),
        op,
        mode,
        str(threads),
        sched,
        f"{scale:.2f}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Benchmark failed (exit {proc.returncode}) for {' '.join(cmd)}:\n"
            f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        )

    match = OUTPUT_PATTERN.search(proc.stdout)
    if not match:
        raise ValueError(f"Could not parse output line:\n{proc.stdout}")

    max_diff = int(match.group("max_diff"))
    if max_diff != 0:
        raise AssertionError(
            f"Pixel mismatch (max_diff={max_diff}) on {pgm_path.name} "
            f"[{op}, {mode}, p={threads}, sched={sched}, scale={scale}]"
        )

    return {
        "median_ms": float(match.group("median")),
        "range_ms": float(match.group("range")),
        "max_diff": max_diff,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full CDA 4125 CPU/OpenMP benchmark sweep.")
    parser.add_argument("--binary", default="./bench_cpu", help="Path to compiled CPU/OpenMP executable")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing .pgm datasets")
    parser.add_argument("--out", type=Path, default=Path("results/raw_timings.csv"), help="Output CSV path")
    args = parser.parse_args()

    binary_path = Path(args.binary)
    if not binary_path.exists() and not Path(f"{args.binary}.exe").exists():
        print(f"[ERROR] Executable not found: {args.binary}. Compile bench_cpu first.", file=sys.stderr)
        sys.exit(1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    for img_class in IMAGE_CLASSES:
        for res in RESOLUTIONS:
            pgm_path = args.data_dir / f"{img_class}_{res}.pgm"
            if not pgm_path.exists():
                print(f"[ERROR] Missing dataset {pgm_path}. Run scripts/prepare_datasets.py first.", file=sys.stderr)
                sys.exit(1)

            for op, scale in WORKLOADS:
                # 1. Sequential baseline (p = 1)
                seq_res = run_single(args.binary, pgm_path, op, "seq", 1, "static", scale)
                t_seq = seq_res["median_ms"]

                rows.append({
                    "image_class": img_class,
                    "resolution": f"{res}x{res}",
                    "pixels": res * res,
                    "operation": op,
                    "scale": scale,
                    "mode": "seq",
                    "threads": 1,
                    "schedule": "none",
                    "median_ms": f"{t_seq:.4f}",
                    "range_ms": f"{seq_res['range_ms']:.4f}",
                    "speedup": "1.0000",
                    "efficiency": "1.0000",
                    "max_diff": seq_res["max_diff"],
                })
                print(f"[SEQ] {img_class}_{res} | {op} (scale={scale}) -> {t_seq:.4f} ms")

                # 2. OpenMP sweep across p in {1, 2, 4, 8} and static vs dynamic
                for sched in SCHEDULES:
                    for p in THREAD_COUNTS:
                        omp_res = run_single(args.binary, pgm_path, op, "omp", p, sched, scale)
                        t_omp = omp_res["median_ms"]
                        speedup = t_seq / t_omp if t_omp > 0 else 0.0
                        efficiency = speedup / p

                        rows.append({
                            "image_class": img_class,
                            "resolution": f"{res}x{res}",
                            "pixels": res * res,
                            "operation": op,
                            "scale": scale,
                            "mode": "omp",
                            "threads": p,
                            "schedule": sched,
                            "median_ms": f"{t_omp:.4f}",
                            "range_ms": f"{omp_res['range_ms']:.4f}",
                            "speedup": f"{speedup:.4f}",
                            "efficiency": f"{efficiency:.4f}",
                            "max_diff": omp_res["max_diff"],
                        })
                        print(
                            f"[OMP] {img_class}_{res} | {op} (scale={scale}) | "
                            f"p={p} {sched:<7} -> {t_omp:.4f} ms (Speedup={speedup:.2f}x)"
                        )

    fieldnames = [
        "image_class", "resolution", "pixels", "operation", "scale",
        "mode", "threads", "schedule", "median_ms", "range_ms",
        "speedup", "efficiency", "max_diff",
    ]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[DONE] Saved {len(rows)} benchmark configurations to {args.out}")


if __name__ == "__main__":
    main()