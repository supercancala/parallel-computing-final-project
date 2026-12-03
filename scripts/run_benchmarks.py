"""
Unified Benchmark Runner for CDA 4125 (Sequential, OpenMP, and CUDA)
====================================================================

Runs CPU/OpenMP or CUDA sweeps, exports timing CSVs, and saves representative
processed output images as PNGs in results/images/.

Usage:
    python scripts/run_benchmarks.py --target cpu  --binary ./bench_cpu --out results/cpu_timings.csv
    python scripts/run_benchmarks.py --target cuda --binary ./bench_gpu --out results/cuda_timings.csv
"""

import argparse
import csv
import io
import re
import subprocess
from pathlib import Path
from PIL import Image

IMAGE_CLASSES = ["portrait", "landscape"]
RESOLUTIONS = [512, 1024]
THREAD_COUNTS = [1, 2, 4, 8]
SCHEDULES = ["static", "dynamic"]
CUDA_BLOCKS = [16, 32]
WORKLOADS = [("blur", 1.0), ("scale", 0.5), ("scale", 2.0)]

CPU_PATTERN = re.compile(
    r"op=(?P<op>\w+)\s*\|\s*mode=(?P<mode>\w+)\s*\|\s*p=(?P<p>\d+)\s*\|\s*"
    r"sched=(?P<sched>\w+)\s*\|\s*scale=(?P<scale>[\d.]+)\s*\|\s*"
    r"median=(?P<median>[\d.]+)\s*ms\s*\|\s*range=(?P<range>[\d.]+)\s*ms\s*\|\s*"
    r"max_diff=(?P<max_diff>-?\d+)"
)

GPU_PATTERN = re.compile(
    r"op=(?P<op>\w+)\s*\|\s*mode=cuda\s*\|\s*block=(?P<block>\d+x\d+)\s*\|\s*"
    r"scale=(?P<scale>[\d.]+)\s*\|\s*"
    r"kernel_median=(?P<k_med>[\d.]+)\s*ms\s*\|\s*kernel_range=(?P<k_rng>[\d.]+)\s*ms\s*\|\s*"
    r"total_median=(?P<t_med>[\d.]+)\s*ms\s*\|\s*total_range=(?P<t_rng>[\d.]+)\s*ms\s*\|\s*"
    r"max_diff=(?P<max_diff>-?\d+)"
)


def run_cmd(cmd: list[str], png_dest: Path | None = None) -> str:
    """Execute a benchmark run; optionally save its PGM output as a PNG."""
    tmp_pgm = None
    if png_dest is not None:
        png_dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_pgm = png_dest.with_suffix(".tmp.pgm")
        cmd = [*cmd, str(tmp_pgm)]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        if tmp_pgm and tmp_pgm.exists():
            tmp_pgm.unlink()
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"{proc.stderr}\n{proc.stdout}"
        )

    if tmp_pgm is not None and tmp_pgm.exists():
        # Decode from memory: Pillow memory-maps raw PGM files, and on Windows a
        # live mapping blocks the unlink below (WinError 32).
        with Image.open(io.BytesIO(tmp_pgm.read_bytes())) as im:
            im.save(png_dest)
        tmp_pgm.unlink()

    return proc.stdout


def make_png_path(img_dir: Path, img_class: str, res: int, op: str, scale: float, mode: str) -> Path:
    scale_tag = f"{scale:.1f}".replace(".", "p")
    return img_dir / f"{img_class}_{res}_{op}_{scale_tag}x_{mode}.png"


def sweep_cpu(binary: str, data_dir: Path, img_dir: Path | None) -> list[dict]:
    rows = []
    for img_class in IMAGE_CLASSES:
        for res in RESOLUTIONS:
            pgm = data_dir / f"{img_class}_{res}.pgm"
            for op, scale in WORKLOADS:
                seq_png = make_png_path(img_dir, img_class, res, op, scale, "seq") if img_dir else None
                out = run_cmd([binary, str(pgm), op, "seq", "1", "static", f"{scale:.2f}"], png_dest=seq_png)
                m = CPU_PATTERN.search(out)
                if not m or int(m.group("max_diff")) != 0:
                    raise AssertionError(f"Verification failed on {out}")
                t_seq = float(m.group("median"))
                rows.append({
                    "image_class": img_class, "resolution": f"{res}x{res}",
                    "operation": op, "scale": scale, "mode": "seq",
                    "threads": 1, "schedule": "none",
                    "median_ms": f"{t_seq:.4f}", "range_ms": m.group("range"),
                    "speedup": "1.0000", "efficiency": "1.0000", "max_diff": 0,
                })
                print(f"[SEQ] {img_class}_{res} {op} ({scale}x): {t_seq:.4f} ms")

                saved_omp_png = False
                for sched in SCHEDULES:
                    for p in THREAD_COUNTS:
                        omp_png = (
                            make_png_path(img_dir, img_class, res, op, scale, "omp")
                            if (img_dir and not saved_omp_png)
                            else None
                        )
                        out = run_cmd(
                            [binary, str(pgm), op, "omp", str(p), sched, f"{scale:.2f}"],
                            png_dest=omp_png,
                        )
                        if omp_png is not None:
                            saved_omp_png = True

                        m = CPU_PATTERN.search(out)
                        if not m or int(m.group("max_diff")) != 0:
                            raise AssertionError(f"Verification failed on {out}")
                        t_omp = float(m.group("median"))
                        spd = t_seq / t_omp
                        rows.append({
                            "image_class": img_class, "resolution": f"{res}x{res}",
                            "operation": op, "scale": scale, "mode": "omp",
                            "threads": p, "schedule": sched,
                            "median_ms": f"{t_omp:.4f}", "range_ms": m.group("range"),
                            "speedup": f"{spd:.4f}", "efficiency": f"{spd / p:.4f}", "max_diff": 0,
                        })
                        print(f"[OMP] {img_class}_{res} {op} ({scale}x) p={p} {sched}: {t_omp:.4f} ms ({spd:.2f}x)")
    return rows


def sweep_cuda(binary: str, data_dir: Path, img_dir: Path | None) -> list[dict]:
    rows = []
    for img_class in IMAGE_CLASSES:
        for res in RESOLUTIONS:
            pgm = data_dir / f"{img_class}_{res}.pgm"
            for op, scale in WORKLOADS:
                saved_cuda_png = False
                for b in CUDA_BLOCKS:
                    cuda_png = (
                        make_png_path(img_dir, img_class, res, op, scale, "cuda")
                        if (img_dir and not saved_cuda_png)
                        else None
                    )
                    out = run_cmd([binary, str(pgm), op, str(b), f"{scale:.2f}"], png_dest=cuda_png)
                    if cuda_png is not None:
                        saved_cuda_png = True

                    m = GPU_PATTERN.search(out)
                    if not m or int(m.group("max_diff")) != 0:
                        raise AssertionError(f"CUDA verification failed on {out}")
                    rows.append({
                        "image_class": img_class, "resolution": f"{res}x{res}",
                        "operation": op, "scale": scale, "mode": "cuda",
                        "block_size": m.group("block"),
                        "kernel_median_ms": m.group("k_med"),
                        "kernel_range_ms": m.group("k_rng"),
                        "total_median_ms": m.group("t_med"),
                        "total_range_ms": m.group("t_rng"),
                        "max_diff": 0,
                    })
                    print(
                        f"[CUDA] {img_class}_{res} {op} ({scale}x) {b}x{b}: "
                        f"kernel={m.group('k_med')} ms | total={m.group('t_med')} ms"
                    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CDA 4125 CPU or CUDA benchmarks.")
    parser.add_argument("--target", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--binary", required=True, help="Path to bench_cpu or bench_gpu")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True, help="Output CSV path")
    parser.add_argument(
        "--img-dir",
        type=Path,
        default=Path("results/images"),
        help="Folder to save output PNGs (default: results/images)",
    )
    parser.add_argument("--no-images", action="store_true", help="Skip saving PNG outputs")
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    img_dir = None if args.no_images else args.img_dir

    rows = (
        sweep_cpu(args.binary, args.data_dir, img_dir)
        if args.target == "cpu"
        else sweep_cuda(args.binary, args.data_dir, img_dir)
    )

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[DONE] Wrote {len(rows)} rows to {args.out}")
    if img_dir:
        print(f"[DONE] Saved output PNGs to {img_dir}/")


if __name__ == "__main__":
    main()