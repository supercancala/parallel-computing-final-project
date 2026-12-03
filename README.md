# CDA 4125: Parallel Image Processing Benchmark

Empirical performance and scaling comparison of **3×3 Gaussian Blur** (stencil convolution) and **Nearest-Neighbor Resampling** (spatial interpolation) across **Sequential C**, **OpenMP** (shared-memory CPU), and **CUDA** (GPU) implementations[cite: 1].

## Project Scope & Algorithmic Rules

* **Image Format:** Single-channel 8-bit grayscale (`uint8_t`), tested on two photographic classes (**portrait** and **landscape**) at two fixed square resolutions: `512 × 512` (0.26 MP) and `1024 × 1024` (1.05 MP)[cite: 1].
* **3×3 Gaussian Blur:** Kernel weights `[1, 2, 1; 2, 4, 2; 1, 2, 1] / 16` with strict zero-padding on out-of-bounds borders and no border weight renormalization[cite: 1].
* **Nearest-Neighbor Resampling:** Supports arbitrary scale factors (`0.5×` downsampling and `2.0×` upsampling) with out-of-bounds coordinates clamped to edge pixels[cite: 1].
* **Parallel Paradigms:**
  * **OpenMP:** Outer-loop row parallelization comparing `static` vs. `dynamic` scheduling across $p \in \{1, 2, 4, 8\}$ threads[cite: 1].
  * **CUDA:** 2D execution grids (`16×16` and `32×32` thread blocks) reporting both kernel-only and host-to-device transfer-inclusive runtimes[cite: 1].
* **Timing & Validation Protocol:** Disk I/O is excluded from timing boundaries[cite: 1]. Each run executes 1 untimed warm-up pass followed by 5 timed trials, reporting median elapsed time, range (`max - min`), and exact pixel-level accuracy (`max_diff == 0`) against the sequential baseline[cite: 1].

---

## Current Repository Structure

```text
cda4125-parallel-image-processing/
├── .gitignore
├── README.md
├── requirements.txt
├── include/
│   ├── image.h                 # GrayImage struct & PGM I/O declarations
│   └── kernels.h               # Unified signatures for Sequential, OpenMP, and CUDA kernels
├── src/
│   ├── common/
│   │   ├── image.c             # Memory management & binary PGM (P5) loader/saver
│   │   └── main.c              # CLI benchmark driver (1 warm-up + 5 trials, median/range, accuracy check)
│   ├── seq/
│   │   ├── gaussian_seq.c      # Sequential 3x3 Gaussian blur baseline
│   │   └── nearest_seq.c       # Sequential Nearest-Neighbor resampling baseline
│   ├── omp/
│   │   ├── gaussian_omp.c      # OpenMP 3x3 Gaussian blur (static & dynamic schedules)
│   │   └── nearest_omp.c       # OpenMP Nearest-Neighbor resampling (static & dynamic schedules)
│   └── cuda/
│       └── .gitkeep            # Reserved for CUDA (.cu) implementations
├── scripts/
│   └── prepare_datasets.py     # Center-crops & converts source images to 512x512 & 1024x1024 PGM files
├── data/
│   └── .gitkeep                # Local storage for source images and generated .pgm test datasets
└── results/
    └── figures/                # Output images, timing CSVs, and report plots
```

---

## Prerequisites

* **C Compiler with OpenMP:** `gcc` (Linux/WSL/MinGW) supporting `-fopenmp` and C99/C11.
* **Python 3.9+:** Required for dataset preprocessing (`pip install -r requirements.txt`).
* **NVIDIA CUDA Toolkit (`nvcc`):** Required once CUDA kernels are integrated in `src/cuda/`.

---

## Quick Start (CPU & OpenMP)

### 1. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Standardized `.pgm` Datasets
Place your raw portrait and landscape photos in `data/` (e.g., `data/portrait.jpg` and `data/landscape.jpg`), then run:
```bash
python scripts/prepare_datasets.py --portrait data/portrait.jpg --landscape data/landscape.jpg
```
This center-crops each image to a square, converts it to single-channel 8-bit grayscale, and generates four files in `data/`:
* `portrait_512.pgm` & `portrait_1024.pgm`
* `landscape_512.pgm` & `landscape_1024.pgm`

*(For live class demos on an unseen image, run `python scripts/prepare_datasets.py --extra path/to/image.png demo`[cite: 1].)*

### 3. Compile the CPU/OpenMP Benchmark Harness
From the repository root:
```bash
gcc -O3 -fopenmp -Wall -Wextra -Iinclude \
    src/common/main.c src/common/image.c \
    src/seq/gaussian_seq.c src/seq/nearest_seq.c \
    src/omp/gaussian_omp.c src/omp/nearest_omp.c \
    -o bench_cpu -lm
```

### 4. Run Benchmarks & Accuracy Verification
Command syntax:
```bash
./bench_cpu <input.pgm> <blur|scale> <seq|omp> <threads> [static|dynamic] [scale_factor] [output.pgm]
```

Example runs:
```bash
# Sequential Gaussian blur baseline
./bench_cpu data/portrait_512.pgm blur seq 1 static 1.0

# OpenMP Gaussian blur (4 threads, static schedule)
./bench_cpu data/portrait_1024.pgm blur omp 4 static 1.0 results/portrait_blur.pgm

# OpenMP Nearest-Neighbor 2.0x upsampling (8 threads, dynamic schedule)
./bench_cpu data/landscape_1024.pgm scale omp 8 dynamic 2.0 results/landscape_2x.pgm

# OpenMP Nearest-Neighbor 0.5x downsampling (4 threads, static schedule)
./bench_cpu data/landscape_1024.pgm scale omp 4 static 0.5 results/landscape_05x.pgm
```

Every run validates the parallel output against the sequential baseline and exits with status `0` only when `max_diff=0` across all pixels.

---

## Git Workflow & Branching Rules

* **`main`**: Stable, demo-ready code only (updated via Pull Request from `dev`).
* **`dev`**: Integration branch where Sequential, OpenMP, and CUDA modules are tested together.
* **`feat/*`**: Isolated feature branches per deliverable (`feat/you-omp`, `feat/mate-cuda`, `feat/bench-scripts`).
* **Commit Rules:** Use conventional prefixes (`feat:`, `fix:`, `perf:`, `bench:`, `docs:`), keep commits atomic, and never commit compiled binaries or large raw image datasets.