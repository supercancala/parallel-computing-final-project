#ifndef KERNELS_H
#define KERNELS_H

#include <math.h>
#include "image.h"

#ifdef __cplusplus
extern "C" {
#endif

/* CUDA timings in milliseconds, measured with cudaEvent_t. */
typedef struct {
    double kernel_ms; /* Kernel execution only */
    double total_ms;  /* H2D copy + kernel + D2H copy (no malloc/free, no disk I/O) */
} CudaTiming;

/*
 * Shared rules so every implementation produces identical output.
 *
 * Gaussian blur (3x3):
 *   weights [1 2 1; 2 4 2; 1 2 1] / 16, out-of-bounds pixels read as 0,
 *   no border renormalization, output is WxH, separate dst buffer.
 *   Computed exactly in integers: out = (sum(w * p) + 8) / 16  (round half up).
 *   The maximum sum is 16 * 255, so the result never exceeds 255 (no clipping).
 *
 * Nearest-neighbor scaling (scale > 0, e.g. 0.5 or 2.0):
 *   dst size  = nearest_scaled_dim(src size, scale)
 *   inv_scale = 1.0f / scale
 *   src_x     = clamp(lroundf((float)dst_x * inv_scale), 0, src_w - 1)
 *   src_y     = clamp(lroundf((float)dst_y * inv_scale), 0, src_h - 1)
 */
static inline int nearest_scaled_dim(int src_dim, float scale) {
    long d = lroundf((float)src_dim * scale);
    return d < 1 ? 1 : (int)d;
}

/* ---------------- Sequential baselines ---------------- */

void gaussian_blur_seq(const GrayImage *src, GrayImage *dst);

/* dst must be pre-allocated with nearest_scaled_dim() dimensions. */
void nearest_scale_seq(const GrayImage *src, GrayImage *dst, float scale);

/* ---------------- OpenMP implementations (partner) ---------------- */

/* sched_kind: 0 = static, 1 = dynamic */
void gaussian_blur_omp(const GrayImage *src, GrayImage *dst,
                       int num_threads, int sched_kind);

void nearest_scale_omp(const GrayImage *src, GrayImage *dst, float scale,
                       int num_threads, int sched_kind);

/* ---------------- CUDA implementations ---------------- */

/*
 * block_size: 16 or 32 (16x16 or 32x32 thread blocks).
 * dst must be pre-allocated (same size as src for blur; nearest_scaled_dim()
 * for scale). Returns 0 on success and fills *timing; -1 on error.
 */
int gaussian_blur_cuda(const GrayImage *src, GrayImage *dst,
                       int block_size, CudaTiming *timing);

int nearest_scale_cuda(const GrayImage *src, GrayImage *dst, float scale,
                       int block_size, CudaTiming *timing);

#ifdef __cplusplus
}
#endif

#endif /* KERNELS_H */
