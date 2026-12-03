#ifndef KERNELS_H
#define KERNELS_H

#include <math.h>
#include "image.h"

/*
 * Shared rules: every implementation (seq / omp / cuda) must produce
 * bit-identical output, which the drivers check with max_diff == 0.
 *
 * Gaussian blur (3x3): weights [1 2 1; 2 4 2; 1 2 1] / 16, out-of-bounds
 *   pixels read as 0 (zero padding), no border renormalization, output is WxH,
 *   separate dst buffer. Integer math: out = (sum(w * p) + 8) >> 4.
 *   The maximum sum is 16 * 255, so the result never exceeds 255 (no clipping).
 *
 * Nearest-neighbor scaling (scale > 0, e.g. 0.5 or 2.0):
 *   dst size  = lroundf(src size * scale)
 *   inv_scale = 1.0f / scale
 *   src_x     = clamp(lroundf((float)dst_x * inv_scale), 0, src_w - 1)  (same for y)
 */

/* extern "C" so the CUDA (C++) driver links against the C implementations. */
#ifdef __cplusplus
extern "C" {
#endif

/* Sequential baselines */
void gaussian_blur_seq(const GrayImage *src, GrayImage *dst);
void nearest_neighbor_seq(const GrayImage *src, GrayImage *dst, float scale);

/* OpenMP parallel implementations (is_dynamic: 0 = static, non-zero = dynamic) */
void gaussian_blur_omp(const GrayImage *src, GrayImage *dst, int num_threads, int is_dynamic);
void nearest_neighbor_omp(const GrayImage *src, GrayImage *dst, float scale,
                          int num_threads, int is_dynamic);

/* CUDA timings in milliseconds, measured with cudaEvent_t. */
typedef struct {
    float kernel_ms; /* kernel execution only */
    float total_ms;  /* H2D copy + kernel + D2H copy (no cudaMalloc/cudaFree, no disk I/O) */
} CudaTiming;

/*
 * CUDA parallel implementations. block_dim: 16 or 32 (16x16 or 32x32 threads).
 * dst must be pre-allocated with the output size. Return 0 on success, -1 on error.
 */
int gaussian_blur_cuda(const GrayImage *src, GrayImage *dst, int block_dim,
                       CudaTiming *timing);
int nearest_neighbor_cuda(const GrayImage *src, GrayImage *dst, float scale,
                          int block_dim, CudaTiming *timing);

#ifdef __cplusplus
}
#endif

#endif /* KERNELS_H */
