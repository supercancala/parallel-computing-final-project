#ifndef KERNELS_H
#define KERNELS_H

#include <math.h>
#include "image.h"

/* Sequential baselines */
void gaussian_blur_seq(const GrayImage *src, GrayImage *dst);
void nearest_neighbor_seq(const GrayImage *src, GrayImage *dst, float scale);

/* OpenMP parallel implementations (is_dynamic: 0 = static, non-zero = dynamic) */
void gaussian_blur_omp(const GrayImage *src, GrayImage *dst, int num_threads, int is_dynamic);
void nearest_neighbor_omp(const GrayImage *src, GrayImage *dst, float scale, int num_threads, int is_dynamic);

/* CUDA parallel implementations */
#ifdef __cplusplus
extern "C" {
#endif
void gaussian_blur_cuda(const GrayImage *src, GrayImage *dst, int block_dim,
                        float *kernel_ms, float *total_ms);
void nearest_neighbor_cuda(const GrayImage *src, GrayImage *dst, float scale, int block_dim,
                           float *kernel_ms, float *total_ms);
#ifdef __cplusplus
}
#endif

#endif /* KERNELS_H */
