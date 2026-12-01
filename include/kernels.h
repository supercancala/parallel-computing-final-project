#ifndef KERNELS_H
#define KERNELS_H

#include "image.h"

/* Sequential baselines */
void gaussian_blur_seq(const GrayImage *src, GrayImage *dst);
void nearest_neighbor_seq(const GrayImage *src, GrayImage *dst, float scale);

/* Parallel counterparts (implement with identical signatures) */
void nearest_neighbor_omp(const GrayImage *src, GrayImage *dst, float scale, int num_threads, int is_dynamic);

#ifdef __cplusplus
extern "C" {
#endif
void nearest_neighbor_cuda(const GrayImage *src, GrayImage *dst, float scale, int block_dim,
                           float *kernel_ms, float *total_ms);
#ifdef __cplusplus
}
#endif

#endif /* KERNELS_H */