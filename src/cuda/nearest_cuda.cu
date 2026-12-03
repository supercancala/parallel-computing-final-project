#include <cuda_runtime.h>
#include <stdio.h>

#include "kernels.h"

/* On failure: print, set rc = -1, jump to cleanup (no leaks). */
#define CUDA_TRY(call)                                                         \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,      \
                    cudaGetErrorString(err__));                                \
            rc = -1;                                                           \
            goto cleanup;                                                      \
        }                                                                      \
    } while (0)

__device__ static int clamp_int(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/*
 * One thread per output pixel. The mapping matches the sequential version
 * exactly (see kernels.h): src = clamp(lroundf(dst * inv_scale)).
 */
__global__ static void nearest_scale_kernel(const uint8_t *__restrict__ in,
                                            int src_w, int src_h,
                                            uint8_t *__restrict__ out,
                                            int dst_w, int dst_h,
                                            float inv_scale) {
    const int ox = blockIdx.x * blockDim.x + threadIdx.x;
    const int oy = blockIdx.y * blockDim.y + threadIdx.y;

    /* Boundary mask: the grid is rounded up to whole blocks. */
    if (ox >= dst_w || oy >= dst_h) {
        return;
    }

    const int sx = clamp_int((int)lroundf((float)ox * inv_scale), 0, src_w - 1);
    const int sy = clamp_int((int)lroundf((float)oy * inv_scale), 0, src_h - 1);

    out[(size_t)oy * dst_w + ox] = in[(size_t)sy * src_w + sx];
}

extern "C" int nearest_neighbor_cuda(const GrayImage *src, GrayImage *dst, float scale,
                                  int block_size, CudaTiming *timing) {
    if (!src || !dst || !src->data || !dst->data || !(scale > 0.0f) ||
        src->width <= 0 || src->height <= 0 || dst->width <= 0 || dst->height <= 0) {
        fprintf(stderr, "nearest_neighbor_cuda: invalid arguments\n");
        return -1;
    }
    if (block_size != 16 && block_size != 32) {
        fprintf(stderr, "nearest_neighbor_cuda: block size must be 16 or 32 (got %d)\n",
                block_size);
        return -1;
    }

    int rc = 0;
    const size_t src_bytes = (size_t)src->width * (size_t)src->height;
    const size_t dst_bytes = (size_t)dst->width * (size_t)dst->height;
    const float inv_scale = 1.0f / scale;

    uint8_t *d_in = NULL, *d_out = NULL;
    cudaEvent_t t_start = NULL, t_stop = NULL, k_start = NULL, k_stop = NULL;
    float kernel_ms = 0.0f, total_ms = 0.0f;

    const dim3 block((unsigned)block_size, (unsigned)block_size);
    const dim3 grid(((unsigned)dst->width + block.x - 1) / block.x,
                    ((unsigned)dst->height + block.y - 1) / block.y);

    /* Untimed setup: device allocation and event creation. */
    CUDA_TRY(cudaMalloc((void **)&d_in, src_bytes));
    CUDA_TRY(cudaMalloc((void **)&d_out, dst_bytes));
    CUDA_TRY(cudaEventCreate(&t_start));
    CUDA_TRY(cudaEventCreate(&t_stop));
    CUDA_TRY(cudaEventCreate(&k_start));
    CUDA_TRY(cudaEventCreate(&k_stop));

    /* Timed: [H2D [kernel] D2H] */
    CUDA_TRY(cudaEventRecord(t_start));
    CUDA_TRY(cudaMemcpy(d_in, src->data, src_bytes, cudaMemcpyHostToDevice));

    CUDA_TRY(cudaEventRecord(k_start));
    nearest_scale_kernel<<<grid, block>>>(d_in, src->width, src->height,
                                          d_out, dst->width, dst->height, inv_scale);
    CUDA_TRY(cudaGetLastError());
    CUDA_TRY(cudaEventRecord(k_stop));

    CUDA_TRY(cudaMemcpy(dst->data, d_out, dst_bytes, cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaEventRecord(t_stop));
    CUDA_TRY(cudaEventSynchronize(t_stop));

    CUDA_TRY(cudaEventElapsedTime(&kernel_ms, k_start, k_stop));
    CUDA_TRY(cudaEventElapsedTime(&total_ms, t_start, t_stop));
    if (timing) {
        timing->kernel_ms = kernel_ms;
        timing->total_ms = total_ms;
    }

cleanup:
    if (t_start) cudaEventDestroy(t_start);
    if (t_stop) cudaEventDestroy(t_stop);
    if (k_start) cudaEventDestroy(k_start);
    if (k_stop) cudaEventDestroy(k_stop);
    cudaFree(d_in);
    cudaFree(d_out);
    return rc;
}
