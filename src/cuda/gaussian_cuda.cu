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

/* One thread per output pixel. See kernels.h for the shared blur rules. */
__global__ static void gaussian_blur_kernel(const uint8_t *__restrict__ in,
                                            uint8_t *__restrict__ out,
                                            int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    /* Boundary mask: the grid is rounded up to whole blocks. */
    if (x >= width || y >= height) {
        return;
    }

    const int w[3][3] = { { 1, 2, 1 }, { 2, 4, 2 }, { 1, 2, 1 } };

    int acc = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        const int ny = y + dy;
        if (ny < 0 || ny >= height) {
            continue; /* zero padding */
        }
        for (int dx = -1; dx <= 1; ++dx) {
            const int nx = x + dx;
            if (nx < 0 || nx >= width) {
                continue; /* zero padding */
            }
            acc += w[dy + 1][dx + 1] * in[(size_t)ny * width + nx];
        }
    }
    out[(size_t)y * width + x] = (uint8_t)((acc + 8) >> 4);
}

extern "C" int gaussian_blur_cuda(const GrayImage *src, GrayImage *dst,
                                  int block_size, CudaTiming *timing) {
    if (!src || !dst || !src->data || !dst->data || src->data == dst->data ||
        src->width <= 0 || src->height <= 0 ||
        src->width != dst->width || src->height != dst->height) {
        fprintf(stderr, "gaussian_blur_cuda: invalid arguments\n");
        return -1;
    }
    if (block_size != 16 && block_size != 32) {
        fprintf(stderr, "gaussian_blur_cuda: block size must be 16 or 32 (got %d)\n",
                block_size);
        return -1;
    }

    int rc = 0;
    const int width = src->width;
    const int height = src->height;
    const size_t bytes = (size_t)width * (size_t)height;

    uint8_t *d_in = NULL, *d_out = NULL;
    cudaEvent_t t_start = NULL, t_stop = NULL, k_start = NULL, k_stop = NULL;
    float kernel_ms = 0.0f, total_ms = 0.0f;

    const dim3 block((unsigned)block_size, (unsigned)block_size);
    const dim3 grid(((unsigned)width + block.x - 1) / block.x,
                    ((unsigned)height + block.y - 1) / block.y);

    /* Untimed setup: device allocation and event creation. */
    CUDA_TRY(cudaMalloc((void **)&d_in, bytes));
    CUDA_TRY(cudaMalloc((void **)&d_out, bytes));
    CUDA_TRY(cudaEventCreate(&t_start));
    CUDA_TRY(cudaEventCreate(&t_stop));
    CUDA_TRY(cudaEventCreate(&k_start));
    CUDA_TRY(cudaEventCreate(&k_stop));

    /* Timed: [H2D [kernel] D2H] */
    CUDA_TRY(cudaEventRecord(t_start));
    CUDA_TRY(cudaMemcpy(d_in, src->data, bytes, cudaMemcpyHostToDevice));

    CUDA_TRY(cudaEventRecord(k_start));
    gaussian_blur_kernel<<<grid, block>>>(d_in, d_out, width, height);
    CUDA_TRY(cudaGetLastError());
    CUDA_TRY(cudaEventRecord(k_stop));

    CUDA_TRY(cudaMemcpy(dst->data, d_out, bytes, cudaMemcpyDeviceToHost));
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
