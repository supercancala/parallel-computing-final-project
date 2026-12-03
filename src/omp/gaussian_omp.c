#include <stddef.h>
#include <omp.h>
#include "kernels.h"

static inline uint8_t convolve_pixel_3x3(const uint8_t * restrict src_data,
                                         int width, int height, int x, int y) {
    static const int kernel[3][3] = {
        {1, 2, 1},
        {2, 4, 2},
        {1, 2, 1}
    };

    int sum = 0;
    for (int ky = -1; ky <= 1; ++ky) {
        int ny = y + ky;
        /* Out-of-bounds rows contribute 0 (zero-padding, no renormalization) */
        if (ny < 0 || ny >= height) {
            continue;
        }
        const uint8_t *row_ptr = src_data + (size_t)ny * (size_t)width;

        for (int kx = -1; kx <= 1; ++kx) {
            int nx = x + kx;
            /* Out-of-bounds columns contribute 0 */
            if (nx < 0 || nx >= width) {
                continue;
            }
            sum += (int)row_ptr[nx] * kernel[ky + 1][kx + 1];
        }
    }

    /* Divide by 16 with rounding to nearest integer, matching standard integer convolution */
    return (uint8_t)((sum + 8) >> 4);
}

void gaussian_blur_omp(const GrayImage *src, GrayImage *dst, int num_threads, int is_dynamic) {
    if (!src || !dst || !src->data || !dst->data ||
        src->width != dst->width || src->height != dst->height) {
        return;
    }

    const int width = src->width;
    const int height = src->height;
    const uint8_t * restrict src_data = src->data;
    uint8_t * restrict dst_data = dst->data;

    omp_set_dynamic(0);

    if (is_dynamic) {
        #pragma omp parallel for num_threads(num_threads) schedule(dynamic) \
            default(none) shared(src_data, dst_data, width, height)
        for (int y = 0; y < height; ++y) {
            uint8_t *dst_row = dst_data + (size_t)y * (size_t)width;
            for (int x = 0; x < width; ++x) {
                dst_row[x] = convolve_pixel_3x3(src_data, width, height, x, y);
            }
        }
    } else {
        #pragma omp parallel for num_threads(num_threads) schedule(static) \
            default(none) shared(src_data, dst_data, width, height)
        for (int y = 0; y < height; ++y) {
            uint8_t *dst_row = dst_data + (size_t)y * (size_t)width;
            for (int x = 0; x < width; ++x) {
                dst_row[x] = convolve_pixel_3x3(src_data, width, height, x, y);
            }
        }
    }
}