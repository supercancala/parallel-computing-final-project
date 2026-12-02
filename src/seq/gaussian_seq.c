#include <stddef.h>
#include "kernels.h"

void gaussian_blur_seq(const GrayImage *src, GrayImage *dst) {
    if (!src || !dst || !src->data || !dst->data ||
        src->width != dst->width || src->height != dst->height) {
        return;
    }

    static const int kernel[3][3] = {
        {1, 2, 1},
        {2, 4, 2},
        {1, 2, 1}
    };

    const int width = src->width;
    const int height = src->height;
    const uint8_t *src_data = src->data;
    uint8_t *dst_data = dst->data;

    for (int y = 0; y < height; ++y) {
        uint8_t *dst_row = dst_data + (size_t)y * (size_t)width;

        for (int x = 0; x < width; ++x) {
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

            dst_row[x] = (uint8_t)((sum + 8) >> 4);
        }
    }
}