#include "kernels.h"

/* See kernels.h for the shared blur rules. Integer math keeps it exact. */
void gaussian_blur_seq(const GrayImage *src, GrayImage *dst) {
    static const int w[3][3] = {
        { 1, 2, 1 },
        { 2, 4, 2 },
        { 1, 2, 1 }
    };

    if (!src || !dst || !src->data || !dst->data || src->data == dst->data) {
        return;
    }
    if (src->width <= 0 || src->height <= 0 ||
        src->width != dst->width || src->height != dst->height) {
        return;
    }

    const int width = src->width;
    const int height = src->height;
    const uint8_t *in = src->data;
    uint8_t *out = dst->data;

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int acc = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                const int ny = y + dy;
                if (ny < 0 || ny >= height) {
                    continue; /* zero padding */
                }
                const uint8_t *row = in + (size_t)ny * (size_t)width;
                for (int dx = -1; dx <= 1; ++dx) {
                    const int nx = x + dx;
                    if (nx < 0 || nx >= width) {
                        continue; /* zero padding */
                    }
                    acc += w[dy + 1][dx + 1] * row[nx];
                }
            }
            out[(size_t)y * (size_t)width + x] = (uint8_t)((acc + 8) >> 4);
        }
    }
}
