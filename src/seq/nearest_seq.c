#include <math.h>
#include <stddef.h>
#include "kernels.h"

static inline int clamp_int(int val, int min_val, int max_val) {
    if (val < min_val) return min_val;
    if (val > max_val) return max_val;
    return val;
}

/*
 * Sequential Nearest-Neighbor Resampling
 * - Supports arbitrary scale factors (e.g., 0.5f downsampling, 2.0f upsampling)
 * - Clamps out-of-bounds source coordinates to [0, width - 1] and [0, height - 1]
 * - Assumes dst is pre-allocated with dimensions:
 *     dst->width  = (int)lroundf(src->width * scale)
 *     dst->height = (int)lroundf(src->height * scale)
 */
void nearest_neighbor_seq(const GrayImage *src, GrayImage *dst, float scale) {
    if (!src || !dst || !src->data || !dst->data || scale <= 0.0f) {
        return;
    }

    const int src_w = src->width;
    const int src_h = src->height;
    const int dst_w = dst->width;
    const int dst_h = dst->height;
    const float inv_scale = 1.0f / scale;

    for (int out_y = 0; out_y < dst_h; ++out_y) {
        /* Map destination row to nearest source row and clamp to image edges */
        int src_y = (int)lroundf((float)out_y * inv_scale);
        src_y = clamp_int(src_y, 0, src_h - 1);

        const uint8_t *src_row = src->data + (size_t)src_y * (size_t)src_w;
        uint8_t *dst_row = dst->data + (size_t)out_y * (size_t)dst_w;

        for (int out_x = 0; out_x < dst_w; ++out_x) {
            /* Map destination column to nearest source column and clamp */
            int src_x = (int)lroundf((float)out_x * inv_scale);
            src_x = clamp_int(src_x, 0, src_w - 1);

            dst_row[out_x] = src_row[src_x];
        }
    }
}
