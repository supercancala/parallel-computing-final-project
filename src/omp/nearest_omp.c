#include <math.h>
#include <stddef.h>
#include <omp.h>
#include "kernels.h"

static inline int clamp_int(int val, int min_val, int max_val) {
    if (val < min_val) return min_val;
    if (val > max_val) return max_val;
    return val;
}

void nearest_neighbor_omp(const GrayImage *src, GrayImage *dst, float scale,
                          int num_threads, int is_dynamic) {
    if (!src || !dst || !src->data || !dst->data || scale <= 0.0f) {
        return;
    }

    const int src_w = src->width;
    const int src_h = src->height;
    const int dst_w = dst->width;
    const int dst_h = dst->height;
    const float inv_scale = 1.0f / scale;
    const uint8_t * restrict src_data = src->data;
    uint8_t * restrict dst_data = dst->data;

    omp_set_dynamic(0);

    if (is_dynamic) {
        #pragma omp parallel for num_threads(num_threads) schedule(dynamic) \
            default(none) shared(src_data, dst_data, src_w, src_h, dst_w, dst_h, inv_scale)
        for (int out_y = 0; out_y < dst_h; ++out_y) {
            int src_y = clamp_int((int)lroundf((float)out_y * inv_scale), 0, src_h - 1);
            const uint8_t *src_row = src_data + (size_t)src_y * (size_t)src_w;
            uint8_t *dst_row = dst_data + (size_t)out_y * (size_t)dst_w;

            for (int out_x = 0; out_x < dst_w; ++out_x) {
                int src_x = clamp_int((int)lroundf((float)out_x * inv_scale), 0, src_w - 1);
                dst_row[out_x] = src_row[src_x];
            }
        }
    } else {
        #pragma omp parallel for num_threads(num_threads) schedule(static) \
            default(none) shared(src_data, dst_data, src_w, src_h, dst_w, dst_h, inv_scale)
        for (int out_y = 0; out_y < dst_h; ++out_y) {
            int src_y = clamp_int((int)lroundf((float)out_y * inv_scale), 0, src_h - 1);
            const uint8_t *src_row = src_data + (size_t)src_y * (size_t)src_w;
            uint8_t *dst_row = dst_data + (size_t)out_y * (size_t)dst_w;

            for (int out_x = 0; out_x < dst_w; ++out_x) {
                int src_x = clamp_int((int)lroundf((float)out_x * inv_scale), 0, src_w - 1);
                dst_row[out_x] = src_row[src_x];
            }
        }
    }
}