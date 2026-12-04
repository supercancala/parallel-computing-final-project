#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include "image.h"
#include "kernels.h"

GrayImage *image_load_pgm(const char *path);
int image_save_pgm(const char *path, const GrayImage *img);

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static int verify_exact(const GrayImage *ref, const GrayImage *test) {
    if (ref->width != test->width || ref->height != test->height) return -1;
    size_t n = (size_t)ref->width * (size_t)ref->height;
    int max_diff = 0;
    for (size_t i = 0; i < n; ++i) {
        int diff = abs((int)ref->data[i] - (int)test->data[i]);
        if (diff > max_diff) max_diff = diff;
    }
    return max_diff;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <input.pgm> <blur|scale> <seq|omp> <threads> [static|dynamic] [scale_factor] [out.pgm]\n", argv[0]);
        return 1;
    }

    const char *in_path  = argv[1];
    const char *op       = argv[2];
    const char *mode     = argv[3];
    int threads          = atoi(argv[4]);
    int is_dynamic       = (argc > 5 && strcmp(argv[5], "dynamic") == 0) ? 1 : 0;
    float scale          = (argc > 6) ? strtof(argv[6], NULL) : 1.0f;
    const char *out_path = (argc > 7) ? argv[7] : NULL;

    GrayImage *src = image_load_pgm(in_path);
    if (!src) {
        fprintf(stderr, "Failed to load %s\n", in_path);
        return 1;
    }

    int is_scale = (strcmp(op, "scale") == 0);
    int dst_w = is_scale ? (int)lroundf(src->width * scale) : src->width;
    int dst_h = is_scale ? (int)lroundf(src->height * scale) : src->height;

    GrayImage *ref = image_create(dst_w, dst_h);
    GrayImage *dst = image_create(dst_w, dst_h);

    /* Compute sequential reference once for pixel accuracy check */
    if (is_scale) nearest_neighbor_seq(src, ref, scale);
    else          gaussian_blur_seq(src, ref);

    /* 1 untimed warm-up run */
    if (strcmp(mode, "seq") == 0) {
        if (is_scale) nearest_neighbor_seq(src, dst, scale);
        else          gaussian_blur_seq(src, dst);
    } else {
        if (is_scale) nearest_neighbor_omp(src, dst, scale, threads, is_dynamic);
        else          gaussian_blur_omp(src, dst, threads, is_dynamic);
    }

    /* 5 recorded repetitions */
    double times_ms[5];
    for (int t = 0; t < 5; ++t) {
        double t0 = omp_get_wtime();
        if (strcmp(mode, "seq") == 0) {
            if (is_scale) nearest_neighbor_seq(src, dst, scale);
            else          gaussian_blur_seq(src, dst);
        } else {
            if (is_scale) nearest_neighbor_omp(src, dst, scale, threads, is_dynamic);
            else          gaussian_blur_omp(src, dst, threads, is_dynamic);
        }
        times_ms[t] = (omp_get_wtime() - t0) * 1000.0;
    }

    int max_diff = verify_exact(ref, dst);
    qsort(times_ms, 5, sizeof(double), cmp_double);
    double median_ms = times_ms[2];
    double range_ms  = times_ms[4] - times_ms[0];

    printf("op=%s | mode=%s | p=%d | sched=%s | scale=%.2f | median=%.4f ms | range=%.4f ms | max_diff=%d\n",
           op, mode, threads, is_dynamic ? "dynamic" : "static", scale, median_ms, range_ms, max_diff);

    if (out_path) {
        image_save_pgm(out_path, dst);
    }

    image_free(src);
    image_free(ref);
    image_free(dst);
    return (max_diff == 0) ? 0 : 1;
}
