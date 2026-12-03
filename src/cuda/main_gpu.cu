#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "image.h"
#include "kernels.h"

#define TRIALS 5

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static void stats(double arr[TRIALS], double *median, double *range) {
    double sorted[TRIALS];
    memcpy(sorted, arr, TRIALS * sizeof(double));
    qsort(sorted, TRIALS, sizeof(double), cmp_double);
    *median = sorted[TRIALS / 2];
    *range = sorted[TRIALS - 1] - sorted[0];
}

static int max_abs_diff(const GrayImage *a, const GrayImage *b) {
    if (a->width != b->width || a->height != b->height) return -1;
    size_t n = (size_t)a->width * (size_t)a->height;
    int max_d = 0;
    for (size_t i = 0; i < n; ++i) {
        int d = abs((int)a->data[i] - (int)b->data[i]);
        if (d > max_d) max_d = d;
    }
    return max_d;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <input.pgm> <blur|scale> <16|32> <scale_factor> [output.pgm]\n", argv[0]);
        return 1;
    }

    const char *in_path = argv[1];
    const char *op = argv[2];
    int block_size = atoi(argv[3]);
    float scale = strtof(argv[4], NULL);
    const char *out_path = (argc >= 6) ? argv[5] : NULL;

    int is_scale = (strcmp(op, "scale") == 0);
    if (!is_scale && strcmp(op, "blur") != 0) {
        fprintf(stderr, "Error: operation must be 'blur' or 'scale'\n");
        return 1;
    }
    if (!is_scale) scale = 1.0f;

    GrayImage *src = image_load_pgm(in_path);
    if (!src) {
        fprintf(stderr, "Error: failed to load %s\n", in_path);
        return 1;
    }

    int dst_w = is_scale ? (int)lroundf(src->width * scale) : src->width;
    int dst_h = is_scale ? (int)lroundf(src->height * scale) : src->height;

    GrayImage *ref = image_create(dst_w, dst_h);
    GrayImage *dst = image_create(dst_w, dst_h);
    if (!ref || !dst) {
        fprintf(stderr, "Error: memory allocation failed\n");
        image_free(src); image_free(ref); image_free(dst);
        return 1;
    }

    /* Compute sequential ground truth */
    if (is_scale) nearest_neighbor_seq(src, ref, scale);
    else          gaussian_blur_seq(src, ref);

    /* 1 untimed warm-up pass (initializes CUDA context) */
    CudaTiming t_warm = {0.0f, 0.0f};
    int rc = is_scale ? nearest_neighbor_cuda(src, dst, scale, block_size, &t_warm)
                      : gaussian_blur_cuda(src, dst, block_size, &t_warm);
    if (rc != 0) {
        image_free(src); image_free(ref); image_free(dst);
        return 1;
    }

    /* 5 timed runs */
    double k_times[TRIALS], t_times[TRIALS];
    for (int i = 0; i < TRIALS; ++i) {
        CudaTiming t = {0.0f, 0.0f};
        rc = is_scale ? nearest_neighbor_cuda(src, dst, scale, block_size, &t)
                      : gaussian_blur_cuda(src, dst, block_size, &t);
        if (rc != 0) {
            image_free(src); image_free(ref); image_free(dst);
            return 1;
        }
        k_times[i] = (double)t.kernel_ms;
        t_times[i] = (double)t.total_ms;
    }

    double k_med, k_rng, t_med, t_rng;
    stats(k_times, &k_med, &k_rng);
    stats(t_times, &t_med, &t_rng);

    int diff = max_abs_diff(ref, dst);

    printf("op=%s | mode=cuda | block=%dx%d | scale=%.2f | "
           "kernel_median=%.4f ms | kernel_range=%.4f ms | "
           "total_median=%.4f ms | total_range=%.4f ms | max_diff=%d\n",
           op, block_size, block_size, scale,
           k_med, k_rng, t_med, t_rng, diff);

    if (out_path) {
        image_save_pgm(out_path, dst);
    }

    image_free(src);
    image_free(ref);
    image_free(dst);
    return (diff == 0) ? 0 : 1;
}