/*
 * Benchmark driver for the parallel image processing project.
 *
 * Protocol: load the image (untimed), run W untimed warm-up runs, then N timed
 * runs, and report the median and range (max - min). Disk I/O, allocation, and
 * format conversion are all outside the timed region.
 *
 * Optional partner code is linked in with compile-time flags:
 *   -DHAVE_NEAREST_SEQ   src/seq/nearest_seq.c is linked (seq scaling + scale --verify)
 *   -DHAVE_OMP           src/omp/*.c is linked (--mode omp)
 */
#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "image.h"
#include "kernels.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double now_ms(void) {
    static LARGE_INTEGER freq;
    LARGE_INTEGER t;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1000.0 / (double)freq.QuadPart;
}
#else
#include <time.h>
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1.0e6;
}
#endif

typedef enum { OP_BLUR, OP_SCALE } Op;
typedef enum { MODE_SEQ, MODE_OMP, MODE_CUDA } Mode;

typedef struct {
    const char *input;
    const char *out;
    int gen_w, gen_h;   /* --gen WxH: synthetic input instead of a file */
    Op op;
    Mode mode;
    float scale;
    int block;
    int runs;
    int warmup;
    int threads;
    int sched;          /* 0 static, 1 dynamic */
    int verify;
    int csv;
} Options;

static void usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s (--input <file.pgm|ppm> | --gen <W>x<H>) --op blur|scale [options]\n"
        "  --mode seq|omp|cuda   implementation to run (default seq)\n"
        "  --scale <float>       scale factor for --op scale, e.g. 0.5 or 2.0 (default 2.0)\n"
        "  --block 16|32         CUDA thread block edge (default 16)\n"
        "  --runs <n>            timed runs (default 5)\n"
        "  --warmup <n>          untimed warm-up runs (default 1)\n"
        "  --threads <n>         OpenMP threads (default 0 = runtime default)\n"
        "  --sched static|dynamic OpenMP schedule (default static)\n"
        "  --out <file.pgm>      save the result (binary PGM)\n"
        "  --verify              compare the result with the sequential reference\n"
        "  --csv                 also print one machine-readable CSV summary line\n",
        prog);
}

static int parse_args(int argc, char **argv, Options *o) {
    memset(o, 0, sizeof(*o));
    o->op = (Op)-1;
    o->mode = MODE_SEQ;
    o->scale = 2.0f;
    o->block = 16;
    o->runs = 5;
    o->warmup = 1;

    for (int i = 1; i < argc; ++i) {
        const char *a = argv[i];
        const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
#define NEED_VALUE() do { if (!v) { fprintf(stderr, "Missing value for %s\n", a); return -1; } ++i; } while (0)
        if (!strcmp(a, "--help") || !strcmp(a, "-h")) {
            return -1;
        } else if (!strcmp(a, "--input")) {
            NEED_VALUE(); o->input = v;
        } else if (!strcmp(a, "--gen")) {
            NEED_VALUE();
            if (sscanf(v, "%dx%d", &o->gen_w, &o->gen_h) != 2 || o->gen_w <= 0 || o->gen_h <= 0) {
                fprintf(stderr, "--gen expects WxH, e.g. 1920x1080\n"); return -1;
            }
        } else if (!strcmp(a, "--out")) {
            NEED_VALUE(); o->out = v;
        } else if (!strcmp(a, "--op")) {
            NEED_VALUE();
            if (!strcmp(v, "blur")) o->op = OP_BLUR;
            else if (!strcmp(v, "scale")) o->op = OP_SCALE;
            else { fprintf(stderr, "--op must be blur or scale\n"); return -1; }
        } else if (!strcmp(a, "--mode")) {
            NEED_VALUE();
            if (!strcmp(v, "seq")) o->mode = MODE_SEQ;
            else if (!strcmp(v, "omp")) o->mode = MODE_OMP;
            else if (!strcmp(v, "cuda")) o->mode = MODE_CUDA;
            else { fprintf(stderr, "--mode must be seq, omp, or cuda\n"); return -1; }
        } else if (!strcmp(a, "--scale")) {
            NEED_VALUE(); o->scale = (float)atof(v);
        } else if (!strcmp(a, "--block")) {
            NEED_VALUE(); o->block = atoi(v);
        } else if (!strcmp(a, "--runs")) {
            NEED_VALUE(); o->runs = atoi(v);
        } else if (!strcmp(a, "--warmup")) {
            NEED_VALUE(); o->warmup = atoi(v);
        } else if (!strcmp(a, "--threads")) {
            NEED_VALUE(); o->threads = atoi(v);
        } else if (!strcmp(a, "--sched")) {
            NEED_VALUE();
            if (!strcmp(v, "static")) o->sched = 0;
            else if (!strcmp(v, "dynamic")) o->sched = 1;
            else { fprintf(stderr, "--sched must be static or dynamic\n"); return -1; }
        } else if (!strcmp(a, "--verify")) {
            o->verify = 1;
        } else if (!strcmp(a, "--csv")) {
            o->csv = 1;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", a);
            return -1;
        }
#undef NEED_VALUE
    }

    if (!o->input == !o->gen_w) {
        fprintf(stderr, "Give exactly one of --input or --gen\n"); return -1;
    }
    if ((int)o->op < 0) {
        fprintf(stderr, "--op is required\n"); return -1;
    }
    if (o->op == OP_SCALE && !(o->scale > 0.0f)) {
        fprintf(stderr, "--scale must be > 0\n"); return -1;
    }
    if (o->block != 16 && o->block != 32) {
        fprintf(stderr, "--block must be 16 or 32\n"); return -1;
    }
    if (o->runs < 1 || o->warmup < 0) {
        fprintf(stderr, "--runs must be >= 1 and --warmup >= 0\n"); return -1;
    }
#ifndef HAVE_OMP
    if (o->mode == MODE_OMP) {
        fprintf(stderr, "--mode omp: this build has no OpenMP code (rebuild with -DHAVE_OMP)\n");
        return -1;
    }
#endif
#ifndef HAVE_NEAREST_SEQ
    if (o->op == OP_SCALE && (o->mode == MODE_SEQ || o->verify)) {
        fprintf(stderr, "Sequential scaling is not linked in this build "
                        "(rebuild with src/seq/nearest_seq.c and -DHAVE_NEAREST_SEQ)\n");
        return -1;
    }
#endif
    return 0;
}

/* Deterministic synthetic test pattern (gradient + texture). */
static GrayImage make_test_image(int w, int h) {
    GrayImage img = image_create(w, h);
    if (!img.data) return img;
    unsigned s = 12345u;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            s = s * 1103515245u + 12345u;
            int v = (x * 255) / (w > 1 ? w - 1 : 1) / 2 + ((x / 8 + y / 8) & 1) * 64 + (int)((s >> 16) & 63);
            img.data[(size_t)y * w + x] = (uint8_t)(v > 255 ? 255 : v);
        }
    }
    return img;
}

/* Runs the selected implementation once. Fills *ms (wall time for seq/omp,
 * kernel time for CUDA) and *total_ms (CUDA transfer-inclusive time). */
static int run_once(const Options *o, const GrayImage *src, GrayImage *dst,
                    double *ms, double *total_ms) {
    *total_ms = 0.0;
    if (o->mode == MODE_CUDA) {
        CudaTiming t = { 0.0, 0.0 };
        int rc = (o->op == OP_BLUR)
                     ? gaussian_blur_cuda(src, dst, o->block, &t)
                     : nearest_scale_cuda(src, dst, o->scale, o->block, &t);
        *ms = t.kernel_ms;
        *total_ms = t.total_ms;
        return rc;
    }

    double t0 = now_ms();
    if (o->mode == MODE_SEQ) {
        if (o->op == OP_BLUR) gaussian_blur_seq(src, dst);
#ifdef HAVE_NEAREST_SEQ
        else nearest_scale_seq(src, dst, o->scale);
#endif
    }
#ifdef HAVE_OMP
    else {
        if (o->op == OP_BLUR) gaussian_blur_omp(src, dst, o->threads, o->sched);
        else nearest_scale_omp(src, dst, o->scale, o->threads, o->sched);
    }
#endif
    *ms = now_ms() - t0;
    return 0;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Median and range (max - min) of n samples; does not modify the input. */
static void summarize(const double *v, int n, double *median, double *range) {
    double *s = (double *)malloc((size_t)n * sizeof(double));
    if (!s) { *median = *range = 0.0; return; }
    memcpy(s, v, (size_t)n * sizeof(double));
    qsort(s, (size_t)n, sizeof(double), cmp_double);
    *median = (n % 2) ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
    *range = s[n - 1] - s[0];
    free(s);
}

int main(int argc, char **argv) {
    Options o;
    if (parse_args(argc, argv, &o) != 0) {
        usage(argv[0]);
        return 2;
    }

    static const char *op_names[] = { "blur", "scale" };
    static const char *mode_names[] = { "seq", "omp", "cuda" };
    int exit_code = 1, verify_failed = 0;
    double *ms = NULL, *total = NULL;
    GrayImage src = { 0, 0, 1, NULL }, dst = { 0, 0, 1, NULL }, ref = { 0, 0, 1, NULL };

    /* ---- Untimed: load input, allocate output ---- */
    if (o.input) {
        if (image_load(o.input, &src) != 0) goto cleanup;
    } else {
        src = make_test_image(o.gen_w, o.gen_h);
        if (!src.data) { fprintf(stderr, "Out of memory\n"); goto cleanup; }
    }

    int dw = src.width, dh = src.height;
    if (o.op == OP_SCALE) {
        dw = nearest_scaled_dim(src.width, o.scale);
        dh = nearest_scaled_dim(src.height, o.scale);
    }
    dst = image_create(dw, dh);
    ms = (double *)calloc((size_t)o.runs, sizeof(double));
    total = (double *)calloc((size_t)o.runs, sizeof(double));
    if (!dst.data || !ms || !total) { fprintf(stderr, "Out of memory\n"); goto cleanup; }

    printf("input   : %s (%dx%d)\n", o.input ? o.input : "synthetic", src.width, src.height);
    printf("op      : %s", op_names[o.op]);
    if (o.op == OP_SCALE) printf(" x%g", o.scale);
    printf(" -> output %dx%d\n", dw, dh);
    printf("mode    : %s", mode_names[o.mode]);
    if (o.mode == MODE_CUDA) printf(" (block %dx%d)", o.block, o.block);
    if (o.mode == MODE_OMP) printf(" (threads %d, %s)", o.threads, o.sched ? "dynamic" : "static");
    printf("\nprotocol: %d warm-up + %d timed runs\n", o.warmup, o.runs);

    /* ---- Warm-up (untimed) ---- */
    for (int i = 0; i < o.warmup; ++i) {
        double a, b;
        if (run_once(&o, &src, &dst, &a, &b) != 0) goto cleanup;
    }

    /* ---- Timed runs ---- */
    for (int i = 0; i < o.runs; ++i) {
        if (run_once(&o, &src, &dst, &ms[i], &total[i]) != 0) goto cleanup;
        if (o.mode == MODE_CUDA)
            printf("  run %d: kernel %.4f ms, total %.4f ms\n", i + 1, ms[i], total[i]);
        else
            printf("  run %d: %.4f ms\n", i + 1, ms[i]);
    }

    double med, rng, tmed = 0.0, trng = 0.0;
    summarize(ms, o.runs, &med, &rng);
    if (o.mode == MODE_CUDA) {
        summarize(total, o.runs, &tmed, &trng);
        printf("kernel_ms: median %.4f, range %.4f\n", med, rng);
        printf("total_ms : median %.4f, range %.4f  (H2D + kernel + D2H)\n", tmed, trng);
    } else {
        printf("time_ms : median %.4f, range %.4f\n", med, rng);
    }

    /* ---- Verification against the sequential reference (untimed) ---- */
    if (o.verify) {
        ref = image_create(dw, dh);
        if (!ref.data) { fprintf(stderr, "Out of memory\n"); goto cleanup; }
        if (o.op == OP_BLUR) gaussian_blur_seq(&src, &ref);
#ifdef HAVE_NEAREST_SEQ
        else nearest_scale_seq(&src, &ref, o.scale);
#endif
        int maxd = 0;
        double meand = 0.0;
        image_compare(&dst, &ref, &maxd, &meand);
        verify_failed = (maxd != 0);
        printf("verify  : max_diff %d, mean_diff %.6f -> %s\n",
               maxd, meand, verify_failed ? "MISMATCH" : "MATCH");
    }

    if (o.csv) {
        /* op,mode,scale,block,threads,sched,in_w,in_h,out_w,out_h,runs,median_ms,range_ms,total_median_ms,total_range_ms */
        printf("CSV,%s,%s,%g,%d,%d,%s,%d,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f\n",
               op_names[o.op], mode_names[o.mode], o.op == OP_SCALE ? o.scale : 1.0f,
               o.mode == MODE_CUDA ? o.block : 0, o.threads, o.sched ? "dynamic" : "static",
               src.width, src.height, dw, dh, o.runs, med, rng, tmed, trng);
    }

    /* ---- Untimed: save output ---- */
    if (o.out) {
        if (image_save(o.out, &dst) != 0) goto cleanup;
        printf("saved   : %s\n", o.out);
    }
    exit_code = verify_failed ? 3 : 0;

cleanup:
    free(ms);
    free(total);
    image_free(&src);
    image_free(&dst);
    image_free(&ref);
    return exit_code;
}
