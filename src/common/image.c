#define _CRT_SECURE_NO_WARNINGS /* MSVC: allow fopen */
#include "image.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>

GrayImage image_create(int width, int height) {
    GrayImage img = { 0, 0, 1, NULL };
    if (width <= 0 || height <= 0) {
        return img;
    }
    img.data = (uint8_t *)calloc((size_t)width * (size_t)height, 1);
    if (img.data) {
        img.width = width;
        img.height = height;
    }
    return img;
}

void image_free(GrayImage *img) {
    if (!img) {
        return;
    }
    free(img->data);
    img->data = NULL;
    img->width = 0;
    img->height = 0;
}

int image_compare(const GrayImage *a, const GrayImage *b,
                  int *max_diff, double *mean_diff) {
    if (!a || !b || !a->data || !b->data ||
        a->width != b->width || a->height != b->height) {
        return -1;
    }
    const size_t n = (size_t)a->width * (size_t)a->height;
    int max_d = 0;
    unsigned long long sum = 0;
    for (size_t i = 0; i < n; ++i) {
        int d = (int)a->data[i] - (int)b->data[i];
        if (d < 0) d = -d;
        if (d > max_d) max_d = d;
        sum += (unsigned)d;
    }
    if (max_diff) *max_diff = max_d;
    if (mean_diff) *mean_diff = n ? (double)sum / (double)n : 0.0;
    return 0;
}

/* ---------------------------- PGM / PPM I/O ---------------------------- */

/* Reads one unsigned decimal header/ASCII token, skipping whitespace and '#' comments. */
static int read_uint(FILE *f, unsigned *out) {
    int c = fgetc(f);
    for (;;) {
        while (c != EOF && isspace(c)) c = fgetc(f);
        if (c == '#') {
            while (c != EOF && c != '\n' && c != '\r') c = fgetc(f);
            continue;
        }
        break;
    }
    if (c == EOF || !isdigit(c)) {
        return -1;
    }
    unsigned long v = 0;
    while (c != EOF && isdigit(c)) {
        v = v * 10 + (unsigned long)(c - '0');
        if (v > 0xFFFFFFu) return -1;
        c = fgetc(f);
    }
    /* For binary formats, exactly one whitespace byte follows maxval; it is consumed here. */
    *out = (unsigned)v;
    return 0;
}

/* Reads one sample (binary 8/16-bit big-endian, or ASCII) and rescales to 0..255. */
static int read_sample(FILE *f, int binary, unsigned maxval, uint8_t *out) {
    unsigned v;
    if (!binary) {
        if (read_uint(f, &v) != 0) return -1;
    } else if (maxval < 256) {
        int c = fgetc(f);
        if (c == EOF) return -1;
        v = (unsigned)c;
    } else {
        int hi = fgetc(f), lo = fgetc(f);
        if (hi == EOF || lo == EOF) return -1;
        v = ((unsigned)hi << 8) | (unsigned)lo;
    }
    if (v > maxval) v = maxval;
    *out = (maxval == 255) ? (uint8_t)v
                           : (uint8_t)((v * 255u + maxval / 2u) / maxval);
    return 0;
}

int image_load(const char *path, GrayImage *out) {
    if (!path || !out) {
        return -1;
    }
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "image_load: cannot open '%s'\n", path);
        return -1;
    }

    int rc = -1;
    GrayImage img = { 0, 0, 1, NULL };
    unsigned w = 0, h = 0, maxval = 0;
    char magic[2];

    if (fread(magic, 1, 2, f) != 2 || magic[0] != 'P' ||
        (magic[1] != '2' && magic[1] != '3' && magic[1] != '5' && magic[1] != '6')) {
        fprintf(stderr, "image_load: '%s' is not a PGM/PPM file (expected P2/P3/P5/P6). "
                        "Convert e.g. with: magick in.png -colorspace Gray out.pgm\n", path);
        goto done;
    }
    const int binary = (magic[1] == '5' || magic[1] == '6');
    const int color = (magic[1] == '3' || magic[1] == '6');

    if (read_uint(f, &w) || read_uint(f, &h) || read_uint(f, &maxval) ||
        w == 0 || h == 0 || maxval == 0 || maxval > 65535) {
        fprintf(stderr, "image_load: bad header in '%s'\n", path);
        goto done;
    }

    img = image_create((int)w, (int)h);
    if (!img.data) {
        fprintf(stderr, "image_load: out of memory (%ux%u)\n", w, h);
        goto done;
    }

    const size_t n = (size_t)w * (size_t)h;
    for (size_t i = 0; i < n; ++i) {
        if (!color) {
            if (read_sample(f, binary, maxval, &img.data[i])) goto truncated;
        } else {
            uint8_t r, g, b;
            if (read_sample(f, binary, maxval, &r) ||
                read_sample(f, binary, maxval, &g) ||
                read_sample(f, binary, maxval, &b)) goto truncated;
            /* BT.601 luma in fixed point: 0.299 R + 0.587 G + 0.114 B */
            img.data[i] = (uint8_t)((299u * r + 587u * g + 114u * b + 500u) / 1000u);
        }
    }

    *out = img;
    rc = 0;
    goto done;

truncated:
    fprintf(stderr, "image_load: '%s' is truncated or has invalid pixel data\n", path);
    image_free(&img);
done:
    fclose(f);
    return rc;
}

int image_save(const char *path, const GrayImage *img) {
    if (!path || !img || !img->data || img->width <= 0 || img->height <= 0) {
        return -1;
    }
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "image_save: cannot open '%s' for writing\n", path);
        return -1;
    }
    const size_t n = (size_t)img->width * (size_t)img->height;
    int ok = fprintf(f, "P5\n%d %d\n255\n", img->width, img->height) > 0 &&
             fwrite(img->data, 1, n, f) == n;
    ok = (fclose(f) == 0) && ok;
    if (!ok) {
        fprintf(stderr, "image_save: write failed for '%s'\n", path);
        return -1;
    }
    return 0;
}
