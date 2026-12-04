#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>
#include "image.h"

GrayImage *image_create(int width, int height) {
    GrayImage *img = (GrayImage *)malloc(sizeof(GrayImage));
    if (!img) return NULL;
    img->width = width;
    img->channels = 1;
    img->height = height;
    img->data = (uint8_t *)calloc((size_t)width * (size_t)height, sizeof(uint8_t));
    if (!img->data) {
        free(img);
        return NULL;
    }
    return img;
}

void image_free(GrayImage *img) {
    if (!img) return;
    free(img->data);
    free(img);
}

static void skip_comments(FILE *fp) {
    int ch;
    while ((ch = fgetc(fp)) != EOF) {
        if (isspace(ch)) continue;
        if (ch == '#') {
            while ((ch = fgetc(fp)) != EOF && ch != '\n') {}
        } else {
            ungetc(ch, fp);
            break;
        }
    }
}

GrayImage *image_load_pgm(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;

    char magic[3] = {0};
    if (fscanf(fp, "%2s", magic) != 1 || magic[0] != 'P' || magic[1] != '5') {
        fclose(fp);
        return NULL;
    }

    int w = 0, h = 0, maxval = 0;
    skip_comments(fp);
    if (fscanf(fp, "%d", &w) != 1) { fclose(fp); return NULL; }
    skip_comments(fp);
    if (fscanf(fp, "%d", &h) != 1) { fclose(fp); return NULL; }
    skip_comments(fp);
    if (fscanf(fp, "%d", &maxval) != 1 || maxval != 255) { fclose(fp); return NULL; }
    fgetc(fp); /* Consume single whitespace byte before pixel data */

    GrayImage *img = image_create(w, h);
    if (!img) { fclose(fp); return NULL; }

    size_t count = (size_t)w * (size_t)h;
    if (fread(img->data, 1, count, fp) != count) {
        image_free(img);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    return img;
}

int image_save_pgm(const char *path, const GrayImage *img) {
    if (!img || !img->data) return -1;
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    fprintf(fp, "P5\n%d %d\n255\n", img->width, img->height);
    size_t count = (size_t)img->width * (size_t)img->height;
    fwrite(img->data, 1, count, fp);
    fclose(fp);
    return 0;
}
