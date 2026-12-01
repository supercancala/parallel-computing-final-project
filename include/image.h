#ifndef IMAGE_H
#define IMAGE_H

#include <stdint.h>

typedef struct {
    int width;
    int height;
    uint8_t *data; /* Single-channel grayscale row-major buffer (height * width) */
} GrayImage;

GrayImage *image_create(int width, int height);
void image_free(GrayImage *img);

#endif /* IMAGE_H */