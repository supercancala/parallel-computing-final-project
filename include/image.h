#ifndef IMAGE_H
#define IMAGE_H

#include <stddef.h>
#include <stdint.h>

/* extern "C" so the CUDA (C++) driver links against the C implementations. */
#ifdef __cplusplus
extern "C" {
#endif

/* Single-channel 8-bit image, row-major: pixel (x, y) is data[y * width + x]. */
typedef struct {
    int width;
    int height;
    int channels;  /* Always 1 */
    uint8_t *data;
} GrayImage;

/* Allocates a zero-initialized WxH image on the heap. Returns NULL on failure. */
GrayImage *image_create(int width, int height);

/* Frees the pixel buffer and the struct. Safe to call with NULL. */
void image_free(GrayImage *img);

/* Loads a binary 8-bit PGM (P5, maxval 255). Returns NULL on failure. */
GrayImage *image_load_pgm(const char *path);

/* Saves as binary PGM (P5). Returns 0 on success, -1 on failure. */
int image_save_pgm(const char *path, const GrayImage *img);

#ifdef __cplusplus
}
#endif

#endif /* IMAGE_H */
