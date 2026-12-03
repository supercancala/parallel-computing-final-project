#ifndef IMAGE_H
#define IMAGE_H

#include <stddef.h>
#include <stdint.h>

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

/* Allocates a zero-initialized WxH image. On failure, returns data == NULL. */
GrayImage image_create(int width, int height);

/* Frees pixel memory and resets the struct. Safe to call on an empty image. */
void image_free(GrayImage *img);

/*
 * Pixel-wise comparison: max and mean absolute difference.
 * Returns 0 on success, -1 if the images are missing or differ in size.
 */
int image_compare(const GrayImage *a, const GrayImage *b,
                  int *max_diff, double *mean_diff);

/*
 * Loads a PGM (P2/P5) or PPM (P3/P6) file as a single-channel image.
 * Color is converted to gray (BT.601 luma); 16-bit samples are rescaled to
 * 8-bit. Returns 0 on success, -1 on error (message printed to stderr).
 */
int image_load(const char *path, GrayImage *out);

/* Saves as binary PGM (P5). Returns 0 on success, -1 on error. */
int image_save(const char *path, const GrayImage *img);

#ifdef __cplusplus
}
#endif

#endif /* IMAGE_H */
