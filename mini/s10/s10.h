#ifndef HEUR_SWIFTBOX_S10_H
#define HEUR_SWIFTBOX_S10_H
#ifdef __cplusplus
extern "C" {
#endif
enum {
    S10_WIDTH = 512,
    S10_HEIGHT = 384,
    S10_BOXES = 60,
    S10_WORKSPACE = 4 * 1024 * 1024
};
/* Packed RGBA input. The caller supplies 60 x 5 floats and a separate,
 * malloc-aligned scratch allocation of S10_WORKSPACE bytes. No initialization
 * is needed. Row i represents VOC class i % 20. Its fields are left, top,
 * right, bottom and score. Filter by score, then sort as needed. */
void d(unsigned char *pixels, float *rows, void *scratch);
#ifdef __cplusplus
}
#endif
#endif
