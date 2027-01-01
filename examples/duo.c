/* cc -std=c11 -O3 -ffp-contract=off -fno-math-errno examples/duo.c \
 *    mask/release/duomask.c -lm -o duo
 * ./duo < frame.rgba > mask.pgm
 * Input is one packed 512 x 384 RGBA frame. Writes the strongest candidate's
 * full-frame mask as binary PGM. There is deliberately no score threshold. */
#include "../mask/swiftmask.h"
#include "../mini/s10/s10.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { PIXELS = S10_WIDTH * S10_HEIGHT };
static unsigned char rgba[4 * PIXELS], image[PIXELS];

int main(void) {
    if (fread(rgba, 4, PIXELS, stdin) != PIXELS) {
        fprintf(stderr, "Expected 512 x 384 packed RGBA pixels\n");
        return 1;
    }
    float boxes[S10_BOXES * 5];
    void *scratch = malloc(S10_WORKSPACE);
    if (!scratch)
        return 1;
    d(rgba, boxes, scratch);
    int best = 0;
    for (int i = 1; i < S10_BOXES; ++i)
        if (boxes[5 * i + 4] > boxes[5 * best + 4])
            best = i;
    const float *box = boxes + 5 * best;
    int x = (int)box[0], y = (int)box[1];
    int w = (int)ceilf(box[2]) - x, h = (int)ceilf(box[3]) - y;
    /* d has finished. Reuse its scratch memory as labels and mask workspace. */
    _Static_assert(PIXELS + sizeof(float) * (2 * PIXELS + 71874) <= S10_WORKSPACE,
                   "mask must fit in detector workspace");
    signed char *mask = scratch;
    float *work = (float *)(mask + PIXELS);
    memset(mask, 0, (size_t)w * h);
    m(rgba, S10_WIDTH, S10_HEIGHT, x, y, w, h, best % 20, mask, work);
    for (int j = 0; j < h; ++j)
        for (int i = 0; i < w; ++i)
            image[(y + j) * S10_WIDTH + x + i] = 255 * mask[j * w + i];
    free(scratch);
    fprintf(stderr, "class %d, score %.4f, crop %d %d %d %d\n", best % 20, box[4], x, y, w, h);
    printf("P5\n%d %d\n255\n", S10_WIDTH, S10_HEIGHT);
    return fwrite(image, 1, PIXELS, stdout) == PIXELS ? 0 : 1;
}
