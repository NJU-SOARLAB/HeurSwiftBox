/* Build this translation unit with one of the self-contained C sources
 * and enable address/undefined behavior sanitizers. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if FIXED
#ifdef MARGINS
extern void d(int *, int *);
#elif defined(PACKED)
extern void d(int *, char *);
#elif defined(CHAR_INPUT)
extern void d(char *, float *);
#elif defined(WORKSPACE)
extern void d(unsigned char *, float *, void *);
#else
extern void d(unsigned char *, float *);
#endif
#else
extern void d(unsigned char *, int, int, float *);
#endif
static void frame(int w, int h) {
    size_t z = 4u * w * h;
    unsigned char *im = malloc(z);
    float *pred = malloc(5 * SLOTS * sizeof(float));
    if (!im || !pred)
        abort();
#ifdef WORKSPACE
    void *scratch = malloc(WORKSPACE);
    if (!scratch)
        abort();
#endif
    for (int test = 0; test < 4; test++) {
        for (size_t j = 0; j < z; j++)
            im[j] = test < 2    ? test * 255
                    : test == 2 ? (j >> 2 & 1) * 255
                                : (unsigned char)((j + 163u) * (j ^ 9271u));
        memset(pred, 0xff, 5 * SLOTS * sizeof(float));
#ifdef MARGINS
        int words[SLOTS] = {0};
        d(words, (int *)im);
        for (int i = 0; i < SLOTS; i++) {
            uint32_t b = (uint32_t)words[i];
            pred[5 * i] = ((b >> 20) & 7) * 32;
            pred[5 * i + 1] = ((b >> 23) & 7) * 20;
            pred[5 * i + 2] = 512 - ((b >> 26) & 7) * 32;
            pred[5 * i + 3] = 320 - (b >> 29) * 20;
            pred[5 * i + 4] = (b & 1048575) / 1048575.f;
        }
#elif defined(PACKED)
        int words[SLOTS * 2] = {0};
        d(words, (char *)im);
        for (int i = 0; i < SLOTS; i++) {
            uint32_t b = (uint32_t)words[2 * i];
            for (int k = 0; k < 4; k++)
                pred[5 * i + k] = ((b >> (8 * k)) & 255u) * 2;
            pred[5 * i + 4] = words[2 * i + 1] / 1044480.f;
        }
#elif defined(WORKSPACE)
        memset(scratch, test ? 0xff : 0, WORKSPACE);
        d(im, pred, scratch);
#elif FIXED
        d((void *)im, pred);
#else
        d(im, w, h, pred);
#endif
        for (int i = 0; i < SLOTS; i++) {
            float *q = pred + 5 * i;
            if (!(q[0] >= 0 && q[0] < q[2] && q[2] <= w + .001 && q[1] >= 0 && q[1] < q[3] &&
                  q[3] <= h + .001 && q[4] >= 0 && q[4] <= 1))
                abort();
        }
    }
#ifdef WORKSPACE
    free(scratch);
#endif
    free(pred);
    free(im);
}
int main(void) {
#if FIXED
    frame(FIXED, HEIGHT);
#else
    frame(1, 1);
    frame(320, 180);
    frame(1, 4096);
    frame(4096, 1);
    frame(568, 320);
    frame(4096, 4096);
#endif
}
