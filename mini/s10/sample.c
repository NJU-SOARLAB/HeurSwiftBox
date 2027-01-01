#define S10_TRAIN
#include "features.h"

#include <stdlib.h>
S *create(int *size, F *head) {
    S *d = calloc(1, sizeof(S));
    if (!d)
        return NULL;
    *size = sizeof(S);
    if (head) {
        for (int j = 0; j < KM; j++)
            for (int i = 0; i < 32; i++) {
                F z = head[32 * j + i];
                d->dic[j][i] = z;
                d->C[j] -= .5f * z * z;
            }
        for (int i = 0; i < 32; i++) {
            d->sd[i] = head[KM * 32 + i];
            d->obj[i] = head[KM * 32 + 32 + i];
        }
    }
    return d;
}
void drop(S *d) {
    free(d);
}
void draw(S *d, U *im, int mode, int n, int *markers, F *vectors, B *b, F *x) {
    for (int j = 0; j < NLEVEL; j++) {
        grid(d, im, j);
        if (mode > 1)
            words(d, j);
        if (mode == 3)
            anchors(d, j);
    }
    if (mode == 3)
        for (int j = 0; j < NUM; j++)
            b[j] = d->b[j];
    if (mode == 0) {
        for (int j = 0; j < n; j++) {
            int t = markers[3 * j] % NLEVEL, w = N(t);
            patch(d->map[t] + (markers[3 * j + 1] % (w - 3)) +
                      (w + 1) * (markers[3 * j + 2] % (w * 3 / 4 - 3)),
                  w + 1, vectors + j * 32, 0);
        }
    }
    if (mode == 1)
        for (int j = 0; j < n; j++)
            b[j].s = gate(d, b[j], vectors + j * 32);
    if (mode >= 2)
        for (int j = 0; j < n; j++)
            describe(d, b[markers ? markers[j] : j], x + j * DIM);
}
void regions(S *d, B *b, int cnt, F *x, const F *W) {
    F buf[DIM];
    for (int j = 0; j < cnt; j++) {
        F *u = W ? buf : x + DIM * j;
        describe(d, b[j], u);
        if (W) {
            F *s = x + 20 * j;
            for (int c = 0; c < 20; c++)
                s[c] = W[DIM * 20 + c];
            for (int i = 0; i < DIM; i++)
                for (int c = 0; c < 20; c++)
                    s[c] += u[i] * W[20 * i + c];
        }
    }
}
