#include "swiftmask.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { W = 391, H = 320 };

static int test(int x, int y, int w, int h, int label) {
    const int n = w * h;
    size_t workspace = (size_t)n * 2 + 71874;
    float *scratch = malloc(workspace * sizeof(float));
    unsigned char *pixels = malloc(W * H * 4);
    signed char *s = malloc(n + 2);
    if (!scratch || !pixels || !s)
        return 0;
    int fg = (n - 1) / 2;
    for (int i = 0; i < W * H; i++) {
        int dx = i % W - x, dy = i / W - y;
        int hot = dx >= w / 4 && dx < w - w / 4 && dy >= h / 4 && dy < h - h / 4;
        memset(pixels + i * 4, hot ? 255 : 0, 4);
    }
    int ok = 1;
    for (int pass = 0; pass < 3; pass++) {
        memset(scratch, 255, workspace * sizeof(float));
        memset(s, 0, n + 2);
        s[0] = 109;
        s[n + 1] = -77;
        if (pass) {
            s[1 + fg] = pass == 1 ? 1 : -1;
            if (fg != 0)
                s[1] = -s[1 + fg];
        }
        m(pixels, W, H, x, y, w, h, label, s + 1, scratch);
        if (s[0] != 109 || s[n + 1] != -77)
            ok = 0;
        for (int i = 1; i <= n; i++)
            if (s[i] != 0 && s[i] != 1)
                ok = 0;
        if (pass && (s[1 + fg] != (pass == 1) || (fg && s[1] != (pass != 1))))
            ok = 0;
        if (!pass && w > 30 && h > 30 && (!s[w * (h / 2) + w / 2 + 1] || s[1]))
            ok = 0;
    }
    free(pixels);
    free(s);
    free(scratch);
    return ok;
}

int main(void) {
    const int boxes[][4] = {
        {0, 0, W, H},         {0, H - 1, W, 1},  {W - 1, 0, 1, H},           {0, 0, 1, 1},
        {W - 1, H - 1, 1, 1}, {7, 11, 195, 209}, {W - 90, H - 120, 90, 120}, {12, 0, W - 12, 3}};
    for (unsigned i = 0; i < sizeof boxes / sizeof *boxes; i++) {
        const int *q = boxes[i];
        if (!test(q[0], q[1], q[2], q[3], i == 0 ? -1 : (int)i)) {
            fprintf(stderr, "SwiftMask crop %u failed\n", i);
            return 1;
        }
    }
    return 0;
}
