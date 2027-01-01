#include <cstdlib>
#include <cmath>
extern "C" void cues(const unsigned char *img, float *out, int n, int stride) {
    const int W = 576, H = 320;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            auto p = img + 4 * (x + y * W);
            int j = (x < stride || x + stride >= W) ? 0 : (int(p[1 + 4 * stride]) - p[1 - 4 * stride]);
            int k = (y < stride || y + stride >= H)
                        ? 0
                        : (int(p[1 + 4 * W * stride]) - p[1 - 4 * W * stride]);
            int a = abs(j), b = abs(k), m = a < b ? a : b;
            auto z = out + 12 * (x * n / W + y * n / H * n);
            z[0] += a - m;
            z[1] += b - m;
            z[2 + (j * k < 0)] += m;
            z[4] += j;
            z[5] += k;
            z[6] += *p - p[1];
            z[7] += p[2] - p[1];
            z[8] += p[1] - 128;
            z[9] += a + b;
            z[10] += a;
            z[11] += b;
        }
}
