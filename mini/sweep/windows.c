#include <math.h>
typedef float F;
static F pos(F v) {
    return v > 0 ? v : 0;
}
static int P(int i) {
    return (i < 0 ? 0 : i > 31 ? 31 : i);
}
void windows(F *z, int *boxes, int count, F *out, int patch, int field, int stride, int extra) {
    F table[33 * 33 * 20] = {0};
    for (int y = 1; y <= 32; y++)
        for (int x = 1; x <= 32; x++)
            for (int i = 0; i < 10; i++) {
                F v = z[((y - 1) * 32 + x - 1) * 10 + i];
                F *q = table + 20 * (33 * y + x) + 2 * i;
                q[0] = v + q[-20] + q[-660] - q[-680];
                q[1] = v * v + q[-19] + q[-659] - q[-679];
            }
    for (int w = 0; w < count; w++) {
        int cx = boxes[4 * w], cy = boxes[4 * w + 1], a = boxes[w * 4 + 2], b = boxes[4 * w + 3];
        int r = patch / 2;
        for (int j = -r; j < r; j++)
            for (int k = -r; k < 0; k++) {
                F f[2][30];
                for (int d = 0; d < 2; d++) {
                    int x = cx + a * (d ? -k - 1 : k), y = cy + j * b;
                    int X = P(x + a - 1) + 1, Y = P(y + b - 1) + 1;
                    x = P(x);
                    y = P(y);
                    F s = 1.f / ((X - x) * (Y - y));
                    for (int i = 0; i < field; i++) {
                        int l = (field == 8 && i >= 4) ? i + 2 : i;
                        F *p = table + 2 * l;
                        F h[2];
                        for (int m = 0; m < 2; m++, p++)
                            h[m] = (p[20 * (33 * Y + X)] - p[20 * (33 * Y + x)] - p[20 * (33 * y + X)] +
                                    p[20 * (33 * y + x)]) *
                                   s;
                        f[d][i] = d && (l == 3 || l == 4) ? -h[0] : h[0];
                        f[d][field + i] = sqrtf(pos(h[1] - h[0] * h[0]));
                        f[d][field * 2 + i] = h[0] * h[0];
                    }
                }
                for (int i = 0; i < field * stride; i++)
                    *out++ = f[0][i] + f[1][i];
            }
        if (extra) {
            F t = (cx - 16) / 16.f, u = (cy - 16) / 16.f, v = (a - b) * 1.f / (a + b),
              r = (a + b - 8) / 8.f;
            *out++ = fabsf(t);
            *out++ = u;
            *out++ = fabsf(u);
            *out++ = v;
            *out++ = fabsf(v);
            *out++ = v * v;
            *out++ = r;
            *out++ = fabsf(r);
            *out++ = r * r;
            *out++ = u * v;
            *out++ = v * r;
            *out++ = u * r;
        }
    }
}
