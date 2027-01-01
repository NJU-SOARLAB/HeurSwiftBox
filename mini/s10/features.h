// Train the appearance templates on four grids. At inference, a fifth level
// and a different grid origin increase coverage without another parameter set.
// No allocation, state between frames, file I/O or external parameter lookup.
#define KM 10
#define RAD 4
#define CNT 352
#if defined(S10_TRAIN) || defined(S10_FOUR_SCALES)
#define NLEVEL 4
#define MAP_CELLS 17020
#define HEIGHT(w) ((w) * 3 / 4)
#else
#define NLEVEL 5
#define MAP_CELLS 19860
#define HEIGHT(w) (w >> 2) * 3
#endif
#define DIM 1168
#define BASE 528
#define BOD 3
#define NUM (CNT * NLEVEL)
typedef unsigned char U;
typedef float F;
typedef struct {
    F f[16], r[32];
    int k;
} T;
typedef struct {
    F s;
    int x, y, a, b, n;
} B;
typedef struct {
    T p[MAP_CELLS], *map[NLEVEL];
    B b[NUM];
    F dic[KM][32], C[KM], sd[32], obj[32];
} S;
#if defined(S10_SIMD)
// The caller's RGBA buffer is not vector-aligned. The same operations act on
// four independent channels at a time, without reassociating any reductions.
typedef float VF __attribute__((vector_size(16), aligned(4), may_alias));
#endif
#define A __builtin_fabsf
#define Q __builtin_sqrtf
F L(F x, F y) {
    return x < y ? x : y;
}
F H(F x, F y) {
    return x > y ? x : y;
}
#if defined(__wasm__) || defined(S10_PACKED)
__attribute__((noinline))
#endif
int N(int j) {
#if defined(S10_TRAIN) || defined(S10_FOUR_SCALES)
    return 48 + j * 16;
#else
    return 36 + j * 16;
#endif
}
#if defined(__wasm__) || defined(S10_PACKED)
__attribute__((noinline))
#endif
F R(T *p, int k, int a, int b) {
    return p->f[k] - p[a].f[k] + p[a + b].f[k] - p[b].f[k];
}
// Pool unsigned direction, signed derivatives, texture and colour in each cell.
// The extra zero row and column support constant-time rectangular sums.
void grid(S *d, U *i, int level) {
#ifdef S10_TRAIN
    // Keep the four-scale feature sampler used during model selection.
    // Its table of centres and gain values persists between images.
    int w = N(level), h = w * 3 / 4, n = (w + 1) * (h + 1), j, x, y, k;
    T *p = d->map[level] =
        level ? d->map[level - 1] + (N(level - 1) + 1) * (N(level - 1) * 3 / 4 + 1) : d->p;
    __builtin_memset(p, 0, n * sizeof(T));
#else
    // Every grid width is divisible by four. Consecutive grids grow by
    // 16 columns and 12 rows. The extra border makes the previous pitch
    // w - 15 and its number of rows h - 11.
    int w = N(level), h = HEIGHT(w), j, x, y, k;
    T *p = d->map[level] = level ? d->map[level - 1] + (w - 15) * (h - 11) : d->p;
#endif
    // h/384 equals w/512 for every scale.
    for (j = 513; j < 196095; j++) {
        if (j % 512 - 1u > 509)
            continue;
        U *f = i + j * 4 + 1;
        F u = f[4] - f[-4], v = f[2048] - f[-2048], a = A(u), b = A(v), m = H(a, b), r = L(a, b);
        F t = 2 * r / (m + .00001f), g = (m + .375f * r) / (1 + .005f * m);
        if (a < b)
            t = 4 - t;
        if (u * v < 0)
            t = 8 - t;
        k = t;
#ifdef S10_TRAIN
        F *q = p[j % 512 * w / 512 + j / 512 * h / 384 * (w + 1) + w + 2].f;
#else
        F *q = p[j % 512u * w / 512 + j / 512u * w / 512 * (w + 1) + w + 2].f;
#endif
        q[k & 7] += g * (1 + k - t);
        q[(k + 1) & 7] += g * (t - k);
#ifdef S10_SIMD
        ((VF *)q)[2] += (VF){u, v, g, *f - 128};
        F u0 = f[-1] - *f, v0 = f[1] - *f;
        ((VF *)q)[3] += (VF){u0, v0, A(u0) + A(v0), 1};
#else
        q[8] += u;
        q[9] += v;
        q[10] += g;
        q[11] += *f - 128;
        u = f[-1] - *f;
        v = f[1] - *f;
        q[12] += u;
        q[13] += v;
        q[14] += A(u) + A(v);
        q[15]++;
#endif
    }
    for (y = 1; y <= h; y++)
        for (x = 1; x <= w; x++) {
            T *r = p + y * (w + 1) + x;
            F *f = r->f, t = f[10], m = f[15], v = 1 / (t + 3 * m);
            for (k = 8; k--;)
                f[k] = Q(L(.56f, f[k] * v));
            f[8] *= v * .42f;
            f[9] *= v * .42f;
            f[10] = t / (t + 18 * m);
            f[11] /= m * 250;
            f[12] /= m * 130;
            f[13] /= m * 130;
            f[14] /= m * 160;
            f[15] = .25f;
            for (k = 16; k--;)
                f[k] += r[-1].f[k] + r[-w - 1].f[k] - r[-w - 2].f[k];
        }
}
// Eight mean directions plus horizontal, vertical and diagonal differences.
// Signed intensity and contrast terms replace a subset of the diagonal terms.
void patch(T *r, int t, F *p, int flip) {
    F norm = 0;
    for (int k = 0; k < 8; k++) {
        F a[4], z = 0;
        int c = k < 4 ? 2 * k : k + 4;
        for (int j = 4; j--;) {
            T *q = r + 2 * ((j / 2) * t + ((j & 1) ^ flip));
            z += R(q, flip ? (-k & 7) : k, 2, 2 * t);
            a[j] = R(q, flip && c < 8 ? (-c & 7) : c, 2, 2 * t) * (flip && c == 8 ? -.25f : .25f);
        }
        *p = z / 16 - .23f;
        p[8] = (*a - a[1] + a[2] - a[3]) * .25f;
        p[16] = (*a + a[1] - a[2] - a[3]) * .25f;
        p[24] = k < 4 ? R(r, 8 + k, 4, 4 * t) * (k == 2       ? .02375f
                                                 : k == 3     ? .0125f
                                                 : !k && flip ? -.0625f
                                                              : .0625f) -
                            (k == 2 ? .145f : 0)
                      : (*a - a[1] - a[2] + a[3]) * .3f;
        p++;
    }
    p -= 8;
    for (int j = 32; j--;)
        norm += p[j] * p[j];
    for (int j = 32; j--;)
        p[j] /= Q(norm + .04f);
}
// Assign either orientation to a shared word, then whiten its residual.
void words(S *d, int l) {
    int w = N(l), h = HEIGHT(w), x, y, k, j;
    T *p = d->map[l];
    for (y = 1; y < h; y++)
        for (x = 1; x < w; x++) {
            T *b = p + (w + 1) * y + x;
            F v[32], peak = -1e5f;
            for (int f = 2; f--;) {
                patch(p + (int)L(H(x - 2, 0), w - 4) + (w + 1) * (int)L(H(y - 2, 0), h - 4), w + 1, v,
                      f);
                for (k = 0; k < KM; k++) {
                    F s = d->C[k], *q = d->dic[k];
                    for (j = 32; j--;)
                        s += v[j] * q[j];
                    if (s > peak) {
                        peak = s;
                        b->k = k * 32;
                        for (j = 32; j--;)
                            b->r[j] = (v[j] - q[j]) * d->sd[j];
                    }
                }
            }
        }
}
// Sixteen inexpensive geometry cues in a fixed channel order.
void geom(B b, F *g) {
    int w = N(b.n), h = HEIGHT(w);
    F x = A(b.x * 2.f / w - 1), y = b.y * 2.f / h - 1, r = BOD * (b.a / (F)w + b.b / (F)h),
      a = (b.a - b.b) / (F)(b.a + b.b);
    *g = x;
    g[1] = y;
    g[2] = A(y);
    g[3] = r;
    g[4] = a;
    g[5] = A(a);
    g[6] = a * a;
    g[7] = r * r;
    g[8] = x * a;
    g[9] = y * a;
    g[10] = a * r;
    g[11] = y * r;
    g[12] = x * r;
    g[13] = x * y;
    g[14] = A(r - .5f);
    g[15] = x * x;
}
// Compare each window with one larger and one smaller rectangle.
F gate(S *d, B b, F *g) {
    int w = N(b.n), h = HEIGHT(w), a = b.a, u = b.b, x = b.x, y = b.y, k;
    T *p = d->map[b.n];
    F s = 0, v = 0;
#ifdef S10_TRAIN
    // Preserve the fitting pass's summation order. The offline compiler
    // uses fast-math, where a different reduction can change mined windows.
    for (k = 0; k < 8; k++) {
        F m[3];
        for (int j = 0; j < 3; j++) {
            int l = BOD + j - 1;
            int X = H(0, x - l * a), Y = H(0, y - l * u);
            int i = L(w, x + l * a) - X, t = L(h, y + l * u) - Y;
            m[j] = R(p + Y * (w + 1) + X, k < 2 ? k * 4 : k + 8, i, t * (w + 1)) / (i * t);
        }
        g[k] = m[1];
        g[k + 8] = m[1] - m[2];
        g[k + 16] = m[1] - m[0];
        v += A(m[1] - m[2]);
    }
#else
    // Compute the eight channels for the box, the outer ring and the
    // inner rectangle in that order. Rectangle coordinates are shared.
    for (int j = 0; j < 3; j++) {
        int l = 2 + (j + 1) % 3;
        int X = H(0, x - l * a), Y = H(0, y - l * u);
        int i = L(w, x + l * a) - X, t = L(h, y + l * u) - Y;
        for (k = 8; k--;) {
            F z = R(p + Y * (w + 1) + X, k < 2 ? k * 4 : k + 8, i, t * (w + 1)) / (i * t);
            g[j * 8 + k] = j ? g[k] - z : z;
        }
    }
    for (k = 0; k < 8; k++) {
        v += A(g[k + 8]);
    }
#endif
    g[24] = v;
    g[25] = a / (F)w;
    g[26] = u / (F)h;
    g[27] = A((a - u) / (F)(a + u));
    g[28] = A(x * 2.f / w - 1);
    g[29] = y * 2.f / h - 1;
    g[30] = A(g[29]);
    g[31] = 1;
    for (k = 32; k--;)
        s += d->obj[k] * g[k];
    return s;
}
// A cyclic set of competitions keeps 352 candidates at each scale.
// The smallest inference grid has 707 legal windows, so every slot gets a winner.
void anchors(S *d, int n) {
    int w = N(n), h = HEIGHT(w), j = 0, a, b, x, y;
    B *q = d->b + n * CNT;
    F g[32];
    for (int m = CNT; m--;)
        q[m].s = -1e5f;
    for (a = 1; a * 2 * BOD <= w; a++)
        for (b = 1; b * 2 * BOD <= h; b++)
            if (a <= b * 4 && b <= a * 3)
                for (y = b * BOD; y + b * BOD <= h; y += b + 1)
                    for (x = a * BOD; x + a * BOD <= w; x += a + 1) {
                        B r = {0, x, y, a, b, n};
                        r.s = gate(d, r, g);
                        if (r.s > q[j].s)
                            q[j] = r;
                        if (++j == CNT)
                            j = 0;
                    }
}
// A symmetric 8 x 8 root consumes 512 coefficients. Append shape and
// two square-root-normalized residual moments pooled across the pyramid.
void describe(S *d, B b, F *out) {
    int a = b.a, u = b.b, w = N(b.n), h = HEIGHT(w), j, k, i, z;
    F t = 0;
    T *r = d->map[b.n];
    for (j = -RAD; j < RAD; j++)
        for (k = -RAD; k < 0; k++, out += 16) {
            __builtin_memset(out, 0, 16 * sizeof(F));
            for (z = 2; z--;) {
                int x = b.x + a * (z ? -1 - k : k), y = b.y + j * u;
                if ((unsigned)x > (unsigned)(w - a) || (unsigned)y > (unsigned)(h - u))
                    continue;
                T *p = r + y * (w + 1) + x;
                for (i = 16; i--;)
                    out[i] += R(p, z && i < 8 ? (-i & 7) : i, a, u * (w + 1)) * (z && i == 8 ? -1 : 1) /
                              (a * u);
            }
        }
    geom(b, out);
    out += 16;
    __builtin_memset(out, 0, KM * 64 * sizeof(F));
    for (z = NLEVEL; z--;) {
        int n = N(z);
        int x0 = (b.x - BOD * a) * n / w, x1 = ((b.x + BOD * a) * n - 1) / w,
            y0 = (b.y - BOD * u) * n / w, y1 = ((b.y + BOD * u) * n - 1) / w;
        int step = 1 + (y1 - y0 + x1 - x0) / 34;
        F v = 128.f / n * step * step;
        for (j = y0 + 1; j <= y1; j += step)
            for (k = x0 + 1; k <= x1; k += step) {
                T *p = d->map[z] + (n + 1) * j + k;
                F *q = out + p->k;
#ifdef S10_SIMD
                for (i = 0; i < 8; i++) {
                    VF m = ((VF *)p->r)[i];
                    ((VF *)q)[i] += v * m;
                    ((VF *)q)[i + KM * 8] += v * (m * m - 1.f);
                }
#else
                for (i = 32; i--;) {
                    F m = p->r[i];
                    q[i] += v * m;
                    q[i + KM * 32] += v * (m * m - 1);
                }
#endif
            }
    }
    for (i = KM * 64; i--;)
        t += A(out[i]);
    for (i = KM * 64; i--;)
        out[i] = (out[i] < 0 ? -1 : 1) * Q(A(out[i]) / (t + .001f));
}
