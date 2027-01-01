#include <vector>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
using namespace std;
// G is the measured input covariance, target and codes class-major.
extern "C" void round_q(int n, int k, int jobs, int loops, const int *g, const float *GG,
                        const float *w, float *s, float *u, int *q, float zero, int fixed, float mix) {
#pragma omp parallel for num_threads(jobs)
    for (int label = 0; label < k; label++) {
        auto G = GG + label * n * n;
        vector<float> y(n), x(n), h(n);
        vector<int> ids(n);
        iota(ids.begin(), ids.end(), 0);
        mt19937 random(8123 + label * 3701 + fixed * 5);
        auto target = w + label * n;
        auto z = q + label * n;
        float a = u[label];
        for (int i = 0; i < n; i++) {
            float v = 0;
            for (int j = 0; j < n; j++)
                v += G[i * n + j] * target[j];
            y[i] = v;
        }
        auto add = [&](int i, float t) {
            if (!t)
                return;
            const float *d = G + i * n;
            for (int j = 0; j < n; j++)
                x[j] += t * d[j];
        };
        for (int it = 0; it < loops; it++) {
            shuffle(ids.begin(), ids.end(), random);
            fill(x.begin(), x.end(), 0);
            for (int i = 0; i < n; i++)
                add(i, s[g[i]] * z[i]);
            float average = 0;
            for (int i = 0; i < n; i++)
                average += s[g[i]] * s[g[i]] * G[i * n + i] / n;
            for (int i : ids) {
                float b = s[g[i]];
                float r = (y[i] / a - x[i]) / (b * G[i * n + i]) + z[i];
                int p = abs(r) > .5f + zero * ((1 - mix) + mix * average / (b * b * G[i * n + i]))
                            ? (r > 0 ? 1 : -1)
                            : 0;
                if (z[i] != p) {
                    add(i, b * (p - z[i]));
                    z[i] = p;
                }
            }
            float num = 0, den = 0;
            for (int i = 0; i < n; i++) {
                float t = s[g[i]] * z[i];
                num += t * y[i];
                den += t * x[i];
            }
            a = clamp(roundf(32 * num / max(den, 1e-12f)), 1.f, 90.f) / 32;
        }
        u[label] = a;
    }
}
extern "C" void scales(int n, int k, int jobs, int ng, const int *g, const float *GG, const float *w,
                       const float *u, const int *q, double *matrix, double *rhs) {
#pragma omp parallel for num_threads(jobs)
    for (int label = 0; label < k; label++) {
        auto G = GG + label * n * n;
        vector<float> partial(ng);
        double *A = matrix + ng * ng * label, *b = rhs + ng * label;
        const auto v = w + label * n;
        const auto z = q + label * n;
        float unit = u[label];
        for (int i = 0; i < n; i++) {
            if (!z[i])
                continue;
            float y = 0;
            fill(partial.begin(), partial.end(), 0);
            for (int j = 0; j < n; j++) {
                float t = G[i * n + j];
                y += t * v[j];
                partial[g[j]] += t * z[j];
            }
            for (int j = 0; j < ng; j++)
                A[g[i] * ng + j] += unit * unit * z[i] * partial[j];
            b[g[i]] += unit * z[i] * y;
        }
    }
}
