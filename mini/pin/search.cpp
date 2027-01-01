// Training only. Fit a packed constant and a single index for each class.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#include <omp.h>
using Row = std::array<float, 20>;
using B = uint8_t;
struct Label {
    float image, cat, x, y, X, Y;
};
struct Match {
    int index;
    float weight;
};
static float overlap(const Label &r, unsigned k) {
    float x = k & 255, y = (k >> 8) & 255, X = (k >> 16) & 255, Y = k >> 24;
    float w = std::max(0.f, std::min(X, r.X) - std::max(x, r.x));
    float h = std::max(0.f, std::min(Y, r.Y) - std::max(y, r.y));
    return w * h / ((X - x) * (Y - y) + (r.X - r.x) * (r.Y - r.y) - w * h);
}
struct Elem {
    int b;
    std::vector<Match> plus, minus;
};
extern "C" void find(const int *pixels, int n, const Label *g, int ng, const unsigned *configs, int nc,
                     const int *pairs, int np, float *out, B *taps, int jobs) {
    omp_set_num_threads(jobs);
    std::vector<int> pix(n * 256);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < 256; j++)
            pix[j * n + i] = pixels[i * 256 + j];
    // Rank by contrast magnitude. Tied high scores use their common tail rank.
    std::vector<std::vector<float>> rank(65536);
#pragma omp parallel for schedule(dynamic)
    for (int idx = 0; idx < np; idx++) {
        int p = pairs[idx];
        for (int b = 0; b < 256; b++) {
            int a = b ^ p;
            if (a == b || a % 4 == 0 || b % 4 == 0)
                continue;
            const int *x = pix.data() + a * n, *y = pix.data() + b * n;
            auto &r = rank[256 * p + b];
            r.resize(n);
            int hist[512] = {};
            for (int j = 0; j < n; j++)
                hist[x[j] > y[j] ? (x[j] - y[j]) >> 11 : (y[j] - x[j]) >> 12]++;
            float factor[512]{};
            int t = 0;
            for (int k = 511; k >= 0; k--) {
                t += hist[k];
                factor[k] = std::pow(float(n) / (t + 36), .70f);
            }
            for (int j = 0; j < n; j++) {
                int z = x[j] - y[j];
                r[j] = std::copysign(factor[std::abs(z) >> (z < 0 ? 12 : 11)], float(z));
            }
        }
    }
    Row count = {};
    for (int i = 0; i < ng; i++)
        count[int(g[i].cat)]++;
#pragma omp parallel for schedule(dynamic)
    for (int ix = 0; ix < nc; ix++) {
        unsigned m = configs[3 * ix];
        int shift = configs[3 * ix + 1], delta = configs[3 * ix + 2];
        std::vector<Elem> ok;
        for (int b = 0; b < 256; b++) {
            int k = (b + delta) & 255;
            if (b % 4 == 0)
                continue;
            unsigned l = k * m, r = (k ^ shift) * m;
            auto valid = [](unsigned f) {
                return int(f >> 16 & 255) > int(f & 255) + 20 && int(f >> 24) > int(f >> 8 & 255) + 20;
            };
            if (!valid(l) || !valid(r))
                continue;
            auto movement = [](unsigned u, unsigned v) {
                return std::abs(int(u & 255) + int(u >> 16 & 255) - int(v & 255) - int(v >> 16 & 255));
            };
            if (movement(l, r) + movement(l >> 8, r >> 8) < 24 || movement(l, r) < 3 ||
                movement(l >> 8, r >> 8) < 3)
                continue;
            Elem e;
            e.b = b;
            auto collect = [&](unsigned box, std::vector<Match> &items) {
                for (int i = 0; i < ng; i++) {
                    auto q = overlap(g[i], box);
                    if (q <= .46f)
                        continue;
                    int h = int(g[i].image) * 20 + int(g[i].cat);
                    float w = std::min(1.f, (q - .46f) * 12.5f);
                    if (!items.empty() && h == items.back().index)
                        items.back().weight = std::max(items.back().weight, w);
                    else
                        items.push_back({h, w});
                }
            };
            collect(l, e.plus);
            collect(r, e.minus);
            if (e.plus.size() + e.minus.size() >= 40)
                ok.push_back(std::move(e));
        }
        const int L = ok.size();
        std::vector<Row> points(L);
        for (int j = 0; j < np; j++) {
            int p = pairs[j];
            for (int l = 0; l < L; l++) {
                auto &q = ok[l];
                Row w = {};
                int b = q.b, a = b ^ p;
                if (a % 4 != 0) {
                    const auto *v = rank[p * 256 + b].data();
                    const float d = 1.f;
                    for (auto h : q.plus)
                        w[h.index % 20] += h.weight * std::max(d * v[h.index / 20], 0.f);
                    for (auto h : q.minus)
                        w[h.index % 20] += h.weight * std::max(-d * v[h.index / 20], 0.f);
                }
                for (int c = 0; c < 20; c++)
                    points[l][c] = w[c] / std::sqrt(count[c]);
            }
            // Rarest categories choose first, one rule per contrast pair.
            int order[20] = {};
            for (int c = 0; c < 20; c++)
                order[c] = c;
            std::sort(order, order + 20, [&](int a, int b) { return count[a] < count[b]; });
            bool used[256] = {};
            float val = 0;
            for (auto c : order) {
                int code = -1;
                float best = 0;
                for (int l = 0; l < L; l++)
                    if (points[l][c] > best && !used[ok[l].b]) {
                        best = points[l][c];
                        code = ok[l].b;
                    }
                if (code < 0) {
                    val = -1000;
                    break;
                }
                used[code] = used[code ^ p] = true;
                val += std::pow(best, 1.32f);
                taps[(ix * np + j) * 20 + c] = code ^ p;
            }
            out[ix * np + j] = val;
        }
    }
}
