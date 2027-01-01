#pragma once
#include "rank.hpp"
#include "grid.hpp"
#include <numeric>
namespace sb {
#if defined(SB_COCO80)
constexpr int NCLS = 80;
constexpr int TOP_REGIONS = 5;
#else
constexpr int NCLS = 20;
constexpr int TOP_REGIONS = 8;
#endif
constexpr int NSTAT = 8;
constexpr int CONTEXT_DIM = 80;
struct Window {
    float x, y, X, Y, rank;
    float w() const { return X - x; }
    float h() const { return Y - y; }
    SB_WASM_NOINLINE float area() const { return w() * h(); }
};
inline float intersection(Window a, Window b) {
    return std::max(0.f, std::min(a.X, b.X) - std::max(a.x, b.x)) *
           std::max(0.f, std::min(a.Y, b.Y) - std::max(a.y, b.y));
}
struct ClassStats {
    float mu, inv, ratio, ratio_inv, scale, scale_inv, prior, ydist;
};
using Scores = std::array<float, NCLS>;
struct ContextRow {
    int region, label;
    float f[CONTEXT_DIM];
};
struct Neighborhood {
    float sum = 0, weight = 0, peak = -8, count = 0, pos = 0, match = 0;
    SB_WASM_NOINLINE void add(float z, float w, float raw, float ov) {
        float a = z * w;
        sum += a;
        weight += w;
        if (z > peak) {
            peak = z;
            match = ov;
        }
        if (z > raw)
            count++;
        pos += w * std::max(z - .6f, 0.f);
    }
    void write(float *f, float z) const {
        f[0] = peak;
        f[1] = z - peak;
        f[2] = sum / (weight + .01f);
        f[3] = z - f[2];
        f[4] = pos / (weight + .75f);
        f[5] = weight;
        f[6] = count;
        f[7] = match;
    }
};
struct Context {
    Buffer<Scores> z;
    Buffer<int> ids;
    Buffer<ContextRow> result;
    void build(const Window *boxes, int n, const Scores *raw, const ClassStats *st, int k, float width,
               float height, const float *edges, int stride) {
        result.clear();
        z.resize(n);
        if (n < 1)
            return;
        ids.resize(n);
        float invw = 1 / width, invh = 1 / height;
        k = std::min(n, k);
        Scores peak, mean{}, spread{};
        peak.fill(-1000.f);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < NCLS; j++) {
                float p = (raw[i][j] - st[j].mu) * st[j].inv;
                z[i][j] = p;
                peak[j] = std::max(p, peak[j]);
                mean[j] += p;
                spread[j] += p * p;
            }
        }
        for (int j = 0; j < NCLS; j++) {
            mean[j] /= n;
            spread[j] = std::sqrt(std::max(.01f, spread[j] / n - mean[j] * mean[j]));
        }
        for (int c = 0; c < NCLS; c++) {
            std::iota(ids.begin(), ids.end(), 0);
            auto cmp = [&](int a, int b) { return z[a][c] > z[b][c]; };
            top(ids.begin(), ids.begin() + k, ids.end(), cmp);
            for (int t = 0; t < k; t++) {
                int i = ids[t];
                float s = z[i][c];
                auto b = boxes[i];
                float area = b.area();
                const auto &P = st[c];
                result.emplace_back();
                auto &row = result.back();
                row.region = i;
                row.label = c;
                float *f = row.f;
                float other = -20, other_peak = -20, avg = 0, sqsum = 0;
                int better = 0;
                for (int j = 0; j < NCLS; j++) {
                    if (j == c)
                        continue;
                    other = std::max(other, z[i][j]);
                    other_peak = std::max(other_peak, peak[j]);
                    avg += z[i][j];
                    sqsum += sq(z[i][j]);
                    better += z[i][j] > s;
                }
                f[0] = s;
                f[1] = s - peak[c];
                f[2] = t;
                f[3] = s - other;
                f[4] = other;
                f[5] = avg;
                f[6] = sqsum;
                f[7] = s - other_peak;
                f[8] = better;
                f[9] = mean[c];
                f[10] = spread[c];
                f[11] = (s - mean[c]) / spread[c];
                f[12] = raw[i][c];
                f[13] = peak[c];
                f[14] = s - mean[c];
                f[15] = b.rank;
                float aspect = b.w() / (b.w() + b.h()), size = std::sqrt(area * invw * invh);
                float dy = (b.y + b.Y) * invh - 1, dx = (b.x + b.X) * invw - 1;
                f[16] = size;
                f[17] = aspect;
                f[18] = (aspect - P.ratio) * P.ratio_inv;
                f[19] = std::abs(f[18]);
                f[20] = std::abs(dx);
                f[21] = dy;
                f[22] = std::abs(dy);
                f[23] = std::abs(dy - P.ydist);
                f[24] = P.prior;
                f[25] = (size - P.scale) * P.scale_inv;
                f[26] = b.w() * invw;
                f[27] = b.h() * invh;
                f[28] = (b.x <= .01f) + (b.X >= width - .01f) + (b.y <= .01f) + (b.Y >= height - .01f);
                f[29] = std::max(f[26], f[27]);
                f[30] = P.scale;
                f[31] = P.ratio;
                Neighborhood inner, outer, near;
                float total = 0, center_x = 0, center_y = 0, w_vote = 0, h_vote = 0;
                float best_far = -10.f;
                for (int j = 0; j < n; j++) {
                    if (i == j)
                        continue;
                    auto a = boxes[j];
                    float o = intersection(a, b);
                    float q = z[j][c];
                    if (o < .02f * area) {
                        best_far = std::max(best_far, q);
                        continue;
                    }
                    float ov = o / (area + a.area() - o);
                    if (ov < .055f)
                        continue;
                    float u = o / std::min(area, a.area());
                    if (u > .57f) {
                        if (a.area() < area)
                            inner.add(q, u * ov, s, ov);
                        else
                            outer.add(q, u * ov, s, ov);
                    }
                    if (ov > .18f) {
                        near.add(q, ov * ov, s, ov);
                        float w = sq(std::max(.0f, q - .15f)) * ov * ov;
                        total += w;
                        center_x += w * ((a.x + a.X) - (b.x + b.X));
                        center_y += w * ((a.y + a.Y) - (b.y + b.Y));
                        w_vote += w * a.w();
                        h_vote += w * a.h();
                    }
                }
                inner.write(f + 32, s);
                outer.write(f + 40, s);
                near.write(f + 48, s);
                f[56] = inner.peak - outer.peak;
                f[57] = f[34] - f[42];
                f[58] = std::abs(center_x) / ((total + .02f) * b.w());
                f[59] = std::abs(center_y) / ((total + .02f) * b.h());
                f[60] = w_vote / ((total + .02f) * b.w());
                f[61] = h_vote / ((total + .02f) * b.h());
                f[62] = total;
                f[63] = s - best_far;
                if (edges) {
                    constexpr int indices[] = {9, 10, 11, 12, 19, 26, 33, 40, 41, 42, 43, 44, 45, 46};
                    for (int j = 0; j < 14; j++)
                        f[64 + j] = edges[stride * i + indices[j]];
                }
                f[78] = s + 2.f * size - .35f * peak[c];
                f[79] = s + .75f * (f[36] - f[44]);
            }
        }
    }
};
} // namespace sb
