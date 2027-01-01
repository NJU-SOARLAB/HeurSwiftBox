// Offline discrete search. Each rule consumes a positive tap, a negative
// tap, and the dimensions of a translated anchor. No classifier is called.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#ifndef CHANNELS
#define CHANNELS 6
#endif
using B = uint8_t;
constexpr int K = 20;
constexpr bool seed = CHANNELS == 2;
constexpr int shapes = seed ? 64 : 256;
struct Label {
    float image, x, y, X, Y, category, difficult;
};
struct Hit {
    int image;
    unsigned mask;
};
struct Pair {
    int a, b;
};
struct Rect {
    float x, y, X, Y;
    float area() const { return (X - x) * (Y - y); }
};

static Rect box(int p, int code) {
    // The seed detector uses nine positions and a 3-bit size per axis.
    // Training shares the larger detector's bit-mask stride of four.
    if constexpr (seed) {
        int x = p % 4, y = p / 4;
        if (x == 3 || y == 3)
            return {0, 0, 0, 0};
        int a = code % 8 + 1, b = code / 8 + 1;
        float l = (8 - a) * (x + 1) / 32.f, t = (8 - b) * (y + 1) / 32.f;
        return {l, t, l + a / 8.f, t + b / 8.f};
    }

    float w = ((code & 15) + 1) / 32.f, h = (1 + (code >> 4)) / 32.f;
    float x = (5 + 2 * (p % 4)) / 16.f, y = (5 + 2 * (p / 4)) / 16.f;
    return {std::max(0.f, x - w), std::max(0.f, y - h), std::min(1.f, x + w), std::min(1.f, y + h)};
}
static float overlap(Rect b, const Label &t) {
    float in = std::max(0.f, std::min(b.X, t.X) - std::max(b.x, t.x)) *
               std::max(0.f, std::min(b.Y, t.Y) - std::max(b.y, t.y));
    return in / ((b.area() - in) + (t.X - t.x) * (t.Y - t.y));
}
using Groups = std::array<std::vector<Hit>, shapes>;
static void assign(Groups *sets, const Label *gt, int nt) {
    // Labels are sorted by (category, image). A matching cell belongs to
    // exactly one object, and a target receives credit for at most one hit.
    for (int start = 0, end; start < nt; start = end) {
        end = start + 1;
        while (end < nt && gt[start].image == gt[end].image && gt[start].category == gt[end].category)
            end++;
        std::vector<unsigned> mask(end - start);
        for (int code = 0; code < shapes; code++) {
            std::fill(mask.begin(), mask.end(), 0u);
            for (int k = 0; k < 16; k++) {
                auto b = box(k, code);
                int slot = -1;
                float best = .5f;
                for (int j = start; j < end; j++) {
                    float d = overlap(b, gt[j]);
                    if (d > best) {
                        best = d;
                        slot = j - start;
                    }
                }
                if (slot >= 0)
                    mask[slot] |= 1u << k;
            }
            auto &v = sets[int(gt[start].category)][code];
            for (int j = start; j < end; j++)
                if (!gt[j].difficult && mask[j - start])
                    v.push_back({int(gt[j].image), mask[j - start]});
        }
    }
}
// Smooth precision at high thresholds to avoid giving one lucky detection
// more weight than many correct matches in the middle of the score range.
static float area(const int *pos, const int *all, float prior) {
    float acc = 0.f, precision = 0.f;
    int hits = 0;
    for (int s = 1; s < 256; s++)
        hits += pos[s];
    for (int s = 1; s < 256 && hits; s++) {
        if (!pos[s])
            continue;
        float p = hits / (all[s] + prior);
        precision = std::max(precision, p);
        acc += precision * pos[s];
        hits -= pos[s];
    }
    return acc;
}

extern "C" void search_rules(const B *images, int n, const Label *gt, int nt, const Pair *pairs,
                             int count, float *metric, int jobs) {
    Groups sets[K];
    assign(sets, gt, nt);
    size_t usable = 0;
    for (auto &g : sets)
        for (auto &v : g)
            usable += v.size();
    std::printf("matched target/anchor pairs %zu, tap pairs %d\n", usable, count);
    std::fflush(stdout);
    std::vector<B> taps(CHANNELS * 64 * n * 16);
    for (int a = 0; a < CHANNELS * 64; a++) {
        if (a % 8 > 4 || (a / 8) % 8 > 4)
            continue;
        B *dst = taps.data() + 16 * n * a;
        for (int i = 0; i < n; i++)
            for (int y = 0; y < 4; y++)
                for (int x = 0; x < 4; x++)
                    dst[i * 16 + 4 * y + x] = images[i * CHANNELS * 64 + a + 8 * y + x];
    }
#pragma omp parallel num_threads(jobs)
    {
        std::vector<B> score(16 * n);
        std::vector<unsigned> peaks(n);
#pragma omp for schedule(static)
        for (int k = 0; k < count; k++) {
            auto [a, b] = pairs[k];
            auto x = taps.data() + a * n * 16, y = taps.data() + b * n * 16;
            for (int i = 0; i < n * 16; i++)
                score[i] = B(std::max(0, int(x[i]) - int(y[i])));
            int hist[256]{}, first[256]{};
            for (int i = 0; i < n; i++) {
                int best = 0, index = 0;
                for (int j = 0; j < 16; j++) {
                    if (seed && (j % 4 == 3 || j >= 12))
                        continue;
                    int s = score[i * 16 + j];
                    hist[s]++;
                    if (s > best) {
                        best = s;
                        index = j;
                    }
                }
                peaks[i] = 1u << index;
                first[best]++;
            }
            for (int s = 254; s > 0; s--) {
                hist[s] += hist[s + 1];
                first[s] += first[s + 1];
            }
            for (int c = 0; c < K; c++) {
                for (int code = 0; code < shapes; code++) {
                    const auto &hits = sets[c][code];
                    if (hits.size() < 5)
                        continue;
                    int positive[256]{}, top[256]{};
                    for (auto hit : hits) {
                        int m = hit.mask;
                        auto *v = score.data() + 16 * hit.image;
                        int z = 0;
                        do {
                            z = std::max(z, int(v[__builtin_ctz(m)]));
                            m &= m - 1;
                        } while (m);
                        positive[z]++;
                        if (hit.mask & peaks[hit.image])
                            top[z]++;
                    }
                    auto out = metric + ((size_t(c) * count + k) * shapes + code) * 2;
                    out[0] = area(positive, hist, 18.f);
                    out[1] = area(top, first, 12.f);
                }
            }
        }
    }
}
