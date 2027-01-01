// Data-aware scalar rounding. At fixed per-block scale each coordinate is
// chosen by a discrete minimum of the squared score reconstruction error.
// Each output channel is independent.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>
extern "C" void refine_codes(int n, int channels, int bits, int loops, int jobs, const float *gram,
                             const float *target, float *scales, signed char *q, float zero_limit) {
    const int m = bits == 1 ? 1 : (bits == 2 ? 3 : (1 << (bits - 1)) - 1);
#pragma omp parallel for schedule(static) num_threads(jobs)
    for (int c = 0; c < channels; c++) {
        auto scale = scales + c * (n / 64);
        auto codes = q + c * n;
        const float *w = target + c * n;
        std::vector<float> r(n, 0.f);
        auto update = [&](int i, float d) {
            if (d == 0.f)
                return;
            auto row = gram + size_t(i) * n;
            for (int j = 0; j < n; j++)
                r[j] += row[j] * d;
        };
        for (int i = 0; i < n; i++)
            update(i, w[i] - codes[i] * scale[i / 64]);
        std::vector<int> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 rng(421 + c * 130);
        for (int k = 0; k < loops; k++) {
            if (k)
                std::shuffle(order.begin(), order.end(), rng);
            for (int i : order) {
                float s = scale[i / 64];
                float u = codes[i] + r[i] / (s * gram[size_t(i) * n + i] + 1.e-19f);
                u = std::clamp(u, -float(m), float(m));
                int code = bits == 2 ? int(2 * std::round((u + 3) * .5f) - 3) : int(std::round(u));
                if (bits == 1 && i >= 768 && std::abs(u) < zero_limit)
                    code = 0;
                if (code != codes[i]) {
                    update(i, (codes[i] - code) * s);
                    codes[i] = static_cast<signed char>(code);
                }
            }
            for (int start = 0; start < n; start += 64) {
                float numer = 0, denom = 0;
                for (int i = start; i < start + 64; i++) {
                    float g = 0;
                    for (int j = start; j < start + 64; j++)
                        g += gram[size_t(i) * n + j] * codes[j];
                    denom += g * codes[i];
                    numer += r[i] * codes[i];
                }
                if (denom < 1.e-16f)
                    continue;
                float old = scale[start / 64], next = std::max(old * .25f, old + numer / denom);
                scale[start / 64] = next;
            }
            std::fill(r.begin(), r.end(), 0.f);
            for (int i = 0; i < n; i++)
                update(i, w[i] - codes[i] * scale[i / 64]);
        }
    }
}
