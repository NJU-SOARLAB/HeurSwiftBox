// Train symmetric, confidence-rated decision trees. A level shares one test
// across the whole tree, so inference is a handful of comparisons and a lookup.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

namespace {
struct Mass {
    float pos, neg;
    void add(Mass v) {
        pos += v.pos;
        neg += v.neg;
    }
    Mass subtract(Mass v) const { return {pos - v.pos, neg - v.neg}; }
    float utility(float reg) const { return (pos - neg) * (pos - neg) / (pos + neg + reg); }
};
constexpr int BINS = 64;
constexpr int MAX_LEAVES = 64;
struct Split {
    int f, cut;
    float quality;
};
} // namespace
extern "C" void train_boost(int n, int d, const uint8_t *x, const float *y, const float *weight,
                            int count, int depth, int n_features, int jobs, float shrink, float reg,
                            int seed, int *tests, int *cuts, float *leaves, float *initial) {
    if (depth < 1 || depth > 6 || n < 1 || d < 1)
        return;
    std::mt19937 rng(seed);
    std::vector<float> score(n);
    std::vector<Mass> mass(n);
    std::vector<int> node(n, 0), ids(d);
    std::iota(ids.begin(), ids.end(), 0);
    double plus = 0, minus = 0;
    for (int i = 0; i < n; i++) {
        plus += weight[i] * y[i];
        minus += weight[i] * (1. - y[i]);
    }
    *initial = .5f * std::log((plus + 1) / (minus + 1));
    std::fill(score.begin(), score.end(), *initial);
    n_features = std::min(d, n_features);
    std::vector<Split> choices(n_features);
    for (int t = 0; t < count; t++) {
#pragma omp parallel for schedule(static) num_threads(jobs)
        for (int i = 0; i < n; i++) {
            float e = std::exp(score[i]);
            mass[i] = {weight[i] * y[i] / e, weight[i] * (1.f - y[i]) * e};
            node[i] = 0;
        }
        for (int j = 0; j < depth; j++) {
            int groups = 1 << j;
            std::shuffle(ids.begin(), ids.end(), rng);
#pragma omp parallel for schedule(static) num_threads(jobs)
            for (int fi = 0; fi < n_features; fi++) {
                Mass hist[BINS][MAX_LEAVES / 2]{}, tot[MAX_LEAVES / 2]{}, cum[MAX_LEAVES / 2]{};
                int f = ids[fi];
                auto col = x + size_t(f) * n;
                for (int i = 0; i < n; i++)
                    hist[col[i]][node[i]].add(mass[i]);
                for (int b = 0; b < BINS; b++)
                    for (int k = 0; k < groups; k++)
                        tot[k].add(hist[b][k]);
                Split trial{f, 0, -1.e30f};
                for (int b = 0; b < BINS - 1; b++) {
                    float q = 0;
                    for (int k = 0; k < groups; k++) {
                        cum[k].add(hist[b][k]);
                        q += cum[k].utility(reg) + tot[k].subtract(cum[k]).utility(reg);
                    }
                    if (q > trial.quality)
                        trial = {f, b, q};
                }
                choices[fi] = trial;
            }
            Split best = *std::max_element(choices.begin(), choices.end(),
                                           [](Split a, Split b) { return a.quality < b.quality; });
            tests[t * depth + j] = best.f;
            cuts[t * depth + j] = best.cut;
            auto col = x + size_t(best.f) * n;
            for (int i = 0; i < n; i++)
                node[i] |= (col[i] > best.cut) << j;
        }
        Mass aggregate[MAX_LEAVES]{};
        for (int i = 0; i < n; i++)
            aggregate[node[i]].add(mass[i]);
        auto out = leaves + (t << depth);
        for (int k = 0; k < (1 << depth); k++) {
            Mass m = aggregate[k];
            out[k] = shrink * .5f * std::log((m.pos + reg) / (m.neg + reg));
        }
        for (int i = 0; i < n; i++)
            score[i] += out[node[i]];
    }
}
