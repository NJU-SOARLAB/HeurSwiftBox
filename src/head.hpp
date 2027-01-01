#pragma once
#include "grid.hpp"
namespace sb {
template <int DIM> struct Head {
    int depth = 0, trees = 0;
    float bias = 0;
    Buffer<byte> feat;
    Buffer<float> splits, leaf;
    template <class Reader> bool load(Reader &r) {
        if (depth < 1 || depth > 6 || trees < 1 || trees > 2048)
            return false;
        bias = r.half();
        feat.resize(trees * depth);
        for (auto &f : feat) {
            f = r.get();
            if (f >= DIM)
                return false;
        }
        r.halves(splits, trees * depth);
        return r.packed(leaf, trees, 1 << depth, 6, false);
    }
    SB_WASM_NOINLINE float logit(const float *f) const {
        float v = bias;
        for (int i = 0, j = 0; i < trees; i++) {
            int code = 0;
            for (int h = 0; h < depth; h++, j++)
                code |= (f[feat[j]] > splits[j]) << h;
            v += leaf[(i << depth) + code];
        }
        return v * 2.f;
    }
    float score(const float *f) const { return 1.f / (1.f + std::exp(clampf(-logit(f), -40.f, 40.f))); }
};

} // namespace sb
