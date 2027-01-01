#pragma once
#include "appearance.hpp"
#include "fast_projection.hpp"
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

namespace sb {
// Codebook of contrast-normalised gradient patches. Each observation casts a
// vote for one cluster and carries the signed and squared residual to its centre.
constexpr int PATCH_SIDE = 4;
constexpr int PATCH_DIM = D_CELL * PATCH_SIDE * PATCH_SIDE;
constexpr int COMP = 32;

// Mirror the eight orientation bins and the eight direction bins. The
// remaining measurements (chromaticity, brightness, contrast) are scalars.
inline int reflect_channel(int j) {
    return j < 8 ? (-j & 7) : (j < 16 ? 8 + ((4 - j) & 7) : j);
}
#ifdef __wasm_simd128__
inline float horizontal_sum(v128_t x) {
    return wasm_f32x4_extract_lane(x, 0) + wasm_f32x4_extract_lane(x, 1) +
           wasm_f32x4_extract_lane(x, 2) + wasm_f32x4_extract_lane(x, 3);
}
#endif

SB_WASM_NOINLINE inline void patch(const Level &map, int x, int y, float *out) {
    // The patch is centred on the intersection of four cells.
    for (int j = -1; j <= 2; ++j) {
        const auto *p = map.tiles.data() + clampi(y + j, map.h - 1) * map.w;
        if (x >= 1 && x + 2 < map.w) {
            std::memcpy(out, p + x - 1, 4 * sizeof(Tile));
        } else {
            for (int i = -1; i <= 2; i++)
                std::memcpy(out + (i + 1) * D_CELL, p + clampi(x + i, map.w - 1), sizeof(Tile));
        }
        out += 4 * D_CELL;
    }
}

struct Dictionary {
    int count = 0;
#if SB_VNNI
    PackedProjection fast;
#endif
    Buffer<float> pca; // (PATCH_DIM+1) x COMP, first row is bias
    Buffer<float> means, invstd, constants;
    void set(const float *p, const float *c, const float *s, int k) {
        count = k;
        int rows = PATCH_DIM + 1;
#if SB_VNNI
        fast.prepare(p, PATCH_DIM);
        if (fast.enabled)
            rows = 1; // integer projection only needs the original bias
#endif
        pca.assign(p, p + rows * COMP);
        means.assign(c, c + k * COMP);
        invstd.assign(s, s + k * COMP);
        constants.resize(k);
        for (int j = 0; j < k; j++) {
            float z = 0;
            for (int i = 0; i < COMP; i++)
                z += sq(c[j * COMP + i]);
            constants[j] = -.5f * z;
        }
    }
#if SB_VNNI
    // FMA fallback for x86 CPUs without the integer dot-product instructions.
    // Computing three patches together hides accumulator dependency latency.
    __attribute__((target("avx2,fma"), noinline)) void project3(const Level &l, int x, int y,
                                                                float *out) const {
        alignas(64) float input[3][PATCH_DIM];
        for (int j = 0; j < 3; j++)
            patch(l, x + j, y, input[j]);
        __m256 v[3][4];
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < 4; k++)
                v[j][k] = _mm256_loadu_ps(pca.data() + 8 * k);
        auto c = pca.data() + COMP;
        for (int i = 0; i < PATCH_DIM; i++, c += COMP) {
            auto a = _mm256_broadcast_ss(input[0] + i);
            auto b = _mm256_broadcast_ss(input[1] + i);
            auto d = _mm256_broadcast_ss(input[2] + i);
            for (int k = 0; k < 4; k++) {
                auto w = _mm256_loadu_ps(c + 8 * k);
                v[0][k] = _mm256_fmadd_ps(a, w, v[0][k]);
                v[1][k] = _mm256_fmadd_ps(b, w, v[1][k]);
                v[2][k] = _mm256_fmadd_ps(d, w, v[2][k]);
            }
        }
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < 4; k++)
                _mm256_storeu_ps(out + j * COMP + 8 * k, v[j][k]);
    }
#endif
    SB_WASM_NOINLINE void project(const float *input, float *vec) const {
#ifdef __wasm_simd128__
        // A row and its reflection have identical even coefficients and
        // opposite odd coefficients. Fold the input before multiplying.
        static_assert(COMP == 32 && PATCH_SIDE == 4);
        v128_t acc[8];
#pragma clang loop unroll(full)
        for (int j = 0; j < 8; j++)
            acc[j] = wasm_v128_load(pca.data() + 4 * j);
        for (int i = 0; i < 8; i++) {
            int p = D_CELL * (2 * i - (i & 1)), q = p + D_CELL * ((i & 1) ? 1 : 3);
            for (int k = 0; k < D_CELL; k++) {
                float a = input[p + k], b = input[q + reflect_channel(k)];
                v128_t even = wasm_f32x4_splat(a + b), odd = wasm_f32x4_splat(a - b);
                auto w = pca.data() + (p + k + 1) * COMP;
#pragma clang loop unroll(full)
                for (int j = 0; j < 8; ++j)
                    acc[j] = wasm_f32x4_add(
                        acc[j], wasm_f32x4_mul(wasm_v128_load(w + 4 * j), j < 4 ? even : odd));
            }
        }
#pragma clang loop unroll(full)
        for (int j = 0; j < 8; j++)
            wasm_v128_store(vec + 4 * j, acc[j]);
#else
        std::copy_n(pca.data(), COMP, vec);
        auto *weights = pca.data() + COMP;
        for (int i = 0; i < PATCH_DIM; i++, weights += COMP) {
            float x = input[i];
            for (int j = 0; j < COMP; j++)
                vec[j] += x * weights[j];
        }
#endif
        normalize(vec);
    }
    SB_WASM_NOINLINE static void normalize(float *vec) {
        float norm = 0.f;
        for (int i = 0; i < COMP; i++)
            norm += vec[i] * vec[i];
        float scale = std::sqrt(COMP / (norm + 1.f));
        for (int i = 0; i < COMP; i++)
            vec[i] *= scale;
    }
    SB_WASM_NOINLINE int closest(const float *v) const {
        auto *m = means.data();
        float best = -1.e10f;
        int id = 0;
        for (int j = 0; j < count; j++, m += COMP) {
#ifdef __wasm_simd128__
            v128_t sum = wasm_f32x4_splat(0.f);
            for (int i = 0; i < COMP; i += 4)
                sum = wasm_f32x4_add(sum, wasm_f32x4_mul(wasm_v128_load(v + i), wasm_v128_load(m + i)));
            float score = horizontal_sum(sum);
#else
            float score = 0;
            for (int i = 0; i < COMP; i++)
                score += v[i] * m[i];
#endif
            score += constants[j];
            if (score > best) {
                id = j;
                best = score;
            }
        }
        return id;
    }
    int dim() const { return count * COMP * 6; }
};
SB_WASM_NOINLINE inline void power_norm(float *v, int n) {
#ifdef __wasm_simd128__
    // Each plane contains a multiple of COMP floats. There is no tail.
    v128_t a = wasm_f32x4_splat(0.f);
    for (int i = 0; i < n; i += 4)
        a = wasm_f32x4_add(a, wasm_f32x4_abs(wasm_v128_load(v + i)));
    v128_t m = wasm_f32x4_splat(std::sqrt(1.f / (horizontal_sum(a) + 1.e-6f)));
    for (int i = 0; i < n; i += 4) {
        v128_t x = wasm_v128_load(v + i);
        v128_t mag = wasm_f32x4_mul(wasm_f32x4_sqrt(wasm_f32x4_abs(x)), m);
        wasm_v128_store(v + i, wasm_v128_or(mag, wasm_v128_and(x, wasm_i32x4_splat(INT32_MIN))));
    }
#else
    float sum = 0;
    for (int i = 0; i < n; i++)
        sum += std::abs(v[i]);
    float m = std::sqrt(1.f / (sum + 1.e-6f));
    for (int i = 0; i < n; i++)
        v[i] = std::copysign(std::sqrt(std::abs(v[i])) * m, v[i]);
#endif
}
struct Word {
    float first[COMP];
};
struct WordMap {
    int w, h, step;
    Buffer<Word> data;
    Buffer<uint16_t> keys;
#if SB_VNNI
    Buffer<byte> packed;
    void pack(const Level &l) {
        int pitch = (w + PackedProjection::T + 4) * D_CELL;
        packed.resize((h + 3) * pitch);
        for (int y = 0; y < h + 3; y++) {
            auto row = l.tiles.data() + clampi(y - 1, l.h - 1) * l.w;
            for (int x = 0; x < w + PackedProjection::T + 4; x++) {
                auto src = row[clampi(x - 1, l.w - 1)].f;
                auto dst = packed.data() + y * pitch + x * D_CELL;
                for (int j = 0; j < D_CELL; j++)
                    dst[j] = byte(clampi(int(src[j] * 208.f + 128.5f), 255));
            }
        }
    }
#endif
    SB_WASM_NOINLINE void create(const Level &l, const Dictionary &book) {
        w = std::max(0, l.w - 1);
        h = std::max(0, l.h - 1);
        step = l.step;
        data.resize(w * h);
        keys.resize(w * h);
        float weight = float(step);
#if SB_VNNI
        if (book.fast.enabled)
            pack(l);
        constexpr int T = PackedProjection::T;
        const bool fma = PackedProjection::fma_available();
#else
        constexpr int T = 1;
#endif
        for (int y = 0; y < h; y++) {
            alignas(64) float block[T][COMP];
            for (int x = 0; x < w; x++) {
                auto v = block[x % T];
#if SB_VNNI
                if (book.fast.enabled) {
                    if (x % T == 0) {
                        int stride = (w + T + 4) * D_CELL;
                        book.fast.apply(packed.data() + y * stride + x * D_CELL, stride, D_CELL,
                                        book.pca.data(), &block[0][0]);
                    }
                    book.normalize(v);
                } else if (fma) {
                    v = block[x % 3];
                    if (x % 3 == 0)
                        book.project3(l, x, y, &block[0][0]);
                    book.normalize(v);
                } else
#endif
                {
                    alignas(64) float input[PATCH_DIM];
                    patch(l, x, y, input);
                    book.project(input, v);
                }
                int key = book.closest(v);
                keys[y * w + x] = key * COMP;
                auto *mean = book.means.data() + key * COMP, *stddev = book.invstd.data() + key * COMP;
                Word &item = data[y * w + x];
                for (int i = 0; i < COMP; i++) {
                    float a = (v[i] - mean[i]) * stddev[i];
                    item.first[i] = weight * a;
                }
            }
        }
    }
    SB_WASM_NOINLINE void accumulate(Rect b, int plane, float *v) const {
        int l = b.x0 / step, t = b.y0 / step;
        int r = std::min(w, (b.x1 - 1) / step), d = std::min(h, (b.y1 - 1) / step);
        int midx = (b.x0 + b.x1) / (2 * step), midy = (b.y0 + b.y1) / (2 * step);
        // The second-order residual is determined by the first. Recompute
        // it while pooling to halve storage and reduce memory traffic.
        const float inv = 1.f / step;
        if (l >= r || t >= d)
            return;
        for (int y = t; y < d; y++) {
            for (int x = l; x < r; x++) {
                int key = keys[y * w + x];
                int q = 2 + (x >= midx) + 2 * (y >= midy);
                float *f = v + key, *s = f + plane, *local = f + q * plane;
                auto &u = data[y * w + x];
#ifdef __wasm_simd128__
                v128_t c = wasm_f32x4_splat(inv), mul = wasm_f32x4_splat(float(step));
                for (int i = 0; i < COMP; i += 4) {
                    v128_t t = wasm_v128_load(u.first + i);
                    wasm_v128_store(f + i, wasm_f32x4_add(wasm_v128_load(f + i), t));
                    v128_t a = wasm_f32x4_mul(t, c);
                    a = wasm_f32x4_sub(wasm_f32x4_mul(a, a), wasm_f32x4_splat(1.f));
                    wasm_v128_store(s + i,
                                    wasm_f32x4_add(wasm_v128_load(s + i), wasm_f32x4_mul(a, mul)));
                    wasm_v128_store(local + i, wasm_f32x4_add(wasm_v128_load(local + i), t));
                }
#else
                for (int i = 0; i < COMP; i++) {
                    f[i] += u.first[i];
                    float a = u.first[i] * inv;
                    s[i] += step * (a * a - 1.f);
                    local[i] += u.first[i];
                }
#endif
            }
        }
    }
};
struct Words {
    std::array<WordMap, 3> maps;
    SB_WASM_NOINLINE void create(const Appearance &ap, const Dictionary &d) {
        for (int j = 0; j < 3; j++)
            maps[j].create(ap.levels[j], d);
    }
    SB_WASM_NOINLINE void pool(Rect r, const Dictionary &d, float *out) const {
        int plane = d.count * COMP;
        std::fill_n(out, d.dim(), 0.f);
        for (auto &m : maps) {
            if (r.area() >= m.step * m.step * 12)
                m.accumulate(r, plane, out);
        }
        power_norm(out, plane * 2);
        power_norm(out + 2 * plane, plane * 4);
    }
};
} // namespace sb
