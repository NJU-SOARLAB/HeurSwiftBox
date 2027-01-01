#pragma once
// This optional CPU kernel implements the same PCA projection with packed
// integer dot products. The portable scalar implementation is always available.
#if (defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))) && !defined(SB_PORTABLE)
#include <immintrin.h>
#define SB_VNNI 1
#endif

namespace sb {
#if SB_VNNI
struct PackedProjection {
    static constexpr int T = 6, outputs = 32;
    float scales[outputs]{};
    int32_t initial[outputs]{};
    std::vector<int8_t> coeff;
    bool enabled = false;
    static bool fma_available() {
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    }
    static bool available() {
#if defined(SB_NO_AVX512)
        return false;
#else
        return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vnni");
#endif
    }
    void prepare(const float *projection, int dim) {
        if (!available())
            return;
        coeff.resize(dim * outputs);
        auto w = projection + outputs;
        for (int j = 0; j < outputs; j++) {
            float m = 1.e-9f;
            int init = 0;
            for (int k = 0; k < dim; k++)
                m = std::max(m, std::abs(w[k * outputs + j]));
            float step = m / 127.f;
            for (int k = 0; k < dim; k++) {
                int v = int(std::round(w[k * outputs + j] / step));
                coeff[(k / 4) * outputs * 4 + j * 4 + k % 4] = int8_t(v);
                init -= v * 128;
            }
            initial[j] = init;
            scales[j] = step * (1.f / 208.f);
        }
        enabled = true;
    }
    // Packed rows include one replicated tile on the left and enough
    // right padding for the final partial strip of T output vectors.
    __attribute__((target("avx512f,avx512vnni"), noinline)) void
    apply(const byte *src, int pitch, int channels, const float *bias, float *out) const {
        __m512i lo[T], hi[T];
        for (int i = 0; i < T; i++) {
            lo[i] = _mm512_loadu_si512(initial);
            hi[i] = _mm512_loadu_si512(initial + 16);
        }
        const int8_t *w = coeff.data();
        for (int y = 0; y < 4; y++) {
            auto p = src + y * pitch;
            for (int k = 0; k < channels * 4; k += 4, w += 128) {
                __m512i a = _mm512_loadu_si512(w), b = _mm512_loadu_si512(w + 64);
                for (int i = 0; i < T; i++) {
                    int value;
                    std::memcpy(&value, p + k + i * channels, 4);
                    auto x = _mm512_set1_epi32(value);
                    lo[i] = _mm512_dpbusd_epi32(lo[i], x, a);
                    hi[i] = _mm512_dpbusd_epi32(hi[i], x, b);
                }
            }
        }
        for (int i = 0; i < T; i++) {
            auto u = _mm512_fmadd_ps(_mm512_cvtepi32_ps(lo[i]), _mm512_loadu_ps(scales),
                                     _mm512_loadu_ps(bias));
            auto v = _mm512_fmadd_ps(_mm512_cvtepi32_ps(hi[i]), _mm512_loadu_ps(scales + 16),
                                     _mm512_loadu_ps(bias + 16));
            _mm512_storeu_ps(out + i * outputs, u);
            _mm512_storeu_ps(out + i * outputs + 16, v);
        }
    }
};
#endif
} // namespace sb
