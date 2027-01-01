#pragma once
// Quantize one feature group at a time. All output channels share the
// same input code, so a 64-byte group needs just sixteen dot-product steps.
namespace sb {
#if SB_VNNI
struct PackedTemplates {
    static constexpr int lanes = (NCLS + 15) / 16;
    static constexpr int stride = lanes * 16;
    struct Group {
        int8_t weights[16][stride * 4]{};
        int32_t zero[stride]{};
        float scale[stride]{};
    };
    std::vector<Group> groups;
    float geom[OBJ_DIM * NCLS]{};
    void create(const float *rows, int desc) {
        if (!PackedProjection::available())
            return;
        groups.resize(desc / 64);
        for (int g = 0; g < int(groups.size()); g++) {
            auto &group = groups[g];

            for (int c = 0; c < NCLS; c++) {
                auto w = rows + desc * c + 64 * g;
                float maxw = 1.e-9f;
                for (int j = 0; j < 64; j++)
                    maxw = std::max(maxw, std::abs(w[j]));
                float step = maxw / 127.f;
                group.scale[c] = step;
                for (int j = 0; j < 64; j++) {
                    int q = int(std::round(w[j] / step));
                    group.weights[j >> 2][4 * c + j % 4] = int8_t(q);
                    group.zero[c] -= q * 128;
                }
            }
        }
    }
    __attribute__((target("avx512f,avx512vnni"), noinline)) void
    apply(const float *in, const float *bias, float *score) const {
        __m512 sums[lanes]{};
        for (int g = 0; g < int(groups.size()); ++g) {
            const Group &v = groups[g];
            auto p = in + 64 * g + (64 * g < HALF_ROOT ? 0 : OBJ_DIM);
            __m512 a0 = _mm512_loadu_ps(p), a1 = _mm512_loadu_ps(p + 16);
            __m512 a2 = _mm512_loadu_ps(p + 32), a3 = _mm512_loadu_ps(p + 48);
            auto near = _mm512_max_ps(_mm512_abs_ps(a0), _mm512_abs_ps(a1));
            auto far = _mm512_max_ps(_mm512_abs_ps(a2), _mm512_abs_ps(a3));
            float bound = _mm512_reduce_max_ps(_mm512_max_ps(near, far));
            if (bound < 1.e-9f)
                continue;
            auto k = _mm512_set1_ps(127.f / bound), b = _mm512_set1_ps(128.f);
            alignas(64) int pack[16];
            _mm_store_si128((__m128i *)(pack + 0),
                            _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(_mm512_fmadd_ps(a0, k, b))));
            _mm_store_si128((__m128i *)(pack + 4),
                            _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(_mm512_fmadd_ps(a1, k, b))));
            _mm_store_si128((__m128i *)(pack + 8),
                            _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(_mm512_fmadd_ps(a2, k, b))));
            _mm_store_si128((__m128i *)(pack + 12),
                            _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(_mm512_fmadd_ps(a3, k, b))));
            __m512i partial[lanes], odd[lanes]{};
            for (int lane = 0; lane < lanes; lane++)
                partial[lane] = _mm512_loadu_si512(v.zero + 16 * lane);
            for (int i = 0; i < 16; i += 2) {
                auto t = _mm512_set1_epi32(pack[i]);
                auto z = _mm512_set1_epi32(pack[i + 1]);
                for (int lane = 0; lane < lanes; lane++) {
                    partial[lane] = _mm512_dpbusd_epi32(partial[lane], t,
                                                        _mm512_loadu_si512(v.weights[i] + 64 * lane));
                    odd[lane] = _mm512_dpbusd_epi32(odd[lane], z,
                                                    _mm512_loadu_si512(v.weights[i + 1] + 64 * lane));
                }
            }
            auto inv = _mm512_set1_ps(bound * (1.f / 127.f));
            for (int lane = 0; lane < lanes; lane++) {
                auto a = _mm512_cvtepi32_ps(_mm512_add_epi32(partial[lane], odd[lane]));
                auto r = _mm512_mul_ps(inv, _mm512_loadu_ps(v.scale + 16 * lane));
                sums[lane] = _mm512_fmadd_ps(a, r, sums[lane]);
            }
        }
        for (int lane = 0; lane < NCLS / 16; lane++)
            _mm512_storeu_ps(score + 16 * lane, sums[lane]);
        if constexpr (NCLS % 16 == 4)
            _mm_storeu_ps(score + NCLS - 4, _mm512_castps512_ps128(sums[lanes - 1]));
        for (int c = 0; c < NCLS; c++)
            score[c] += bias[c];
        for (int i = 0; i < OBJ_DIM; i++) {
            float x = in[HALF_ROOT + i];
            for (int c = 0; c < NCLS; c++)
                score[c] += x * geom[i * NCLS + c];
        }
    }
};
#endif
} // namespace sb
