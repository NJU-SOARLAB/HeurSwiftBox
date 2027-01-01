#pragma once
namespace sb {
inline int tile_index(int i, int side, bool right) {
    int p = i / 24, x = p % (side / 2), y = p / (side / 2);
    int k = i % 24;
    return 24 * (side * y + (right ? side - 1 - x : x)) + (right ? reflect_channel(k) : k);
}
// The first 16 basis vectors are even. The other 16 are odd.
inline float reflect_value(float v, int i) {
    return (i & 16) ? -v : v;
}
inline bool paired_model(Reader &r, Buffer<float> &p, Buffer<float> &c, Buffer<float> &s,
                         Buffer<float> &q, int k, int projection_bits, int bits) {
    if (k % 2 || k < 2 || k > 512)
        return false;
    Buffer<float> z;
    r.halves(p.data(), 16);
    if (!r.packed(z, COMP, PATCH_DIM / 2, projection_bits, false))
        return false;
    for (int i = 0; i < PATCH_DIM / 2; i++)
        for (int j = 0; j < COMP; j++) {
            float v = z[j * (PATCH_DIM / 2) + i];
            p[(tile_index(i, 4, false) + 1) * COMP + j] = v;
            p[(tile_index(i, 4, true) + 1) * COMP + j] = reflect_value(v, j);
        }
    int half = k * COMP / 2;
    if (!r.packed(z, k, COMP, 6, false))
        return false;
    c.resize(2 * half);
    s.resize(2 * half);
    for (int i = 0; i < half; i++) {
        c[i] = z[i];
        c[i + half] = reflect_value(z[i], i);
        s[i] = s[i + half] = z[i + half];
    }
    return r.packed(q, NCLS * (HALF_ROOT + 6 * half) / 64, 64, bits, true);
}
// The projection is parity-constrained. Fold region features before
// classification and keep only one representative per pair in memory.
SB_WASM_NOINLINE inline void fold(const float *raw, float *dst, int k) {
    for (int i = 0; i < HALF_ROOT; i++)
        dst[i] = raw[tile_index(i, 8, false)] + raw[tile_index(i, 8, true)];
    std::copy_n(raw + ROOT_DIM - OBJ_DIM, OBJ_DIM, dst + HALF_ROOT);
    raw += ROOT_DIM;
    dst += HALF_ROOT + OBJ_DIM;
    int h = k * COMP / 2;
    for (int t = 0; t < 6; t++) {
        int other = t < 2 ? t : t ^ 1;
        auto a = raw + t * (2 * h);
        auto b = raw + (other * 2 + 1) * h;
        for (int i = 0; i < h; i += COMP) {
            for (int j = 0; j < 16; j++)
                dst[i + j] = a[i + j] + b[i + j];
            if (t == 1)
                for (int j = 16; j < 32; j++)
                    dst[i + j] = a[i + j] + b[i + j];
            else
                for (int j = 16; j < 32; j++)
                    dst[i + j] = a[i + j] - b[i + j];
        }
        dst += h;
    }
}
} // namespace sb
