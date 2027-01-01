#pragma once
#include "proposals.hpp"
namespace sb {
constexpr int D_CELL = 24;
constexpr int ROOT_DIM = 8 * 8 * D_CELL + OBJ_DIM;
constexpr int HALF_ROOT = (ROOT_DIM - OBJ_DIM) / 2;
struct Tile {
    float f[D_CELL];
};
struct Level {
    int w = 0, h = 0, step = 1;
    Buffer<Tile> tiles;
    // Two scratch rows are enough. Store the unnormalized cells in place,
    // then save each row before replacing it with its normalized features.
    Buffer<Tile> tmp;
    SB_WASM_NOINLINE void create(const Grid &g, int stride) {
        step = stride;
        w = (g.w + step - 1) / step;
        h = (g.h + step - 1) / step;
        tmp.resize(2 * w);
        tiles.resize(w * h);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                auto &a = tiles[y * w + x];
                a = {};
                int n = 0;
                for (int j = y * step; j < std::min((y + 1) * step, g.h); ++j)
                    for (int i = x * step; i < std::min((x + 1) * step, g.w); ++i) {
                        auto &u = g.grad[j * g.w + i];
                        auto c = g.col[j * g.w + i];
                        for (int k = 0; k < 8; ++k) {
                            a.f[k] += u.bins[k];
                            a.f[8 + k] += u.signedbins[k];
                        }
                        a.f[16] += c.l;
                        a.f[17] += c.u;
                        a.f[18] += c.v;
                        a.f[19] += c.chroma;
                        ++n;
                    }
                float z = 1.f / n;
                for (int k = 0; k < 20; ++k)
                    a.f[k] *= z;
                for (int k = 0; k < 8; ++k)
                    a.f[20] += a.f[k];
            }
        }
        for (int y = 0; y < h; y++) {
            auto *out = tiles.data() + y * w;
            auto *row = tmp.data() + (y % 2) * w;
            std::copy_n(out, w, row);
            const auto *up = y ? tmp.data() + ((y + 1) % 2) * w : row, *dn = y + 1 < h ? out + w : row;
            for (int x = 0; x < w; x++) {
                int l = x ? x - 1 : x, r = x + 1 < w ? x + 1 : x;
                float *f = out[x].f;
                auto &p = row[x];
                auto avg = [&](int k) {
                    return (up[x].f[k] + dn[x].f[k] + row[l].f[k] + row[r].f[k]) * .25f;
                };
                float mag = avg(20), base = p.f[20];
                // Hellinger transform of eight undirected bins plus eight
                // directional bins. Compress isolated peaks for stability.
                float inv = 1.f / (.57f * base + .43f * mag + 37.f);
                float orient[16];
                for (int k = 0; k < 8; k++) {
                    float u = (.68f * p.f[k] + .32f * avg(k)) * inv;
                    float signed_sum = (.68f * p.f[k + 8] + .32f * avg(k + 8)) * inv;
                    f[k] = std::sqrt(std::min(.50f, u) * .50f);
                    orient[k] = u + signed_sum;
                    orient[k + 8] = u - signed_sum;
                }
                for (int k = 0; k < 8; k++) {
                    float v =
                        (orient[2 * k] * 2.f + orient[2 * k + 1] + orient[(2 * k + 15) & 15]) * .25f;
                    f[k + 8] = std::sqrt(clampf(v, 0, .5f) * .5f);
                }
                f[16] = (p.f[16] - 128.f) * (1.f / 290.f);
                f[17] = clampf(p.f[17] / 137.f, -.5f, .5f);
                f[18] = clampf(p.f[18] / 137.f, -.5f, .5f);
                f[19] = std::min(.5f, p.f[19] / 190.f);
                f[20] = base / (base + 225.f) * .5f;
                f[21] = clampf((p.f[16] - avg(16)) * .0065f, -.5f, .5f);
                f[22] = (base - mag) * inv * .22f;
                f[23] = .25f;
            }
        }
    }
    void root(Rect box, float *out) const {
        // Six foreground samples per side and one cell of surrounding context.
        const float dx = box.w() / (6.f * step), dy = box.h() / (6.f * step);
        float x0 = float(box.x0) / step - .5f - .5f * dx, y0 = float(box.y0) / step - .5f - .5f * dy;
        int ix[8], rx[8];
        float ax[8];
        for (int i = 0; i < 8; ++i) {
            float x = x0 + dx * i;
            int j = int(std::floor(x));
            ix[i] = clampi(j, w - 1);
            rx[i] = clampi(j + 1, w - 1);
            ax[i] = x - j;
            if (x < -.55f || x > w - .45f)
                ix[i] = -1;
        }
        for (int i = 0; i < 8; ++i) {
            float y = y0 + dy * i;
            if (y < -.55f || y > h - .45f) {
                std::fill_n(out, D_CELL * 8, 0.f);
                out += 8 * D_CELL;
                continue;
            }
            int j = int(std::floor(y));
            auto p = tiles.data() + clampi(j, h - 1) * w, q = tiles.data() + clampi(j + 1, h - 1) * w;
            float f = y - j;
            for (int k = 0; k < 8; ++k, out += D_CELL) {
                int l = ix[k], r = rx[k];
                float a = ax[k];
                if (l < 0) {
                    std::fill_n(out, D_CELL, 0.f);
                    continue;
                }
                float u = (1 - a) * (1 - f), v = a * (1 - f), t = (1 - a) * f, s = a * f;
                for (int d = 0; d < D_CELL; ++d)
                    out[d] = u * p[l].f[d] + v * p[r].f[d] + t * q[l].f[d] + s * q[r].f[d];
            }
        }
    }
};

struct Appearance {
    std::array<Level, 4> levels;
    SB_WASM_NOINLINE void create(const Grid &g) {
        for (int i = 0; i < 4; i++)
            levels[i].create(g, 1 << i);
    }
    void root(const Grid &grid, Rect b, float *out) const {
        int a = b.area();
        int k = (a >= 100) + (a >= 400) + (a >= 1600);
        levels[k].root(b, out);
        object_features(grid, b, out + 8 * 8 * D_CELL);
    }
};
} // namespace sb
