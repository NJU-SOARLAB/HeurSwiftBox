#pragma once
#include "grid.hpp"
#include "swiftbox.h"

namespace sb {
#ifndef SB_COCO80
// Eight colour contrasts at seventeen candidate locations, plus six shape
// features. The two regressors share the same measurement code on every side.
constexpr int EDGE_PROFILE = 17 * 8 + 6;
constexpr int STEP_SIZE = 60 + EDGE_PROFILE;
constexpr int EDGE_STEPS = 2;
struct Border {
    const byte *src;
    int width, height, pitch, channels;

    // Offsets are measured outwards in units of the box width or height.
    // Reading all four sides from 'b' makes the result independent of order.
    SB_WASM_NOINLINE void profile(const float *b, float score, int side, float *f) const {
        int axis = side & 1, dir = side < 2 ? -1 : 1;
        int extent = axis ? height : width, other = axis ? width : height;
        float len = b[axis + 2] - b[axis], span = b[3 - axis] - b[1 - axis];
        int near = std::max(1, int(.018f * len)), far = std::max(1, int(.062f * len));
        float sum[8]{};
        for (int j = 0; j < 17; j++) {
            int base = int(std::floor(b[side] + (j - 8) * .04f * dir * len));
            float *v = f + 8 * j;
            std::fill_n(v, 8, 0.f);
            float u[3]{}, t[3]{};
            for (int i = 0; i < 24; i++) {
                int along = int(b[1 - axis] + span * (i + .5f) / 24);
                auto at = [&](int normal, int tangent = 0) {
                    int a = clampi(base + dir * normal, extent - 1);
                    int z = clampi(along + tangent, other - 1);
                    return src + size_t(axis ? a : z) * pitch + (axis ? z : a) * channels;
                };
                auto l = at(-1), r = at(1), p = at(-near), q = at(near);
                auto m = at(-far), n = at(far), y = at(0), z = at(0, 2);
                for (int c = 0; c < 3; c++) {
                    v[0] += std::abs(l[c] - r[c]);
                    v[1] += std::abs(p[c] - q[c]);
                    v[2] += std::abs(m[c] - n[c]);
                    v[3] += std::abs(y[c] - z[c]);
                    v[4] += std::abs(m[c] - p[c]);
                    v[5] += std::abs(q[c] - n[c]);
                    u[c] += p[c] - q[c];
                    t[c] += m[c] - n[c];
                }
            }
            for (int c = 0; c < 3; c++) {
                v[6] += std::abs(u[c]);
                v[7] += std::abs(t[c]);
            }
            for (int c = 0; c < 8; c++)
                sum[c] += v[c];
        }
        // Keep the stabilizer in units of raw channel values.
        for (int j = 0; j < 136; j++)
            f[j] /= 504 + sum[j % 8] / 17;
        float a = len / extent, v = span / other, gap = side < 2 ? b[side] : extent - b[side];
        f[136] = a;
        f[137] = v;
        f[138] = std::min(.35f, gap / len);
        f[139] = (a - v) / (a + v);
        f[140] = gap < .057f * extent;
        f[141] = score;
    }

    SB_WASM_NOINLINE void refine(sb_box &box, const float *weights) const {
        float b[4] = {box.x0, box.y0, box.x1, box.y1};
        float next[4];
        for (int s = 0; s < EDGE_STEPS; s++, weights += STEP_SIZE) {
            for (int k = 0; k < 4; k++) {
                float f[EDGE_PROFILE];
                profile(b, box.score, k, f);
                float move = weights[3 * box.label + (k == 3 ? 2 : k & 1)];
                for (int j = 0; j < EDGE_PROFILE; j++)
                    move += f[j] * weights[j + 60];
                int i = k & 1;
                next[k] =
                    clampf(b[k] + (k < 2 ? -1 : 1) * (b[i + 2] - b[i]) * clampf(move, -.21f, .30f), 0,
                           float(i ? height : width));
            }
            // Rounding must not collapse a subpixel interval at a large origin.
            if (next[0] < next[2] && next[1] < next[3])
                std::copy_n(next, 4, b);
        }
        box.x0 = b[0];
        box.y0 = b[1];
        box.x1 = b[2];
        box.y1 = b[3];
    }
};
#endif
} // namespace sb
