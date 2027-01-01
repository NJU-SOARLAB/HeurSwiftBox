#pragma once
#include "buffer.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <utility>

namespace sb {
using byte = unsigned char;
// A descriptor's reference size is independent of the pixel sampling floor.
constexpr int CELL = 4;
constexpr int MIN_SHORT_SIDE = 320;
SB_WASM_NOINLINE inline int clampi(int x, int high) {
    return std::max(0, std::min(x, high));
}
SB_WASM_NOINLINE inline float clampf(float x, float lo, float hi) {
    return std::max(lo, std::min(hi, x));
}
inline float sq(float x) {
    return x * x;
}
struct Rect {
    int x0, y0, x1, y1;
    int w() const { return x1 - x0; }
    int h() const { return y1 - y0; }
    SB_WASM_NOINLINE int area() const { return w() * h(); }
};
inline int inter(Rect a, Rect b) {
    return std::max(0, std::min(a.x1, b.x1) - std::max(a.x0, b.x0)) *
           std::max(0, std::min(a.y1, b.y1) - std::max(a.y0, b.y0));
}
inline float overlap(Rect a, Rect b) {
    int i = inter(a, b);
    return float(i) / std::max(1, a.area() + b.area() - i);
}

// Max side is bounded. Downscale directly into a packed working image. Large
// reductions sample both halves of each footprint instead of picking one pixel.
struct Pixel {
    byte b, g, r, l;
};
struct ResizeTap {
    int a, b, f;
};
inline ResizeTap tap(int i, int src, int dst) {
    if (src > 2 * dst) {
        return {int((4 * i + 1) * int64_t(src) / (4 * dst)),
                int((4 * i + 3) * int64_t(src) / (4 * dst)), 128};
    }
    float p = (i + .5f) * float(src) / dst - .5f;
    int j = int(std::floor(p));
    return {clampi(j, src - 1), clampi(j + 1, src - 1), int((p - j) * 256 + .5f)};
}

struct Color {
    float l, u, v, chroma;
};
struct Grad {
    float bins[8], signedbins[8];
};
struct Edge {
    float x, y;
    Edge operator+(Edge a) const { return {x + a.x, y + a.y}; }
    Edge operator-(Edge a) const { return {x - a.x, y - a.y}; }
    SB_WASM_NOINLINE float mag() const { return x + y; }
};

// Fold the gradient angle, local contrast compression and two soft votes
// into one small lookup. Quantisation is exact for the first 24 grey levels.
struct GradientLut {
    struct Vote {
        float x, y, a, b;
        byte i, j;
        int8_t s, t;
    };
    static constexpr int Max = 64, N = 2 * Max + 1;
    int lookup[511]{};
    Vote votes[N * N]{};
    static int magnitude(int q) {
        if (q <= 24)
            return q;
        if (q <= 40)
            return 24 + (q - 24) * 2;
        if (q <= 56)
            return 56 + (q - 40) * 4;
        return 120 + (q - 56) * 17;
    }
    GradientLut() {
        for (int v = 0; v <= 255; v++) {
            int i = 0;
            while (i < Max && 2 * v > magnitude(i) + magnitude(i + 1))
                i++;
            lookup[255 + v] = Max + i;
            lookup[255 - v] = Max - i;
        }
        for (int y = -Max; y <= Max; y++)
            for (int x = -Max; x <= Max; x++) {
                int ax = magnitude(std::abs(x)), ay = magnitude(std::abs(y));
                int big = std::max(ax, ay), small = std::min(ax, ay);
                float z = float(small) / std::max(1, big);
                float theta = z * (2.54f - .54f * z);
                if (ay > ax)
                    theta = 4.f - theta;
                if ((x < 0) != (y < 0))
                    theta = 8.f - theta;
                if (y < 0)
                    theta += 8.f;
                float mag = big + .375f * small;
                float weight = big < 3 ? 0.f : 1.f / (1.f + .005f * mag);
                int k = int(theta);
                float b = mag * weight * (theta - k);
                votes[(y + Max) * N + x + Max] = {ax * weight,
                                                  ay * weight,
                                                  mag * weight - b,
                                                  b,
                                                  byte(k & 7),
                                                  byte((k + 1) & 7),
                                                  int8_t((k & 8) ? -1 : 1),
                                                  int8_t(((k + 1) & 8) ? -1 : 1)};
            }
    }
    const Vote &operator()(int x, int y) const { return votes[lookup[y + 255] * N + lookup[x + 255]]; }
};

struct Grid {
    int w = 0, h = 0;
    int W = 0, H = 0, cell = 4;
    float sx = 0, sy = 0;
    Buffer<Pixel> pixels;
    Buffer<ResizeTap> xmap;
    Buffer<Edge> ii;
    Buffer<Grad> grad;
    Buffer<Color> col;
    // Process every pixel in at least a 320p frame, including the fast mode.
    // Pool directly into the feature grid, without building a smaller image.
    void dimensions(int width, int height, int size) {
        int longest = std::max(width, height);
        w = std::max(16, int(float(size) * width / (CELL * longest) + .5f));
        h = std::max(16, int(float(size) * height / (CELL * longest) + .5f));
        int small = std::min(w, h);
        cell = std::max(CELL, (MIN_SHORT_SIDE + small - 1) / small);
        sx = float(width) / w;
        sy = float(height) / h;
        W = w * cell;
        H = h * cell;
    }
    SB_WASM_NOINLINE void resize(const byte *src, int width, int height, int stride, int nc, bool rgb,
                                 int size) {
        dimensions(width, height, size);
        pixels.resize(W * H);
        xmap.resize(W);
        for (int x = 0; x < W; ++x) {
            xmap[x] = tap(x, width, W);
            xmap[x].a *= nc;
            xmap[x].b *= nc;
        }
        for (int y = 0; y < H; ++y) {
            auto v = tap(y, height, H);
            const byte *a = src + size_t(v.a) * stride, *b = src + size_t(v.b) * stride;
            Pixel *dst = pixels.data() + y * W;
            for (int x = 0; x < W; ++x) {
                auto t = xmap[x];
                auto mix = [&](int k) {
                    int p = a[t.a + k] * (256 - t.f) + a[t.b + k] * t.f;
                    int q = b[t.a + k] * (256 - t.f) + b[t.b + k] * t.f;
                    return byte((p * (256 - v.f) + q * v.f + 32768) >> 16);
                };
                byte blue = mix(rgb ? 2 : 0), green = mix(1), red = mix(rgb ? 0 : 2);
                dst[x] = {blue, green, red, byte((red + 2 * green + blue + 2) >> 2)};
            }
        }
    }
    void gradients() {
        static const GradientLut lut;
        grad.assign(w * h, {});
        col.assign(w * h, {});
        ii.resize((w + 1) * (h + 1));
        std::fill_n(ii.data(), w + 1, Edge{});
        int span = std::max(1, cell / CELL);
        // Contrast compression keeps saturated edges from dominating a tile.
        for (int cy = 0; cy < h; cy++) {
            Edge prefix{};
            ii[(cy + 1) * (w + 1)] = {};
            for (int cx = 0; cx < w; cx++) {
                int idx = cy * w + cx;
                auto &g = grad[idx];
                int l = 0, u = 0, v = 0, c = 0;
                Edge e{};
                for (int dy = 0; dy < cell; dy++) {
                    int y = cy * cell + dy;
                    const Pixel *p = pixels.data() + y * W;
                    const Pixel *t = p - std::min(y, span) * W, *b = p + std::min(H - 1 - y, span) * W;
                    for (int dx = 0; dx < cell; dx++) {
                        int x = cx * cell + dx;
                        auto m = p[x];
                        l += m.l;
                        u += m.r - m.g;
                        v += m.b - m.g;
                        c += std::max(m.r, std::max(m.b, m.g)) - std::min(m.r, std::min(m.g, m.b));
                        int gx = int(p[std::min(W - 1, x + span)].l) - p[std::max(0, x - span)].l;
                        int gy = int(b[x].l) - t[x].l;
                        const auto &v0 = lut(gx, gy);
                        e.x += v0.x;
                        e.y += v0.y;
                        g.bins[v0.i] += v0.a;
                        g.bins[v0.j] += v0.b;
                        g.signedbins[v0.i] += v0.a * v0.s;
                        g.signedbins[v0.j] += v0.b * v0.t;
                    }
                }
                float z = 1.f / (cell * cell);
                // Keep the strength of one histogram independent of the
                // number of full-resolution pixel votes in that cell.
                if (cell != CELL)
                    for (int j = 0; j < 8; j++) {
                        g.bins[j] *= 16 * z;
                        g.signedbins[j] *= 16 * z;
                    }
                col[idx] = {l * z, u * z, v * z, c * z};
                prefix = prefix + Edge{e.x * z, e.y * z};
                ii[(cy + 1) * (w + 1) + cx + 1] = ii[cy * (w + 1) + cx + 1] + prefix;
            }
        }
    }
    SB_WASM_NOINLINE void create(const byte *src, int width, int height, int stride, int nc, bool rgb,
                                 int size, bool flip = false) {
        resize(src, width, height, stride, nc, rgb, size);
        if (flip)
            for (int y = 0; y < H; y++)
                std::reverse(pixels.data() + y * W, pixels.data() + (y + 1) * W);
        gradients();
    }
    SB_WASM_NOINLINE Edge sum(int x, int y, int X, int Y) const {
        auto p = ii.data() + y * (w + 1), q = ii.data() + Y * (w + 1);
        return (q[X] - p[X]) - (q[x] - p[x]);
    }
#ifdef SB_TRAINING
    Rect from_pixels(const float *box) const {
        int x = clampi(int(box[0] / sx + .5f), w - 1), y = clampi(int(box[1] / sy + .5f), h - 1);
        return {x, y, std::max(x + 1, clampi(int(box[2] / sx + .5f), w)),
                std::max(y + 1, clampi(int(box[3] / sy + .5f), h))};
    }
#endif
};
} // namespace sb
