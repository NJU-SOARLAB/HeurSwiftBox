#pragma once
#include "rank.hpp"
#include "grid.hpp"
namespace sb {
// Anchors live in a grid with at most 768 / CELL = 192 cells per side.
// Keep them packed for storage. Compute geometry in int after unpacking.
struct PackedRect {
    byte x0, y0, x1, y1;
    PackedRect() = default;
    PackedRect(int x, int y, int X, int Y) : x0(byte(x)), y0(byte(y)), x1(byte(X)), y1(byte(Y)) {}
    operator Rect() const { return {x0, y0, x1, y1}; }
    SB_WASM_NOINLINE int area() const { return Rect(*this).area(); }
};
struct Candidate : PackedRect {
    float score;
};
struct Anchors {
    int width = 0, height = 0, mode = -1;
    Buffer<PackedRect> boxes;
    Buffer<std::pair<int, int>> shapes;
    void build(int w, int h, int density) {
        if (w == width && h == height && density == mode)
            return;
        width = w;
        height = h;
        mode = density;
        boxes.clear();
        // Square roots of width/height ratios, from upright bottles to long trains.
        static constexpr float aspects[] = {.564f, .740f, .944f, 1.217f, 1.545f, 1.927f};
        shapes.clear();
        float base = density > 0 ? 4.75f : 6.25f;
        float scale = density > 0 ? 1.314f : 1.375f;
        for (float s = base; s < 1.25f * std::sqrt(float(w * h)); s *= scale) {
            for (float a : aspects) {
                int X = int(s * a + .5f), Y = int(s / a + .5f);
                if (X > w * 1.17f || Y > h * 1.17f || X < 3 || Y < 3)
                    continue;
                shapes.emplace_back(std::min(w, X), std::min(h, Y));
            }
        }
        shapes.emplace_back(w, h);
        order(shapes.begin(), shapes.end());
        shapes.erase(std::unique(shapes.begin(), shapes.end()), shapes.end());
        float step = density > 1 ? .165f : density == 1 ? .215f : .245f;
        for (auto [X, Y] : shapes) {
            const int dx = std::max(1, int(X * step + .5f)), dy = std::max(1, int(Y * step + .5f));
            int nx = (w - X + dx - 1) / dx, ny = (h - Y + dy - 1) / dy;
            for (int j = 0; j <= ny; j++) {
                int y = (j * (h - Y) + ny / 2) / std::max(1, ny);
                for (int i = 0; i <= nx; i++) {
                    int x = (i * (w - X) + nx / 2) / std::max(1, nx);
                    boxes.push_back({x, y, x + X, y + Y});
                }
            }
        }
    }
};

constexpr int OBJ_DIM = 48;
inline void object_features(const Grid &g, Rect b, float *out) {
    int x = b.x0, y = b.y0, X = b.x1, Y = b.y1;
    int w = X - x, h = Y - y;
    int dx = (w + 5) / 8, dy = (h + 5) / 8;
    int l = std::min(x, dx), r = std::min(g.w - X, dx), t = std::min(y, dy), v = std::min(g.h - Y, dy);
    Edge total = g.sum(x, y, X, Y);
    float area = float(w * h), area_inv = 1.f / area;
    float mean = total.mag() * area_inv;
    float inv = 1.f / (mean + 5.f);
    float pw = float(w) / g.w, ph = float(h) / g.h;
    float aspect = float(w) / (w + h);
    out[0] = pw;
    out[1] = ph;
    out[2] = pw * ph;
    out[3] = std::abs(pw - ph);
    out[4] = std::abs(float(X + x) / g.w - 1.f);
    out[5] = float(Y + y) / g.h - 1.f;
    out[6] = std::abs(out[5]);
    out[7] = aspect;
    out[8] = std::abs(aspect - .5f);
    out[9] = inv;
    out[10] = mean;
    out[11] = total.x * area_inv * inv;
    float bound = 0.f, exterior = 0.f, minratio = 10.f;
    auto side = [&](int k, Edge a, Edge inside, Edge c, float a_size, float c_size, bool vertical) {
        float f = 1.f / a_size;
        float n = (vertical ? a.x : a.y) * f, m = (vertical ? a.y : a.x) * f;
        float outer = c_size > 0 ? c.mag() / c_size : mean;
        float inner = (vertical ? inside.x : inside.y) * f;
        float align = n / (2.f + inner * .5f + m * .75f + mean * .25f);
        float contrast = (n - .5f * outer) / (5.f + outer * .5f + mean);
        out[k + 0] = n * inv;
        out[k + 1] = m * inv;
        out[k + 2] = inner * inv;
        out[k + 3] = outer * inv;
        out[k + 4] = align;
        out[k + 5] = contrast;
        out[k + 6] = c_size == 0;
        bound += n;
        exterior += outer;
        minratio = std::min(minratio, align);
    };
    side(12, g.sum(x, y, x + dx, Y), g.sum(x + dx, y, x + 2 * dx, Y), g.sum(x - l, y, x, Y), dx * h,
         l * h, true);
    side(19, g.sum(X - dx, y, X, Y), g.sum(X - 2 * dx, y, X - dx, Y), g.sum(X, y, X + r, Y), dx * h,
         r * h, true);
    side(26, g.sum(x, y, X, y + dy), g.sum(x, y + dy, X, y + 2 * dy), g.sum(x, y - t, X, y), dy * w,
         t * w, false);
    side(33, g.sum(x, Y - dy, X, Y), g.sum(x, Y - 2 * dy, X, Y - dy), g.sum(x, Y, X, Y + v), dy * w,
         v * w, false);
    out[40] = bound * inv;
    out[41] = exterior * inv;
    out[42] = minratio;
    out[43] = (bound + 4.f) / (exterior + 12.f);
    out[44] = g.sum(x + dx, y + dy, X - dx, Y - dy).mag() / ((w - 2 * dx) * (h - 2 * dy)) * inv;
    out[45] = std::abs(out[12] - out[19]) + std::abs(out[26] - out[33]);
    out[46] = std::min(out[17], out[24]) + std::min(out[31], out[38]);
    out[47] = 1.f;
}

#ifdef SB_TRAINING
// The linear proposal baseline is used to fit the two-stage detector.
struct Proposal {
    float weights[OBJ_DIM]{};
    float operator()(const Grid &g, Rect r) const {
        float f[OBJ_DIM];
        object_features(g, r, f);
        float s = 0;
        for (int i = 0; i < OBJ_DIM; ++i)
            s += weights[i] * f[i];
        return s;
    }
};

inline void propose(const Grid &g, const Anchors &a, const Proposal &m, int n, float iou,
                    Buffer<Candidate> &buf, Buffer<Candidate> &out) {
    buf.clear();
    out.clear();
    buf.reserve(a.boxes.size());
    for (auto r : a.boxes)
        buf.push_back({r, m(g, r)});
    auto cmp = [](const Candidate &p, const Candidate &q) { return p.score > q.score; };
    // Only sort a short prefix. Extend lazily in crowded scenes.
    auto start = buf.begin();
    while (start != buf.end() && int(out.size()) < n) {
        auto stop = start + std::min<size_t>(std::max(32, n * 4), buf.end() - start);
        if (stop != buf.end())
            trim(start, stop, buf.end(), cmp);
        order(start, stop, cmp);
        for (auto i = start; i != stop; ++i) {
            bool keep = true;
            int area = i->area();
            for (const auto &prev : out) {
                if (inter(*i, prev) * (1 + iou) > iou * (area + prev.area())) {
                    keep = false;
                    break;
                }
            }
            if (keep) {
                out.push_back(*i);
                if (int(out.size()) == n)
                    break;
            }
        }
        start = stop;
    }
}
#endif
} // namespace sb
