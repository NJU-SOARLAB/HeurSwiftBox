#pragma once
#include "rank.hpp"
#include "proposals.hpp"

namespace sb {
constexpr int EDGE_DIM = 96;
#ifdef SB_TRAINING
constexpr int ROI_DIM = EDGE_DIM + 2;
#endif
struct Moments {
    float a[8];
    Moments operator+(const Moments &b) const {
        Moments r;
        for (int i = 0; i < 8; i++)
            r.a[i] = a[i] + b.a[i];
        return r;
    }
    Moments operator-(const Moments &b) const {
        Moments r;
        for (int i = 0; i < 8; i++)
            r.a[i] = a[i] - b.a[i];
        return r;
    }
    Moments mul(float k) const {
        Moments r;
        for (int i = 0; i < 8; i++)
            r.a[i] = a[i] * k;
        return r;
    }
    SB_WASM_NOINLINE float variance(int k) const { return std::max(0.f, a[k + 4] - sq(a[k])); }
    SB_WASM_NOINLINE float diff(const Moments &m) const {
        return std::abs(a[0] - m.a[0]) + .75f * (std::abs(a[1] - m.a[1]) + std::abs(a[2] - m.a[2]));
    }
};
struct Surround {
    int w = 0, h = 0;
    Buffer<Moments> ii;
    SB_WASM_NOINLINE void create(const Grid &g) {
        w = g.w;
        h = g.h;
        ii.resize((w + 1) * (h + 1));
        std::fill_n(ii.data(), w + 1, Moments{});
        for (int y = 0; y < h; y++) {
            Moments prefix{};
            ii[(y + 1) * (w + 1)] = {};
            for (int x = 0; x < w; x++) {
                auto a = g.col[y * w + x];
                float grad = 0;
                for (float v : g.grad[y * w + x].bins)
                    grad += v * (1.f / 16.f);
                prefix = prefix + Moments{{a.l, a.u, a.v, grad, sq(a.l), sq(a.u), sq(a.v), sq(grad)}};
                ii[(y + 1) * (w + 1) + x + 1] = ii[y * (w + 1) + x + 1] + prefix;
            }
        }
    }
    Moments area(int x, int y, int X, int Y) const {
        auto p = ii.data() + y * (w + 1), q = ii.data() + Y * (w + 1);
        return (q[X] - p[X]) - (q[x] - p[x]);
    }
    Moments mean(int x, int y, int X, int Y) const {
        return area(x, y, X, Y).mul(1.f / ((Y - y) * (X - x)));
    }
    void describe(const Grid &g, Rect box, float *f) const {
        object_features(g, box, f);
        int x = box.x0, y = box.y0, X = box.x1, Y = box.y1;
        int dx = (X - x + 5) / 8, dy = (Y - y + 5) / 8;
        int a = std::max(0, x - dx * 2), b = std::max(0, y - dy * 2);
        int A = std::min(w, X + dx * 2), B = std::min(h, Y + dy * 2);
        auto v = area(x, y, X, Y);
        auto inner = v.mul(1.f / box.area());
        auto outer = (area(a, b, A, B) - v).mul(1.f / std::max(1, (A - a) * (B - b) - box.area()));
        auto centre = mean(x + dx, y + dy, X - dx, Y - dy);
        float color_sd =
            std::sqrt(inner.variance(0) + .5f * (inner.variance(1) + inner.variance(2)) + 100.f);
        f[48] = inner.variance(0);
        f[49] = inner.variance(1) + inner.variance(2);
        f[50] = inner.variance(3) / sq(5 + inner.a[3]);
        f[51] = inner.diff(outer) / color_sd;
        f[52] = std::abs(inner.a[0] - outer.a[0]);
        f[53] = std::abs(inner.a[1] - outer.a[1]) + std::abs(inner.a[2] - outer.a[2]);
        f[54] = inner.diff(centre) / color_sd;
        f[55] = (inner.a[3] + 3.f) / (outer.a[3] + 5.f);
        f[56] = (inner.variance(0) + 200) / (outer.variance(0) + 400);
        f[57] = (inner.variance(3) + 36) / (outer.variance(3) + 36);
        f[58] = std::abs(inner.a[1]) + std::abs(inner.a[2]);
        f[59] = std::abs(inner.a[0] - 128);
        float mn = 10.f, total = 0.f, cost = 0.f, outside = 0.f;
        auto edge = [&](int q, const Moments &in, const Moments &out, const Moments &left) {
            float d = in.diff(out);
            float ext = inner.diff(out);
            float l = std::sqrt(100 + in.variance(0) + out.variance(0));
            f[q] = d / color_sd;
            f[q + 1] = d / l;
            f[q + 2] = (ext - inner.diff(in)) / color_sd;
            f[q + 3] = d / (left.diff(in) + 10.f);
            f[q + 4] = std::abs(in.a[0] - out.a[0]) / (in.a[3] + out.a[3] + 10);
            f[q + 5] = std::abs(in.a[1] - out.a[1]) + std::abs(in.a[2] - out.a[2]);
            f[q + 6] = std::abs(in.a[3] - out.a[3]) / (inner.a[3] + 5);
            f[q + 7] = std::sqrt(in.variance(3) + 1) / (in.a[3] + 5);
            mn = std::min(mn, f[q]);
            total += f[q];
            cost += f[q + 3];
            outside += f[q + 2];
        };
        edge(60, mean(x, y, x + dx, Y), x > a ? mean(a, y, x, Y) : outer,
             mean(x + dx, y, x + 2 * dx, Y));
        edge(68, mean(X - dx, y, X, Y), A > X ? mean(X, y, A, Y) : outer,
             mean(X - 2 * dx, y, X - dx, Y));
        edge(76, mean(x, y, X, y + dy), y > b ? mean(x, b, X, y) : outer,
             mean(x, y + dy, X, y + 2 * dy));
        edge(84, mean(x, Y - dy, X, Y), B > Y ? mean(x, Y, X, B) : outer,
             mean(x, Y - 2 * dy, X, Y - dy));
        f[92] = mn;
        f[93] = total;
        f[94] = cost;
        f[95] = outside;
    }
};

// The first pass only needs a box sum and four strips of perpendicular edges.
struct Gate {
    float weights[OBJ_DIM]{};
    float score(const Grid &g, Rect r) const {
        int x = r.x0, y = r.y0, X = r.x1, Y = r.y1;
        int w = X - x, h = Y - y, dx = (w + 5) / 8, dy = (h + 5) / 8;
        Edge total = g.sum(x, y, X, Y);
        Edge l = g.sum(x, y, x + dx, Y), a = g.sum(X - dx, y, X, Y);
        Edge t = g.sum(x, y, X, y + dy), b = g.sum(x, Y - dy, X, Y);
        float aw = w / float(g.w), ah = h / float(g.h);
        float cx = (x + X) / float(g.w) - 1.f, cy = (y + Y) / float(g.h) - 1.f;
        float ratio = float(w) / (w + h);
        auto p = weights;
        float s = p[0] * aw + p[1] * ah + p[2] * aw * ah + p[3] * std::abs(aw - ah) +
                  p[4] * std::abs(cx) + p[5] * cy + p[6] * std::abs(cy) + p[7] * ratio +
                  p[8] * std::abs(ratio - .5f) + p[47];
        float ma = total.mag(), iw = 1.f / (ma + 5.f * w * h);
        float ax = (l.x * (p[12] + p[40]) + a.x * (p[19] + p[40]) + l.y * p[13] + a.y * p[20] +
                    p[45] * std::abs(l.x - a.x)) *
                   w / dx;
        float ay = (t.y * (p[26] + p[40]) + b.y * (p[33] + p[40]) + t.x * p[27] + b.x * p[34] +
                    p[45] * std::abs(t.y - b.y)) *
                   h / dy;
        return s + p[10] * ma / (w * h) + (p[9] * w * h + p[11] * total.x + ax + ay) * iw;
    }
    void shortlist(const Grid &g, const Anchors &a, int n, Buffer<Candidate> &out) const {
        out.clear();
        out.reserve(a.boxes.size());
        for (auto r : a.boxes)
            out.push_back({r, score(g, r)});
        if (int(out.size()) > n) {
            trim(out.begin(), out.begin() + n, out.end(),
                 [](const Candidate &u, const Candidate &v) { return u.score > v.score; });
            out.resize(n);
        }
    }
};
} // namespace sb
#include "head.hpp"
namespace sb {
struct Refine {
    Gate gate;
    Head<EDGE_DIM> head;
    float bias = 0.f, mix = 0.f;
    void score(const Grid &g, const Anchors &a, int pool, Surround &color,
               Buffer<Candidate> &options) const {
        gate.shortlist(g, a, pool, options);
        color.create(g);
        for (auto &b : options) {
            float f[EDGE_DIM];
            color.describe(g, b, f);
            b.score = head.logit(f) + bias * (f[0] + f[1]) + mix * b.score;
        }
    }
    static void choose(Buffer<Candidate> &ranked, Buffer<Candidate> &out, int n, float threshold) {
        out.clear();
        order(ranked.begin(), ranked.end(),
              [](const Candidate &u, const Candidate &v) { return u.score > v.score; });
        for (auto &c : ranked) {
            int area = c.area();
            bool accept = true;
            for (auto &other : out) {
                if (inter(c, other) * (1 + threshold) > threshold * (area + other.area())) {
                    accept = false;
                    break;
                }
            }
            if (accept) {
                out.push_back(c);
                if (int(out.size()) == n)
                    break;
            }
        }
    }
};
} // namespace sb
