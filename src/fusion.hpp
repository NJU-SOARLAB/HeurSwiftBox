#pragma once
#include "buffer.hpp"
#include "rank.hpp"
#include "swiftbox.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace sb {
// Sharing the comparator type lets the Wasm sorter serve candidates from
// all three ranking stages with one copy of the heap implementation.
inline constexpr auto by_score = [](const sb_box &a, const sb_box &b) { return a.score > b.score; };
SB_WASM_NOINLINE inline float box_area(const sb_box &b) {
    return (b.x1 - b.x0) * (b.y1 - b.y0);
}
SB_WASM_NOINLINE inline float box_overlap(const sb_box &p, const sb_box &q) {
    return std::max(0.f, std::min(p.x1, q.x1) - std::max(p.x0, q.x0)) *
           std::max(0.f, std::min(p.y1, q.y1) - std::max(p.y0, q.y0));
}
SB_WASM_NOINLINE inline float box_iou(const sb_box &p, const sb_box &q) {
    float in = box_overlap(p, q);
    return in / (box_area(p) + box_area(q) - in + 1.e-8f);
}
// A smaller box on a part of the same object can have a low IoU even
// when it is entirely inside a stronger detection. Penalize it softly.
// Read the original scores throughout. Only stronger boxes can contribute,
// so pruning below the display threshold cannot change any surviving score.
inline int suppress_parts(const sb_box *boxes, int count, float threshold, sb_box *dst) {
    int n = 0;
    for (int i = 0; i < count; i++) {
        auto b = boxes[i];
        float covered = .7f;
        for (int j = 0; j < count; j++) {
            const auto &q = boxes[j];
            if (q.label == b.label && q.score > b.score)
                covered = std::max(covered, box_overlap(b, q) / std::min(box_area(b), box_area(q)));
        }
        b.score *= 1.f - 1.5f * (covered - .7f);
        if (b.score >= threshold)
            dst[n++] = b;
    }
    return n;
}
struct View {
    std::array<sb_box, 160> boxes;
    int n, span;
};
// A coarse grid can miss a small object even when all fine grids agree.
// Its missing vote should cost less. The uncalibrated training pass uses
// equal weights, so the same score correction can serve different grids.
inline int fuse(const View *views, int num, sb_box *result, int limit, float threshold, float nms,
                int side, Buffer<sb_box> &pool) {
    const bool quality = num > 3;
    const float correction = side ? .60f : quality ? .65f : .83f;
    pool.clear();
    pool.reserve(num * views[0].boxes.size());
    for (int v = 0; v < num; v++) {
        for (int i = 0; i < views[v].n; i++) {
            auto c = views[v].boxes[i];
            float size = side ? std::sqrt(box_area(c)) / side : 0;
            float match = side ? std::min(.61f, .49f + .32f * size) : quality ? .59f : .35f;
            float total = 0, mass = 0, x = 0, y = 0, X = 0, Y = 0;
            // Start with the seed box, then use at most one vote per other view.
            for (int j = -1; j < num; j++) {
                if (v == j)
                    continue;
                const auto &view = views[j < 0 ? v : j];
                float base = side ? std::min(1.f, size * view.span / 120.f) : 1.f;
                mass += base;
                float best = j < 0 ? c.score : 0.f;
                const sb_box *vote = j < 0 ? &c : nullptr;
                for (int k = 0; j >= 0 && k < view.n; k++) {
                    const auto &q = view.boxes[k];
                    if (q.score <= best)
                        break;
                    if (q.label != c.label)
                        continue;
                    float ov = box_iou(c, q);
                    if (ov <= match)
                        continue;
                    float a = q.score * std::min(1.f, ov * 2.2f);
                    if (a > best) {
                        best = a;
                        vote = &q;
                    }
                }
                if (vote) {
                    // Give stronger votes more say in both score and location.
                    // At score one the added mass exactly balances the numerator.
                    if (side) {
                        base *= 1 + best;
                        mass += .5f * base;
                    }
                    float w = best * base;
                    total += w;
                    x += vote->x0 * w;
                    y += vote->y0 * w;
                    X += vote->x1 * w;
                    Y += vote->y1 * w;
                }
            }
            float score = quality ? total / mass : .32f * c.score + .68f * total / num;
            score = score / (score + (1.f - score) * correction);
            if (score >= threshold && total > 0.f)
                pool.push_back({x / total, y / total, X / total, Y / total, score, c.label});
        }
    }
    order(pool.begin(), pool.end(), by_score);
    int n = 0;
    for (auto &c : pool) {
        bool keep = true;
        for (int j = 0; j < n; j++) {
            if (c.label == result[j].label && box_iou(c, result[j]) > nms) {
                keep = false;
                break;
            }
        }
        if (keep) {
            result[n++] = c;
            if (n >= limit)
                break;
        }
    }
    return n;
}
} // namespace sb
