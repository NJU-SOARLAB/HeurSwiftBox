#include "swiftbox.h"
#include "model.hpp"
#include "fusion.hpp"
#include <memory>
#ifdef SB_PROFILE
#include <chrono>
using Clock = std::chrono::steady_clock;
#define SB_TICK(i)                                                                                     \
    do {                                                                                               \
        auto now = Clock::now();                                                                       \
        times[i] = std::chrono::duration<double, std::micro>(now - last).count();                      \
        last = now;                                                                                    \
    } while (0)
#else
#define SB_TICK(i) ((void)0)
#endif

namespace sb {
constexpr int BLOCK = 4;

#if SB_VNNI
__attribute__((always_inline))
#endif
static inline void score_float(const Model &m, const float *data, Scores *pred, int n) {
#ifdef __wasm_simd128__
    // Five independent SIMD accumulators per group of 20 classes. This
    // fixed-width loop also serves the 80-class detector without unrolling 80 lanes.
    static_assert(NCLS % 20 == 0);
    int len = m.dim;
    for (int i = 0; i < n; i++) {
        for (int c = 0; c < NCLS; c += 20) {
            v128_t sum[5];
#pragma clang loop unroll(full)
            for (int j = 0; j < 5; j++)
                sum[j] = wasm_v128_load(m.bias + c + j * 4);
            auto x = data + i * len;
            for (int k = 0; k < len; k++) {
                const float *w = m.W.data() + c + k * NCLS;
                auto a = wasm_f32x4_splat(x[k]);
#pragma clang loop unroll(full)
                for (int j = 0; j < 5; j++)
                    sum[j] = wasm_f32x4_add(sum[j], wasm_f32x4_mul(wasm_v128_load(w + 4 * j), a));
            }
#pragma clang loop unroll(full)
            for (int j = 0; j < 5; j++)
                wasm_v128_store(pred[i].data() + c + 4 * j, sum[j]);
        }
    }
#else
    // Accumulate multiple windows at once; each block reuses the same weights.
    float scores[BLOCK][NCLS];
    for (int j = 0; j < BLOCK; ++j)
        std::copy_n(m.bias, NCLS, scores[j]);
    int len = m.dim;
    for (int k = 0; k < len; ++k) {
        const float *p = m.W.data() + k * NCLS;
        for (int j = 0; j < BLOCK; ++j) {
            float x = data[j * len + k];
            for (int c = 0; c < NCLS; ++c)
                scores[j][c] += x * p[c];
        }
    }
    for (int j = 0; j < n; ++j)
        std::copy_n(scores[j], NCLS, pred[j].data());
#endif
}

#if SB_VNNI
__attribute__((target("avx2,fma"), noinline)) static void score_avx2(const Model &m, const float *data,
                                                                     Scores *pred, int n) {
    score_float(m, data, pred, n);
}
#endif

static void score_windows(const Model &m, const float *data, Scores *pred, int n) {
#if SB_VNNI
    if (!m.packed.groups.empty()) {
        for (int j = 0; j < n; j++)
            m.packed.apply(data + j * m.dim, m.bias, pred[j].data());
        return;
    }
    if (PackedProjection::fma_available()) {
        score_avx2(m, data, pred, n);
        return;
    }
#endif
    score_float(m, data, pred, n);
}

struct Engine {
#ifdef SB_BROWSER
    // Each worker owns one instance. Keep its scratch space even when replacing
    // the model. Only a successfully decoded model may replace the active one.
    std::unique_ptr<Model> active;
#else
    Model m;
#endif
    int views_used = 0;
    int raster[SB_MAX_PASSES][2]{};
    Grid g;
    Appearance ap;
    Surround color;
    Words words;
    Context ctx;
    Anchors anchors;
    Buffer<float> raw, desc, edges;
    Buffer<Candidate> all, selected;
    Buffer<Window> boxes;
    Buffer<Scores> scores;
    Buffer<sb_box> hits;
#ifdef SB_PROFILE
    double times[7]{};
#endif
    int run(const byte *image, int width, int height, int stride, int format, const sb_options &o,
            sb_box *out, int capacity, bool flip = false) {
#ifdef SB_PROFILE
        auto last = Clock::now();
#endif
#ifdef SB_BROWSER
        auto &m = *active;
#endif
        g.create(image, width, height, stride, 3 + (format >> 1), format & 1, o.size, flip);
        raster[views_used][0] = g.W;
        raster[views_used++][1] = g.H;
        SB_TICK(0);
        anchors.build(g.w, g.h, o.density);
        int pool = std::min(5600, std::max(360, 10 * o.candidates - 150));
        m.proposal.score(g, anchors, pool, color, all);
        m.proposal.choose(all, selected, o.candidates, .55f);
        int n = int(selected.size());
        if (!n)
            return 0;
        SB_TICK(1);
        ap.create(g);
        words.create(ap, m.dict);
        SB_TICK(2);
        boxes.resize(n);
        scores.resize(n);
        edges.resize(n * OBJ_DIM);
        desc.resize(BLOCK * m.dim);
        raw.resize(ROOT_DIM + m.dict.dim());
        for (int i = 0; i < n; i += BLOCK) {
            int num = std::min(BLOCK, n - i);
            for (int j = 0; j < num; j++) {
                auto r = selected[i + j];
                boxes[i + j] = {r.x0 * g.sx, r.y0 * g.sy, r.x1 * g.sx, r.y1 * g.sy, r.score};
                float *x = raw.data();
                ap.root(g, r, x);
                std::copy_n(x + ROOT_DIM - OBJ_DIM, OBJ_DIM, edges.data() + (i + j) * OBJ_DIM);
                words.pool(r, m.dict, x + ROOT_DIM);
                fold(x, desc.data() + j * m.dim, m.dict.count);
            }
            score_windows(m, desc.data(), scores.data() + i, num);
        }
        SB_TICK(3);
        ctx.build(boxes.data(), n, scores.data(), m.stats, TOP_REGIONS, float(width), float(height),
                  edges.data(), OBJ_DIM);
        SB_TICK(4);
        hits.clear();
        for (auto &row : ctx.result) {
            float prob = m.head.score(row.f);

            auto b = boxes[row.region];
            hits.push_back(
                {b.x, b.y, std::min(float(width), b.X), std::min(float(height), b.Y), prob, row.label});
        }
        SB_TICK(5);
        order(hits.begin(), hits.end(), by_score);
        int count = 0;
        for (auto &b : hits) {
            if (b.score < o.threshold)
                break;
            bool keep = true;
            Window a{b.x0, b.y0, b.x1, b.y1, 0.f};
            for (int i = 0; i < count; i++) {
                auto &prev = out[i];
                if (prev.label != b.label)
                    continue;
                Window z{prev.x0, prev.y0, prev.x1, prev.y1, 0.f};
                if (intersection(a, z) * (1.f + o.nms) > o.nms * (a.area() + z.area())) {
                    keep = false;
                    break;
                }
            }
            if (keep) {
                out[count++] = b;
                if (count == capacity)
                    break;
            }
        }
        // Re-estimate the extent using consistent votes from the same class.
        // Votes below the output threshold still contribute to coordinates.
        for (int i = 0; i < count; i++) {
            auto &box = out[i];
            Window a{box.x0, box.y0, box.x1, box.y1, 0.f};
            float x = 0, y = 0, X = 0, Y = 0, total = 0;
            for (auto &q : hits) {
                if (q.label != box.label)
                    continue;
                Window b{q.x0, q.y0, q.x1, q.y1, 0.f};
                if (intersection(a, b) * 1.31f <= .31f * (a.area() + b.area()))
                    continue;
                float w = q.score * std::sqrt(q.score);
                total += w;
                x += q.x0 * w;
                y += q.y0 * w;
                X += q.x1 * w;
                Y += q.y1 * w;
            }
            if (total > 1.e-18f) {
                box.x0 = x / total;
                box.y0 = y / total;
                box.x1 = std::min(float(width), X / total);
                box.y1 = std::min(float(height), Y / total);
            }
        }
        // Voting can move two previously separate candidates onto one object.
        int kept = 0;
        for (int i = 0; i < count; i++) {
            Window a{out[i].x0, out[i].y0, out[i].x1, out[i].y1, 0};
            bool duplicate = false;
            for (int j = 0; j < kept; j++) {
                if (out[j].label != out[i].label)
                    continue;
                Window b{out[j].x0, out[j].y0, out[j].x1, out[j].y1, 0};
                float in = intersection(a, b), total = a.area() + b.area();
                if (in * 1.52f > .52f * total ||
                    (in > .94f * std::min(a.area(), b.area()) && in * 1.30f > .30f * total)) {
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate)
                out[kept++] = out[i];
        }
        SB_TICK(6);
        if (flip)
            for (int j = 0; j < kept; j++) {
                float l = out[j].x0;
                out[j].x0 = width - out[j].x1;
                out[j].x1 = width - l;
            }
        return kept;
    }
    // Class-aware recalibration uses the unfiltered fused set. A user changing
    // the display threshold must never change the scores of remaining objects.
    int adjust(sb_box *found, int n, int width, int height, const sb_options &o, sb_box *out, int cap) {
#ifdef SB_BROWSER
        auto &m = *active;
#endif
        int count = 0;
        std::array<sb_box, 160> sorted;
        Scores presence{};
        if constexpr (NCLS == 20)
            for (int i = 0; i < n; i++) {
                auto &v = presence[found[i].label];
                v = std::max(v, found[i].score);
            }
        for (int i = 0; i < n; i++) {
            auto b = found[i];
            float s = b.score;
            float w = (b.x1 - b.x0) / width, h = (b.y1 - b.y0) / height, r = std::sqrt(w * h),
                  a = w / (w + h);
            float x = std::abs((b.x0 + b.x1) * .5f / width - .5f), y = (b.y0 + b.y1) * .5f / height;
            float same = 0, other = 0, rival = 0, total = 0;
            for (int j = 0; j < n; j++) {
                if (j == i)
                    continue;
                const auto &q = found[j];
                if (q.label == b.label)
                    same = std::max(same, q.score);
                else {
                    other = std::max(other, q.score);
                    rival = std::max(rival, box_iou(b, q) * q.score);
                }
                total += q.score;
            }
            float f[] = {1,
                         w,
                         h,
                         r,
                         a,
                         x,
                         y,
                         std::abs(y - .5f),
                         w * h,
                         std::abs(a - .5f),
                         same,
                         other,
                         rival,
                         total,
                         rival / (s + .04f),
                         total / (1 + total),
                         same / (s + .04f),
                         float(s > same)};
            float local[] = {1, r, a, y, x, rival, total, same, s};
            float delta = 0;
            for (int j = 0; j < 18; j++)
                delta += m.shared[j] * f[j];
            auto z = m.adjustment.data();
            for (float v : local) {
                delta += z[b.label] * v;
                z += NCLS;
            }
            if constexpr (NCLS == 20)
                for (int j = 0; j < NCLS; j++)
                    if (j != b.label)
                        delta += z[b.label * NCLS + j] * presence[j];
            b.score = s / (s + (1 - s) * std::exp(clampf(-delta, -16.f, 16.f)));
            if (b.score >= o.threshold)
                sorted[count++] = b;
        }
        count = suppress_parts(sorted.data(), count, o.threshold, found);
        order(found, found + count, by_score);
        count = std::min(count, cap);
        std::copy_n(found, count, out);
        return count;
    }
    int dispatch(const byte *image, int w, int h, int stride, int fmt, const sb_options &o, sb_box *out,
                 int cap) {
#ifdef SB_BROWSER
        auto &m = *active;
#endif
        views_used = 0;
        if (o.passes == 1)
            return run(image, w, h, stride, fmt, o, out, cap);
        View views[SB_MAX_PASSES]{};
        for (int i = 0; i < o.passes; i++) {
            sb_options sub = o;
            sub.threshold = .001f;
            sub.nms = .37f;
            // Quality uses the same dictionary and templates at every scale.
            // The third column encodes reflection (bit 0) and grid density.
            bool reflect = i == 1;
            if (o.passes > 3) {
                static constexpr uint16_t plan[SB_MAX_PASSES][3] = {
                    {352, 210, 0}, {293, 183, 1}, {488, 354, 0}, {248, 165, 0}, {392, 260, 1},
                    {576, 400, 1}, {324, 200, 2}, {224, 160, 1}, {496, 360, 1}, {312, 200, 0},
                    {408, 272, 0}, {536, 370, 0}, {640, 440, 0}, {298, 190, 3}, {704, 510, 1},
                    {748, 560, 0}, {304, 385, 4}, {272, 280, 0}};
                sub.size = std::clamp(o.size * plan[i][0] / 352, 64, 768);
                sub.candidates = std::clamp(o.candidates * plan[i][1] / 210, 1, 1024);
                reflect = (plan[i][2] & 1) != 0;
                sub.density = std::max(o.density, plan[i][2] >> 1);
            } else if (i == 1) {
                sub.size = std::max(64, o.size * 5 / 6);
                sub.candidates = std::max(1, o.candidates * 7 / 8);
            } else if (i == 2) {
                sub.size = std::min(768, o.size * 25 / 18);
                sub.candidates = std::min(1024, o.candidates * 27 / 16);
            }
            auto &v = views[i];
            v.span = sub.size;
            v.n = run(image, w, h, stride, fmt, sub, v.boxes.data(), int(v.boxes.size()), reflect);
        }
#ifdef SB_CALIBRATION_VIEWS
        // Fit a correction from the same weighted votes as the shipping detector.
        // The training target is the fused box before score correction.
        if (o.passes > 3)
            return fuse(views, o.passes, out, cap, .003f, o.nms, std::max(w, h), hits);
#endif
        if (o.passes > 3 && !m.adjustment.empty()) {
            sb_box detected[160];
            const int n = fuse(views, o.passes, detected, 160, .003f, o.nms, std::max(w, h), hits);
            return adjust(detected, n, w, h, o, out, cap);
        }
        return fuse(views, o.passes, out, cap, o.threshold, o.nms, 0, hits);
    }
};
} // namespace sb
struct sb_detector : sb::Engine {};

extern "C" {
int sb_resolution(int width, int height, int size, int *w, int *h) {
    if (!w || !h || width < 1 || width > 65536 || height < 1 || height > 65536 || size < 64 ||
        size > 768)
        return -1;
    sb::Grid grid;
    grid.dimensions(width, height, size);
    *w = grid.W;
    *h = grid.H;
    return 0;
}
int sb_last_resolution(const sb_detector *h, int pass, int *w, int *height) {
    if (!h || !w || !height || pass < 0 || pass >= h->views_used)
        return -1;
    *w = h->raster[pass][0];
    *height = h->raster[pass][1];
    return 0;
}
#ifdef SB_BROWSER
sb_detector *sb_reload(sb_detector *current, const void *model, size_t n) {
    std::unique_ptr<sb::Model> next(new sb::Model);
    if (!next->load(model, n))
        return nullptr;
    if (!current)
        current = new sb_detector;
    current->active = std::move(next);
    current->views_used = 0;
    return current;
}
#else
sb_detector *sb_create(const void *model, size_t n) {
#if defined(__cpp_exceptions)
    try {
#endif
        std::unique_ptr<sb_detector> h(new sb_detector);
        if (!h->m.load(model, n))
            return nullptr;
        return h.release();
#if defined(__cpp_exceptions)
    } catch (...) {
        return nullptr;
    }
#endif
}
void sb_destroy(sb_detector *h) {
    delete h;
}
#endif
const char *sb_backend(const sb_detector *h) {
    if (!h)
        return nullptr;
#if SB_VNNI
    if (h->m.dict.fast.enabled)
        return "avx512-vnni";
    if (sb::PackedProjection::fma_available())
        return "avx2-fma";
#endif
    return "portable";
}
const char *sb_label(int i) {
#ifdef SB_COCO80
    static const char *const names[] = {"person",        "bicycle",      "car",
                                        "motorcycle",    "airplane",     "bus",
                                        "train",         "truck",        "boat",
                                        "traffic_light", "fire_hydrant", "stop_sign",
                                        "parking_meter", "bench",        "bird",
                                        "cat",           "dog",          "horse",
                                        "sheep",         "cow",          "elephant",
                                        "bear",          "zebra",        "giraffe",
                                        "backpack",      "umbrella",     "handbag",
                                        "tie",           "suitcase",     "frisbee",
                                        "skis",          "snowboard",    "sports_ball",
                                        "kite",          "baseball_bat", "baseball_glove",
                                        "skateboard",    "surfboard",    "tennis_racket",
                                        "bottle",        "wine_glass",   "cup",
                                        "fork",          "knife",        "spoon",
                                        "bowl",          "banana",       "apple",
                                        "sandwich",      "orange",       "broccoli",
                                        "carrot",        "hot_dog",      "pizza",
                                        "donut",         "cake",         "chair",
                                        "couch",         "potted_plant", "bed",
                                        "dining_table",  "toilet",       "tv",
                                        "laptop",        "mouse",        "remote",
                                        "keyboard",      "cell_phone",   "microwave",
                                        "oven",          "toaster",      "sink",
                                        "refrigerator",  "book",         "clock",
                                        "vase",          "scissors",     "teddy_bear",
                                        "hair_drier",    "toothbrush"};
#else
    static const char *const names[] = {"aeroplane",   "bicycle", "bird",  "boat",      "bottle",
                                        "bus",         "car",     "cat",   "chair",     "cow",
                                        "diningtable", "dog",     "horse", "motorbike", "person",
                                        "pottedplant", "sheep",   "sofa",  "train",     "tvmonitor"};
#endif
    static_assert(sizeof(names) / sizeof(names[0]) == sb::NCLS, "check label list");
    return i >= 0 && i < sb::NCLS ? names[i] : nullptr;
}
sb_options sb_defaults(int preset) {
    switch (preset) {
    case SB_FAST:
        return {192, 72, 0, .28f, .37f, 1};
    case SB_QUALITY:
        return {352, 210, 0, .28f, .45f, SB_MAX_PASSES};
    case SB_DETAIL:
        return {288, 160, 0, .28f, .38f, 3};
    default:
        return {288, 160, 0, .28f, .37f, 1};
    }
}
sb_options sb_settings(const sb_detector *h, int preset) {
    auto o = sb_defaults(preset);
    if (!h)
        return o;
    if constexpr (sb::NCLS == 20) {
#ifdef SB_BROWSER
        int words = h->active->dict.count;
#else
        int words = h->m.dict.count;
#endif
        if (words <= 8) {
            if (preset == SB_FAST) {
                o.size = 160;
                o.candidates = 48;
            } else if (preset == SB_BALANCED) {
                o.size = 208;
                o.candidates = 84;
            } else if (preset == SB_DETAIL) {
                o.size = 240;
                o.candidates = 112;
            }
        } else if (words <= 16) {
            if (preset == SB_FAST) {
                o.candidates = 64;
            } else if (preset == SB_BALANCED) {
                o.size = 240;
                o.candidates = 112;
            }
        } else if (preset == SB_FAST) {
            o.size = 224;
            o.candidates = 80;
        } else if (preset == SB_DETAIL) {
            o.size = 352;
            o.candidates = 210;
        }
    }
    return o;
}
int sb_detect(sb_detector *h, const unsigned char *src, int width, int height, int stride, int fmt,
              const sb_options *opt, sb_box *out, int cap) {
    if (!h || !src || !out || cap < 1 || width < 1 || width > 65536 || height < 1 || height > 65536 ||
        fmt < 0 || fmt > 3 || stride < width * (3 + fmt / 2) ||
        size_t(stride) > SIZE_MAX / size_t(height))
        return -1;
    auto o = opt ? *opt : sb_settings(h, SB_BALANCED);
    auto finite = [](float x) {
        uint32_t n = 0;
        std::memcpy(&n, &x, sizeof(x));
        return (n & 0x7f800000u) != 0x7f800000u;
    };
    if (!finite(o.nms) || !finite(o.threshold) || o.size < 64 || o.size > 768 || o.candidates < 1 ||
        o.candidates > 1024 || o.density < 0 || o.density > 2 || o.passes < 1 ||
        o.passes > SB_MAX_PASSES || !(o.nms > 0.f && o.nms <= 1.f) ||
        !(o.threshold >= 0.f && o.threshold <= 1.f))
        return -1;
#if defined(__cpp_exceptions)
    try {
#endif
#ifdef SB_COCO80
        return h->dispatch(src, width, height, stride, fmt, o, out, cap);
#else
        int n = h->dispatch(src, width, height, stride, fmt, o, out, cap);
#ifdef SB_BROWSER
        auto &m = *h->active;
#else
        auto &m = h->m;
#endif
        if (!m.localization.empty()) {
            sb::Border border{src, width, height, stride, 3 + (fmt >> 1)};
            for (int i = 0; i < n; i++)
                border.refine(out[i], m.localization.data());
        }
        return n;
#endif
#if defined(__cpp_exceptions)
    } catch (...) {
        return -2;
    }
#endif
}
#ifdef SB_PROFILE
SB_API void sb_timing(sb_detector *h, double *out) {
    std::copy_n(h->times, 7, out);
}
#endif
}
