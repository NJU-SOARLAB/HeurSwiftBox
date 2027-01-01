#define SB_TRAINING 1
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include "words.hpp"
#include "context.hpp"
#include "filter.hpp"
#include "border.hpp"
#include <random>
#include <chrono>

namespace py = pybind11;
using namespace sb;
template <class T> using Arr = py::array_t<T, py::array::c_style | py::array::forcecast>;
using A = Arr<float>;
struct Scene {
    Grid g;
    Appearance ap;
    Anchors anchor;
    std::vector<Candidate> all, selected;
    Scene(Arr<byte> pixels, int size, int density) {
        if (pixels.ndim() != 3 || pixels.shape(2) != 3 || pixels.shape(0) < 1 || pixels.shape(1) < 1 ||
            size < 32 || size > 768)
            throw py::value_error("expected a BGR image and a valid size");
        py::gil_scoped_release r;
        g.create(pixels.data(), pixels.shape(1), pixels.shape(0), pixels.strides(0), 3, false, size);
        anchor.build(g.w, g.h, density);
    }
    A boxes() {
        A out({int(anchor.boxes.size()), 4});
        auto *p = out.mutable_data();
        for (auto b : anchor.boxes) {
            *p++ = b.x0 * g.sx;
            *p++ = b.y0 * g.sy;
            *p++ = b.x1 * g.sx;
            *p++ = b.y1 * g.sy;
        }
        return out;
    }
    A sample(A gt, int count, int pos_per_gt, unsigned seed) {
        if (gt.ndim() != 2 || gt.shape(1) < 6)
            throw py::value_error("expected annotations");
        std::mt19937 rng(seed);
        A out({count + pos_per_gt * int(gt.shape(0)), OBJ_DIM + 2});
        int n = 0;
        {
            py::gil_scoped_release release;
            std::vector<Rect> targets;
            std::vector<std::vector<std::pair<float, int>>> good(gt.shape(0));
            for (int i = 0; i < gt.shape(0); i++) {
                targets.push_back(g.from_pixels(gt.data(i, 0)));
                if (gt.at(i, 5))
                    continue;
                Rect box = targets.back();
                for (int j = 0; j < int(anchor.boxes.size()); j++) {
                    Rect w = anchor.boxes[j];
                    if (w.x0 >= box.x1 || w.x1 <= box.x0 || w.y0 >= box.y1 || w.y1 <= box.y0)
                        continue;
                    float o = overlap(w, box);
                    if (o > 0.52f)
                        good[i].emplace_back(o, j);
                }
            }
            auto add = [&](Rect b, float w) {
                float o = 0;
                for (auto t : targets)
                    o = std::max(o, overlap(b, t));
                float *p = out.mutable_data(n++, 0);
                object_features(g, b, p);
                p[OBJ_DIM] = o;
                p[OBJ_DIM + 1] = w;
            };
            for (int j = 0; j < count; ++j) {
                add(anchor.boxes[rng() % anchor.boxes.size()], 0);
            }
            for (auto &options : good) {
                if (options.empty())
                    continue;
                std::shuffle(options.begin(), options.end(), rng);
                std::iter_swap(options.begin(), std::max_element(options.begin(), options.end()));
                int num = std::min<int>(pos_per_gt, options.size());
                for (int j = 0; j < num; ++j)
                    add(anchor.boxes[options[j].second], 1.f / num);
            }
        }
        out.resize({n, OBJ_DIM + 2});
        return out;
    }
    A draw(A gt, A gate, int pool, int per, unsigned seed) {
        if (gt.ndim() != 2 || gt.shape(1) != 6 || gate.size() != OBJ_DIM || pool <= 0 || per < 1)
            throw py::value_error("invalid draw arguments");
        A out({per, ROI_DIM});
        int n = 0;
        {
            py::gil_scoped_release release;
            Gate x;
            std::copy_n(gate.data(), OBJ_DIM, x.weights);
            std::mt19937 rng(seed);
            x.shortlist(g, anchor, pool, all);
            Surround color;
            color.create(g);
            std::vector<float> qual(all.size(), 0.f);
            std::vector<int> pos, neg;
            for (int i = 0; i < int(all.size()); i++) {
                auto b = all[i];
                Window reg{b.x0 * g.sx, b.y0 * g.sy, b.x1 * g.sx, b.y1 * g.sy, b.score};
                for (int j = 0; j < gt.shape(0); j++) {
                    auto t = gt.data(j, 0);
                    Window obj{t[0], t[1], t[2], t[3], 0};
                    float in = intersection(reg, obj);
                    float ov = in / (reg.area() + obj.area() - in);
                    qual[i] = std::max(qual[i], ov);
                }
                (qual[i] > .55f ? pos : neg).push_back(i);
            }
            std::shuffle(neg.begin(), neg.end(), rng);
            std::shuffle(pos.begin(), pos.end(), rng);
            // Always keep the best fit per scene. Do not let one large object
            // occupy the whole training batch.
            if (!pos.empty())
                std::iter_swap(pos.begin(), std::max_element(pos.begin(), pos.end(), [&](int a, int b) {
                                   return qual[a] < qual[b];
                               }));
            int p = std::min<int>(pos.size(), per / 3);
            n = std::min<int>(p + neg.size(), per);
            for (int i = 0; i < n; i++) {
                int j = i < p ? pos[i] : neg[i - p];
                float *f = out.mutable_data(i, 0);
                color.describe(g, all[j], f);
                f[EDGE_DIM] = qual[j];
                f[EDGE_DIM + 1] = all[j].score;
            }
        }
        out.resize({n, ROI_DIM});
        return out;
    }
    A refined(const Refine &ref, int pool, int count, float threshold) {
        if (pool < 1 || count < 1)
            throw py::value_error("invalid proposals");
        {
            py::gil_scoped_release release;
            Surround surround;
            ref.score(g, anchor, pool, surround, all);
            ref.choose(all, selected, count, threshold);
        }
        A out({int(selected.size()), 5});
        auto p = out.mutable_data();
        for (auto b : selected) {
            *p++ = b.x0 * g.sx;
            *p++ = b.y0 * g.sy;
            *p++ = b.x1 * g.sx;
            *p++ = b.y1 * g.sy;
            *p++ = b.score;
        }
        return out;
    }
    A patches(int n, unsigned seed) {
        if (n < 1)
            throw py::value_error("invalid count");
        A result({n, PATCH_DIM});
        py::gil_scoped_release lock;
        if (ap.levels[0].w == 0)
            ap.create(g);
        std::mt19937 rng(seed);
        for (int i = 0; i < n; i++) {
            auto &l = ap.levels[rng() % 3];
            int x = rng() % std::max(1, l.w - 1), y = rng() % std::max(1, l.h - 1);
            patch(l, x, y, result.mutable_data(i, 0));
        }
        return result;
    }
    A encode(A boxes, const Dictionary &dictionary) {
        if (boxes.ndim() != 2 || boxes.shape(1) < 4 || dictionary.count == 0)
            throw py::value_error("invalid input");
        A arr({int(boxes.shape(0)), ROOT_DIM + dictionary.dim()});
        py::gil_scoped_release r;
        if (ap.levels[0].w == 0)
            ap.create(g);
        Words words;
        words.create(ap, dictionary);
        for (int i = 0; i < boxes.shape(0); i++) {
            auto b = g.from_pixels(boxes.data(i, 0));
            if (b.w() < 3 || b.h() < 3) {
                b.x0 = std::min(g.w - 3, b.x0);
                b.y0 = std::min(g.h - 3, b.y0);
                b.x1 = std::max(b.x1, b.x0 + 3);
                b.y1 = std::max(b.y1, b.y0 + 3);
            }
            ap.root(g, b, arr.mutable_data(i, 0));
            words.pool(b, dictionary, arr.mutable_data(i, ROOT_DIM));
        }
        return arr;
    }
    A root(A boxes) {
        if (boxes.ndim() != 2 || boxes.shape(1) < 4)
            throw py::value_error("rectangles expected");
        A arr({int(boxes.shape(0)), ROOT_DIM});
        py::gil_scoped_release r;
        if (ap.levels[0].w == 0)
            ap.create(g);
        for (int i = 0; i < boxes.shape(0); i++) {
            auto b = g.from_pixels(boxes.data(i, 0));
            if (b.w() < 3 || b.h() < 3) {
                b.x0 = std::min(g.w - 3, b.x0);
                b.y0 = std::min(g.h - 3, b.y0);
                b.x1 = std::max(b.x1, b.x0 + 3);
                b.y1 = std::max(b.y1, b.y0 + 3);
            }
            ap.root(g, b, arr.mutable_data(i, 0));
        }
        return arr;
    }
    A proposals(A model, int count, float thresh) {
        if (model.size() != OBJ_DIM || count < 1)
            throw py::value_error("bad proposal arguments");
        Proposal m;
        std::copy_n(model.data(), OBJ_DIM, m.weights);
        {
            py::gil_scoped_release release;
            propose(g, anchor, m, count, thresh, all, selected);
        }
        A out({int(selected.size()), 5});
        float *p = out.mutable_data();
        for (auto b : selected) {
            *p++ = b.x0 * g.sx;
            *p++ = b.y0 * g.sy;
            *p++ = b.x1 * g.sx;
            *p++ = b.y1 * g.sy;
            *p++ = b.score;
        }
        return out;
    }
};
// Research helper. Exported detector has its own bounded postprocessing.
static A reduce(A rect, A scores, Arr<int> starts, float nms, int maxclass, int limit) {
    if (rect.ndim() != 2 || rect.shape(1) < 4 || scores.ndim() != 2 ||
        scores.shape(0) != rect.shape(0) || starts.size() < 2 || starts.at(0) != 0 ||
        starts.at(starts.size() - 1) != rect.shape(0))
        throw py::value_error("wrong detection shapes");
    int K = scores.shape(1), N = starts.size() - 1;
    std::vector<std::array<float, 7>> res;
    {
        py::gil_scoped_release release;
        std::vector<int> ids, kept;
        std::vector<std::pair<float, std::pair<int, int>>> pool;
        for (int i = 0; i < N; ++i) {
            int a = starts.data()[i], b = starts.data()[i + 1];
            if (a < 0 || a > b || b > scores.shape(0))
                throw std::runtime_error("bad interval");
            pool.clear();
            ids.resize(b - a);
            for (int k = 0; k < K; k++) {
                std::iota(ids.begin(), ids.end(), a);
                auto cmp = [&](int x, int y) { return *scores.data(x, k) > *scores.data(y, k); };
                int n = std::min<int>(ids.size(), std::max(12, maxclass * 4));
                if (n < int(ids.size()))
                    std::nth_element(ids.begin(), ids.begin() + n, ids.end(), cmp);
                std::sort(ids.begin(), ids.begin() + n, cmp);
                kept.clear();
                for (int t = 0; t < n; t++) {
                    int j = ids[t];
                    auto p = rect.data(j, 0);
                    bool accept = true;
                    for (int z : kept) {
                        auto q = rect.data(z, 0);
                        float inter = std::max(0.f, std::min(p[2], q[2]) - std::max(p[0], q[0])) *
                                      std::max(0.f, std::min(p[3], q[3]) - std::max(p[1], q[1]));
                        if (inter * (1 + nms) >
                            nms * ((p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]))) {
                            accept = false;
                            break;
                        }
                    }
                    if (accept) {
                        pool.push_back({*scores.data(j, k), {j, k}});
                        kept.push_back(j);
                        if (int(kept.size()) >= maxclass)
                            break;
                    }
                }
            }
            std::sort(pool.begin(), pool.end(), std::greater<>());
            int ct = 0;
            for (auto &v : pool) {
                auto r = rect.data(v.second.first, 0);
                res.push_back({r[0], r[1], r[2], r[3], float(v.second.second), v.first, float(i)});
                if (++ct >= limit)
                    break;
            }
        }
    }
    A out({int(res.size()), 7});
    if (!res.empty())
        std::memcpy(out.mutable_data(), res.data(), res.size() * 7 * sizeof(float));
    return out;
}

static A design(A rect, A scores, A stats, A edges, A sizes, Arr<int> starts, int K) {
    if (scores.ndim() != 2 || scores.shape(1) != NCLS || stats.size() != NCLS * NSTAT ||
        rect.ndim() != 2 || rect.shape(1) < 5 || rect.shape(0) != scores.shape(0) ||
        sizes.size() != 2 * (starts.size() - 1) || edges.ndim() != 2 || edges.shape(1) < OBJ_DIM ||
        edges.shape(0) != rect.shape(0) || K < 1 || K > 128)
        throw py::value_error("invalid context arrays");
    Context ctx;
    int rows = 0;
    for (int i = 0; i < starts.size() - 1; i++) {
        if (starts.at(i) < 0 || starts.at(i + 1) > rect.shape(0) || starts.at(i) > starts.at(i + 1))
            throw py::value_error("bad indices");
        rows += std::min(K, starts.at(i + 1) - starts.at(i)) * NCLS;
    }
    A out({rows, CONTEXT_DIM + 2});
    float *line = out.mutable_data();
    ClassStats st[NCLS];
    std::memcpy(st, stats.data(), sizeof(st));
    std::vector<Window> boxes;
    std::vector<Scores> raw;
    py::gil_scoped_release release;
    for (int i = 0; i < starts.size() - 1; i++) {
        int a = starts.data()[i], n = starts.data()[i + 1] - a;
        if (n == 0)
            continue;
        boxes.resize(n);
        raw.resize(n);
        for (int j = 0; j < n; j++)
            std::memcpy(&boxes[j], rect.data(j + a, 0), sizeof(Window));
        std::memcpy(raw.data(), scores.data(a, 0), n * sizeof(Scores));
        ctx.build(boxes.data(), n, raw.data(), st, K, sizes.data()[2 * i], sizes.data()[2 * i + 1],
                  edges.data(a, 0), edges.shape(1));
        for (auto &v : ctx.result) {
            line[0] = v.region + a;
            line[1] = v.label;
            std::copy_n(v.f, CONTEXT_DIM, line + 2);
            line += CONTEXT_DIM + 2;
        }
    }
    return out;
}

PYBIND11_MODULE(_sb, m) {
#ifndef SB_COCO80
    m.def("profiles", [](Arr<byte> pixels, A boxes) {
        if (pixels.ndim() != 3 || pixels.shape(2) != 3 || pixels.shape(0) < 1 || pixels.shape(1) < 1 ||
            pixels.shape(0) > 65536 || pixels.shape(1) > 65536 || boxes.ndim() != 2 ||
            boxes.shape(1) != 6)
            throw py::value_error("expected BGR and rows of x0,y0,x1,y1,class,score");
        int n = int(boxes.shape(0)), w = int(pixels.shape(1)), h = int(pixels.shape(0));
        A out({n, 4, EDGE_PROFILE});
        auto *p = out.mutable_data();
        const float *b = boxes.data();
        Border border{pixels.data(), w, h, w * 3, 3};
        py::gil_scoped_release release;
        for (int i = 0; i < n; i++, b += 6) {
            if (!(b[0] >= 0 && b[1] >= 0 && b[0] < b[2] && b[1] < b[3] && b[2] <= w && b[3] <= h &&
                  b[5] >= 0 && b[5] <= 1))
                throw py::value_error("invalid detection");
            for (int k = 0; k < 4; k++, p += EDGE_PROFILE)
                border.profile(b, b[5], k, p);
        }
        return out;
    });
#endif
    m.def("design", &design);
    m.def("reduce", &reduce);
    m.attr("ROOT_DIM") = ROOT_DIM;
    m.attr("OBJ_DIM") = OBJ_DIM;
    m.attr("COMP") = COMP;
    py::class_<Dictionary>(m, "Dictionary").def(py::init([](A p, A c, A s) {
        if (p.size() != (PATCH_DIM + 1) * COMP || c.ndim() != 2 || c.shape(1) != COMP ||
            s.size() != c.size() || c.shape(0) < 1 || c.shape(0) > 512)
            throw py::value_error("bad codebook");
        Dictionary book;
        book.set(p.data(), c.data(), s.data(), int(c.shape(0)));
        return book;
    }));
    py::class_<Refine>(m, "Refine")
        .def(py::init([](A gate, Arr<int> tests, A cut, A leaf, float bias, float offset, float mix) {
            if (gate.size() != OBJ_DIM || tests.ndim() != 2 || tests.shape(1) < 1 ||
                tests.shape(1) > 6 || tests.size() != cut.size() ||
                leaf.size() != (tests.shape(0) << tests.shape(1)))
                throw py::value_error("invalid proposal parameters");
            Refine obj;
            std::copy_n(gate.data(), OBJ_DIM, obj.gate.weights);
            auto &head = obj.head;
            head.trees = tests.shape(0);
            head.depth = tests.shape(1);
            head.bias = bias;
            head.feat.assign(tests.data(), tests.data() + tests.size());
            for (auto k : head.feat)
                if (k >= EDGE_DIM)
                    throw py::value_error("unknown test");
            head.splits.assign(cut.data(), cut.data() + cut.size());
            head.leaf.assign(leaf.data(), leaf.data() + leaf.size());
            obj.bias = offset;
            obj.mix = mix;
            return obj;
        }));
    py::class_<Scene>(m, "Scene")
        .def(py::init<Arr<byte>, int, int>())
        .def("boxes", &Scene::boxes)
        .def("sample", &Scene::sample)
        .def("refine", &Scene::refined)
        .def("draw", &Scene::draw)
        .def("patches", &Scene::patches)
        .def("encode", &Scene::encode)
        .def("root", &Scene::root)
        .def("propose", &Scene::proposals);
}
