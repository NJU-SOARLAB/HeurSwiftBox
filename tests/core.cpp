#include "swiftbox.h"
#include "../src/fusion.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <random>
#include <vector>
#include <memory>
#include <array>
#include <algorithm>

#define CHECK(expr)                                                                                    \
    do {                                                                                               \
        if (!(expr)) {                                                                                 \
            std::fprintf(stderr, "Failed at line %d: %s\n", __LINE__, #expr);                          \
            return 1;                                                                                  \
        }                                                                                              \
    } while (0)
int main(int argc, char **argv) {
    CHECK(argc == 2);
    // A whole bicycle, a small box on its wheel, a partially overlapping
    // bicycle, and a rider. Only the lower-ranked wheel should lose score.
    {
        const sb_box raw[] = {{0, 0, 200, 100, .94f, 1},
                              {10, 15, 50, 80, .50f, 1},
                              {150, 0, 290, 100, .46f, 1},
                              {30, 0, 90, 95, .70f, 14}};
        sb_box out[4];
        CHECK(sb::suppress_parts(raw, 4, 0.f, out) == 4);
        CHECK(out[0].score == raw[0].score && std::abs(out[1].score - .275f) < 1.e-6f);
        CHECK(out[2].score == raw[2].score && out[3].score == raw[3].score);
        CHECK(sb::suppress_parts(raw, 4, .38f, out) == 3);
        CHECK(out[1].x0 == raw[2].x0 && out[2].label == 14);
        CHECK(sb::suppress_parts(raw, 0, .38f, out) == 0);
    }
    {
        sb::View views[4]{};
        sb_box out[4]{};
        sb::Buffer<sb_box> pool;
        auto combine = [&]() { return sb::fuse(views, 4, out, 4, 0.f, .95f, 1000, pool); };
        for (int j = 0; j < 4; ++j) {
            views[j].span = 100 * (j + 1);
            views[j].boxes[0] = {20, 10, 30, 20, .8f, 1};
        }
        CHECK(combine() == 0);
        views[0].n = 1;
        CHECK(combine() == 1);
        float coarse = out[0].score;
        views[0].n = 0;
        views[3].n = 1;
        CHECK(combine() == 1 && out[0].score > coarse);
        // Relative scale weights are 1:2:3:4. One vote of .8 on the
        // finest grid contributes 4*1.8*.8 to a mass of 10+4*1.8/2.
        float raw = (4 * 1.8f * .8f) / (10 + 4 * .9f);
        CHECK(std::abs(out[0].score - raw / (raw + (1 - raw) * .60f)) < 1.e-6f);
        // A location offset of 30% gives IoU 7/13. Small boxes may agree
        // despite this offset. Large boxes at the same IoU stay separate.
        views[0].n = 1;
        views[0].boxes[0] = {23, 10, 33, 20, .8f, 1};
        CHECK(combine() == 1 && std::abs(out[0].x0 - 20.6f) < 1.e-4f);
        views[0].boxes[0] = {120, 0, 520, 400, .8f, 1};
        views[3].boxes[0] = {0, 0, 400, 400, .8f, 1};
        CHECK(combine() == 2);
        // Multiple candidates from one view must not duplicate its vote.
        for (auto &v : views) {
            v.n = 1;
            v.boxes[0] = {0, 0, 400, 400, .8f, 1};
        }
        CHECK(combine() == 1);
        float once = out[0].score;
        views[0].n = 2;
        views[0].boxes[1] = views[0].boxes[0];
        CHECK(combine() == 1 && out[0].score == once);
    }
    std::ifstream f(argv[1], std::ios::binary);
    std::vector<unsigned char> model((std::istreambuf_iterator<char>(f)), {});
    CHECK(model.size() > 100);
    CHECK(!sb_create(nullptr, 120));
    CHECK(!sb_create(model.data(), 12));
    CHECK(!sb_create(model.data(), model.size() - 1));
    model.back() ^= 1;
    CHECK(!sb_create(model.data(), model.size()));
    model.back() ^= 1;
    using Handle = std::unique_ptr<sb_detector, decltype(&sb_destroy)>;
    Handle d(sb_create(model.data(), model.size()), sb_destroy);
    CHECK(d);
    CHECK(!sb_backend(nullptr) && sb_backend(d.get()) && std::strlen(sb_backend(d.get())) > 1);
    std::fill(model.begin(), model.end(), 0);
    CHECK(sb_label(0) && sb_label(19) && !sb_label(-1) && !sb_label(10000));
    auto opts = sb_defaults(SB_FAST);
    sb_box b[256]{};
    std::vector<unsigned char> v(128 * 128 * 3, 127);
    auto test = [&]() { return sb_detect(d.get(), v.data(), 128, 128, 384, SB_RGB, &opts, b, 256); };
    CHECK(!sb_detect(d.get(), v.data(), 128, 128, 384, SB_RGB, nullptr, b, 256));
    CHECK(test() == 0);
    CHECK(sb_detect(nullptr, v.data(), 128, 128, 384, SB_RGB, nullptr, b, 256) < 0);
    CHECK(sb_detect(d.get(), nullptr, 128, 128, 384, SB_RGB, nullptr, b, 256) < 0);
    CHECK(sb_detect(d.get(), v.data(), 128, 128, 383, SB_RGB, nullptr, b, 256) < 0);
    CHECK(sb_detect(d.get(), v.data(), 128, 128, 384, SB_RGB, nullptr, b, 0) < 0);
    CHECK(sb_detect(d.get(), v.data(), 128, 128, 384, SB_RGB, nullptr, nullptr, 10) < 0);
    CHECK(sb_detect(d.get(), v.data(), -1, 128, 384, SB_RGB, nullptr, b, 256) < 0);
    CHECK(sb_detect(d.get(), v.data(), 1, 1, 384, 7, nullptr, b, 256) < 0);
    opts.size = -20;
    CHECK(test() < 0);
    opts.size = 128;
    opts.threshold = -.5f;
    CHECK(test() < 0);
    opts.threshold = std::numeric_limits<float>::quiet_NaN();
    CHECK(test() < 0);
    opts.threshold = 0;
    opts.nms = 0;
    CHECK(test() < 0);
    opts.nms = std::numeric_limits<float>::infinity();
    CHECK(test() < 0);
    opts = sb_defaults(SB_FAST);
    opts.threshold = 0;
    std::mt19937 rng(912);
    for (auto [w, h] : {std::pair<int, int>{1, 1},
                        {3, 7},
                        {3, 640},
                        {705, 1},
                        {32, 41},
                        {209, 231},
                        {640, 359},
                        {641, 421},
                        {177, 999}}) {
        int row = w * 3 + 9;
        std::vector<unsigned char> src(size_t(h) * row);
        for (auto &x : src)
            x = rng() & 255;
        int n = sb_detect(d.get(), src.data(), w, h, row, SB_BGR, &opts, b, 256);
        CHECK(n >= 0 && n <= 256);
        for (int i = 0; i < n; i++) {
            auto &x = b[i];
            CHECK(x.x0 >= 0 && x.x1 <= w + .0001f && x.x0 < x.x1);
            CHECK(x.y0 >= 0 && x.y1 <= h + .0001f && x.y0 < x.y1);
            CHECK(x.score >= 0 && x.score <= 1 && sb_label(x.label));
            CHECK(!i || b[i - 1].score >= x.score);
        }
        for (int fmt : {SB_RGB, SB_BGRA, SB_RGBA, SB_BGR}) {
            int channels = fmt > 1 ? 4 : 3;
            std::vector<unsigned char> copy(w * h * channels, 128);
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                    for (int k = 0; k < 3; k++)
                        copy[(y * w + x) * channels + k] =
                            src[y * row + x * 3 + ((fmt & 1) ? 2 - k : k)];
            sb_box other[256]{};
            int m = sb_detect(d.get(), copy.data(), w, h, w * channels, fmt, &opts, other, 256);
            CHECK(n == m);
            for (int i = 0; i < n; i++)
                CHECK(std::memcmp(b + i, other + i, sizeof(sb_box)) == 0);
        }
        if (n > 0) {
            sb_box single[2]{};
            single[1].label = 883;
            CHECK(sb_detect(d.get(), src.data(), w, h, row, SB_BGR, &opts, single, 1) == 1);
            CHECK(single[1].label == 883);
            CHECK(single[0].label == b[0].label);
        }
    }
    opts = sb_settings(d.get(), SB_QUALITY);
    CHECK(opts.passes == SB_MAX_PASSES);
    CHECK(test() >= 0);
    opts.passes++;
    CHECK(test() < 0);
    opts.passes = 0;
    CHECK(test() < 0);
    for (int i = 0; i < 16; i++) {
        opts.passes = i < 12 ? i % 3 + 1 : i - 5;
        opts.size = 64 + int(rng() % 330);
        opts.density = int(rng() % 3);
        opts.candidates = 1 + int(rng() % 130);
        CHECK(test() >= 0);
        int pw = 0, ph = 0;
        for (int view = 0; view < opts.passes; view++) {
            CHECK(sb_last_resolution(d.get(), view, &pw, &ph) == 0);
            CHECK(std::min(pw, ph) >= 320);
        }
        CHECK(sb_last_resolution(d.get(), opts.passes, &pw, &ph) < 0);
    }
    for (int size : {64, 160, 192, 240, 288, 400, 768}) {
        for (auto [w, h] :
             {std::pair<int, int>{1, 1}, {640, 480}, {1920, 1080}, {401, 2500}, {1, 65536}}) {
            int a = 0, bh = 0;
            CHECK(sb_resolution(w, h, size, &a, &bh) == 0);
            CHECK(std::min(a, bh) >= 320);
        }
    }
    sb_destroy(nullptr);
    std::puts("Core checks passed");
}
