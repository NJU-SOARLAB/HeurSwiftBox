// Standalone, single-threaded instrumentation. Tracks bytes requested through
// C++ new/delete by the core, not RSS or internal allocation overhead.
#include "swiftbox.h"
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <new>
#include <vector>

namespace {
struct alignas(std::max_align_t) Header {
    size_t size;
};
size_t live, peak, calls;
void *allocate(size_t n) {
    if (n > size_t(-1) - sizeof(Header))
        throw std::bad_alloc();
    auto p = static_cast<Header *>(std::malloc(n + sizeof(Header)));
    if (!p)
        throw std::bad_alloc();
    p->size = n;
    live += n;
    ++calls;
    peak = std::max(peak, live);
    return p + 1;
}
void release(void *v) noexcept {
    if (v) {
        auto p = static_cast<Header *>(v) - 1;
        live -= p->size;
        std::free(p);
    }
}
} // namespace

void *operator new(size_t n) {
    return allocate(n);
}
void *operator new[](size_t n) {
    return allocate(n);
}
void operator delete(void *p) noexcept {
    release(p);
}
void operator delete[](void *p) noexcept {
    release(p);
}
void operator delete(void *p, size_t) noexcept {
    release(p);
}
void operator delete[](void *p, size_t) noexcept {
    release(p);
}

int main(int argc, char **argv) {
    if (argc < 2)
        return 2;
    constexpr int w = 640, h = 480;
    std::vector<unsigned char> img(w * h * 3);
    unsigned seed = 42;
    for (auto &p : img) {
        seed = seed * 1664525 + 1013904223;
        p = static_cast<unsigned char>(seed >> 24);
    }
    sb_box out[256];
    const char *modes[] = {"fast", "balanced", "detail", "quality"};
    for (int j = 1; j < argc; ++j) {
        std::ifstream f(argv[j], std::ios::binary | std::ios::ate);
        if (!f || f.tellg() < 36 || f.tellg() > (32 << 20))
            return 1;
        std::vector<char> data(static_cast<size_t>(f.tellg()));
        f.seekg(0);
        if (!f.read(data.data(), data.size()))
            return 1;
        for (int mode = 0; mode < 4; ++mode) {
            size_t base = live;
            peak = base;
            auto det = sb_create(data.data(), data.size());
            if (!det)
                return 1;
            auto o = sb_settings(det, mode);
            size_t create = live - base, transient = peak - base;
            peak = live;
            auto detect = [&]() {
                return sb_detect(det, img.data(), w, h, w * 3, SB_BGR, &o, out, 256);
            };
            if (detect() < 0)
                return 1;
            size_t before = calls;
            if (detect() < 0)
                return 1;
            std::printf("%s,%s,%zu,%zu,%zu,%zu,%zu\n", argv[j], modes[mode], create, transient,
                        live - base, peak - base, calls - before);
            sb_destroy(det);
            if (live != base)
                return 1;
        }
    }
}
