#include <new>
// Minimal WebAssembly bridge. The image and the model never leave the host.
#include "swiftbox.h"
#include <cstdlib>
#include <cstdint>
#include <cstring>

namespace {
sb_detector *detector = nullptr;
uint8_t *data = nullptr;
uint32_t allocated = 0;
sb_box boxes[160];
} // namespace
extern "C" {
uintptr_t sb_buffer(uint32_t n) {
    if (n > 256u * 1024u * 1024u || n == 0)
        return 0;
    if (n > allocated) {
        ::operator delete(data);
        auto p = static_cast<uint8_t *>(::operator new(n));
        if (!p)
            return 0;
        data = p;
        allocated = n;
    }
    return reinterpret_cast<uintptr_t>(data);
}
sb_detector *sb_reload(sb_detector *, const void *, size_t);
int sb_open(uint32_t n) {
    if (n > allocated)
        return 0;
    auto d = sb_reload(detector, data, n);
    if (!d)
        return 0;
    detector = d;
    return 1;
}
int sb_run(int w, int h, int mode, float threshold, float overlap) {
    if (w <= 0 || h <= 0 || uint64_t(w) * uint64_t(h) * 4 > allocated || w > 65536 || h > 65536)
        return -1;
    sb_options opts = sb_settings(detector, mode);
    opts.threshold = threshold;
    opts.nms = overlap;
    return sb_detect(detector, data, w, h, w * 4, SB_RGBA, &opts, boxes, 160);
}
unsigned sb_dimensions(int view) {
    int w = 0, h = 0;
    return sb_last_resolution(detector, view, &w, &h) == 0 ? (unsigned(w) << 16) | unsigned(h) : 0;
}
uintptr_t sb_results() {
    return reinterpret_cast<uintptr_t>(boxes);
}
}
