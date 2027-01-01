#include "swiftbox.h"
#include "image.hpp"
#include "model_bytes.inc"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
struct Options {
    std::string model, out;
    std::vector<std::string> inputs;
    int preset = SB_BALANCED, size = 0, regions = 0, bench = 0;
    float min_score = -1.f, nms = -1.f;
    bool replace = false;
};

void usage() {
    std::puts(
        "SwiftBox  |  CPU object detection  |  --classes lists this model's categories\n"
        "Usage: swiftbox [options] IMAGE [IMAGE ...]\n"
        "  --mode fast|balanced|detail|quality  Choose an operating point\n"
        "  --threshold 0.28              Minimum score in [0,1]\n"
        "  --nms 0.37                    Overlap limit in (0,1]\n"
        "  --model FILE.sbx              Use external parameters instead of embedded ones\n"
        "  --out FILE.png                Annotate a single source (.jpg or .png)\n"
        "  --force                       Allow replacing a separate output file\n"
        "  --size N                      Grid scale, 64..768. Each input axis stays >= 320 pixels\n"
        "  --regions N                   Number of candidates, 1..1024\n"
        "  --bench N                     Warm up, then time N inference calls per input\n"
        "  --classes                     Print the class IDs\n"
        "  -h, --help                    Show this help\n"
        "JSON lines go to stdout. Times and errors go to stderr. Box coordinates\n"
        "are half-open pixels on the oriented source image. No network required.");
}

bool integer(const std::string &s, int &out, int lo, int hi) {
    if (s.empty())
        return false;
    char *end = nullptr;
    errno = 0;
    long n = std::strtol(s.c_str(), &end, 10);
    if (errno || *end != 0 || n < lo || n > hi)
        return false;
    out = int(n);
    return true;
}
bool fraction(const std::string &s, float &out) {
    if (s.empty())
        return false;
    char *end = nullptr;
    errno = 0;
    out = std::strtof(s.c_str(), &end);
    return !errno && *end == 0 && std::isfinite(out) && out >= 0 && out <= 1;
}
int parse(int argc, char **argv, Options &cfg) {
    bool flags = true;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (flags && a == "--") {
            flags = false;
            continue;
        }
        if (!flags || a.empty() || a[0] != '-') {
            cfg.inputs.push_back(a);
            continue;
        }
        if (a == "--help" || a == "-h") {
            usage();
            return 0;
        }
        if (a == "--classes") {
            for (int c = 0; sb_label(c); c++)
                std::printf("%d\t%s\n", c, sb_label(c));
            return 0;
        }
        if (a == "--force") {
            cfg.replace = true;
            continue;
        }
        if (++i >= argc) {
            std::fprintf(stderr, "Missing argument for %s\n", a.c_str());
            return 2;
        }
        std::string v = argv[i];
        bool ok = true;
        if (a == "--mode") {
            if (v == "fast")
                cfg.preset = SB_FAST;
            else if (v == "balanced")
                cfg.preset = SB_BALANCED;
            else if (v == "detail")
                cfg.preset = SB_DETAIL;
            else if (v == "quality")
                cfg.preset = SB_QUALITY;
            else
                ok = false;
        } else if (a == "--model" || a == "-m")
            cfg.model = v;
        else if (a == "--out" || a == "-o")
            cfg.out = v;
        else if (a == "--size")
            ok = integer(v, cfg.size, 64, 768);
        else if (a == "--regions")
            ok = integer(v, cfg.regions, 1, 1024);
        else if (a == "--bench")
            ok = integer(v, cfg.bench, 1, 1000000);
        else if (a == "--threshold" || a == "-t")
            ok = fraction(v, cfg.min_score);
        else if (a == "--nms")
            ok = fraction(v, cfg.nms) && cfg.nms > 0.f;
        else
            ok = false;
        if (!ok) {
            std::fprintf(stderr, "Invalid option or value: %s %s\n", a.c_str(), v.c_str());
            return 2;
        }
    }
    if (cfg.inputs.empty()) {
        usage();
        return 2;
    }
    if (!cfg.out.empty() && cfg.inputs.size() != 1) {
        std::fprintf(stderr, "--out requires exactly one input\n");
        return 2;
    }
    if (!cfg.out.empty() && fs::exists(cfg.out)) {
        if (!cfg.replace || fs::equivalent(cfg.out, cfg.inputs.front()) ||
            (!cfg.model.empty() && fs::equivalent(cfg.out, cfg.model))) {
            std::fprintf(stderr, "Cannot overwrite %s. Choose a new output path.\n", cfg.out.c_str());
            return 2;
        }
    }
    return -1;
}
std::string escape(const std::string &value) {
    std::string out;
    for (unsigned char c : value) {
        if (c < 32) {
            char tmp[10];
            std::snprintf(tmp, sizeof(tmp), "\\u%04x", unsigned(c));
            out += tmp;
        } else {
            if (c == '"' || c == '\\')
                out += '\\';
            out += char(c);
        }
    }
    return out;
}

int run(const Options &cfg) {
    const unsigned char *model = embedded_model;
    size_t bytes = sizeof(embedded_model);
    std::vector<unsigned char> data;
    if (!cfg.model.empty()) {
        std::unique_ptr<FILE, int (*)(FILE *)> f(std::fopen(cfg.model.c_str(), "rb"), std::fclose);
        if (!f) {
            std::fprintf(stderr, "Cannot open %s\n", cfg.model.c_str());
            return 1;
        }
        std::fseek(f.get(), 0, SEEK_END);
        auto n = std::ftell(f.get());
        if (n <= 0 || n > 32 * 1024 * 1024) {
            std::fprintf(stderr, "Invalid model length\n");
            return 1;
        }
        data.resize(n);
        std::rewind(f.get());
        if (std::fread(data.data(), 1, data.size(), f.get()) != data.size()) {
            std::fprintf(stderr, "Failed to read model\n");
            return 1;
        }
        bytes = data.size();
        model = data.data();
    }
    std::unique_ptr<sb_detector, decltype(&sb_destroy)> net(sb_create(model, bytes), sb_destroy);
    if (!net) {
        std::fprintf(stderr, "Invalid or unsupported model\n");
        return 1;
    }
    sb_options o = sb_settings(net.get(), cfg.preset);
    if (cfg.min_score >= 0)
        o.threshold = cfg.min_score;
    if (cfg.nms > 0)
        o.nms = cfg.nms;
    if (cfg.regions)
        o.candidates = cfg.regions;
    if (cfg.size)
        o.size = cfg.size;
    int status = 0;
    Image frame;
    for (const auto &name : cfg.inputs) {
        std::string msg;
        if (!frame.read(name, msg)) {
            std::fprintf(stderr, "%s: %s\n", name.c_str(), msg.c_str());
            status = 1;
            continue;
        }
        sb_box hits[256];
        auto detect = [&]() {
            return sb_detect(net.get(), frame.rgb.data(), frame.w, frame.h, frame.w * 3, SB_RGB, &o,
                             hits, 256);
        };
        int n = detect();
        if (n < 0) {
            std::fprintf(stderr, "sb_detect failed with code %d\n", n);
            status = 1;
            continue;
        }
        int pixelWidth = 0, pixelHeight = 0;
        sb_last_resolution(net.get(), 0, &pixelWidth, &pixelHeight);
        if (cfg.bench) {
            for (int i = 0; i < 10; i++)
                detect();
            std::vector<double> ms(cfg.bench);
            for (double &value : ms) {
                auto t = Clock::now();
                n = detect();
                value = std::chrono::duration<double, std::milli>(Clock::now() - t).count();
                if (n < 0) {
                    std::fprintf(stderr, "Benchmark failed\n");
                    return 1;
                }
            }
            std::sort(ms.begin(), ms.end());
            double avg = std::accumulate(ms.begin(), ms.end(), 0.) / ms.size();
            std::fprintf(stderr,
                         "CPU %s model=%zu B  image=%dx%d  analysis=%dx%d  grid=%d regions=%d  N=%d  "
                         "mean=%.3f ms  "
                         "p50=%.3f ms  p95=%.3f ms  %.1f FPS (decode and drawing excluded)\n",
                         sb_backend(net.get()), bytes, frame.w, frame.h, pixelWidth, pixelHeight,
                         o.size, o.candidates, cfg.bench, avg, ms[(ms.size() - 1) / 2],
                         ms[(ms.size() * 95 + 99) / 100 - 1], 1000. / avg);
        }
        std::printf("{\"image\":\"%s\",\"width\":%d,\"height\":%d,\"rasters\":[", escape(name).c_str(),
                    frame.w, frame.h);
        for (int pass = 0; pass < o.passes; pass++) {
            if (sb_last_resolution(net.get(), pass, &pixelWidth, &pixelHeight) == 0)
                std::printf("%s[%d,%d]", pass ? "," : "", pixelWidth, pixelHeight);
        }
        std::printf("],\"boxes\":[");
        for (int j = 0; j < n; j++) {
            auto &b = hits[j];
            std::printf("%s{\"id\":%d,\"label\":\"%s\",\"score\":%.6f,\"xyxy\":[%.2f,%.2f,%.2f,%.2f]}",
                        j ? "," : "", b.label, sb_label(b.label), b.score, b.x0, b.y0, b.x1, b.y1);
        }
        std::puts("]}");
        if (!cfg.out.empty()) {
            frame.draw(hits, n);
            if (!frame.write(cfg.out, msg)) {
                std::fprintf(stderr, "%s: %s\n", cfg.out.c_str(), msg.c_str());
                status = 1;
            }
        }
    }
    return status;
}
} // namespace

int main(int argc, char **argv) {
    try {
        Options cfg;
        int p = parse(argc, argv, cfg);
        return p < 0 ? run(cfg) : p;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
