#include "image.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csetjmp>
#include <memory>
#include <cctype>
#include <jpeglib.h>
#include <png.h>
#ifdef SB_WEBP
#include <webp/decode.h>
#endif

namespace {
constexpr size_t pixel_limit = 64000000;
using Bytes = std::vector<uint8_t>;
using File = std::unique_ptr<FILE, int (*)(FILE *)>;

bool fits(uint32_t w, uint32_t h) {
    return w && h && w <= 65536 && h <= 65536 && uint64_t(w) * h <= pixel_limit;
}
struct JError {
    jpeg_error_mgr base{};
    std::jmp_buf recover;
    char text[JMSG_LENGTH_MAX]{};
};
void on_error(j_common_ptr j) {
    auto e = reinterpret_cast<JError *>(j->err);
    (*e->base.format_message)(j, e->text);
    std::longjmp(e->recover, 1);
}
struct Decoder {
    jpeg_decompress_struct info{};
    JError error;
    ~Decoder() { jpeg_destroy_decompress(&info); }
    bool decode(FILE *input, Image &im, std::string &why) {
        info.err = jpeg_std_error(&error.base);
        error.base.error_exit = on_error;
        if (setjmp(error.recover)) {
            why = error.text;
            return false;
        }
        jpeg_create_decompress(&info);
        jpeg_stdio_src(&info, input);
        jpeg_read_header(&info, TRUE);
        if (!fits(info.image_width, info.image_height)) {
            why = "Image dimensions out of range";
            return false;
        }
        info.out_color_space = JCS_RGB;
        jpeg_start_decompress(&info);
        im.w = int(info.output_width);
        im.h = int(info.output_height);
        im.rgb.resize(size_t(im.w) * im.h * 3);
        while (info.output_scanline < info.output_height) {
            auto row = im.rgb.data() + size_t(info.output_scanline) * im.w * 3;
            jpeg_read_scanlines(&info, &row, 1);
        }
        jpeg_finish_decompress(&info);
        return true;
    }
};
struct Encoder {
    jpeg_compress_struct info{};
    JError error;
    ~Encoder() { jpeg_destroy_compress(&info); }
    bool encode(FILE *output, Image &im, std::string &why) {
        info.err = jpeg_std_error(&error.base);
        error.base.error_exit = on_error;
        if (setjmp(error.recover)) {
            why = error.text;
            return false;
        }
        jpeg_create_compress(&info);
        jpeg_stdio_dest(&info, output);
        info.image_width = im.w;
        info.image_height = im.h;
        info.input_components = 3;
        info.in_color_space = JCS_RGB;
        jpeg_set_defaults(&info);
        jpeg_set_quality(&info, 93, TRUE);
        jpeg_start_compress(&info, TRUE);
        while (info.next_scanline < info.image_height) {
            auto row = im.rgb.data() + size_t(info.next_scanline) * im.w * 3;
            jpeg_write_scanlines(&info, &row, 1);
        }
        jpeg_finish_compress(&info);
        return true;
    }
};
// EXIF orientation, TIFF IFD0. Ignore missing, invalid or unsupported metadata.
int orientation(FILE *f) {
    int a = std::fgetc(f), b = std::fgetc(f);
    if (a != 255 || b != 216)
        return 1;
    for (int j = 0; j < 128; j++) {
        int tag = std::fgetc(f);
        if (tag != 255)
            break;
        do {
            tag = std::fgetc(f);
        } while (tag == 255);
        if (tag == 218 || tag == 217 || tag < 0)
            break;
        if (tag == 1 || (tag >= 208 && tag <= 216))
            continue;
        int high = std::fgetc(f), low = std::fgetc(f);
        if (high < 0 || low < 0)
            break;
        int bytes = high * 256 + low - 2;
        if (bytes < 0)
            break;
        if (tag != 225 || bytes < 14) {
            if (std::fseek(f, bytes, SEEK_CUR))
                break;
            continue;
        }
        Bytes part(bytes);
        if (std::fread(part.data(), 1, bytes, f) != size_t(bytes))
            break;
        if (std::memcmp(part.data(), "Exif\0\0", 6))
            continue;
        const auto *t = part.data() + 6;
        const size_t len = bytes - 6;
        bool le = t[0] == 'I' && t[1] == 'I';
        if (!le && (t[0] != 'M' || t[1] != 'M'))
            break;
        auto u16 = [&](size_t p) { return uint32_t(t[p + !le]) + 256u * t[p + le]; };
        auto u32 = [&](size_t p) { return u16(p + (le ? 0 : 2)) | (u16(p + (le ? 2 : 0)) << 16); };
        size_t pos = u32(4);
        if (u16(2) != 42 || pos > len - 2)
            break;
        unsigned count = u16(pos);
        pos += 2;
        for (unsigned i = 0; i < count && pos <= len && len - pos >= 12; ++i, pos += 12)
            if (u16(pos) == 0x112 && u16(pos + 2) == 3 && u32(pos + 4) == 1) {
                int o = int(u16(pos + 8));
                return o >= 1 && o <= 8 ? o : 1;
            }
    }
    return 1;
}
void orient(Image &im, int tag) {
    if (tag <= 1)
        return;
    int w = im.w, h = im.h;
    if (tag >= 5)
        std::swap(im.w, im.h);
    Bytes result(im.rgb.size());
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            int u = tag >= 5 ? y : x, v = tag >= 5 ? x : y;
            if (tag == 2 || tag == 3 || tag == 6 || tag == 7)
                u = im.w - 1 - u;
            if (tag == 3 || tag == 4 || tag == 7 || tag == 8)
                v = im.h - 1 - v;
            std::memcpy(result.data() + 3 * (v * im.w + u), im.rgb.data() + 3 * (y * w + x), 3);
        }
    im.rgb.swap(result);
}
using Paint = std::array<uint8_t, 3>;
void fill(Image &im, int x, int y, int X, int Y, Paint c) {
    x = std::max(0, x);
    y = std::max(0, y);
    X = std::min(X, im.w);
    Y = std::min(Y, im.h);
    for (int j = y; j < Y; j++)
        for (int i = x; i < X; i++)
            std::memcpy(&im.rgb[3 * (j * im.w + i)], c.data(), 3);
}
void frame(Image &im, int x, int y, int X, int Y, Paint c, int t) {
    fill(im, x, y, X, y + t, c);
    fill(im, x, Y - t, X, Y, c);
    fill(im, x, y, x + t, Y, c);
    fill(im, X - t, y, X, Y, c);
}
// Original 5 x 7 glyphs for the built-in label renderer, one byte per column.
const char *alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789. ";
constexpr uint8_t letters[][5] = {
    {126, 9, 9, 9, 126},   {127, 73, 73, 73, 54}, {62, 65, 65, 65, 34},  {127, 65, 65, 34, 28},
    {127, 73, 73, 73, 65}, {127, 9, 9, 9, 1},     {62, 65, 73, 73, 122}, {127, 8, 8, 8, 127},
    {0, 65, 127, 65, 0},   {32, 64, 65, 63, 1},   {127, 8, 20, 34, 65},  {127, 64, 64, 64, 64},
    {127, 2, 12, 2, 127},  {127, 4, 8, 16, 127},  {62, 65, 65, 65, 62},  {127, 9, 9, 9, 6},
    {62, 65, 81, 33, 94},  {127, 9, 25, 41, 70},  {38, 73, 73, 73, 50},  {1, 1, 127, 1, 1},
    {63, 64, 64, 64, 63},  {31, 32, 64, 32, 31},  {63, 64, 56, 64, 63},  {99, 20, 8, 20, 99},
    {3, 4, 120, 4, 3},     {97, 81, 73, 69, 67},  {62, 81, 73, 69, 62},  {0, 66, 127, 64, 0},
    {98, 81, 73, 73, 70},  {34, 65, 73, 73, 54},  {24, 20, 18, 127, 16}, {39, 69, 69, 69, 57},
    {62, 73, 73, 73, 50},  {1, 113, 9, 5, 3},     {54, 73, 73, 73, 54},  {38, 73, 73, 73, 62},
    {0, 96, 96, 0, 0},     {0, 0, 0, 0, 0}};
void text(Image &im, const char *label, int x, int y, int scale, Paint color) {
    for (; *label; label++, x += 6 * scale) {
        auto ch = std::strchr(alphabet, std::toupper(static_cast<unsigned char>(*label)));
        if (!ch)
            continue;
        auto bitmap = letters[ch - alphabet];
        for (int k = 0; k < 5; k++)
            for (int r = 0; r < 7; r++)
                if (bitmap[k] & (1 << r))
                    fill(im, x + k * scale, y + r * scale, x + (k + 1) * scale, y + (r + 1) * scale,
                         color);
    }
}
} // namespace

bool Image::read(const std::string &file, std::string &why) {
    File input(std::fopen(file.c_str(), "rb"), std::fclose);
    if (!input) {
        why = "Cannot open input";
        return false;
    }
    uint8_t head[12];
    if (std::fread(head, 1, sizeof(head), input.get()) != sizeof(head)) {
        why = "Truncated input";
        return false;
    }
    std::rewind(input.get());
    if (head[0] == 255 && head[1] == 216) {
        int angle = orientation(input.get());
        std::rewind(input.get());
        Decoder jpg;
        if (!jpg.decode(input.get(), *this, why))
            return false;
        orient(*this, angle);
        return true;
    }
    if (!png_sig_cmp(head, 0, 8)) {
        png_image image{};
        image.version = PNG_IMAGE_VERSION;
        if (!png_image_begin_read_from_stdio(&image, input.get())) {
            why = image.message;
            png_image_free(&image);
            return false;
        }
        auto guard = std::unique_ptr<png_image, decltype(&png_image_free)>(&image, &png_image_free);
        if (!fits(image.width, image.height)) {
            why = "Image dimensions out of range";
            return false;
        }
        image.format = PNG_FORMAT_RGB;
        w = int(image.width);
        h = int(image.height);
        rgb.resize(PNG_IMAGE_SIZE(image));
        png_color solid{255, 255, 255};
        if (!png_image_finish_read(&image, &solid, rgb.data(), 0, nullptr)) {
            why = image.message;
            return false;
        }
        return true;
    }
#ifdef SB_WEBP
    if (!std::memcmp(head, "RIFF", 4) && !std::memcmp(head + 8, "WEBP", 4)) {
        std::fseek(input.get(), 0, SEEK_END);
        auto len = std::ftell(input.get());
        if (len <= 0 || len > 64 * 1024 * 1024) {
            why = "Invalid WebP size";
            return false;
        }
        Bytes enc(static_cast<size_t>(len));
        std::rewind(input.get());
        if (std::fread(enc.data(), 1, enc.size(), input.get()) != enc.size() ||
            !WebPGetInfo(enc.data(), enc.size(), &w, &h) || !fits(w, h)) {
            why = "Invalid WebP";
            return false;
        }
        rgb.resize(size_t(w) * h * 3);
        if (!WebPDecodeRGBInto(enc.data(), enc.size(), rgb.data(), rgb.size(), w * 3)) {
            why = "Failed to decode WebP";
            return false;
        }
        return true;
    }
#endif
    why = "Unknown or unsupported image type";
    return false;
}

bool Image::write(const std::string &file, std::string &why) {
    std::string ext = file.substr(file.find_last_of('.') + 1);
    for (char &ch : ext)
        ch = char(std::tolower(static_cast<unsigned char>(ch)));
    if (ext != "png" && ext != "jpg" && ext != "jpeg") {
        why = "Output path must end in .png or .jpg";
        return false;
    }
    File output(std::fopen(file.c_str(), "wb"), std::fclose);
    if (!output) {
        why = "Cannot open output";
        return false;
    }
    if (ext == "png") {
        png_image image{};
        image.version = PNG_IMAGE_VERSION;
        image.width = w;
        image.height = h;
        image.format = PNG_FORMAT_RGB;
        if (!png_image_write_to_stdio(&image, output.get(), 0, rgb.data(), 0, nullptr)) {
            why = image.message;
            png_image_free(&image);
            return false;
        }
        png_image_free(&image);
    } else {
        Encoder enc;
        if (!enc.encode(output.get(), *this, why))
            return false;
    }
    if (std::fflush(output.get())) {
        why = "Cannot flush image data";
        return false;
    }
    return true;
}
void Image::draw(const sb_box *out, int n) {
    const Paint colors[] = {{123, 246, 198}, {255, 206, 103}, {150, 207, 253},
                            {247, 166, 206}, {210, 181, 255}, {141, 240, 255}};
    const Paint ink{12, 36, 49};
    int unit = std::clamp((std::max(w, h) + 230) / 480, 1, 24);
    for (int i = n - 1; i >= 0; i--) {
        const auto &r = out[i];
        auto color = colors[i % 6];
        int x = int(r.x0), y = int(r.y0), X = int(std::ceil(r.x1)), Y = int(std::ceil(r.y1));
        frame(*this, x - 1, y - 1, X + 1, Y + 1, ink, unit + 3);
        frame(*this, x, y, X, Y, color, unit + 1);
        char label[48];
        std::snprintf(label, sizeof(label), "%s %.2f", sb_label(r.label), r.score);
        int tw = (int(std::strlen(label)) * 6 + 4) * unit, th = 12 * unit;
        int ax = std::max(0, std::min(w - tw, x)), ay = y >= th ? y - th : y;
        fill(*this, ax, ay, ax + tw, ay + th, color);
        text(*this, label, ax + 2 * unit, ay + 2 * unit, unit, ink);
    }
}
