#pragma once
#include "context.hpp"
#include "filter.hpp"
#include "words.hpp"
#include "packed_templates.hpp"
#include "border.hpp"
#include <limits>

namespace sb {
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "32-bit IEEE floats required");
struct Reader {
    const byte *p, *end;
    bool valid = true;
    SB_WASM_NOINLINE byte get() {
        if (p == end) {
            valid = false;
            return 0;
        }
        return *p++;
    }
    SB_WASM_NOINLINE uint32_t u32() {
        if (end - p < 4) {
            valid = false;
            return 0;
        }
        uint32_t a =
            uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
        p += 4;
        return a;
    }
    SB_WASM_NOINLINE float half() {
        unsigned u = get();
        u |= unsigned(get()) << 8;
        return decode_half(u);
    }
    SB_WASM_NOINLINE float decode_half(unsigned u) {
        unsigned e = (u >> 10) & 31U, m = u & 1023U;
        if (e == 31U) {
            valid = false;
            return 0;
        }
        if (!e)
            return float(m) * ((u & 32768u) ? -0x1p-24f : 0x1p-24f);
        uint32_t bits = ((u & 32768u) << 16) | ((e + 112u) << 23) | (m << 13);
        float x;
        std::memcpy(&x, &bits, 4);
        return x;
    }
    SB_WASM_NOINLINE void halves(float *v, int n) {
        for (int i = 0; i < n; ++i)
            v[i] = half();
    }
    SB_WASM_NOINLINE void halves(Buffer<float> &v, int n) {
        v.resize(n);
        halves(v.data(), n);
    }
    // Range asymmetric numeral decoding. A block ends at the original state,
    // so the following byte belongs to the next field, without a length header.
    bool symbols(Buffer<byte> &out, int n, int bits) {
        if (bits < 1 || bits > 8)
            return false;
        unsigned m = 1u << bits, start[257]{};
        byte table[4096];
        for (unsigned i = 0; i < m; i++) {
            unsigned count = 4096 - start[i];
            if (i + 1 < m) {
                count = get();
                count += unsigned(get()) << 8;
            }
            if (!count || count > 4096 - start[i])
                return false;
            std::fill_n(table + start[i], count, byte(i));
            start[i + 1] = start[i] + count;
        }
        constexpr unsigned init = 1u << 23;
        unsigned state = u32();
        if (state < init || state >= (init << 8))
            return false;
        out.resize(n);
        for (byte &v : out) {
            unsigned t = state & 4095;
            v = table[t];
            state = (state >> 12) * (start[v + 1] - start[v]) + t - start[v];
            while (state < init) {
                if (p == end)
                    return false;
                state = (state << 8) | *p++;
            }
        }
        return valid && state == init;
    }
    bool packed(Buffer<float> &dest, int rows, int cols, int bits, bool part) {
        if (bits < 2 || bits > 8)
            return false;
        Buffer<float> scale(rows);
        Buffer<byte> code;
        if (part) {
            int shift = get();
            int width = get();
            if (!symbols(code, rows, width))
                return false;
            for (int i = 0; i < rows; i++) {
                unsigned h = code[i] + shift;
                if (h >= 124)
                    return false;
                scale[i] = decode_half(get() | (h << 8));
            }
        } else
            halves(scale.data(), rows);
        if (!symbols(code, rows * cols, bits))
            return false;
        dest.resize(rows * cols);
        for (int i = 0; i < rows * cols; i++) {
            int q = code[i] - (1 << (bits - 1));
            dest[i] = (bits == 2 ? 2 * q + 1 : q) * scale[i / cols];
        }
        return valid;
    }
};

} // namespace sb
#include "paired.hpp"
namespace sb {
struct Model {
    Refine proposal;
    Dictionary dict;
    Buffer<float> W;
#if SB_VNNI
    PackedTemplates packed;
#endif
    float bias[NCLS]{};
    ClassStats stats[NCLS]{};
    Head<CONTEXT_DIM> head;
    int dim = 0;
    float shared[18]{};
    Buffer<float> adjustment;
#ifndef SB_COCO80
    Buffer<float> localization;
#endif
    bool load(const void *data, size_t bytes) {
        if (!data || bytes < 36 || bytes > 32u * 1024 * 1024 || std::memcmp(data, "SBX", 3) != 0)
            return false;
        auto raw = static_cast<const byte *>(data);
        if (raw[3] != '8')
            return false;
        Reader r{raw + 4, raw + bytes};
        if (r.u32() != bytes - 12)
            return false;
        auto expected = r.u32();
        uint32_t hash = 2166136261U;
        for (auto ptr = r.p; ptr != r.end; ptr++)
            hash = (hash ^ *ptr) * 16777619U;
        if (hash != expected || r.u32() != (NCLS == 20 ? 1u : 80u))
            return false;
        int k = int(r.u32()), bits = int(r.u32());
        head.trees = int(r.u32());
        head.depth = int(r.u32());
        unsigned flags = r.u32();
#ifndef SB_COCO80
        bool refine = (flags & 256) != 0;
        if (refine && !(flags & 128))
            return false;
        flags &= ~256U;
#endif
        if ((flags & ~143U) != 112U)
            return false;
        int projection_bits = int(flags & 15);
        if (projection_bits < 4 || projection_bits > 8 || k < 1 || k > 512)
            return false;
        r.halves(proposal.gate.weights, OBJ_DIM);
        proposal.head.trees = int(r.u32());
        proposal.head.depth = int(r.u32());
        proposal.bias = r.half();
        if (!proposal.head.load(r))
            return false;
        Buffer<float> p((PATCH_DIM + 1) * COMP), q, c, s;
        if (!paired_model(r, p, c, s, q, k, projection_bits, bits))
            return false;
        dict.set(p.data(), c.data(), s.data(), k);
        int desc = (ROOT_DIM - OBJ_DIM + dict.dim()) / 2;
        dim = desc + OBJ_DIM;
        auto geometry = [&](float *dst) {
            Buffer<float> geom;
            if (!r.packed(geom, OBJ_DIM, NCLS, 6, false)) {
                r.valid = false;
                return;
            }
            std::copy_n(geom.data(), OBJ_DIM * NCLS, dst);
        };
        // Decode straight from the class-major rows. Avoid a second full
        // float coefficient matrix when the integer kernel is available.
#if SB_VNNI
        packed.create(q.data(), desc);
        if (!packed.groups.empty()) {
            geometry(packed.geom);
        } else
#endif
        {
            W.resize(dim * NCLS);
            for (int i = 0; i < desc; i++) {
                float *dst = W.data() + (i < HALF_ROOT ? i : i + OBJ_DIM) * NCLS;
                for (int j = 0; j < NCLS; j++)
                    dst[j] = q[j * desc + i];
            }
            geometry(W.data() + HALF_ROOT * NCLS);
        }
        r.halves(bias, NCLS);
        for (auto &st : stats) {
            st = {r.half(), r.half(), r.half(), r.half(),
                  r.half(), r.half(), r.half(), r.half()};
        }
        if (!head.load(r))
            return false;
        if (flags & 128) {
            r.halves(shared, 18);
            if (!r.packed(adjustment, NCLS == 20 ? 29 : 9, NCLS, 6, false))
                return false;
        }
#ifndef SB_COCO80
        if (refine) {
            localization.resize(EDGE_STEPS * STEP_SIZE);
            for (int i = 0; i < EDGE_STEPS * STEP_SIZE; i++) {
                int j = i % STEP_SIZE;
                localization[i] = (int(r.get()) - 128) / (j < 60 ? 768.f : j < 196 ? 4096.f : 1024.f);
            }
        }
#endif
        return r.valid && r.p == r.end;
    }
};
} // namespace sb
