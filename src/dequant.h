// autumn-engine: a tensor's rows as floats, on the CPU: every type this engine reads.
#pragma once
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ae {

static float f16_to_f32(uint16_t h) {
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, f = h & 1023, o;
    if (e == 0) { if (f == 0) o = s << 31; else { e = 127 - 15 + 1; while (!(f & 1024)) { f <<= 1; --e; } f &= 1023; o = (s << 31) | (e << 23) | (f << 13); } }
    else if (e == 31) o = (s << 31) | (0xff << 23) | (f << 13);
    else o = (s << 31) | ((e - 15 + 127) << 23) | (f << 13);
    float r; std::memcpy(&r, &o, 4); return r;
}
static void dequant_bytes(const Tensor& t, const uint8_t* p, float* out) {   // p: a row's bytes, wherever they are
    const int64_t n = t.ne[0];
    switch (t.type) {
        case T_F32: std::memcpy(out, p, n * 4); break;
        case T_F16: for (int64_t k = 0; k < n; ++k) { uint16_t h; std::memcpy(&h, p + 2 * k, 2); out[k] = f16_to_f32(h); } break;
        case T_BF16: for (int64_t k = 0; k < n; ++k) { uint16_t h; std::memcpy(&h, p + 2 * k, 2); uint32_t u = (uint32_t) h << 16; std::memcpy(out + k, &u, 4); } break;
        case T_Q8_0: for (int64_t b = 0; b < n / 32; ++b) { uint16_t h; std::memcpy(&h, p + 34 * b, 2); float d = f16_to_f32(h);
                for (int k = 0; k < 32; ++k) out[32 * b + k] = d * (float) (int8_t) p[34 * b + 2 + k]; } break;
        case T_Q6_K: for (int64_t b = 0; b < n / 256; ++b) {
                const uint8_t* ql = p + 210 * b; const uint8_t* qh = ql + 128; const int8_t* sc = (const int8_t*) (ql + 192);
                uint16_t hd; std::memcpy(&hd, ql + 208, 2); float d = f16_to_f32(hd); float* y = out + 256 * b;
                for (int half = 0; half < 2; ++half) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        int q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l] = d * sc[is] * q1; y[l + 32] = d * sc[is + 2] * q2; y[l + 64] = d * sc[is + 4] * q3; y[l + 96] = d * sc[is + 6] * q4;
                    }
                    y += 128; ql += 64; qh += 32; sc += 8;
                }
            } break;
        default: std::fprintf(stderr, "no CPU reference for %s\n", traits(t.type).name); std::exit(1);
    }
}
static void dequant_row(const Tensor& t, int64_t row, float* out) { dequant_bytes(t, t.data + (size_t) row * t.row_bytes(), out); }

}  // namespace ae
