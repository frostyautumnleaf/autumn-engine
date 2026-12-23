// autumn-engine: reading a picture file. PNG with libpng on the CPU (palette, grey, 16-bit and alpha made 8-bit RGB the
// way stb_image does it, so the pixels are llama.cpp's: no gamma, alpha dropped). JPEG with libjpeg(-turbo) on the CPU,
// its default decoding (the accurate integer IDCT, the colour planes enlarged with its smoothing filter), so the pixels
// are Pillow's, which the model's own processor reads pictures with; nvJPEG on the card (AE_JPEG=gpu) is 5-15 ms faster
// on 1920x1080 but enlarges the colour planes by repeating their samples, which moves pixels at colour edges by up to
// 91 levels. Base64 for data URIs.
#pragma once
#include <cuda_runtime.h>
#include <nvjpeg.h>
#include <png.h>

#include <cstdio>
#include <jpeglib.h>

#include <csetjmp>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace ae {
namespace img {

// base64 (standard or URL alphabet; whitespace skipped; padding optional); false on a bad character
inline bool b64decode(const char* s, size_t n, std::vector<uint8_t>& out) {
    static int8_t tab[256];
    static bool init = false;
    if (!init) {
        std::memset(tab, -1, sizeof tab);
        const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) tab[(uint8_t) a[i]] = (int8_t) i;
        tab[(uint8_t) '-'] = 62;
        tab[(uint8_t) '_'] = 63;
        init = true;
    }
    out.clear();
    out.reserve(n / 4 * 3 + 3);
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint8_t c = (uint8_t) s[i];
        if (c == '=') break;
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
        const int v = tab[c];
        if (v < 0) return false;
        acc = (acc << 6) | (uint32_t) v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((uint8_t) (acc >> bits));
        }
    }
    return true;
}

enum Fmt { F_UNKNOWN = 0, F_PNG, F_JPEG };
inline Fmt sniff(const uint8_t* p, size_t n) {
    if (n >= 8 && std::memcmp(p, "\x89PNG\r\n\x1a\n", 8) == 0) return F_PNG;
    if (n >= 3 && p[0] == 0xFF && p[1] == 0xD8 && p[2] == 0xFF) return F_JPEG;
    return F_UNKNOWN;
}

// PNG to 8-bit RGB rows (w * 3 bytes each)
inline bool png_decode(const uint8_t* data, size_t n, std::vector<uint8_t>& rgb, int& w, int& h, std::string& err) {
    struct Src { const uint8_t* p; size_t n, at; } src{data, n, 0};
    png_structp ps = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!ps) { err = "libpng could not start"; return false; }
    png_infop pi = png_create_info_struct(ps);
    if (!pi) { png_destroy_read_struct(&ps, nullptr, nullptr); err = "libpng could not start"; return false; }
    std::vector<png_bytep> rows;
    if (setjmp(png_jmpbuf(ps))) {
        png_destroy_read_struct(&ps, &pi, nullptr);
        err = "the PNG could not be read";
        return false;
    }
    png_set_read_fn(ps, &src, [](png_structp p, png_bytep out, png_size_t len) {
        Src* s = (Src*) png_get_io_ptr(p);
        if (s->at + len > s->n) png_error(p, "truncated");
        std::memcpy(out, s->p + s->at, len);
        s->at += len;
    });
    png_read_info(ps, pi);
    const int ct = png_get_color_type(ps, pi), bd = png_get_bit_depth(ps, pi);
    if (ct == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(ps);
    if (ct == PNG_COLOR_TYPE_GRAY && bd < 8) png_set_expand_gray_1_2_4_to_8(ps);
    if (bd == 16) png_set_strip_16(ps);
    if (ct & PNG_COLOR_MASK_ALPHA) png_set_strip_alpha(ps);
    if (ct == PNG_COLOR_TYPE_GRAY || ct == PNG_COLOR_TYPE_GRAY_ALPHA) png_set_gray_to_rgb(ps);
    png_set_interlace_handling(ps);
    png_read_update_info(ps, pi);
    w = (int) png_get_image_width(ps, pi);
    h = (int) png_get_image_height(ps, pi);
    if (png_get_rowbytes(ps, pi) != (size_t) w * 3) { png_destroy_read_struct(&ps, &pi, nullptr); err = "unexpected PNG layout"; return false; }
    rgb.resize((size_t) w * h * 3);
    rows.resize(h);
    for (int y = 0; y < h; ++y) rows[y] = rgb.data() + (size_t) y * w * 3;
    png_read_image(ps, rows.data());
    png_read_end(ps, nullptr);
    png_destroy_read_struct(&ps, &pi, nullptr);
    return true;
}

// JPEG to 8-bit RGB rows (w * 3 bytes each) with libjpeg's defaults
inline bool jpeg_decode_cpu(const uint8_t* data, size_t n, std::vector<uint8_t>& rgb, int& w, int& h, std::string& err) {
    struct Err {
        jpeg_error_mgr pub;
        std::jmp_buf jb;
        char msg[JMSG_LENGTH_MAX];
    } je;
    jpeg_decompress_struct ci;
    ci.err = jpeg_std_error(&je.pub);
    je.pub.error_exit = [](j_common_ptr c) {
        Err* e = reinterpret_cast<Err*>(c->err);
        (*c->err->format_message)(c, e->msg);
        std::longjmp(e->jb, 1);
    };
    je.pub.output_message = [](j_common_ptr) {};   // warnings (a truncated file, say) stay quiet; the picture is still read
    if (setjmp(je.jb)) {
        jpeg_destroy_decompress(&ci);
        err = std::string("the JPEG could not be read (") + je.msg + ")";
        return false;
    }
    jpeg_create_decompress(&ci);
    jpeg_mem_src(&ci, data, (unsigned long) n);
    jpeg_read_header(&ci, TRUE);
    ci.out_color_space = JCS_RGB;
    jpeg_start_decompress(&ci);
    w = (int) ci.output_width;
    h = (int) ci.output_height;
    if (ci.output_components != 3) {
        jpeg_destroy_decompress(&ci);
        err = "the JPEG could not be made RGB";
        return false;
    }
    rgb.resize((size_t) w * h * 3);
    while (ci.output_scanline < ci.output_height) {
        JSAMPROW row = rgb.data() + (size_t) ci.output_scanline * w * 3;
        jpeg_read_scanlines(&ci, &row, 1);
    }
    jpeg_finish_decompress(&ci);
    jpeg_destroy_decompress(&ci);
    return true;
}

struct Jpeg {
    nvjpegHandle_t h = nullptr;
    nvjpegJpegState_t st = nullptr;
    bool ok = false;
    bool init() {
        if (ok) return true;
        if (nvjpegCreateSimple(&h) != NVJPEG_STATUS_SUCCESS) return false;
        if (nvjpegJpegStateCreate(h, &st) != NVJPEG_STATUS_SUCCESS) return false;
        ok = true;
        return true;
    }
    // size without decoding
    bool info(const uint8_t* data, size_t n, int& w, int& hh) {
        int nc = 0;
        nvjpegChromaSubsampling_t sub;
        int ws[NVJPEG_MAX_COMPONENT], hs[NVJPEG_MAX_COMPONENT];
        if (!init() || nvjpegGetImageInfo(h, data, n, &nc, &sub, ws, hs) != NVJPEG_STATUS_SUCCESS) return false;
        w = ws[0];
        hh = hs[0];
        return w > 0 && hh > 0;
    }
    // decode to interleaved RGB on the card (rows of w * 3 bytes)
    bool decode(const uint8_t* data, size_t n, uint8_t* dev, int w, cudaStream_t s, std::string& err) {
        nvjpegImage_t out{};
        out.channel[0] = dev;
        out.pitch[0] = (size_t) w * 3;
        const nvjpegStatus_t r = nvjpegDecode(h, st, data, n, NVJPEG_OUTPUT_RGBI, &out, s);
        if (r != NVJPEG_STATUS_SUCCESS) { err = "nvJPEG could not decode the JPEG (status " + std::to_string((int) r) + ")"; return false; }
        return true;
    }
};

}  // namespace img
}  // namespace ae
