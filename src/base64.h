// autumn-engine: base64, for the pictures and frames of a request.
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace ae {
namespace img {

// standard or URL alphabet; whitespace skipped; padding optional; false on a bad character
inline bool b64decode(const char* s, size_t n, std::vector<uint8_t>& out) {
    static const std::array<int8_t, 256> tab = [] {
        std::array<int8_t, 256> t;
        t.fill(-1);
        const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) t[(uint8_t) a[i]] = (int8_t) i;
        t[(uint8_t) '-'] = 62;
        t[(uint8_t) '_'] = 63;
        return t;
    }();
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

inline std::string b64encode(const uint8_t* p, size_t n) {
    static const char a[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string o;
    o.reserve((n + 2) / 3 * 4);
    for (size_t i = 0; i < n; i += 3) {
        const uint32_t v = (uint32_t) p[i] << 16 | (i + 1 < n ? (uint32_t) p[i + 1] << 8 : 0) | (i + 2 < n ? p[i + 2] : 0);
        o += a[v >> 18];
        o += a[v >> 12 & 63];
        o += i + 1 < n ? a[v >> 6 & 63] : '=';
        o += i + 2 < n ? a[v & 63] : '=';
    }
    return o;
}

}  // namespace img
}  // namespace ae
