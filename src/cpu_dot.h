// autumn-engine: the CPU's experts, one Q8_0 or Q6_K row against one or several tokens' inputs (AVX2).
//
// The inputs are taken as 16-bit integers with a scale for every 32 (Q8_0) or 256 (Q6_K) values: the products then run
// in integers, sixteen a time instead of eight, and a sum of 32 products is exact.  What the rounding costs is about
// 3e-5 of a result, a hundredth of what the weights' own rounding is.  A row is decoded once for all the tokens that
// take the expert.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <vector>

namespace ae {

// n inputs of `cols` values each, as integers
struct Act16 {
    int cols = 0, block = 32;
    std::vector<int16_t> v;
    std::vector<float> s;
    void size(int n, int cols_, bool q6) {
        cols = cols_; block = q6 ? 256 : 32;
        if (v.size() < (size_t) n * cols) v.resize((size_t) n * cols);
        if (s.size() < (size_t) n * (cols / block)) s.resize((size_t) n * (cols / block));
    }
    // the first n inputs of another one
    void copy(const Act16& o, int n) {
        cols = o.cols; block = o.block;
        const size_t a = (size_t) n * cols, b = (size_t) n * (cols / block);
        if (v.size() < a) v.resize(a);
        if (s.size() < b) s.resize(b);
        std::memcpy(v.data(), o.v.data(), a * sizeof v[0]);
        std::memcpy(s.data(), o.s.data(), b * sizeof s[0]);
    }
    const int16_t* x(int i) const { return v.data() + (size_t) i * cols; }
    const float* sc(int i) const { return s.data() + (size_t) i * (cols / block); }
    void set(int i, const float* in) {
        int16_t* o = v.data() + (size_t) i * cols;
        float* so = s.data() + (size_t) i * (cols / block);
        const __m256 mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
        for (int b = 0; b < cols / block; ++b, in += block, o += block) {
            __m256 m = _mm256_setzero_ps();
            for (int k = 0; k < block; k += 8) m = _mm256_max_ps(m, _mm256_and_ps(mask, _mm256_loadu_ps(in + k)));
            alignas(32) float t[8];
            _mm256_store_ps(t, m);
            float mx = 0.f;
            for (float a : t) mx = std::max(mx, a);
            so[b] = mx / 32767.f;
            const __m256 inv = _mm256_set1_ps(mx > 1e-30f ? 32767.f / mx : 0.f);
            for (int k = 0; k < block; k += 16) {
                const __m256i a = _mm256_cvtps_epi32(_mm256_mul_ps(inv, _mm256_loadu_ps(in + k)));
                const __m256i c = _mm256_cvtps_epi32(_mm256_mul_ps(inv, _mm256_loadu_ps(in + k + 8)));
                _mm256_storeu_si256((__m256i*) (o + k), _mm256_permute4x64_epi64(_mm256_packs_epi32(a, c), 0xD8));
            }
        }
    }
};

static inline float sum8(__m256 a) {
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(_mm_hadd_ps(lo, lo));
}
static inline __m256i wide16(const uint8_t* p) { return _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*) p)); }
static inline __m256i load16(const int16_t* p) { return _mm256_loadu_si256((const __m256i*) p); }

template <int N>
static inline void q8_rows_n(const uint8_t* p, const Act16& A, const int* id, float* out) {
    const int nb = A.cols / 32;
    // two sums, of the even and the odd blocks, for every N: a token's result must not depend on how many it is computed with
    __m256 acc[2][N];
    const int16_t* x[N];
    const float* s[N];
    for (int t = 0; t < N; ++t) { acc[0][t] = acc[1][t] = _mm256_setzero_ps(); x[t] = A.x(id[t]); s[t] = A.sc(id[t]); }
    for (int i = 0; i < nb * 34; i += 64) _mm_prefetch((const char*) p + 4096 + i, _MM_HINT_T0);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* q = p + 34 * b;
        uint16_t h;
        std::memcpy(&h, q, 2);
        const float d = _cvtsh_ss(h);
        const __m256i q0 = wide16(q + 2), q1 = wide16(q + 18);
        for (int t = 0; t < N; ++t) {
            const __m256i m = _mm256_add_epi32(_mm256_madd_epi16(q0, load16(x[t] + 32 * b)), _mm256_madd_epi16(q1, load16(x[t] + 32 * b + 16)));
            const __m256 f = _mm256_cvtepi32_ps(m), sc = _mm256_set1_ps(d * s[t][b]);
            acc[b & 1][t] = _mm256_fmadd_ps(f, sc, acc[b & 1][t]);
        }
    }
    for (int t = 0; t < N; ++t) out[t] = sum8(_mm256_add_ps(acc[0][t], acc[1][t]));
}

template <int N>
static inline void q6_rows_n(const uint8_t* p, const Act16& A, const int* id, float* out) {
    __m256 a0[N], a1[N];
    const int16_t* x[N];
    const float* s[N];
    for (int t = 0; t < N; ++t) { a0[t] = a1[t] = _mm256_setzero_ps(); x[t] = A.x(id[t]); s[t] = A.sc(id[t]); }
    const __m256i m0F = _mm256_set1_epi8(0x0F), m30 = _mm256_set1_epi8(0x30), c32 = _mm256_set1_epi8(32);
    for (int b = 0; b < A.cols / 256; ++b) {
        const uint8_t *ql = p + 210 * b, *qh = ql + 128;
        const __m128i sc = _mm_loadu_si128((const __m128i*) (ql + 192));
        uint16_t hd;
        std::memcpy(&hd, ql + 208, 2);
        const __m256 d = _mm256_set1_ps(_cvtsh_ss(hd));
        alignas(32) float S[N][16];
        const __m256 s0 = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(sc)));
        const __m256 s1 = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(sc, 8))));
        for (int t = 0; t < N; ++t) {
            const __m256 st = _mm256_set1_ps(s[t][b]);
            _mm256_store_ps(S[t], _mm256_mul_ps(st, s0));
            _mm256_store_ps(S[t] + 8, _mm256_mul_ps(st, s1));
        }
        for (int half = 0; half < 2; ++half, ql += 64, qh += 32) {
            const __m256i A0 = _mm256_loadu_si256((const __m256i*) ql), C0 = _mm256_loadu_si256((const __m256i*) (ql + 32)), H = _mm256_loadu_si256((const __m256i*) qh);
            const __m256i q[4] = {
                _mm256_or_si256(_mm256_and_si256(A0, m0F), _mm256_and_si256(_mm256_slli_epi16(H, 4), m30)),
                _mm256_or_si256(_mm256_and_si256(C0, m0F), _mm256_and_si256(_mm256_slli_epi16(H, 2), m30)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(A0, 4), m0F), _mm256_and_si256(H, m30)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(C0, 4), m0F), _mm256_and_si256(_mm256_srli_epi16(H, 2), m30))};
            for (int k = 0; k < 4; ++k) {
                const __m256i v = _mm256_sub_epi8(q[k], c32);
                const __m256i v0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v)), v1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v, 1));
                const int o = 256 * b + 128 * half + 32 * k, g = 8 * half + 2 * k;
                for (int t = 0; t < N; ++t) {
                    a0[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(&S[t][g]), _mm256_cvtepi32_ps(_mm256_madd_epi16(v0, load16(x[t] + o))), a0[t]);
                    a1[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(&S[t][g + 1]), _mm256_cvtepi32_ps(_mm256_madd_epi16(v1, load16(x[t] + o + 16))), a1[t]);
                }
            }
        }
    }
    for (int t = 0; t < N; ++t) out[t] = sum8(_mm256_add_ps(a0[t], a1[t]));
}

// one row against the inputs id[0..n-1] of A
static inline void dot_rows16(bool q6, const uint8_t* p, const Act16& A, const int* id, int n, float* out) {
    for (; n >= 4; n -= 4, id += 4, out += 4) q6 ? q6_rows_n<4>(p, A, id, out) : q8_rows_n<4>(p, A, id, out);
    switch (n) {
        case 3: q6 ? q6_rows_n<3>(p, A, id, out) : q8_rows_n<3>(p, A, id, out); break;
        case 2: q6 ? q6_rows_n<2>(p, A, id, out) : q8_rows_n<2>(p, A, id, out); break;
        case 1: q6 ? q6_rows_n<1>(p, A, id, out) : q8_rows_n<1>(p, A, id, out); break;
        default: break;
    }
}

}  // namespace ae
