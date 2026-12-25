// the prompts' products with 6-bit experts: unpack (src/tc.cuh) and the grouped tensor-core GEMM on random Q6_K and Q8_0
// matrices of Qwen3.8's sizes, against double precision on the CPU.
//   nvcc -O3 -std=c++17 -arch=sm_86 tests/q6_gemm_test.cu -o q6_gemm_test
#include "../src/tc.cuh"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
template <class T> T* dev(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
static double h2d(uint16_t h) { __half x; memcpy(&x, &h, 2); return (double) __half2float(x); }
static uint16_t f2h(float f) { __half x = __float2half(f); uint16_t h; memcpy(&h, &x, 2); return h; }

int main() {
    std::mt19937 g(3);
    int bad = 0;
    for (int type : {6, 8}) for (auto [R, K] : {std::pair<int, int>{640, 2560}, {2560, 768}}) {
        const int G = 24, NT = 200;
        if (type == 8 && K == 768) continue;
        const size_t rb = type == 6 ? (size_t) K / 256 * 210 : (size_t) K / 32 * 34;
        std::vector<uint8_t> raw(G * R * rb);
        for (auto& b : raw) b = (uint8_t) g();
        std::vector<double> W((size_t) G * R * K);
        for (size_t r = 0; r < (size_t) G * R; ++r) {
            uint8_t* p = &raw[r * rb];
            if (type == 6) for (int b = 0; b < K / 256; ++b, p += 210) {
                const uint16_t d = f2h((g() % 50 == 0 ? 0.f : 1.f) * 2e-4f * (1 + (g() % 100) / 30.f));
                memcpy(p + 208, &d, 2);
                if (g() % 8 == 0) p[192 + g() % 16] = 0;
                const uint8_t *ql = p, *qh = p + 128;
                for (int h = 0; h < 2; ++h, ql += 64, qh += 32) for (int l = 0; l < 32; ++l) {
                    const int q[4] = {(ql[l] & 15) | (qh[l] & 3) << 4, (ql[l + 32] & 15) | ((qh[l] >> 2) & 3) << 4, ql[l] >> 4 | ((qh[l] >> 4) & 3) << 4, ql[l + 32] >> 4 | (qh[l] >> 6) << 4};
                    for (int s = 0; s < 4; ++s) W[r * K + 256 * b + 128 * h + 32 * s + l] = h2d(d) * (int8_t) p[192 + 8 * h + 2 * s + l / 16] * (q[s] - 32);
                }
            } else for (int b = 0; b < K / 32; ++b, p += 34) {
                const uint16_t d = f2h((g() % 50 == 0 ? 0.f : 1.f) * 1e-3f * (1 + (g() % 100) / 30.f));
                memcpy(p, &d, 2);
                for (int i = 0; i < 32; ++i) { if ((int8_t) p[2 + i] == -128) p[2 + i] = 1; W[r * K + 32 * b + i] = h2d(d) * (int8_t) p[2 + i]; }
            }
        }
        std::vector<float> xf((size_t) NT * K);
        std::normal_distribution<float> nd;
        for (auto& v : xf) v = nd(g);
        std::vector<__half> x(xf.size());
        for (size_t i = 0; i < x.size(); ++i) x[i] = __float2half(xf[i]);
        const int sper = type == 6 ? 16 : 32;
        uint8_t* draw = dev(raw);
        uint8_t* q; __half* d;
        CK(cudaMalloc(&q, (size_t) G * R * K)); CK(cudaMalloc(&d, (size_t) G * R * (K / sper) * 2));
        std::vector<tc::Unpack> u;
        std::vector<const uint8_t*> wz; std::vector<const __half*> dz;
        for (int z = 0; z < G; ++z) { u.push_back({draw + z * R * rb, q + (size_t) z * R * K, d + (size_t) z * R * (K / sper), nullptr}); wz.push_back(u[z].q); dz.push_back(u[z].d); }
        // random tokens for every matrix; the last ones none
        std::vector<int> cnt(G), off(G), tst(G + 1, 0), list;
        for (int z = 0; z < G; ++z) { cnt[z] = z > 20 ? 0 : 1 + g() % 150; off[z] = list.size(); tst[z + 1] = tst[z] + (cnt[z] + 63) / 64; for (int i = 0; i < cnt[z]; ++i) list.push_back(g() % NT); }
        auto* du = dev(u);
        tc::k_unpack_q6<false><<<1, 256>>>(du, 0, R, K); tc::k_unpack_q8<<<1, 256>>>(du, 0, R, K);
        CK(cudaDeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();
        const int reps = 20;
        for (int i = 0; i < reps; ++i) {
            if (type == 6) tc::k_unpack_q6<false><<<512, 256>>>(du, G, R, K); else tc::k_unpack_q8<<<512, 256>>>(du, G, R, K);
        }
        CK(cudaDeviceSynchronize());
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
        if (type == 6) {   // the same from the planes the token path keeps on a card: every matrix's low bits, high bits, small scales; its fp16 scales apart
            const size_t nb = (size_t) R * (K / 256);
            std::vector<uint8_t> pl(G * nb * 208);
            std::vector<uint16_t> ds(G * nb);
            for (int z = 0; z < G; ++z) for (size_t b = 0; b < nb; ++b) {
                const uint8_t* p = &raw[(z * nb + b) * 210];
                uint8_t* o = &pl[z * nb * 208];
                memcpy(o + 128 * b, p, 128); memcpy(o + 128 * nb + 64 * b, p + 128, 64); memcpy(o + 192 * nb + 16 * b, p + 192, 16); memcpy(&ds[z * nb + b], p + 208, 2);
            }
            uint8_t *dpl = dev(pl), *q2; uint16_t* dds = dev(ds); __half* d2;
            const size_t nq = (size_t) G * R * K, nd = (size_t) G * R * (K / 16);
            CK(cudaMalloc(&q2, nq)); CK(cudaMalloc(&d2, nd * 2));
            std::vector<tc::Unpack> u2;
            for (int z = 0; z < G; ++z) u2.push_back({dpl + z * nb * 208, q2 + (size_t) z * R * K, d2 + (size_t) z * R * (K / 16), reinterpret_cast<const __half*>(dds + z * nb)});
            tc::k_unpack_q6<true><<<512, 256>>>(dev(u2), G, R, K);
            CK(cudaDeviceSynchronize());
            std::vector<uint8_t> h1(nq), h2(nq); std::vector<uint16_t> s1(nd), s2(nd);
            CK(cudaMemcpy(h1.data(), q, nq, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h2.data(), q2, nq, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(s1.data(), d, nd * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(s2.data(), d2, nd * 2, cudaMemcpyDeviceToHost));
            const bool same = h1 == h2 && s1 == s2;
            printf("Q6_K %d x %d from a card's planes: %s\n", R, K, same ? "the same bytes" : "OTHER BYTES");
            bad += !same;
            CK(cudaFree(dpl)); CK(cudaFree(q2)); CK(cudaFree(dds)); CK(cudaFree(d2));
        }
        tc::Args a;
        a.wz = dev(wz); a.dz = dev(dz); a.R = R; a.K = K; a.X = dev(x); a.x_ld = K; a.y_ld = R; a.cnt = dev(cnt); a.off = dev(off); a.tstart = dev(tst); a.G = G;
        // rows of y: the item's place in the list, so every product is kept; x: the list's token
        std::vector<int> rows(list.size());
        std::vector<__half> xl(list.size() * K);
        for (size_t i = 0; i < list.size(); ++i) { rows[i] = i; memcpy(&xl[i * K], &x[(size_t) list[i] * K], K * 2); }
        a.X = dev(xl); a.list = nullptr;
        CK(cudaMalloc(&a.Y, list.size() * R * 4));
        const dim3 grid((R + 127) / 128, tst[G]);
        if (type == 6) tc::gemm_tc<5, 64><<<grid, 256, tc::smem_bytes<5, 64>()>>>(a); else tc::gemm_tc<2, 64><<<grid, 256, tc::smem_bytes<2, 64>()>>>(a);
        CK(cudaDeviceSynchronize());
        std::vector<float> y(list.size() * R);
        CK(cudaMemcpy(y.data(), a.Y, y.size() * 4, cudaMemcpyDeviceToHost));
        double e2 = 0, r2 = 0, worst = 0;
        for (int z = 0; z < G; ++z) for (int i = 0; i < cnt[z]; i += 7) for (int r = 0; r < R; r += 5) {
            const __half* xr = &xl[(size_t) (off[z] + i) * K];
            const double* w = &W[((size_t) z * R + r) * K];
            double s = 0, n = 0;
            for (int k = 0; k < K; ++k) { const double t = w[k] * (double) __half2float(xr[k]); s += t; n += t * t; }
            const double e = y[(size_t) (off[z] + i) * R + r] - s;
            e2 += e * e; r2 += n; worst = std::max(worst, std::fabs(e) / std::sqrt(n + 1e-30));
        }
        const double rel = std::sqrt(e2 / r2);
        printf("Q%d_%s %d x %d: relative error %.2e (worst %.2e); unpack %.2f ms for %.1f MB of file = %.0f GB/s\n", type, type == 6 ? "K" : "0", R, K, rel, worst, ms, raw.size() / 1e6, raw.size() / ms / 1e6);
        if (!(rel < 3e-4)) ++bad;
        CK(cudaFree(draw)); CK(cudaFree(q)); CK(cudaFree(d));
    }
    printf(bad ? "WRONG\n" : "all as in double precision\n");
    return bad;
}
