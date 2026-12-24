// The Loop adapter's kernels against a plain double-precision version of the trainer's formulas, on the real file:
//   nvcc -O2 -std=c++17 -arch=sm_86 -Isrc -o loop_unit tests/loop_unit.cu && ./loop_unit Qwen4-35B-A3B-Loop.safetensors
// The mixer h += sigmoid(gate) * mix_b(silu(mix_a(rms(m_prev - h) * (1 + norm)))) and a LoRA y += 0.25 * cd * B(A x),
// its rows split over three "cards" the way the engine adds them before the all-reduce, for seven tokens at once (including a partial tile).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <random>
#include <string>
#include <vector>
#include <algorithm>
#define CK(x)                                                                                                   \
    do {                                                                                                        \
        cudaError_t e_ = (x);                                                                                   \
        if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } \
    } while (0)
#include "layer.cuh"
#include "loop.cuh"

using namespace eng;

static std::pair<int64_t, int64_t> split3(int64_t n, int c, int C) {
    const int64_t base = n / C, rem = n % C;
    const int64_t start = c * base + std::min<int64_t>(c, rem);
    return {start, base + (c < rem ? 1 : 0)};
}

// the file's raw tensors, read again here (not through Loop::load)
struct File {
    js::Value H;
    std::vector<char> data;
    uint64_t data0 = 0;
    std::vector<double> get(const std::string& n) {
        const js::Value& t = H[n];
        const uint64_t a = (uint64_t) t["data_offsets"].a.at(0).integer(), b = (uint64_t) t["data_offsets"].a.at(1).integer();
        std::vector<double> v((b - a) / 2);
        for (size_t i = 0; i < v.size(); ++i) {
            uint16_t u;
            std::memcpy(&u, data.data() + data0 + a + 2 * i, 2);
            const uint32_t w = (uint32_t) u << 16;
            float f;
            std::memcpy(&f, &w, 4);
            v[i] = f;
        }
        return v;
    }
};

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: loop_unit FILE.safetensors\n"); return 2; }
    const int E = 2048, HC = 4, HD = E * HC, NT = 7, C = 3;
    Loop L;
    std::string err;
    if (!L.load(argv[1], "universal", 2, 40, E, HC, 1, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    std::printf("%s\n", L.summary.c_str());
    File F;
    {
        FILE* f = std::fopen(argv[1], "rb");
        std::fseek(f, 0, SEEK_END);
        F.data.resize(std::ftell(f));
        std::fseek(f, 0, SEEK_SET);
        if (std::fread(F.data.data(), 1, F.data.size(), f) != F.data.size()) return 1;
        std::fclose(f);
        uint64_t hn;
        std::memcpy(&hn, F.data.data(), 8);
        std::string perr;
        js::parse(std::string(F.data.data() + 8, hn), F.H, &perr);
        F.data0 = 8 + hn;
    }
    std::mt19937 rng(7);
    std::normal_distribution<double> nd(0.0, 1.0);
    // inputs: the streams h (scale ~ the model's), m_prev = h + a change, a block input x, a partial y
    std::vector<float> h((size_t) NT * HD), m((size_t) NT * HD), x((size_t) NT * E), y((size_t) NT * E);
    for (auto& v : h) v = (float) (3.0 * nd(rng));
    for (size_t i = 0; i < m.size(); ++i) m[i] = h[i] + (float) (0.7 * nd(rng));
    for (auto& v : x) v = (float) nd(rng);
    for (auto& v : y) v = (float) (0.5 * nd(rng));
    float *dh, *dm, *ddn, *dt, *dx, *dy;
    CK(cudaMalloc(&dh, h.size() * 4)); CK(cudaMalloc(&dm, m.size() * 4)); CK(cudaMalloc(&ddn, h.size() * 4));
    CK(cudaMalloc(&dt, NT * 256 * 4)); CK(cudaMalloc(&dx, x.size() * 4)); CK(cudaMalloc(&dy, y.size() * 4));
    CK(cudaMemcpy(dm, m.data(), m.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    int* dnb;
    Step* dst;
    CK(cudaMalloc(&dnb, 4)); CK(cudaMalloc(&dst, NT * sizeof(Step)));
    const int nb = NT;
    CK(cudaMemcpy(dnb, &nb, 4, cudaMemcpyHostToDevice));
    std::vector<Step> sts(NT);
    std::memset(sts.data(), 0, NT * sizeof(Step));
    sts[1].closed = 1;   // token 1 after </think>
    CK(cudaMemcpy(dst, sts.data(), NT * sizeof(Step), cudaMemcpyHostToDevice));
    double worst = 0;
    // the error of the change the kernel made (got - base) against the reference change (want - base)
    auto rel = [&](const std::vector<float>& got, const std::vector<double>& want, const std::vector<float>& base, const char* what) {
        double num = 0, den = 0, b2 = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double dg = (double) got[i] - base[i], dw = want[i] - base[i];
            num += (dg - dw) * (dg - dw); den += dw * dw; b2 += (double) base[i] * base[i];
        }
        const double r = std::sqrt(num / std::max(den, 1e-30));
        worst = std::max(worst, r);
        std::printf("%-34s change |d|/|base| %.3e, its relative error %.2e\n", what, std::sqrt(den / b2), r);
    };
    const LoopCardW& w = L.dev[0];
    for (int li : {12, 19, 27}) {
        const int i = li - L.cs;
        // the engine's loop_mix(), the same launches
        CK(cudaMemcpy(dh, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        k_loop_norm<<<NT, 256>>>(dh, dm, w.w1[i], ddn, HD, 1e-6f, dnb);
        k_lr_a<<<dim3((L.r_mix + 7) / 8, NT), 256>>>(ddn, HD, w.ma[i], L.r_mix, HD, dt, 256, 1, dnb);
        k_lr_b<<<dim3((HD + 7) / 8, NT), 256>>>(dt, 256, w.mb[i], L.r_mix, 0, HD, dh, HD, 1.f, -1.f, dst, w.g[i], dnb);
        std::vector<float> got(h.size());
        CK(cudaMemcpy(got.data(), dh, got.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(dh, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        loop_batch(nullptr, NT, dnb, ddn, w.ma[i], w.mb[i], HD, L.r_mix, dt, dh, 1.f, -1.f, dst, w.g[i]);
        std::vector<float> batched(got.size());
        CK(cudaMemcpy(batched.data(), dh, got.size() * 4, cudaMemcpyDeviceToHost));
        if (std::memcmp(got.data(), batched.data(), got.size() * 4)) { std::fprintf(stderr, "mixer batch differs at %d\n", li); return 1; }
        const std::string p = "mixers." + std::to_string(li) + ".";
        const auto nw = F.get(p + "norm.weight"), ma = F.get(p + "mix_a.weight"), mb = F.get(p + "mix_b.weight"), gt = F.get(p + "gate.weight");
        const int R = (int) ma.size() / HD;
        std::vector<double> want(h.size());
        for (int t = 0; t < NT; ++t) {
            std::vector<double> d(HD), u(R);
            double ss = 0;
            for (int j = 0; j < HD; ++j) { d[j] = (double) m[t * HD + j] - h[t * HD + j]; ss += d[j] * d[j]; }
            const double inv = 1.0 / std::sqrt(ss / HD + 1e-6);
            for (int j = 0; j < HD; ++j) d[j] = d[j] * inv * (1.0 + nw[j]);
            for (int r = 0; r < R; ++r) {
                double a = 0;
                for (int j = 0; j < HD; ++j) a += ma[(size_t) r * HD + j] * d[j];
                u[r] = a / (1.0 + std::exp(-a));
            }
            for (int j = 0; j < HD; ++j) {
                double a = 0;
                for (int r = 0; r < R; ++r) a += mb[(size_t) j * R + r] * u[r];
                want[t * HD + j] = h[t * HD + j] + 1.0 / (1.0 + std::exp(-gt[j])) * a;
            }
        }
        rel(got, want, h, ("mixer, layer " + std::to_string(li)).c_str());
    }
    // LoRAs: a core one (pass 1), a coda one (gated by cd after </think>)
    struct Case { int l, pass, kind; const char* name; };
    for (Case cs : {Case{15, 1, 0, "core_lora.pass_1.15.attn"}, Case{20, 1, 1, "core_lora.pass_1.20.mlp"}, Case{30, 0, 0, "coda_lora.universal.30.attn"},
                    Case{39, 0, 1, "coda_lora.universal.39.mlp"}}) {
        const int li = L.lora(cs.l, cs.pass, cs.kind);
        CK(cudaMemset(dy, 0, y.size() * 4));
        std::vector<float> acc(y);
        // three cards: each computes t = A x, adds its rows of B t to its own partial; the all-reduce sums the partials
        const float cdv = L.is_coda(cs.l) ? L.cd[cs.l - L.ce] : -1.f;
        for (int c = 0; c < C; ++c) {
            CK(cudaMemset(dy, 0, y.size() * 4));
            k_lr_a<<<dim3((L.rank + 7) / 8, NT), 256>>>(dx, E, w.a[li], L.rank, E, dt, 256, 0, dnb);
            auto [r0, rn] = split3(E, c, C);
            k_lr_b<<<dim3((unsigned) ((rn + 7) / 8), NT), 256>>>(dt, 256, w.b[li], L.rank, (int) r0, (int) rn, dy, E, Loop::kScale, cdv, dst, nullptr, dnb);
            std::vector<float> part(y.size());
            CK(cudaMemcpy(part.data(), dy, part.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t q = 0; q < acc.size(); ++q) acc[q] += part[q];
        }
        // Compare the whole projection, including its residual addition, before the decode's all-reduce.
        std::vector<float> single(y.size()), batched(y.size());
        CK(cudaMemcpy(dy, y.data(), y.size() * 4, cudaMemcpyHostToDevice));
        k_lr_b<<<dim3((E + 7) / 8, NT), 256>>>(dt, 256, w.b[li], L.rank, 0, E, dy, E, Loop::kScale, cdv, dst, nullptr, dnb);
        CK(cudaMemcpy(single.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(dy, y.data(), y.size() * 4, cudaMemcpyHostToDevice));
        loop_batch(nullptr, NT, dnb, dx, w.a[li], w.b[li], E, L.rank, dt, dy, Loop::kScale, cdv, dst, nullptr);
        CK(cudaMemcpy(batched.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
        if (std::memcmp(single.data(), batched.data(), y.size() * 4)) { std::fprintf(stderr, "LoRA batch differs at %d\n", li); return 1; }
        const std::string b = cs.name;
        const auto A = F.get(b + "_a.weight"), B = F.get(b + "_b.weight");
        const int R = (int) A.size() / E;
        const double cdd = L.is_coda(cs.l) ? std::min(1.0, std::max(0.0, F.get("meta.cd_omega")[cs.l - L.ce])) : 1.0;
        std::vector<double> want(y.size());
        for (int t = 0; t < NT; ++t) {
            std::vector<double> u(R);
            for (int r = 0; r < R; ++r) { double a = 0; for (int j = 0; j < E; ++j) a += A[(size_t) r * E + j] * x[t * E + j]; u[r] = a; }
            const double s = 0.25 * (L.is_coda(cs.l) && sts[t].closed ? cdd : 1.0);
            for (int o = 0; o < E; ++o) { double a = 0; for (int r = 0; r < R; ++r) a += B[(size_t) o * R + r] * u[r]; want[t * E + o] = y[t * E + o] + s * a; }
        }
        rel(acc, want, y, cs.name);
    }
    std::printf("%s (worst relative error %.2e)\n", worst < 1e-3 ? "PASS" : "FAIL", worst);
    return worst < 1e-3 ? 0 : 1;
}
