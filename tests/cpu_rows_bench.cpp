// the CPU's experts on synthetic Q6_K / Q8_0 rows of Qwen3.8's sizes, from the RAM of both sockets, no cards:
//   g++ -O3 -march=native -std=c++17 -pthread tests/cpu_rows_bench.cpp -o cpu_rows_bench && ./cpu_rows_bench [threads on socket 0] [on socket 1] [experts a call] [tokens an expert]
// The threads and their cores are the engine's.  First what the RAM gives (a plain read), then gate/up and down as in a layer.
#include "../src/cpu_dot.h"
#include "../src/shelf.h"
#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <random>
#include <sched.h>
#include <thread>
using namespace ae;
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void pin(int c) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(c, &s); sched_setaffinity(0, sizeof s, &s); }
struct Pool {
    int n; std::vector<std::thread> th; alignas(64) std::atomic<int> gen{0}; alignas(64) std::atomic<int> done{0}; std::atomic<bool> stop{false}; std::function<void(int)> job;
    explicit Pool(const std::vector<int>& c) : n((int) c.size()) {
        for (int t = 0; t < n; ++t) th.emplace_back([this, t, core = c[t]] { pin(core); int seen = 0; for (;;) { while (gen.load(std::memory_order_acquire) == seen) _mm_pause(); if (stop) return; seen = gen; job(t); done.fetch_add(1, std::memory_order_acq_rel); } });
    }
    void start(std::function<void(int)> f) { job = std::move(f); done = 0; gen.fetch_add(1); }
    void wait() { while (done.load(std::memory_order_acquire) < n) _mm_pause(); }
    ~Pool() { stop = true; gen.fetch_add(1); for (auto& t : th) t.join(); }
};
// a layer of a batch as the engine has it: T tokens, each with ~PICK of the CPU's experts; the phases timed.  own: every thread
// reads the inputs from a copy of its own; psum: the tokens' sums are made by the threads too
static void layer(Pool** P, uint8_t** buf, size_t per, int NX, int E, int ff, size_t rg, size_t rd, bool own, bool psum, int STEP, bool steal, bool fixed) {
    const int T = 8, PICK = 4, hf = ff / 2, hn = E / 2, calls = 250;
    std::mt19937 g(3); std::normal_distribution<float> nd;
    std::vector<float> src((size_t) T * E), x((size_t) T * E), hv((size_t) T * 10 * ff), yd((size_t) T * 10 * E), out((size_t) T * E), src2((size_t) T * E);
    for (auto& v : src) v = nd(g) * .5f;
    Act16 X, H; X.size(T, E, true); H.size(T * 10, ff, false);
    struct alignas(64) Next { std::atomic<int64_t> v{0}; }; Next nx[2];
    double ph[6] = {}; long items = 0, exps = 0;
    std::vector<Act16> ox(40), oh(40);
    auto rows = [&](int G, int n, auto&& pre, auto&& f) {
        const int64_t all = (int64_t) G * n; for (auto& q : nx) q.v = 0;
        for (int me = 0; me < 2; ++me) P[me]->start([&, me](int t) { const int id = me * 20 + t; pre(id); if (fixed) { const int TT = P[me]->n; for (int64_t j = all * t / TT; j < all * (t + 1) / TT; ++j) f((int) (j / n), (int) (j % n), me, id); return; } for (int q = 0; q < (steal ? 2 : 1); ++q) { const int p = q ? 1 - me : me; for (int64_t i; (i = nx[p].v.fetch_add(STEP)) < all;) for (int64_t j = i; j < std::min(all, i + STEP); ++j) f((int) (j / n), (int) (j % n), p, id); } });
        for (int me = 0; me < 2; ++me) P[me]->wait();
    };
    double tt = 0;
    for (int k = 0; k < calls; ++k) {
        // (what a card would have written: from another core's view it is new every time)
        P[1]->start([&](int t) { if (!t) std::memcpy(src2.data(), src.data(), src.size() * 4); }); P[1]->wait();
        std::vector<std::vector<int>> pk; std::vector<int> ex; std::vector<std::vector<int>> mine(T);
        for (int i = 0; i < T * PICK; ++i) { size_t e = g() % 8 == 0 && !ex.empty() ? g() % ex.size() : ex.size(); if (e == ex.size()) { ex.push_back(g() % NX); pk.emplace_back(); } const int id = i / PICK * 10 + i % PICK; pk[e].push_back(id); mine[i / PICK].push_back(id); }
        const int G = (int) ex.size(); items += T * PICK; exps += G;
        const double a0 = now();
        std::memcpy(x.data(), src2.data(), x.size() * 4);
        for (int t = 0; t < T; ++t) X.set(t, &x[(size_t) t * E]);
        const double a1 = now();
        rows(G, hf, [&](int id) { if (own) ox[id] = X; }, [&](int e, int r, int p, int id) {
            const Act16& A = own ? ox[id] : X; const uint8_t* q = buf[p] + ex[e] * per; const int n = (int) pk[e].size(); int ids[64]; float a[64], b[64];
            for (int j = 0; j < n; ++j) ids[j] = pk[e][j] / 10;
            dot_rows16(true, q + r * rg, A, ids, n, a); dot_rows16(true, q + (hf + r) * rg, A, ids, n, b);
            for (int j = 0; j < n; ++j) { const float v = a[j] / (1.f + std::exp(-a[j])) * b[j]; hv[(size_t) pk[e][j] * ff + p * hf + r] = std::fabs(v) < 1e6f ? v : 1.f; }
        });
        const double a2 = now();
        for (auto& v : pk) for (int i : v) H.set(i, &hv[(size_t) i * ff]);
        const double a3 = now();
        rows(G, hn, [&](int id) { if (own) oh[id] = H; }, [&](int e, int r, int p, int id) {
            float a[64]; dot_rows16(false, buf[p] + ex[e] * per + 2 * hf * rg + r * rd, own ? oh[id] : H, pk[e].data(), (int) pk[e].size(), a);
            for (size_t j = 0; j < pk[e].size(); ++j) yd[(size_t) pk[e][j] * E + p * hn + r] = a[j];
        });
        const double a4 = now();
        auto sum = [&](int i0, int i1) { for (int t = 0; t < T; ++t) { float* o = &out[(size_t) t * E]; for (int i = i0; i < i1; ++i) o[i] = 0; for (int id : mine[t]) { const float* y = &yd[(size_t) id * E]; for (int i = i0; i < i1; ++i) o[i] += .3f * y[i]; } } };
        if (psum) { for (int me = 0; me < 2; ++me) P[me]->start([&, me](int t) { const int TT = P[me]->n, n = hn / 16; sum(me * hn + n * t / TT * 16, me * hn + n * (t + 1) / TT * 16); }); for (int me = 0; me < 2; ++me) P[me]->wait(); }
        else sum(0, E);
        const double a5 = now();
        ph[0] += a1 - a0; ph[1] += a2 - a1; ph[2] += a3 - a2; ph[3] += a4 - a3; ph[4] += a5 - a4; tt += a5 - a0;
    }
    printf("a layer, 8 tokens, %.1f experts%s%s, %d rows a piece%s: %.0f us (input %.0f, gate/up %.0f, inner values %.0f, down %.0f, sums %.0f), %.0f us an expert\n", (double) exps / calls, own ? ", own copies" : "", psum ? ", sums in parallel" : "", STEP, fixed ? " (fixed shares)" : steal ? "" : ", own socket only",
           tt * 1e3 / calls, ph[0] * 1e3 / calls, ph[1] * 1e3 / calls, ph[2] * 1e3 / calls, ph[3] * 1e3 / calls, ph[4] * 1e3 / calls, tt * 1e3 / exps);
}
int main(int argc, char** argv) {
    const int T0 = argc > 1 ? atoi(argv[1]) : 7, T1 = argc > 2 ? atoi(argv[2]) : 10, cnt = argc > 3 ? atoi(argv[3]) : 24, N = argc > 4 ? atoi(argv[4]) : 1, NX = 900, E = 2560, ff = 640;
    const int hf = ff / 2, hn = E / 2;
    const size_t rg = E / 256 * 210, rd = ff / 32 * 34, per = (2 * hf * rg + hn * rd + 63) / 64 * 64;
    std::vector<int> c0, c1;   // the engine's: socket 0's cores 1-7 (FIRST=33: by their second threads), socket 1's 17-31 (then their second threads)
    const int first = getenv("FIRST") ? atoi(getenv("FIRST")) : 33;
    for (int i = 0; i < T0; ++i) c0.push_back(i < 7 ? first + i : (34 - first) + i - 7);
    for (int i = 0; i < T1; ++i) c1.push_back(i < 15 ? 17 + i : 49 + i - 15);
    Pool P0(c0), P1(c1); Pool* P[2] = {&P0, &P1};
    pin(16);
    uint8_t* buf[2];
    for (int p = 0; p < 2; ++p) {
        buf[p] = socket_memory(per * NX + (2 << 20), p); buf[p] = (uint8_t*) (((uintptr_t) buf[p] + (2 << 20) - 1) >> 21 << 21);
        P[p]->start([&, p](int t) { uint64_t z = t + 100 * p + 1; auto g = [&] { z ^= z << 13; z ^= z >> 7; z ^= z << 17; return (uint32_t) (z >> 16); }; uint32_t* q = (uint32_t*) buf[p]; const size_t w = per * NX / 4; for (size_t i = w * t / P[p]->n; i < w * (t + 1) / P[p]->n; ++i) q[i] = g() & 0x3bff3bff; });
        P[p]->wait();
    }
    std::vector<int64_t> sink(64 * 64);
    auto both = [&](auto f) { const double t = now(); for (int p = 0; p < 2; ++p) P[p]->start([&, p](int i) { f(p, i, P[p]->n); }); for (auto* q : P) q->wait(); return now() - t; };
    for (int one : {0, 1, 2}) {
        const double t = now();
        for (int p = 0; p < 2; ++p) if (one != 1 - p) P[p]->start([&, p](int i) {
            const uint8_t* b = buf[p]; const size_t w = per * NX / 256; __m256i s = _mm256_setzero_si256();
            for (size_t k = w * i / P[p]->n; k < w * (i + 1) / P[p]->n; ++k) { const __m256i* q = (const __m256i*) (b + 256 * k); for (int j = 0; j < 8; ++j) s = _mm256_xor_si256(s, _mm256_loadu_si256(q + j)); }
            alignas(32) int64_t v[4]; _mm256_store_si256((__m256i*) v, s); sink[64 * i + 8 * p] += v[0] ^ v[1] ^ v[2] ^ v[3];
        });
        for (int p = 0; p < 2; ++p) if (one != 1 - p) P[p]->wait();
        printf("plain read, %s: %.1f GB/s\n", one == 0 ? "socket 0" : one == 1 ? "socket 1" : "both", (one == 2 ? 2 : 1) * per * NX / (now() - t) / 1e6);
    }
    layer(P, buf, per, NX, E, ff, rg, rd, false, false, 16, false, true);   // equal shares fixed beforehand
    for (int step : {16, 64, 128, 320}) layer(P, buf, per, NX, E, ff, rg, rd, true, true, step, true, false);
    std::mt19937 g(1); std::normal_distribution<float> nd;
    std::vector<float> x((size_t) N * E), hv((size_t) cnt * N * ff), yd((size_t) cnt * N * E);
    for (auto& v : x) v = nd(g);
    Act16 X, H; X.size(N, E, true); H.size(cnt * N, ff, false);
    for (int i = 0; i < N; ++i) X.set(i, &x[(size_t) i * E]);
    double tg = 0, td = 0, ts = 0; const int calls = std::max(20, 3000 / cnt);
    std::vector<int> id(N); for (int i = 0; i < N; ++i) id[i] = i;
    for (int k = 0; k < calls; ++k) {
        std::vector<int> ex(cnt); for (auto& e : ex) e = g() % NX;
        tg += both([&](int p, int t, int TT) {
            const int64_t tot = (int64_t) cnt * hf; float a[64], b[64];
            for (int64_t i = tot * t / TT; i < tot * (t + 1) / TT; ++i) {
                const uint8_t* q = buf[p] + ex[i / hf] * per; const int r = i % hf;
                dot_rows16(true, q + r * rg, X, id.data(), N, a); dot_rows16(true, q + (hf + r) * rg, X, id.data(), N, b);
                for (int j = 0; j < N; ++j) hv[((i / hf) * N + j) * ff + p * hf + r] = a[j] / (1.f + std::exp(-a[j])) * b[j];
            }
        });
        const double t1 = now();
        for (int i = 0; i < cnt * N; ++i) { for (int j = 0; j < ff; ++j) if (!(std::fabs(hv[(size_t) i * ff + j]) < 1e6f)) hv[(size_t) i * ff + j] = 1.f; H.set(i, &hv[(size_t) i * ff]); }
        ts += now() - t1;
        td += both([&](int p, int t, int TT) {
            const int64_t tot = (int64_t) cnt * hn; float a[64]; int ids[64];
            for (int64_t i = tot * t / TT; i < tot * (t + 1) / TT; ++i) {
                const int e = i / hn, r = i % hn; for (int j = 0; j < N; ++j) ids[j] = e * N + j;
                dot_rows16(false, buf[p] + ex[e] * per + 2 * hf * rg + r * rd, H, ids, N, a);
                for (int j = 0; j < N; ++j) yd[(size_t) ids[j] * E + p * hn + r] = a[j];
            }
        });
    }
    const double gb = 2.0 * calls * cnt / 1e6;
    printf("%d + %d threads, %d experts a layer, %d token(s) each: gate/up %.1f GB/s, down %.1f GB/s, together with the serial part %.1f GB/s, %.0f us an expert (serial %.0f)\n", T0, T1, cnt, N, gb * 2 * hf * rg / tg, gb * hn * rd / td,
           gb * per / (tg + td + ts), (tg + td + ts) * 1e3 / calls / cnt, ts * 1e3 / calls / cnt);
    return (int) (sink[0] & 1) * 0;
}
