// autumn-engine: long prompts of a model whose experts do not all fit on the cards, thousands of tokens at a time.
//
// The batched path (Engine::prefill) has the CPU compute the experts beside the cards, which sets its pace.  With thousands
// of tokens at once most experts are picked by many of them, and then it is quicker to bring the expert to a card:
//  - a chunk goes through the layers one by one.  The parts of a layer before its routed experts run as in the batched path,
//    on all cards together (Engine::batch_front), a batch of the chunk's rows at a time;
//  - then the routing of the whole chunk is known.  Every card computes the experts it holds, for all their tokens, and
//    its share of the others, which stream over its bus from RAM (or from the SSD through RAM) a few at a time.  The
//    products are tensor-core GEMMs (tc.cuh) on the file's own integers and scales;
//  - an expert that only a few tokens picked is not worth its trip: the CPU computes it meanwhile.
// Who computes an expert follows from the counts alone, and sums are made in a fixed order: the numbers are the same
// wherever the experts lie (--load-mode).
#pragma once
#include "engine.cuh"
#include "tc.cuh"
#include "copy_pool.h"

#include <array>

namespace eng {

// rows tok[i] of x, one after the other
__global__ void k_take_rows(const float* __restrict__ x, int E, const int* __restrict__ tok, int n, float* __restrict__ out) {
    const float* r = x + (size_t) tok[blockIdx.y] * E;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < E; i += gridDim.x * blockDim.x) out[(size_t) blockIdx.y * E + i] = r[i];
}
// row i of x into row tok[i] of y
__global__ void k_give_rows(const float* __restrict__ x, int E, const int* __restrict__ tok, int n, float* __restrict__ y) {
    float* r = y + (size_t) tok[blockIdx.y] * E;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < E; i += gridDim.x * blockDim.x) r[i] += x[(size_t) blockIdx.y * E + i];
}
// a group's results to their tokens: row tok[u] of y gets items ts[u] .. ts[u + 1], each by its pick's weight, in pick order
__global__ void k_moe_add(const float* __restrict__ dy, const int* __restrict__ tok, const int* __restrict__ ts, const int* __restrict__ item,
                          const int* __restrict__ pick, const float* __restrict__ w, int E, float* __restrict__ y) {
    const int u = blockIdx.y, a = ts[u], b = ts[u + 1];
    float* r = y + (size_t) tok[u] * E;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < E; i += gridDim.x * blockDim.x) {
        float v = 0.f;
        for (int j = a; j < b; ++j) v += w[pick[j]] * dy[(size_t) item[j] * E + i];
        r[i] += v;
    }
}

struct Stream {
    Engine& e;
    const Hp& h;
    static constexpr int W = 8, RB = 3;   // experts a group; groups under way over a bus
    int N = 4096;                         // tokens a chunk (AE_STREAM_CHUNK)
    int I = 4096;                         // picks a group, at most
    int min_tokens = 48;                  // shorter prompts: the batched path (AE_STREAM_MIN)
    bool ready = false, timing = std::getenv("AE_STREAM_VERBOSE") != nullptr;
    // what an expert costs (ms), to share the work out: over a bus; a pick on a card; on the CPU, by itself and a pick of it
    double t_bus = 0.42, t_pick = 0.0025, t_cpu = 0.02, t_cpick = 0.035;
    size_t eb = 0;                        // the bytes of the largest expert, as in the file

    struct Dev {
        cudaStream_t cs = nullptr;
        // a chunk's rows
        float *res = nullptr, *blk = nullptr, *lo2 = nullptr, *inj2 = nullptr, *mixed = nullptr, *part = nullptr, *wts = nullptr, *anc = nullptr, *mpv = nullptr;
        __half* xh = nullptr;
        int *ids = nullptr, *none = nullptr;
        uint8_t* bst = nullptr;
        // the experts of a group: their integers and scales, the picks' inner values and results
        uint8_t* q = nullptr;
        __half* d = nullptr;
        float *gy = nullptr, *uy = nullptr, *dy = nullptr;
        __half* hh = nullptr;
        // the experts on their way: RB groups in pinned RAM, the same on the card
        uint8_t *ring_h = nullptr, *ring = nullptr;
        cudaEvent_t up[RB][W] = {}, used[RB] = {};
        std::atomic<long> fed{0}, launched{0};   // streamed groups whose copies are queued; whose work is queued
        std::atomic<int> through{0};             // steps whose plan the feeder has left
        // a layer's lists
        uint8_t *blob = nullptr, *blob_h[RB] = {};
        cudaEvent_t blob_ev[RB] = {};
        // the CPU's rows (card 0)
        float *cx = nullptr;
        double t_wait = 0, t_front = 0, t_ffn = 0;
    };
    std::vector<std::unique_ptr<Dev>> D;
    size_t blob_bytes = 0, vram = 0, pinned = 0;
    float *emb_h = nullptr, *ple_h = nullptr, *wts_h = nullptr, *cx_h = nullptr, *cy_h = nullptr;
    int* ids_h = nullptr;
    uint8_t* bst_h = nullptr;
    cudaEvent_t ids_ev = nullptr, cx_ev = nullptr;

    // a group: experts a .. b - 1 of its card's list
    struct Group { int a = 0, b = 0, items = 0; bool bus = false; long seq = 0; };
    struct Plan {
        std::vector<int> cnt, off, order;                  // by expert: its picks order[off .. off + cnt), ascending
        std::vector<Engine::At> at;                        // by expert: its rows in RAM
        std::vector<std::unique_ptr<PieceReader::Batch>> came;
        std::vector<int> ex[3];
        std::vector<Group> gr[3];
        int n_bus = 0, n_cpu = 0;
        long cpu_picks = 0;
        std::vector<int> ctok, cids;                       // the CPU's tokens; their picks (-1: not the CPU's)
        std::vector<float> cw;
        std::vector<char> late;                            // by expert: it is being read from the SSD
    };
    static constexpr int PR = 3;
    Plan plan[PR];
    std::atomic<int> planned{0}, cpu_go{0}, cpu_done{0};
    std::atomic<bool> stop{false};
    std::vector<std::array<long, 3>> first_seq;

    // ---- copies from the experts' places to the pinned ring ---------------------------------------------------------
    ae::CopyPool copiers;
    void put_jobs(int l, const Engine::At& at, uint8_t* to, std::atomic<int>* left) {
        const int P = e.cpu.parts;
        const size_t gn = (size_t) (h.ff / P) * e.cpu.tg[l]->row_bytes(), dn = (size_t) (h.E / P) * e.cpu.td[l]->row_bytes();
        std::vector<ae::CopyPool::Job> v[2];
        for (int p = 0; p < P; ++p)
            for (int i = 0; i < 3; ++i) {
                const size_t n = i == 2 ? dn : gn;
                uint8_t* t = to + (size_t) p * (2 * gn + dn) + (size_t) i * gn;
                ae::CopyPool::split(v[P == 2 ? p : 1], t, at.m[i][p], n, left);
            }
        copiers.put(v, left);
    }

    explicit Stream(Engine& en) : e(en), h(en.h) {}

    // the cards' and the host's buffers: before the experts are placed (Engine::before_place), so that they get the rest
    bool alloc() {
        if (const char* v = std::getenv("AE_STREAM_CHUNK")) N = std::max(e.MB, std::atoi(v));
        if (const char* v = std::getenv("AE_STREAM_MIN")) min_tokens = std::max(2, std::atoi(v));
        if (const char* v = std::getenv("AE_STREAM_COSTS")) std::sscanf(v, "%lf,%lf,%lf,%lf", &t_bus, &t_pick, &t_cpu, &t_cpick);
        N = (N + e.MB - 1) / e.MB * e.MB;
        I = std::max(I, N);
        size_t w = 0;
        for (int l = 0; l < h.n_layer; ++l) {
            const Tensor *g = e.T(l, "ffn_gate_exps.weight"), *u = e.T(l, "ffn_up_exps.weight"), *d = e.T(l, "ffn_down_exps.weight");
            for (const Tensor* t : {g, u, d}) if (!t || (t->type != T_Q8_0 && t->type != T_Q6_K)) return false;
            if (g->type != u->type || h.E % 256 || h.ff % 32 || (d->type == T_Q6_K && h.ff % 256)) return false;
            eb = std::max(eb, 2 * (size_t) h.ff * g->row_bytes() + (size_t) h.E * d->row_bytes());
        }
        eb = (eb + 4095) / 4096 * 4096;
        w = (size_t) 3 * h.ff * h.E;
        const size_t n = (size_t) N, E = h.E, HD = h.HD, K = h.k, it = (size_t) I;
        blob_bytes = n * K * 4 * 5 + (size_t) (h.n_expert + 8) * 512 + ((size_t) 1 << 20);
        const size_t sub = 16 + (size_t) e.MB * sizeof(Step);
        int ldl = 1, ldi = 1;
        for (auto& k : e.cards) { ldl = std::max(ldl, k.ld_lo); ldi = std::max(ldi, k.ld_inj); }
        size_t free0 = 0, free1 = 0, tot = 0;
        for (int c = 0; c < e.C; ++c) {
            D.push_back(std::make_unique<Dev>());
            Dev& d = *D[c];
            CK(cudaSetDevice(c));
            CK(cudaMemGetInfo(&free0, &tot));
            CK(cudaStreamCreateWithFlags(&d.cs, cudaStreamNonBlocking));
            d.res = dalloc<float>(n * HD); d.blk = dalloc<float>(n * E); d.lo2 = dalloc<float>(n * ldl); d.inj2 = dalloc<float>(n * ldi);
            d.mixed = dalloc<float>(n * E); d.part = dalloc<float>(n * E); d.wts = dalloc<float>(n * K); d.ids = dalloc<int>(n * K);
            if (e.loop) { d.anc = dalloc<float>(n * HD); d.mpv = dalloc<float>(n * HD); }
            d.xh = dalloc<__half>(n * E);
            d.none = dalloc<int>((size_t) e.MB * K);
            CK(cudaMemset(d.none, 0xff, (size_t) e.MB * K * 4));
            d.bst = dalloc<uint8_t>(n / e.MB * sub);
            d.q = dalloc<uint8_t>(W * w); d.d = dalloc<__half>(W * w / 16);
            d.gy = dalloc<float>(it * h.ff); d.uy = dalloc<float>(it * h.ff); d.hh = dalloc<__half>(it * h.ff); d.dy = dalloc<float>(it * E);
            d.ring = dalloc<uint8_t>((size_t) RB * W * eb);
            d.blob = dalloc<uint8_t>(blob_bytes);
            if (c == 0) d.cx = dalloc<float>(n * E);
            CK(cudaHostAlloc(&d.ring_h, (size_t) RB * W * eb, cudaHostAllocPortable));
            for (int b = 0; b < RB; ++b) {
                CK(cudaHostAlloc(&d.blob_h[b], blob_bytes, cudaHostAllocPortable));
                CK(cudaEventCreateWithFlags(&d.blob_ev[b], cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&d.used[b], cudaEventDisableTiming));
                for (int j = 0; j < W; ++j) CK(cudaEventCreateWithFlags(&d.up[b][j], cudaEventDisableTiming));
            }
            pinned += (size_t) RB * (W * eb + blob_bytes);
            CK(cudaMemGetInfo(&free1, &tot));
            vram = std::max(vram, free0 - free1);
        }
        CK(cudaSetDevice(0));
        CK(cudaEventCreateWithFlags(&ids_ev, cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&cx_ev, cudaEventDisableTiming));
        CK(cudaHostAlloc(&emb_h, n * E * 4, cudaHostAllocPortable)); CK(cudaHostAlloc(&ple_h, n * E * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc(&cx_h, n * E * 4, cudaHostAllocPortable)); CK(cudaHostAlloc(&cy_h, n * E * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc(&ids_h, n * K * 4, cudaHostAllocPortable)); CK(cudaHostAlloc(&wts_h, n * K * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc(&bst_h, n / e.MB * sub, cudaHostAllocPortable));
        pinned += 4 * n * E * 4 + 2 * n * K * 4;
        for (auto& p : plan) { p.at.resize(h.n_expert); p.late.resize(h.n_expert); for (int x = 0; x < h.n_expert; ++x) p.came.push_back(std::make_unique<PieceReader::Batch>()); }
        // on cores that the CPU experts' threads leave alone while a prompt runs (Crew::only in run())
        copiers.start({{1, 27}, {1, 28}, {1, 29}, {1, 30}, {1, 31}, {0, 1}, {0, 2}, {0, 3}, {0, 4}, {0, 5}});
        ready = true;
        return true;
    }

    // worth its memory: the experts do not all fit on the cards, and the layer-split prefill (lp.cuh), which is quicker but
    // needs Q8_0 experts and a second copy of them in RAM, cannot be used
    static bool wanted(const Engine& e, size_t lp_ram) {
        if (const char* v = std::getenv("AE_STREAM")) return std::atoi(v) != 0;
        size_t all = 0, room = 0;
        bool q8 = true;
        for (int l = 0; l < e.h.n_layer; ++l)
            for (const char* nm : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"})
                if (const Tensor* t = e.T(l, nm)) { all += t->nbytes; q8 &= t->type == T_Q8_0; }
        for (int c = 0; c < e.C; ++c) { size_t fr = 0, tot = 0; CK(cudaSetDevice(c)); CK(cudaMemGetInfo(&fr, &tot)); room += fr; }
        if (all < room) return false;
        if (!q8) return true;
        const size_t avail = Engine::mem_info("MemAvailable:");
        return e.ram_budget > 0 || e.load_mode == "dio" || e.load_mode == "mmap" || e.load_mode == "mmap+mlock" || avail < all + lp_ram + ((size_t) 24 << 30);
    }

    static void spin(const std::function<bool()>& f) { for (long s = 0; !f(); ++s) { if (s > 4000) std::this_thread::yield(); else _mm_pause(); } }

    // ---- a layer's plan ---------------------------------------------------------------------------------------------
    // from the chunk's routing: who computes which expert, in which order; the experts beside the cards are asked for
    void make_plan(Plan& p, int l, int n, std::array<long, 3>& seq) {
        const int K = h.k, X = h.n_expert, C = e.C;
        p.cnt.assign(X, 0); p.off.assign(X + 1, 0); p.order.resize((size_t) n * K);
        // a token picks an expert once. When a model's numbers are not finite its picks can be anything: some that are
        // allowed, then (its weights stay as they are, so its results are not finite either, as in the batched path).
        // An expert's picks never exceed the tokens, so they always fit in a group (I >= N)
        for (int t = 0; t < n; ++t) {
            int* id = ids_h + (size_t) t * K;
            bool good = true;
            for (int j = 0; j < K && good; ++j) {
                good = id[j] >= 0 && id[j] < X;
                for (int i = 0; i < j && good; ++i) good = id[i] != id[j];
            }
            if (!good) for (int j = 0; j < K; ++j) id[j] = j;
        }
        for (int i = 0; i < n * K; ++i) ++p.cnt[ids_h[i]];
        for (int x = 0; x < X; ++x) p.off[x + 1] = p.off[x] + p.cnt[x];
        std::vector<int> at(p.off.begin(), p.off.end() - 1);
        for (int i = 0; i < n * K; ++i) p.order[at[ids_h[i]]++] = i;
        const auto& own = e.owner[l];
        std::vector<int> side;   // beside the cards, the most picked first
        double bus[3] = {}, work[3] = {};
        for (int c = 0; c < C; ++c) { p.ex[c].clear(); p.gr[c].clear(); }
        for (int x = 0; x < X; ++x) {
            if (!p.cnt[x]) continue;
            if (own[x] < 3) { p.ex[own[x]].push_back(x); work[own[x]] += t_pick * p.cnt[x]; }
            else side.push_back(x);
        }
        std::stable_sort(side.begin(), side.end(), [&](int a, int b) { return p.cnt[a] > p.cnt[b]; });
        // the least picked ones are the CPU's, as many as it does in the time the others take over the busses
        int nb = (int) side.size();
        double cpu = 0;
        while (nb > 0) {
            const double more = cpu + t_cpu + t_cpick * p.cnt[side[nb - 1]];
            if (more > t_bus * ((nb - 1 + C - 1) / C) && more > 0.5) break;
            cpu = more;
            --nb;
        }
        p.n_bus = nb; p.n_cpu = (int) side.size() - nb;
        const std::vector<int> bused(side.begin(), side.begin() + nb), cpud(side.begin() + nb, side.end());
        int on[3];
        for (int c = 0; c < C; ++c) on[c] = (int) p.ex[c].size();
        for (int x : bused) {
            int best = 0;
            double bt = 1e300;
            for (int c = 0; c < C; ++c) {
                const double t = std::max(bus[c] + t_bus, work[c] + t_pick * p.cnt[x]) + 0.05 * bus[c];
                if (t < bt - 1e-9) { bt = t; best = c; }
            }
            p.ex[best].push_back(x); bus[best] += t_bus; work[best] += t_pick * p.cnt[x];
        }
        for (int c = 0; c < C; ++c) {
            for (int i = 0; i < (int) p.ex[c].size();) {
                Group g;
                g.a = i; g.bus = i >= on[c];
                const int end = g.bus ? (int) p.ex[c].size() : on[c];
                do g.items += p.cnt[p.ex[c][i++]]; while (i < end && i - g.a < W && g.items + p.cnt[p.ex[c][i]] <= I);
                g.b = i;
                if (g.bus) g.seq = seq[c]++;
                p.gr[c].push_back(g);
            }
        }
        // the CPU's tokens and picks
        p.ctok.clear(); p.cpu_picks = 0;
        if (!cpud.empty()) {
            std::vector<char> mine(X, 0);
            for (int x : cpud) { mine[x] = 1; p.cpu_picks += p.cnt[x]; }
            p.cids.clear(); p.cw.clear();
            for (int t = 0; t < n; ++t) {
                bool any = false;
                for (int j = 0; j < K; ++j) any |= mine[ids_h[t * K + j]] != 0;
                if (!any) continue;
                p.ctok.push_back(t);
                for (int j = 0; j < K; ++j) { const int x = ids_h[t * K + j]; p.cids.push_back(mine[x] ? x : -1); p.cw.push_back(wts_h[t * K + j]); }
            }
        }
        // the profile, and the experts beside the cards: where they are, or on their way from the SSD
        for (int x = 0; x < X; ++x) {
            e.note_pick(l, x, p.cnt[x]); e.picks += p.cnt[x]; e.own_picks[own[x]] += p.cnt[x];
            if (own[x] == 3) e.cpu_picks += p.cnt[x];
        }
        std::vector<int> num;
        for (int x : side) num.push_back(p.cnt[x]);
        e.need_each(l, side, num, n, p.at, p.came, p.late);
    }

    // ---- the experts over a card's bus ------------------------------------------------------------------------------
    // the streamed groups of card c, step by step: copied to the pinned ring, queued on the bus as each is there
    void feeder(int c, int steps) {
        CK(cudaSetDevice(c));
        Dev& d = *D[c];
        struct Fly { std::atomic<int> left{0}; bool asked = false; };
        std::vector<Fly> fly(W);
        for (int si = 0; si < steps; ++si) {
            spin([&] { return planned.load(std::memory_order_acquire) > si; });
            Plan& p = plan[si % PR];
            const int l = step_layer(si);
            for (const Group& g : p.gr[c]) {
                if (!g.bus) continue;
                const int b = (int) (g.seq % RB), n = g.b - g.a;
                spin([&] { return d.launched.load(std::memory_order_acquire) >= g.seq - RB + 1; });
                if (g.seq >= RB) {
                    CK(cudaStreamWaitEvent(d.cs, d.used[b], 0));   // the card is done with the slots
                    for (int j = 0; j < W; ++j) CK(cudaEventSynchronize(d.up[b][j]));   // and the bus with the pinned ones
                }
                for (int j = 0; j < n; ++j) fly[j].asked = false;
                int asked = 0;
                for (int j = 0; j < n; ++j) {
                    // every expert that is in RAM is copied at once; one that is being read, when it is here
                    for (; asked < n && (asked <= j || !p.late[p.ex[c][g.a + asked]]); ++asked) {
                        const int x = p.ex[c][g.a + asked];
                        if (p.late[x]) e.rd->wait(*p.came[x]);
                        put_jobs(l, p.at[x], d.ring_h + ((size_t) b * W + asked) * eb, &fly[asked].left);
                    }
                    spin([&] { return fly[j].left.load(std::memory_order_acquire) == 0; });
                    const size_t o = ((size_t) b * W + j) * eb;
                    CK(cudaMemcpyAsync(d.ring + o, d.ring_h + o, e.expert_file_bytes(l), cudaMemcpyHostToDevice, d.cs));
                    CK(cudaEventRecord(d.up[b][j], d.cs));
                }
                d.fed.store(g.seq + 1, std::memory_order_release);
            }
            d.through.store(si + 1, std::memory_order_release);
        }
    }

    // ---- the CPU's experts ------------------------------------------------------------------------------------------
    double cpu_ms = 0;
    void cpu_side(int steps) {
        pin_core(16);
        for (int si = 0; si < steps; ++si) {
            spin([&] { return cpu_go.load(std::memory_order_acquire) > si; });
            Plan& p = plan[si % PR];
            const int nt = (int) p.ctok.size(), l = step_layer(si);
            if (nt) {
                CK(cudaEventSynchronize(cx_ev));
                const double t = now_ms();
                for (int x = 0; x < h.n_expert; ++x) if (p.late[x]) e.rd->wait(*p.came[x]);
                e.cb_x.resize((size_t) std::max(nt, e.MB) * h.E);
                std::memcpy(e.cb_x.data(), cx_h, (size_t) nt * h.E * 4);
                e.cpu_b_experts += e.cpu_rows(l, nt, p.cids.data(), p.cw.data(), &p.at);
                std::memcpy(cy_h, e.cb_out.data(), (size_t) nt * h.E * 4);
                cpu_ms += now_ms() - t;
                ++e.cpu_b_calls;
            }
            cpu_done.store(si + 1, std::memory_order_release);
        }
    }

    // ---- a card -----------------------------------------------------------------------------------------------------
    std::vector<std::pair<int, int>> sc;   // the steps of a chunk
    int step_layer(int si) const { return sc[(size_t) si % sc.size()].first; }

    // the lists of a layer's groups for card c, in the pinned blob and as the card will see them
    struct Lists { int *cnt, *off, *tst, *list, *utok, *uts, *uitem, *upick; const uint8_t** wz[3]; const __half** dz[3]; tc::Unpack *gu, *dn; int nu = 0, n_gu = 0, n_dn = 0, tiles = 0; };
    size_t lists(int c, const LayerC& L, int l, const Plan& p, uint8_t* host, uint8_t* dev, std::vector<Lists>& out) {
        Dev& d = *D[c];
        const int K = h.k, P = e.cpu.parts, E = h.E, ff = h.ff;
        const bool q6g = e.cpu.tg[l]->type == T_Q6_K, q6d = e.cpu.td[l]->type == T_Q6_K;
        const size_t gn = (size_t) (ff / P) * e.cpu.tg[l]->row_bytes(), dn = (size_t) (E / P) * e.cpu.td[l]->row_bytes();
        const size_t mw = (size_t) ff * E;
        size_t o = 0;
        out.clear();
        std::vector<std::pair<int, int>> bytok;   // (pick, item)
        for (const Group& g : p.gr[c]) {
            Lists x{};
            auto get = [&](auto*& q, size_t n) -> std::remove_reference_t<decltype(q)> {
                using T = std::remove_reference_t<decltype(*q)>;
                o = (o + 15) / 16 * 16;
                T* ho = reinterpret_cast<T*>(host + o);
                q = reinterpret_cast<T*>(dev + o);
                o += n * sizeof(T);
                if (o > blob_bytes) { std::fprintf(stderr, "stream: a layer's lists take more than %zu bytes\n", blob_bytes); std::exit(1); }
                return ho;
            };
            const int G = g.b - g.a;
            int *cnt = get(x.cnt, G), *off = get(x.off, G), *tst = get(x.tst, G + 1), *list = get(x.list, g.items);
            bytok.clear();
            int it = 0;
            tst[0] = 0;
            for (int z = 0; z < G; ++z) {
                const int ex = p.ex[c][g.a + z];
                cnt[z] = p.cnt[ex]; off[z] = it; tst[z + 1] = tst[z] + (cnt[z] + 63) / 64;
                for (int i = 0; i < cnt[z]; ++i, ++it) { const int pk = p.order[p.off[ex] + i]; list[it] = pk / K; bytok.push_back({pk, it}); }
            }
            x.tiles = tst[G];
            std::sort(bytok.begin(), bytok.end());
            int *utok = get(x.utok, g.items), *uts = get(x.uts, g.items + 1), *uitem = get(x.uitem, g.items), *upick = get(x.upick, g.items);
            for (int i = 0; i < it; ++i) {
                const int t = bytok[i].first / K;
                if (!x.nu || utok[x.nu - 1] != t) { utok[x.nu] = t; uts[x.nu++] = i; }
                uitem[i] = bytok[i].second; upick[i] = bytok[i].first;
            }
            uts[x.nu] = it;
            const uint8_t** wz[3]; const __half** dz[3];
            for (int i = 0; i < 3; ++i) { wz[i] = get(x.wz[i], G); dz[i] = get(x.dz[i], G); }
            tc::Unpack *gu = get(x.gu, (size_t) 2 * G * P), *dw = get(x.dn, (size_t) G * P);
            const DevMat* M[3] = {&L.eg, &L.eu, &L.ed};
            for (int z = 0; z < G; ++z) {
                const int ex = p.ex[c][g.a + z];
                const uint8_t* raw = d.ring + ((size_t) (g.seq % RB) * W + z) * eb;
                for (int i = 0; i < 3; ++i) {
                    const bool q6 = i == 2 ? q6d : q6g;
                    const int rows = i == 2 ? E : ff, cols = i == 2 ? ff : E;
                    uint8_t* q = d.q + ((size_t) z * 3 + i) * mw;
                    __half* s = d.d + ((size_t) z * 3 + i) * (mw / 16);
                    tc::Unpack* list_u = i == 2 ? dw : gu;
                    int& nu = i == 2 ? x.n_dn : x.n_gu;
                    if (!g.bus) {
                        const int sl = e.slot_of[l][ex];
                        const uint8_t* w = M[i]->w + (size_t) sl * M[i]->w_stride;
                        const __half* ds = M[i]->d + (size_t) sl * M[i]->d_stride;
                        if (!q6) { wz[i][z] = w; dz[i][z] = ds; continue; }
                        list_u[nu++] = {w, q, s, ds};
                    } else
                        for (int pt = 0; pt < P; ++pt) {
                            const size_t r0 = (size_t) pt * (rows / P);
                            list_u[nu++] = {raw + (size_t) pt * (2 * gn + dn) + (size_t) i * gn, q + r0 * cols, s + r0 * (cols / (q6 ? 16 : 32)), nullptr};
                        }
                    wz[i][z] = q; dz[i][z] = s;
                }
            }
            out.push_back(x);
        }
        return o;
    }
    static unsigned blocks(size_t n, size_t per) { return (unsigned) std::max<size_t>(1, std::min<size_t>(1024, (n + per - 1) / per)); }

    // the routed experts of card c for the chunk's n tokens, added into d.part
    void experts(int c, Card& k, const LayerC& L, int l, int si, const Plan& p, std::vector<Lists>& ls) {
        Dev& d = *D[c];
        const int E = h.E, ff = h.ff, P = e.cpu.parts, br = si % RB;
        const bool q6g = e.cpu.tg[l]->type == T_Q6_K, q6d = e.cpu.td[l]->type == T_Q6_K;
        cudaStream_t s = k.s;
        CK(cudaEventSynchronize(d.blob_ev[br]));
        const size_t nb = lists(c, L, l, p, d.blob_h[br], d.blob, ls);
        if (nb) CK(cudaMemcpyAsync(d.blob, d.blob_h[br], nb, cudaMemcpyHostToDevice, s));
        CK(cudaEventRecord(d.blob_ev[br], s));
        for (size_t gi = 0; gi < ls.size(); ++gi) {
            const Group& g = p.gr[c][gi];
            const Lists& x = ls[gi];
            const int G = g.b - g.a, parts = g.bus ? P : 1;
            if (g.bus) {
                const double t = now_ms();
                spin([&] { return d.fed.load(std::memory_order_acquire) > g.seq; });
                d.t_wait += now_ms() - t;
                CK(cudaStreamWaitEvent(s, d.up[g.seq % RB][G - 1], 0));
            }
            auto unpack = [&](const tc::Unpack* u, int n, int rows, int cols, bool q6) {
                if (!n) return;
                const unsigned gr = blocks((size_t) n * rows * cols, 65536);
                if (!q6) tc::k_unpack_q8<<<gr, 256, 0, s>>>(u, n, rows, cols);
                else if (g.bus) tc::k_unpack_q6<false><<<gr, 256, 0, s>>>(u, n, rows, cols);
                else tc::k_unpack_q6<true><<<gr, 256, 0, s>>>(u, n, rows, cols);
            };
            unpack(x.gu, x.n_gu, ff / parts, E, q6g);
            unpack(x.dn, x.n_dn, E / parts, ff, q6d);
            auto mm = [&](const tc::Args& a, bool q6) { if (q6) tc_go<5, 64>(a, (unsigned) x.tiles, s); else tc_go<W_Q8, 64>(a, (unsigned) x.tiles, s); };
            tc::Args a;
            a.cnt = x.cnt; a.off = x.off; a.tstart = x.tst; a.G = G; a.list = x.list; a.ypack = true;
            a.R = ff; a.K = E; a.X = d.xh; a.x_ld = E; a.y_ld = ff;
            a.wz = x.wz[0]; a.dz = x.dz[0]; a.Y = d.gy;
            mm(a, q6g);
            a.wz = x.wz[1]; a.dz = x.dz[1]; a.Y = d.uy;
            mm(a, q6g);
            tc::k_to_half<<<dim3((ff / 2 + 255) / 256, g.items), 256, 0, s>>>(d.gy, ff, d.uy, 0.f, d.hh, ff, ff, nullptr, g.items);
            a.list = nullptr; a.wz = x.wz[2]; a.dz = x.dz[2]; a.R = E; a.K = ff; a.X = d.hh; a.x_ld = ff; a.Y = d.dy; a.y_ld = E;
            mm(a, q6d);
            k_moe_add<<<dim3((E + 255) / 256, x.nu), 256, 0, s>>>(d.dy, x.utok, x.uts, x.uitem, x.upick, d.wts, E, d.part);
            if (g.bus) {
                CK(cudaEventRecord(d.used[g.seq % RB], s));
                d.launched.store(g.seq + 1, std::memory_order_release);
            }
        }
        CK(cudaGetLastError());
    }

    void card(int c, int n, int base, bool head) {
        CK(cudaSetDevice(c));
        Dev& d = *D[c];
        Card k = e.cards[c];   // the engine's card, its batch rows moved along the chunk's
        const int MB = e.MB, S = (n + MB - 1) / MB, K = h.k, E = h.E, HD = h.HD, HC = h.HC;
        const size_t sub = 16 + (size_t) MB * sizeof(Step);
        auto at = [&](int s) {
            const size_t t = (size_t) s * MB;
            k.res_b = d.res + t * HD; k.blk_b = d.blk + t * E; k.lo2_b = d.lo2 + t * k.ld_lo; k.inj2_b = d.inj2 + t * k.ld_inj;
            k.mixed_b = d.mixed + t * E; k.wts_b = d.wts + t * K;
            if (e.loop) { k.anc_b = d.anc + t * HD; k.mpv_b = d.mpv + t * HD; }
            k.bst = d.bst + (size_t) s * sub;
            k.b_nb = reinterpret_cast<int*>(k.bst);
            k.b_st = reinterpret_cast<Step*>(reinterpret_cast<uint8_t*>(k.bst) + 16);
        };
        CK(cudaMemcpyAsync(d.bst, bst_h, (size_t) S * sub, cudaMemcpyHostToDevice, k.s));
        std::vector<Engine::PendB> pend(S);
        for (int s = 0; s < S; ++s) {
            at(s);
            const int m = std::min(MB, n - s * MB);
            CK(cudaMemcpyAsync(k.emb_b, emb_h + (size_t) s * MB * E, (size_t) m * E * 4, cudaMemcpyHostToDevice, k.s));
            k_embed<<<dim3((HD + 255) / 256, MB), 256, 0, k.s>>>(k.emb_b, k.res_b, E, HC, k.b_nb);
        }
        std::vector<Lists> ls;
        std::vector<Engine::PendB> injs(S);
        for (int si = 0; si < (int) sc.size(); ++si) {
            const int l = sc[si].first, pass = sc[si].second, step = base + si;
            LayerC& L = e.lc(k, l, pass);
            const double t0 = now_ms();
            for (int s = 0; s < S; ++s) {
                at(s);
                const int m = std::min(MB, n - s * MB);
                if (l == h.ple_layer && !pass) CK(cudaMemcpyAsync(k.ple_emb_b, ple_h + (size_t) s * MB * E, (size_t) m * E * 4, cudaMemcpyHostToDevice, k.s));
                injs[s] = e.batch_front(k, l, pass, pend[s]);
                k_route<<<MB, 256, 0, k.s>>>(k.rlog_b, h.n_expert, K, d.ids + (size_t) s * MB * K, k.wts_b, L.place, c, k.lids_b, k.cpu_need_b, h.n_expert + 1, k.b_nb);
                e.batch_shared(k, L);
                k_moe_sum<<<dim3((E + 255) / 256, MB), 256, 0, k.s>>>(k.dy_b, d.none, k.wts_b, K, k.ysh_b, k.rlog_b + h.n_expert, E, d.part + (size_t) s * MB * E, h.n_expert + 1, k.b_nb);
                tc::k_to_half<<<dim3((E / 2 + 255) / 256, MB), 256, 0, k.s>>>(k.mixed_b, E, nullptr, 0.f, d.xh + (size_t) s * MB * E, E, E, k.b_nb, MB);
            }
            Plan& p = plan[step % PR];
            const double t1 = now_ms();
            if (c == 0) {
                CK(cudaMemcpyAsync(ids_h, d.ids, (size_t) n * K * 4, cudaMemcpyDeviceToHost, k.s));
                CK(cudaMemcpyAsync(wts_h, d.wts, (size_t) n * K * 4, cudaMemcpyDeviceToHost, k.s));
                CK(cudaEventRecord(ids_ev, k.s));
                CK(cudaEventSynchronize(ids_ev));
                ms_front += now_ms() - t0;
                const double tp = now_ms();
                // the plan's place is free: the feeders and the CPU are done with the step that had it
                spin([&] {
                    for (auto& o : D) if (o->through.load(std::memory_order_acquire) <= step - PR) return false;
                    return cpu_done.load(std::memory_order_acquire) > step - PR;
                });
                make_plan(p, l, n, seq);
                n_bus += p.n_bus; n_cpu += p.n_cpu; n_cpick += p.cpu_picks;
                planned.store(step + 1, std::memory_order_release);
                if (!p.ctok.empty()) {   // the rows the CPU needs
                    const int nt = (int) p.ctok.size();
                    int* tk = reinterpret_cast<int*>(d.blob_h[step % RB] + blob_bytes - (size_t) n * 4);
                    CK(cudaEventSynchronize(d.blob_ev[step % RB]));
                    std::memcpy(tk, p.ctok.data(), (size_t) nt * 4);
                    int* dt = reinterpret_cast<int*>(d.blob + blob_bytes - (size_t) n * 4);
                    CK(cudaMemcpyAsync(dt, tk, (size_t) nt * 4, cudaMemcpyHostToDevice, k.s));
                    k_take_rows<<<dim3((E + 255) / 256, nt), 256, 0, k.s>>>(d.mixed, E, dt, nt, d.cx);
                    CK(cudaMemcpyAsync(cx_h, d.cx, (size_t) nt * E * 4, cudaMemcpyDeviceToHost, k.s));
                    CK(cudaEventRecord(cx_ev, k.s));
                }
                cpu_go.store(step + 1, std::memory_order_release);
                ms_plan += now_ms() - tp;
            } else spin([&] { return planned.load(std::memory_order_acquire) > step; });
            const double t2 = now_ms();
            experts(c, k, L, l, step, p, ls);
            if (c == 0) {
                const double tc = now_ms();
                spin([&] { return cpu_done.load(std::memory_order_acquire) > step; });
                ms_cpu_wait += now_ms() - tc;
                if (!p.ctok.empty()) {
                    const int nt = (int) p.ctok.size();
                    const int* dt = reinterpret_cast<int*>(d.blob + blob_bytes - (size_t) n * 4);
                    CK(cudaMemcpyAsync(d.cx, cy_h, (size_t) nt * E * 4, cudaMemcpyHostToDevice, k.s));
                    k_give_rows<<<dim3((E + 255) / 256, nt), 256, 0, k.s>>>(d.cx, E, dt, nt, d.part);
                }
            }
            for (int s = 0; s < S; ++s) {
                at(s);
                float* part = d.part + (size_t) s * MB * E;
                e.lora_part(k, l, pass, 1, k.mixed_b, part, k.b_st, k.b_nb, MB, k.ltmp_b);
                e.arb(k, part, E, k.blk_b, nullptr);
                pend[s] = Engine::PendB{injs[s].inj, injs[s].ld, k.blk_b};
                e.loop_after(l, pass, k.res_b, k.mpv_b, [&]() { e.batch_combine(k, pend[s]); }, [&](const float* a, float* b) { e.batch_copy(k, a, b); });
            }
            e.meter.mark(c, k.s);
            if (timing && c == 0) { CK(cudaStreamSynchronize(k.s)); ms_ffn += now_ms() - t2; }
            d.t_front += t1 - t0;
        }
        for (int s = 0; s < S; ++s) { at(s); if (e.HR > 0 || (head && s == S - 1)) e.batch_tail(k, pend[s], head && s == S - 1); }
        CK(cudaStreamSynchronize(k.s));
        CK(cudaStreamSynchronize(d.cs));
    }

    std::array<long, 3> seq{};
    double ms_front = 0, ms_plan = 0, ms_ffn = 0, ms_cpu_wait = 0;
    long n_bus = 0, n_cpu = 0, n_cpick = 0;

    // the prompt's tokens from the current sequence's end on; false: not for this path
    bool run(const std::vector<int>& toks, bool want_logits) {
        const int P = (int) toks.size();
        if (!ready || P < min_tokens || !e.cpu_active) return false;
        e.prefill_done.store(0, std::memory_order_relaxed);
        e.flush();
        if (e.settle) e.settle();
        if (e.pos + P > e.ctx_max) { std::fprintf(stderr, "context full (%d)\n", e.ctx_max); std::exit(1); }
        e.ensure_kv(e.pos + P);
        std::lock_guard<std::mutex> keep(e.shelf_mu);   // the shelf is this prompt's meanwhile
        const double t0 = now_ms();
        const int B = e.pos, chunks = (P + N - 1) / N, MB = e.MB;
        e.cmode = e.lmode;
        sc = e.sched(e.lmode);
        const int steps = chunks * (int) sc.size();
        planned = 0; cpu_go = 0; cpu_done = 0;
        seq = {};
        ms_front = ms_plan = ms_ffn = ms_cpu_wait = cpu_ms = 0;
        n_bus = n_cpu = n_cpick = 0;
        const long long ssd0 = e.ssd_reads;
        for (auto& d : D) { d->fed = 0; d->launched = 0; d->through = 0; d->t_wait = d->t_front = 0; }
        e.meter.begin(steps * e.C);
        e.note_prompt(P);
        if (e.crew) e.crew->only(7, 10);
        std::unique_ptr<Engine::PleAhead> rows;
        if (h.ple_layer >= 0 && e.ple_file) rows = std::make_unique<Engine::PleAhead>(e, toks.data(), B, P, N, 2);
        std::vector<std::thread> side;
        for (int c = 0; c < e.C; ++c) side.emplace_back([this, c, steps]() { loose(); feeder(c, steps); });
        side.emplace_back([this, steps]() { cpu_side(steps); });
        const size_t sub = 16 + (size_t) MB * sizeof(Step);
        for (int q = 0; q < chunks; ++q) {
            const int c0 = q * N, n = std::min(N, P - c0), p0 = B + c0;
            e.history.resize(p0);
            e.history.insert(e.history.end(), toks.begin() + c0, toks.begin() + c0 + n);
            for (int s = 0; s * MB < n; ++s) {
                const int m = std::min(MB, n - s * MB);
                uint8_t* b = bst_h + (size_t) s * sub;
                *reinterpret_cast<int*>(b) = m;
                Step* st = reinterpret_cast<Step*>(b + 16);
                for (int t = 0; t < m; ++t) { st[t] = e.make_step(p0 + s * MB + t); st[t].rn = m; }
            }
            const uint8_t* raw = rows ? rows->get(q) : nullptr;
            {
                std::vector<std::thread> w;
                const int T = 8;
                for (int i = 0; i < T; ++i)
                    w.emplace_back([&, i]() {
                        for (int t = n * i / T; t < n * (i + 1) / T; ++t) {
                            const int tok = toks[c0 + t], p = p0 + t;
                            e.input_row(tok, p, emb_h + (size_t) t * h.E);
                            if (raw) e.ple_dequant(raw + (size_t) t * e.ple_token_bytes(), ple_h + (size_t) t * h.E);
                            else if (h.ple_layer >= 0) e.ple_rows(tok, p, ple_h + (size_t) t * h.E);
                        }
                    });
                for (auto& t : w) t.join();
            }
            std::vector<std::thread> th;
            for (int c = 0; c < e.C; ++c) th.emplace_back([&, c]() { loose(); card(c, n, q * (int) sc.size(), want_logits && q == chunks - 1); });
            for (auto& t : th) t.join();
            e.pos += n;
            e.note_tokens(n);
            e.prefill_done.store(c0 + n, std::memory_order_relaxed);
        }
        for (auto& t : side) t.join();
        e.note_prompt(0);
        if (e.crew) e.crew->all();
        if (e.rd->failed()) { std::fprintf(stderr, "the model's files cannot be read any more\n"); std::exit(1); }
        e.h_lo = std::max(B, e.pos - e.HR);
        e.cmode = 0;
        e.meter.end();
        e.cpu_b_ms += cpu_ms;
        if (timing)
            std::fprintf(stderr, "stream: %d tokens after %d in %.0f ms (%.0f tok/s), %d chunk(s) of %d; front %.0f, plan %.0f, experts %.0f ms; a layer: %.0f experts over the busses, "
                         "%.0f (%.0f picks) on the CPU, %.0f ms of it, waited %.0f; waits for the bus %.0f %.0f %.0f ms; %lld from the SSD\n",
                         P, B, now_ms() - t0, P * 1000.0 / (now_ms() - t0), chunks, N, ms_front, ms_plan, ms_ffn, (double) n_bus / steps, (double) n_cpu / steps,
                         (double) n_cpick / steps, cpu_ms, ms_cpu_wait, D[0]->t_wait, D[e.C > 1 ? 1 : 0]->t_wait, D[e.C > 2 ? 2 : 0]->t_wait, e.ssd_reads - ssd0);
        return true;
    }
    // the threads that queue work: any of socket 0's cores but those the other user's service runs on
    static void loose() {
        cpu_set_t s;
        CPU_ZERO(&s);
        for (int i = 0; i < 8; ++i) { CPU_SET(i, &s); CPU_SET(32 + i, &s); }
        pthread_setaffinity_np(pthread_self(), sizeof s, &s);
    }
};

}  // namespace eng
