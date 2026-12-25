// autumn-engine: the cards' experts follow the text while an answer is written.
//
// A text uses its own set of experts, and most of a token's picks are among those picked of late.  So an expert beside the
// cards that was picked much more of late than one of its layer on a card takes that one's place.  Everything that takes time
// happens next to the rounds, on threads and copy streams of its own: the incoming expert goes into the cards' form and
// up to a stage on the card, the outgoing one comes down and goes to a spare place in RAM.  Between two rounds only the
// stage is copied into the slot (on the card, about 30 us an expert) and the tables change.
#pragma once
#include "engine.cuh"

#include <condition_variable>
#include <deque>

namespace eng {

class Follower {
public:
    explicit Follower(Engine& en) : e(en), h(en.h) {
        if (const char* v = std::getenv("AE_FOLLOW_ITEMS")) per_card = std::clamp(std::atoi(v), 1, 24);
        size_t q = 0;
        for (int l = 0; l < h.n_layer; ++l) {
            bool all = true;
            for (int i = 0; i < 3; ++i) { const Tensor* t = tensor(l, i); all = all && t && (t->type == T_Q8_0 || t->type == T_Q6_K); }
            moves.push_back(all);
        }
        q1 = (size_t) h.ff * h.E;   // one matrix at most (Q8_0)
        d1 = q1 / 32;
        q = 3 * q1 + 3 * d1 * 2;
        const int n = per_card * e.C;
        for (int i = 0; i < n; ++i) {
            Stage s;
            s.c = i % e.C;
            CK(cudaSetDevice(s.c));
            if (cudaHostAlloc((void**) &s.up, q, cudaHostAllocPortable) != cudaSuccess || cudaHostAlloc((void**) &s.down, q, cudaHostAllocPortable) != cudaSuccess || cudaMalloc((void**) &s.dev, q) != cudaSuccess) {
                cudaGetLastError();
                if (s.up) cudaFreeHost(s.up);
                if (s.down) cudaFreeHost(s.down);
                break;
            }
            CK(cudaEventCreateWithFlags(&s.used, cudaEventDisableTiming));
            CK(cudaStreamCreateWithFlags(&s.s, cudaStreamNonBlocking));
            stages.push_back(s);
        }
        for (int i = 0; i < (int) stages.size(); ++i) free_.push_back(i);
        if (stages.empty()) return;
        const int t = std::getenv("AE_FOLLOW_THREADS") ? std::max(1, std::atoi(std::getenv("AE_FOLLOW_THREADS"))) : 2;
        for (int i = 0; i < t; ++i) th.emplace_back([this, i] { work(i); });
    }
    ~Follower() {
        { std::lock_guard<std::mutex> g(m); quit = true; }
        cv.notify_all();
        for (auto& t : th) t.join();
        for (Stage& s : stages) {
            cudaSetDevice(s.c);
            cudaFree(s.dev); cudaFreeHost(s.up); cudaFreeHost(s.down); cudaEventDestroy(s.used); cudaStreamDestroy(s.s);
        }
    }
    Follower(const Follower&) = delete;

    // between two rounds: what is ready changes places, then what the text asks for next is begun.  How many experts moved
    int step() {
        if (stages.empty()) return 0;
        const double t0 = now_ms();
        e.flush();
        if (e.settle) e.settle();
        const int n = land();
        plan();
        ms += now_ms() - t0;
        return n;
    }
    // nothing under way any more, and nothing waiting: before the cards' experts are laid out anew or lent to a prompt
    void still() {
        std::unique_lock<std::mutex> g(m);
        for (Item& it : todo) ready.push_back(it), ready.back().good = false;
        todo.clear();
        cv_done.wait(g, [&] { return busy == 0; });
        g.unlock();
        std::lock_guard<std::mutex> hold(e.shelf_mu);
        for (const Item& it : ready) drop(it);
        ready.clear();
    }
    double ms = 0;
    int per_card = 4;

private:
    struct Stage { int c = 0; uint8_t *up = nullptr, *down = nullptr, *dev = nullptr; cudaEvent_t used = nullptr; cudaStream_t s = nullptr; };
    struct Item { int l, x, b, c, sl, k; int64_t to; Engine::At from; bool good; };
    Engine& e;
    const Hp& h;
    size_t q1 = 0, d1 = 0;
    std::vector<char> moves;
    std::vector<Stage> stages;
    std::vector<int> free_;
    std::mutex m;
    std::condition_variable cv, cv_done;
    std::deque<Item> todo, ready;
    int busy = 0;
    bool quit = false;
    std::vector<std::thread> th;

    const Tensor* tensor(int l, int i) const { return e.T(l, i == 0 ? "ffn_gate_exps.weight" : i == 1 ? "ffn_up_exps.weight" : "ffn_down_exps.weight"); }
    static DevMat& mat(LayerC& L, int i) { return i == 0 ? L.eg : i == 1 ? L.eu : L.ed; }
    uint8_t* q_of(uint8_t* s, int i) const { return s + (size_t) i * q1; }
    uint16_t* d_of(uint8_t* s, int i) const { return reinterpret_cast<uint16_t*>(s + 3 * q1) + (size_t) i * d1; }

    void work(int id) {
        pin_core(63 - id);   // beside threads of the crew, which leave their pieces to the others when they fall behind
        for (;;) {
            Item it;
            {
                std::unique_lock<std::mutex> g(m);
                cv.wait(g, [&] { return quit || !todo.empty(); });
                if (quit) return;
                it = todo.front();
                todo.pop_front();
                ++busy;
            }
            carry(it);
            { std::lock_guard<std::mutex> g(m); ready.push_back(it); --busy; }
            cv_done.notify_all();
        }
    }
    void carry(const Item& it) {
        Stage& s = stages[it.k];
        CK(cudaSetDevice(s.c));
        LayerC& L = e.cards[s.c].L[it.l];
        const int P = e.cpu.parts;
        if (it.to >= 0)   // the one that leaves the card comes down
            for (int i = 0; i < 3; ++i) {
                const DevMat& M = mat(L, i);
                CK(cudaMemcpyAsync(q_of(s.down, i), M.w + (size_t) it.sl * M.w_stride, M.w_stride, cudaMemcpyDeviceToHost, s.s));
                CK(cudaMemcpyAsync(d_of(s.down, i), M.d + (size_t) it.sl * M.d_stride, M.d_stride * 2, cudaMemcpyDeviceToHost, s.s));
            }
        CK(cudaStreamWaitEvent(s.s, s.used, 0));   // the stage's last expert is in its slot
        for (int i = 0; i < 3; ++i) {
            const Tensor& t = *tensor(it.l, i);
            const int64_t rows = i == 2 ? h.E : h.ff, rp = rows / P;
            for (int p = 0; p < P; ++p) Engine::card_rows(t, it.from.m[i][p], p * rp, rp, rows, q_of(s.up, i), d_of(s.up, i));
            const DevMat& M = mat(L, i);
            CK(cudaMemcpyAsync(q_of(s.dev, i), q_of(s.up, i), M.w_stride, cudaMemcpyHostToDevice, s.s));
            CK(cudaMemcpyAsync(d_of(s.dev, i), d_of(s.up, i), M.d_stride * 2, cudaMemcpyHostToDevice, s.s));
        }
        CK(cudaStreamSynchronize(s.s));
        if (it.to >= 0) {
            size_t o = 0;
            for (int i = 0; i < 3; ++i) {
                const Tensor& t = *tensor(it.l, i);
                const int64_t rows = i == 2 ? h.E : h.ff, rp = rows / P;
                for (int p = 0; p < P; ++p) Engine::file_rows(t, e.cpu.shelf.buf[p] + it.to + o, p * rp, rp, rows, q_of(s.down, i), d_of(s.down, i));
                o += (size_t) rp * t.row_bytes();
            }
        }
    }
    // not moved after all
    void drop(const Item& it) {
        if (!e.mapped) {
            e.cpu.shelf.let_go(e.idx(it.l, it.x));
            if (it.to >= 0) e.cpu.shelf.take_lent(it.l, it.to);
        }
        done(it);
    }
    void done(const Item& it) {
        free_.push_back(it.k);
        going[e.idx(it.l, it.x)] = going[e.idx(it.l, it.b)] = 0;
    }
    int land() {
        std::deque<Item> now;
        { std::lock_guard<std::mutex> g(m); now.swap(ready); }
        if (now.empty()) return 0;
        std::lock_guard<std::mutex> hold(e.shelf_mu);
        std::vector<char> touched(h.n_layer, 0);
        int n = 0;
        for (const Item& it : now) {
            const float *r = e.hot.data() + e.idx(it.l, 0);
            if (!it.good || r[it.x] <= r[it.b]) { drop(it); continue; }
            Stage& s = stages[it.k];
            LayerC& L = e.cards[it.c].L[it.l];
            const cudaStream_t ks = e.cards[it.c].s;   // the rounds' own: the next one runs after these copies
            CK(cudaSetDevice(it.c));
            for (int i = 0; i < 3; ++i) {
                const DevMat& M = mat(L, i);
                CK(cudaMemcpyAsync(M.w + (size_t) it.sl * M.w_stride, q_of(s.dev, i), M.w_stride, cudaMemcpyDeviceToDevice, ks));
                CK(cudaMemcpyAsync(M.d + (size_t) it.sl * M.d_stride, d_of(s.dev, i), M.d_stride * 2, cudaMemcpyDeviceToDevice, ks));
            }
            CK(cudaEventRecord(s.used, ks));
            if (!e.mapped) e.cpu.shelf.trade(e.idx(it.l, it.x), e.idx(it.l, it.b), it.to);
            e.owner[it.l][it.x] = it.c; e.owner[it.l][it.b] = 3;
            e.slot_of[it.l][it.x] = it.sl; e.slot_of[it.l][it.b] = -1;
            e.at_slot[it.c][it.l][it.sl] = it.x;
            touched[it.l] = 1;
            done(it);
            ++n;
        }
        for (int l = 0; l < h.n_layer; ++l) {
            if (!touched[l]) continue;
            const std::vector<int> place = e.place_table(l);   // (copied before the call returns: below 64 KB)
            for (int c = 0; c < e.C; ++c) { CK(cudaSetDevice(c)); CK(cudaMemcpyAsync(e.cards[c].L[l].place, place.data(), place.size() * 4, cudaMemcpyHostToDevice, e.cards[c].s)); }
        }
        if (n) e.placement_new = true;
        e.n_swaps += n;
        return n;
    }
    void plan() {
        if (free_.empty()) return;
        e.cool();
        going.resize(e.hot.size(), 0);
        struct Cand { float gain; int l, x, b, c; };
        std::vector<Cand> v;
        std::vector<int> room(e.C, 0);
        for (int k : free_) ++room[stages[k].c];
        for (int l = 0; l < h.n_layer; ++l) {
            if (!moves[l]) continue;
            const float* r = e.hot.data() + e.idx(l, 0);
            const char* g = going.data() + e.idx(l, 0);
            const std::vector<int>& o = e.owner[l];
            // the two most picked beside the cards, each card's two least picked and its load
            int in[2] = {-1, -1}, out[3][2] = {{-1, -1}, {-1, -1}, {-1, -1}};
            float load[3] = {};
            for (int x = 0; x < h.n_expert; ++x) {
                if (o[x] == 3) {
                    if (g[x]) continue;
                    if (in[0] < 0 || r[x] > r[in[0]]) { in[1] = in[0]; in[0] = x; }
                    else if (in[1] < 0 || r[x] > r[in[1]]) in[1] = x;
                } else {
                    load[o[x]] += r[x];
                    if (g[x]) continue;
                    int* q = out[o[x]];
                    if (q[0] < 0 || r[x] < r[q[0]]) { q[1] = q[0]; q[0] = x; }
                    else if (q[1] < 0 || r[x] < r[q[1]]) q[1] = x;
                }
            }
            int nx[3] = {};
            for (int j = 0; j < 2; ++j) {
                const int x = in[j];
                if (x < 0 || r[x] < e.follow_min) break;
                int best = -1;
                for (int c = 0; c < e.C; ++c) {
                    if (nx[c] > 1 || out[c][nx[c]] < 0 || room[c] == 0 || (!e.lp_card.empty() && e.lp_card[l] == c)) continue;
                    if (r[x] < e.follow_gain * r[out[c][nx[c]]] + 0.5f) continue;
                    if (best < 0 || load[c] < load[best]) best = c;
                }
                if (best < 0) break;
                const int b = out[best][nx[best]++];
                load[best] += r[x] - r[b];
                v.push_back({r[x] - r[b], l, x, b, best});
            }
        }
        std::sort(v.begin(), v.end(), [](const Cand& a, const Cand& b) { return a.gain > b.gain; });
        std::vector<Item> go;
        {
            std::lock_guard<std::mutex> hold(e.shelf_mu);
            for (const Cand& w : v) {
                if (free_.empty()) break;
                if (room[w.c] <= 0) continue;
                // (the stage used last: its memory may still be in the processor's cache)
                const auto r = std::find_if(free_.rbegin(), free_.rend(), [&](int i) { return stages[i].c == w.c; });
                if (r == free_.rend()) continue;
                const auto k = std::prev(r.base());
                const int i = e.idx(w.l, w.x);
                Item it{w.l, w.x, w.b, w.c, e.slot_of[w.l][w.b], *k, -1, {}, true};
                if (!e.mapped) {
                    if (e.cpu.shelf.off[i] < 0) continue;   // on the SSD (or on its way)
                    e.cpu.shelf.hold(i);
                    it.to = e.cpu.shelf.lend(w.l);
                }
                it.from = e.where(w.l, w.x);
                free_.erase(k);
                --room[w.c];
                going[i] = going[e.idx(w.l, w.b)] = 1;
                go.push_back(it);
            }
        }
        if (go.empty()) return;
        { std::lock_guard<std::mutex> g(m); for (const Item& it : go) todo.push_back(it); }
        cv.notify_all();
    }
    std::vector<char> going;                     // [l * experts + x]: on its way, or to be replaced
};

inline int Engine::follow() {
    static const bool on = !std::getenv("AE_FOLLOW") || std::atoi(std::getenv("AE_FOLLOW"));
    if (!on || !cpu_active || slot_of.empty() || hot.empty()) return 0;
    if (!follower) follower = std::make_shared<Follower>(*this);
    return follower->step();
}
inline void Engine::hold_still() { if (follower) follower->still(); }

// AE_CHECK_PLACES=1 (run, at its end): every expert's bytes, on its card or in RAM, against the model's file; how many are wrong
inline int check_places(Engine& e) {
    e.hold_still();
    for (int c = 0; c < e.C; ++c) { CK(cudaSetDevice(c)); CK(cudaDeviceSynchronize()); }
    const Hp& h = e.h;
    const int P = e.cpu.parts;
    int bad = 0, cards = 0, ram = 0, ssd = 0;
    std::vector<uint8_t> q, q2;
    std::vector<uint16_t> d, d2;
    for (int l = 0; l < h.n_layer; ++l) {
        std::vector<char> seen(3 * h.n_expert, 0);
        std::vector<int> place(h.n_expert);
        for (int c = 0; c < e.C; ++c) {
            CK(cudaSetDevice(c));
            CK(cudaMemcpy(place.data(), e.cards[c].L[l].place, place.size() * 4, cudaMemcpyDeviceToHost));
            bad += place != e.place_table(l);
        }
        for (int x = 0; x < h.n_expert; ++x) {
            const int o = e.owner[l][x];
            const int64_t at = o == 3 && !e.mapped ? e.cpu.shelf.off[e.idx(l, x)] : 0;
            if (o == 3 && (e.mapped || at < 0)) { ++ssd; continue; }
            ++(o < 3 ? cards : ram);
            if (o < 3 && (seen[o * h.n_expert + e.slot_of[l][x]]++ || e.at_slot[o][l][e.slot_of[l][x]] != x)) ++bad;
            bool good = true;
            for (int i = 0; i < 3 && good; ++i) {
                const Tensor& t = *e.T(l, i == 0 ? "ffn_gate_exps.weight" : i == 1 ? "ffn_up_exps.weight" : "ffn_down_exps.weight");
                if (t.type != T_Q8_0 && t.type != T_Q6_K) continue;
                const int64_t rows = i == 2 ? h.E : h.ff;
                const size_t n = (size_t) rows * t.ne[0], nd = (size_t) rows * (t.ne[0] / (t.type == T_Q8_0 ? 32 : 256));
                q.assign(n, 0); q2.assign(n, 0); d.assign(nd, 0); d2.assign(nd, 0);
                Engine::card_rows(t, t.data + (size_t) x * rows * t.row_bytes(), 0, rows, rows, q.data(), d.data());
                if (o < 3) {
                    LayerC& L = e.cards[o].L[l];
                    const DevMat& M = i == 0 ? L.eg : i == 1 ? L.eu : L.ed;
                    CK(cudaSetDevice(o));
                    CK(cudaMemcpy(q2.data(), M.w + (size_t) e.slot_of[l][x] * M.w_stride, std::min(n, (size_t) M.w_stride), cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(d2.data(), M.d + (size_t) e.slot_of[l][x] * M.d_stride, nd * 2, cudaMemcpyDeviceToHost));
                } else {
                    const Engine::At w = e.where(l, x);
                    for (int p = 0; p < P; ++p) Engine::card_rows(t, w.m[i][p], p * (rows / P), rows / P, rows, q2.data(), d2.data());
                }
                good = q == q2 && d == d2;
            }
            bad += !good;
        }
    }
    std::fprintf(stderr, "places checked: %d experts on the cards, %d in RAM (%d on the SSD, not looked at), %lld moved: %s\n", cards, ram, ssd, e.n_swaps, bad ? "WRONG" : "all as in the file");
    return bad;
}

}  // namespace eng
