// autumn-engine: the Qwen engine as the server sees it (server.cuh).
#pragma once
#include "gen.cuh"
#include "lp.cuh"
#include "server.cuh"
#include "stream.cuh"
#include "vision.cuh"

namespace eng {

// the quick ways to read long prompts: the layer-split prefill, or the streamed one where that cannot be had
struct Prompts {
    Lp* lp = nullptr;
    std::unique_ptr<Stream> st;
    int min_tokens = 0;   // shorter prompts: the batched path
    bool ready = false;
    // before the engine loads
    void plan(Engine& e) {
        e.before_place = [this, &e]() {
            size_t all = 0;
            for (int l = 0; l < e.h.n_layer; ++l) for (const char* nm : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) if (const Tensor* t = e.T(l, nm)) all += t->nbytes;
            if (!Stream::wanted(e, all)) return;
            st = std::make_unique<Stream>(e);
            if (!st->alloc()) { st.reset(); return; }
            std::fprintf(stderr, "long prompts: %d tokens at a time, the experts beside the cards streamed to them (%.2f GiB a card and %.2f GiB of RAM for it)\n", st->N,
                         st->vram / 1073741824.0, st->pinned / 1073741824.0);
        };
    }
    // when it has loaded
    void make(Engine& e) {
        if (!st) lp = lp_make(e);
        min_tokens = lp ? lp->min_tokens : st ? st->min_tokens : 0;
        ready = lp || st;
    }
    // how the tokens were read, or null: not by these
    const char* run(const std::vector<int>& toks, bool want) {
        if (lp && lp_run(lp, toks, want)) return "layer-split";
        if (st && st->run(toks, want)) return "streamed";
        return nullptr;
    }
};

struct Kit {
    using Engine = eng::Engine;
    using Drafter = eng::Mtp;
    using Prompt = eng::Prompts;
    using Generator = eng::Generator;
    using Tower = ae::vis::Tower;
    static constexpr int ROWS = MT_MAX;
    static constexpr int BACK = 0, BACK_LIVE = 0;   // the recurrent state is of one position
    static constexpr const char* TURN_END = "<|im_end|>";
    static constexpr bool OWN_FORMAT = true;   // chat.h knows the models' chat formats
    static constexpr bool BARE_TOOLS = false;
    static const char* const* picture() { static const char* const p[] = {"<|image_pad|>", "<|vision_start|>", "<|vision_end|>"}; return p; }
    static srv::Defaults defaults(bool thinking) { return thinking ? srv::Defaults{0.6f, 0.95f, 20} : srv::Defaults{0.7f, 0.8f, 20}; }
    // what a sequence keeps besides its KV, to and from its snapshots (queued on the cards' streams)
    struct State {
        struct Region { uint8_t* dev; size_t bytes, off; };   // dev: sequence 0's; sequence i's is i * bytes further
        std::vector<std::vector<Region>> regions;             // per card
        std::vector<size_t> n;
        void init(Engine& e) {
            regions.assign(e.C, {});
            n.assign(e.C, 0);
            const auto& h = e.h;
            for (int c = 0; c < e.C; ++c)
                e.each_layer(e.cards[c], [&](LayerC& L, int l) {
                    auto add = [&](void* p, size_t b) { if (p && b) { regions[c].push_back({(uint8_t*) p, b, n[c]}); n[c] += (b + 255) / 256 * 256; } };
                    add(L.state, (size_t) L.nv_l * h.sd * h.sd * 4);
                    add(L.ring, (size_t) (h.conv_k - 1) * L.ch * 4);
                    add(L.raw, (size_t) h.kpool * h.idx_dim * 2);
                    if (&L == &e.cards[c].L[l]) add(L.pring, (size_t) (h.ple_k - 1) * h.ngram * h.HD * 4);   // (an extra pass's copy shares the PLE ring)
                });
        }
        size_t bytes(int c) const { return n[c]; }
        void copy(Engine& e, int c, int seq, int, uint8_t* host, bool save) {
            for (auto& r : regions[c]) {
                uint8_t* d = r.dev + (size_t) seq * r.bytes;
                CK(cudaMemcpyAsync(save ? host + r.off : d, save ? d : host + r.off, r.bytes, save ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, e.cards[c].s));
            }
        }
    };
    // tokens of a prompt on the current sequence's end; the way they were read
    static const char* read(Engine& e, Prompt* lp, const std::vector<int>& part, bool want) {
        if (lp && (int) part.size() >= 2) if (const char* how = lp->run(part, want)) return how;
        e.prefill(part, want);
        return "batched";
    }
    static bool fast(const Engine& e, const Prompt* p, int n) { return p && (p->lp ? e.lp_ok : p->st && e.cpu_active) && n >= p->min_tokens; }
    // the most tokens of a prompt read in one go at position a while other chats are being answered
    static int piece(const Prompt& p, int a) { return p.lp ? std::max(8192, (8192 + a / 4) / 4096 * 4096) : p.st->N; }
    static bool see(Engine&, Tower& t, ae::vis::Raw& a, ae::vis::Raw* b, int& nx, int& ny, std::string& err) { return t.see(a, b, nx, ny, err); }
    // what /metrics says of the experts beside the cards
    template <class Line> static void metrics(const Engine& e, Line&& line) {
        double ms = 0;
        long long n = 0;
        for (size_t i = 0; i < std::size(e.t_verify); ++i) ms += e.t_verify[i], n += e.n_verify[i];
        line("batch_steps_total", "steps of the answers (a batch of tokens each)", "counter", (double) n);
        line("batch_step_seconds_total", "the time of these steps on the cards and the CPU", "counter", ms / 1e3);
        if (e.ple_file) line("table_wait_seconds_total", "the time answers waited for rows of the n-gram table", "counter", e.table_ms / 1e3);
        line("cpu_expert_seconds_total", "the CPU's time on its experts", "counter", (e.cpu_ms + e.cpu_b_ms) / 1e3);
        line("cpu_expert_steps_total", "layer steps the CPU took part in", "counter", (double) (e.cpu_calls + e.cpu_b_calls));
        line("ssd_experts_total", "experts read from the SSD because they were picked", "counter", (double) e.ssd_reads);
        line("ssd_wait_seconds_total", "the time the CPU waited for them", "counter", e.ssd_ms / 1e3);
        line("ram_expert_bytes", "experts held in RAM", "gauge", (double) e.cpu.shelf.held());
    }
    static const ae::RowFile* table(const Engine& e) { return e.ple_file.get(); }
    static double shape(int n) { static const double t[9] = {0, 14.1, 19.4, 22.0, 24.5, 31.3, 34.4, 44.1, 47.0}; return t[n]; }
};

}  // namespace eng
