// autumn-engine: text generation for the Qwen4 family (qwen4exp) on the three RTX 3060s.  Included by main.cu (it
// uses its helpers: upload, gemv, gemv2, dot_row, pin_core, SockPool).
//
// How a token is split over the cards (each card runs the whole token as one CUDA graph; they meet only in
// all-reduces through mapped host memory):
//   - the residual streams and every hyper-connection mix are on every card (the mix matrices are small: replicated);
//   - a gated DeltaNet layer: each card owns a third of the key heads and the value heads that read them, with their
//     rows of the projections, their conv channels, their recurrent state and their columns of the output matrix;
//     the cards' partial outputs meet in one all-reduce;
//   - an attention layer: the projections are split by rows and gathered (one all-reduce); the KV cache is split by
//     blocks of 4 positions (block b on card b % 3); the indexer is on every card, so every card picks the same
//     blocks; each card attends over its picked positions and the partials are combined; the output matrix is split
//     by rows (one all-reduce);
//   - the MoE: the router is on every card; each routed expert lives whole on one card or in RAM (the CPU), the
//     shared expert is split by its hidden rows; the cards and the CPU meet in one all-reduce;
//   - the output head is split by rows; the host samples.
#pragma once
#include "layer.cuh"
#include "tokenizer.h"

#include <fstream>
#include <sys/mman.h>
#include <sys/stat.h>

namespace eng {

struct Hp {
    int E, HC, HD, LR, n_layer, n_head, n_kv, hd, n_rot;
    float theta_scale, eps;
    int kpool, top_k, n_ih, idx_dim;
    int nk, nv, sd, conv_k;
    int ple_layer = -1, ngram = 0, per_gram = 0, ple_heads = 0, ple_dim = 0, ple_k = 0, ple_eos = 0;
    std::vector<uint64_t> mult, offs, vsz;
    int n_expert, k, ff, ff_sh;
    std::vector<bool> attn;
    int vocab;
};

static Hp hp_of(const Model& m) {
    const std::string a = m.arch + ".";
    Hp h;
    const int nextn = (int) m.i(a + "nextn_predict_layers", 0);
    h.n_layer = (int) m.i(a + "block_count") - nextn;
    h.E = (int) m.i(a + "embedding_length");
    h.HC = (int) m.i(a + "hyper_connection.count");
    h.HD = h.E * h.HC;
    h.LR = (int) m.i(a + "hyper_connection.low_rank");
    h.n_head = (int) m.i(a + "attention.head_count");
    h.n_kv = (int) m.i(a + "attention.head_count_kv");
    h.hd = (int) m.i(a + "attention.key_length");
    h.n_rot = (int) m.i(a + "rope.dimension_count");
    const float base = (float) m.f(a + "rope.freq_base", 10000.0);
    h.theta_scale = powf(base, -2.0f / (float) h.n_rot);
    h.eps = (float) m.f(a + "attention.layer_norm_rms_epsilon", 1e-6);
    h.top_k = (int) m.i(a + "attention.indexer.top_k");
    h.n_ih = (int) m.i(a + "attention.indexer.head_count");
    h.idx_dim = (int) m.i(a + "attention.indexer.key_length");
    h.kpool = 0;
    for (auto r : m.ivec(a + "attention.compress_ratios")) if (r > 0) h.kpool = (int) r;
    h.nk = (int) m.i(a + "ssm.group_count");
    h.nv = (int) m.i(a + "ssm.time_step_rank");
    h.sd = (int) m.i(a + "ssm.state_size");
    h.conv_k = (int) m.i(a + "ssm.conv_kernel");
    auto pl = m.ivec(a + "ple.layers");
    if (!pl.empty()) {
        h.ple_layer = (int) pl[0];
        h.ngram = (int) m.i(a + "ple.ngram_size");
        h.per_gram = (int) m.i(a + "ple.heads_per_ngram");
        h.ple_heads = (h.ngram - 1) * h.per_gram;
        h.ple_dim = (int) m.i(a + "embedding_length_per_layer_input");
        h.ple_k = (int) m.i(a + "ple.conv_kernel");
        h.ple_eos = (int) m.i(a + "ple.eos_token_id");
        for (auto v : m.ivec(a + "ple.layer_multipliers")) h.mult.push_back((uint64_t) v);
        for (auto v : m.ivec(a + "ple.head_offsets")) h.offs.push_back((uint64_t) v);
        for (auto v : m.ivec(a + "ple.head_vocab_sizes")) h.vsz.push_back((uint64_t) v);
    }
    h.n_expert = (int) m.i(a + "expert_count");
    h.k = (int) m.i(a + "expert_used_count");
    h.ff = (int) m.i(a + "expert_feed_forward_length");
    h.ff_sh = (int) m.i(a + "expert_shared_feed_forward_length");
    auto rec = m.ivec(a + "attention.recurrent_layers");
    const int interval = (int) m.i(a + "full_attention_interval", 4);
    for (int l = 0; l < h.n_layer; ++l) h.attn.push_back(rec.size() > (size_t) l ? rec[l] == 0 : ((l + 1) % interval == 0));
    h.vocab = (int) m.get("output.weight").ne[1];
    return h;
}

// ---- uploads of slices --------------------------------------------------------------------------------------------

struct Rows { const Tensor* t; int64_t r0, n; };

// rows of one or more tensors (same type and width), one after the other, as one matrix (or a stack of `mats`)
static DevMat upload_rows(const std::vector<Rows>& parts, int dev, const std::string& name, int64_t mats = 1) {
    const Tensor* t0 = parts.at(0).t;
    const size_t rb = t0->row_bytes();
    int64_t total = 0;
    for (const auto& p : parts) {
        if (p.t->type != t0->type || p.t->ne[0] != t0->ne[0]) { std::fprintf(stderr, "%s: parts of different type or width\n", name.c_str()); std::exit(1); }
        total += p.n;
    }
    std::vector<uint8_t> buf((size_t) total * rb);
    size_t off = 0;
    for (const auto& p : parts) { std::memcpy(buf.data() + off, p.t->data + (size_t) p.r0 * rb, (size_t) p.n * rb); off += (size_t) p.n * rb; }
    Tensor tmp;
    tmp.name = name; tmp.type = t0->type; tmp.data = buf.data(); tmp.nbytes = buf.size();
    tmp.ne = {t0->ne[0], total / mats, mats};
    DevMat dm = upload(tmp, dev, 0, mats, 0, total / mats);
    dm.name = name;
    return dm;
}

struct Cols { int64_t c0, n; };

// the given column ranges of every row of t, as one matrix (F32, BF16, Q8_0 with ranges in whole blocks)
static DevMat upload_cols(const Tensor& t, const std::vector<Cols>& cs, int dev, const std::string& name) {
    const auto& tr = traits(t.type);
    int64_t ncols = 0;
    for (const auto& c : cs) {
        if (c.c0 % tr.block || c.n % tr.block) { std::fprintf(stderr, "%s: columns not in whole blocks\n", name.c_str()); std::exit(1); }
        ncols += c.n;
    }
    const int64_t rows = t.ne[1];
    const size_t src_rb = t.row_bytes(), rb = (size_t) (ncols / tr.block) * tr.bytes;
    std::vector<uint8_t> buf((size_t) rows * rb);
    for (int64_t r = 0; r < rows; ++r) {
        size_t o = 0;
        for (const auto& c : cs) {
            const size_t n = (size_t) (c.n / tr.block) * tr.bytes;
            std::memcpy(buf.data() + (size_t) r * rb + o, t.data + (size_t) r * src_rb + (size_t) (c.c0 / tr.block) * tr.bytes, n);
            o += n;
        }
    }
    Tensor tmp;
    tmp.name = name; tmp.type = t.type; tmp.data = buf.data(); tmp.nbytes = buf.size();
    tmp.ne = {ncols, rows};
    DevMat dm = upload(tmp, dev, 0, 1, 0, rows);
    dm.name = name;
    return dm;
}

template <class T> static T* dalloc(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
    CK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
    return p;
}
static float* dvec(const std::vector<float>& v) {
    float* p = dalloc<float>(v.size());
    CK(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return p;
}
static std::vector<float> host_f32(const Tensor& t) {
    std::vector<float> v((size_t) t.ne[0] * t.rows());
    for (int64_t r = 0; r < t.rows(); ++r) dequant_row(t, r, v.data() + (size_t) r * t.ne[0]);
    return v;
}
static float* dvec(const Tensor& t) { return dvec(host_f32(t)); }

// [n / align] units split over C as evenly as they go, the extra units to the first cards (card 2 of the remote is the
// power-limited one): card c's first row and count
static std::pair<int64_t, int64_t> split(int64_t n, int c, int C, int64_t align = 1) {
    if (n % align) { std::fprintf(stderr, "split: %lld rows are not in units of %lld\n", (long long) n, (long long) align); std::exit(1); }
    const int64_t u = n / align, a = (u * c + C - 1) / C, b = (u * (c + 1) + C - 1) / C;
    return {a * align, (b - a) * align};
}

static size_t devmat_bytes(int type, int64_t rows, int64_t cols) {
    switch (type) {
        case W_Q8: return (size_t) rows * cols + (size_t) rows * (cols / 32) * 2;
        case W_Q6K: return (size_t) rows * (cols / 256) * 210;
        case W_BF16: return (size_t) rows * cols * 2;
        default: return (size_t) rows * cols * 4;
    }
}

// ---- the engine -------------------------------------------------------------------------------------------------

struct HcW { DevMat down, inject, up; float* norm = nullptr; bool sep = false; };

struct LayerC {
    HcW hca, hcf;
    // gated DeltaNet
    DevMat qkvz, ba, ssm_out;
    float *cw = nullptr, *dt = nullptr, *A = nullptr, *ssm_norm = nullptr, *ring = nullptr, *state = nullptr;
    int nk_l = 0, nv_l = 0, ch = 0;
    // attention
    DevMat aq, ak, av, aiq, aik, ao;
    int64_t r0q = 0, r0k = 0, r0v = 0, r0iq = 0, r0ik = 0, r0o = 0;
    float *qn_w = nullptr, *kn_w = nullptr, *iqn_w = nullptr, *ikn_w = nullptr, *scores = nullptr;
    __half *K = nullptr, *V = nullptr, *raw = nullptr, *pooled = nullptr;
    int *slots = nullptr, *nslots = nullptr;
    // PLE
    DevMat pk, pv;
    int64_t r0pk = 0, r0pv = 0;
    float *pn_k = nullptr, *pn_q = nullptr, *pn_c = nullptr, *pring = nullptr;
    void* pconv = nullptr;
    int pconv_f16 = 0;
    // MoE
    DevMat router, shg, shu, shd, eg, eu, ed;
    int n_loc = 0;
    int* place = nullptr;
};

struct Card {
    int dev = 0;
    cudaStream_t s = nullptr;
    int* epoch = nullptr;
    Step* st = nullptr;
    float *res, *xn, *lo_raw, *inj_raw, *lo_raw2, *inj_raw2, *gate, *mixed, *gbuf, *gbuf2, *part, *blk, *emb, *ple_emb;
    float *loc, *bab, *convout, *gdn_o, *qn, *kn, *iqn, *att, *gated, *apart, *mine, *rlog, *wts, *gy, *uy, *dy, *shg_y, *shu_y, *ysh, *logits;
    float* ple_gated;
    int *ids, *lids, *cpu_need;
    DevMat out;
    int64_t r0_out = 0;
    HcW hch;
    std::vector<LayerC> L;
    cudaGraphExec_t g_full = nullptr, g_nohead = nullptr;
};

// the CPU's experts: rows of each expert it holds copied into memory on the socket that reads them; `parts` 1 (one
// pool on socket 1) or 2 (gate/up and down rows halved, each half on its socket with its own pool)
struct CpuExperts {
    int parts = 1;
    std::vector<std::vector<int64_t>> off;    // [layer][expert] offset into each part's buffer, -1 if not on the CPU
    std::vector<const Tensor*> tg, tu, td;    // per layer
    uint8_t* buf[2] = {nullptr, nullptr};
    size_t bytes = 0;
    int count = 0;
};

struct Engine {
    const Model& m;
    Hp h;
    int C = 3;
    std::vector<Card> cards;
    ArShared* sh = nullptr;
    FfnIn* fin = nullptr;
    Step* step_h = nullptr;
    float *emb_h = nullptr, *ple_h = nullptr, *logits_h = nullptr;
    int* ids_h = nullptr;
    int ctx_max = 0, max_blocks = 0, local_cap = 0;
    std::vector<std::vector<int>> owner;      // [layer][expert]: card 0..2, or 3 for the CPU
    std::vector<std::vector<uint32_t>> counts;
    std::string profile_path, strata_profile;
    CpuExperts cpu;
    std::unique_ptr<SockPool> pool[2];
    std::thread cpu_thread;
    std::atomic<bool> cpu_stop{false};
    bool cpu_active = false;
    std::vector<int> history;   // the tokens of the sequence so far
    int pos = 0;
    long long picks = 0, cpu_picks = 0;   // routed experts used, and how many of them the CPU computed
    const Tensor* tok_embd = nullptr;
    const Tensor* ple_embd = nullptr;
    double load_s = 0;

    Engine(const Model& model, int ctx) : m(model), h(hp_of(model)) {
        ctx_max = ctx;
        max_blocks = (ctx + h.kpool - 1) / h.kpool + 1;
        local_cap = ((max_blocks + C - 1) / C + 1) * h.kpool;
        tok_embd = &m.get("token_embd.weight");
        ple_embd = m.find("per_layer_token_embd.weight");
    }
    ~Engine() {
        cpu_stop = true;
        if (cpu_thread.joinable()) cpu_thread.join();
        save_profile();
    }

    std::string bname(int l, const char* s) const { return "blk." + std::to_string(l) + "." + s; }
    const Tensor* T(int l, const char* s) const { return m.find(bname(l, s)); }

    // ---- expert placement ------------------------------------------------------------------------------------------
    void load_profile() {
        const char* home = std::getenv("HOME");
        std::string dir = std::string(home ? home : "/tmp") + "/.cache/autumn-engine";
        mkdir((std::string(home ? home : "/tmp") + "/.cache").c_str(), 0755);
        mkdir(dir.c_str(), 0755);
        std::string base = m.paths[0];
        base = base.substr(base.find_last_of('/') + 1);
        profile_path = dir + "/" + base + ".experts";
        counts.assign(h.n_layer, std::vector<uint32_t>(h.n_expert, 0));
        std::ifstream f(profile_path, std::ios::binary);
        if (f) {
            for (auto& v : counts) f.read(reinterpret_cast<char*>(v.data()), (std::streamsize) (v.size() * 4));
            if (f) return;
            counts.assign(h.n_layer, std::vector<uint32_t>(h.n_expert, 0));
        }
        if (!strata_profile.empty()) import_strata(strata_profile);
    }
    // a Strata expert profile ("STRP", version, layers, experts, then two count arrays of layers x experts at the end):
    // the two arrays summed
    void import_strata(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) { std::fprintf(stderr, "cannot read %s\n", path.c_str()); return; }
        const size_t size = (size_t) f.tellg(), n = (size_t) h.n_layer * h.n_expert;
        uint32_t hdr[4] = {};
        f.seekg(0);
        f.read(reinterpret_cast<char*>(hdr), 16);
        if (std::memcmp(hdr, "STRP", 4) != 0 || (int) hdr[2] != h.n_layer || (int) hdr[3] != h.n_expert || size < 16 + 2 * n * 4) {
            std::fprintf(stderr, "%s: not a Strata profile for %d layers x %d experts\n", path.c_str(), h.n_layer, h.n_expert);
            return;
        }
        std::vector<uint32_t> a(2 * n);
        f.seekg((std::streamoff) (size - 2 * n * 4));
        f.read(reinterpret_cast<char*>(a.data()), (std::streamsize) (2 * n * 4));
        for (int l = 0; l < h.n_layer; ++l)
            for (int e = 0; e < h.n_expert; ++e) counts[l][e] = a[(size_t) l * h.n_expert + e] + a[n + (size_t) l * h.n_expert + e];
        std::fprintf(stderr, "expert placement from the Strata profile %s\n", path.c_str());
    }
    void save_profile() const {
        if (profile_path.empty() || counts.empty()) return;
        std::ofstream f(profile_path, std::ios::binary | std::ios::trunc);
        for (const auto& v : counts) f.write(reinterpret_cast<const char*>(v.data()), (std::streamsize) (v.size() * 4));
    }
    size_t expert_bytes(int l) const {
        const Tensor* g = T(l, "ffn_gate_exps.weight");
        const Tensor* d = T(l, "ffn_down_exps.weight");
        return 2 * devmat_bytes(wtype_of(g->type), h.ff, h.E) + devmat_bytes(wtype_of(d->type), h.E, h.ff);
    }
    // the most-routed (layer, expert) pairs go to the cards until each card's budget is used; ties go layer by layer
    // in rank order, so with no profile every layer gets the same number
    void place_experts(const std::vector<size_t>& budget) {
        owner.assign(h.n_layer, std::vector<int>(h.n_expert, 3));
        struct Cand { uint32_t cnt; int rank, l, e; };
        std::vector<Cand> cand;
        for (int l = 0; l < h.n_layer; ++l) {
            std::vector<int> order(h.n_expert);
            for (int e = 0; e < h.n_expert; ++e) order[e] = e;
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return counts[l][a] > counts[l][b]; });
            for (int r = 0; r < h.n_expert; ++r) cand.push_back({counts[l][order[r]], r, l, order[r]});
        }
        std::stable_sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) {
            if (a.cnt != b.cnt) return a.cnt > b.cnt;
            if (a.rank != b.rank) return a.rank < b.rank;
            return a.l < b.l;
        });
        // each card's expected work in each layer (routings it serves, one more for every expert so an unprofiled layer
        // spreads its experts evenly), weighted by how slow the card is (AE_CARD_WEIGHTS=1,1,1.1)
        std::vector<double> wt(C, 1.0);
        if (const char* s = std::getenv("AE_CARD_WEIGHTS"))
            for (int d = 0; d < C && *s; ++d) { wt[d] = std::atof(s); while (*s && *s != ',') ++s; if (*s) ++s; }
        std::vector<size_t> used(C, 0);
        std::vector<std::vector<double>> load(h.n_layer, std::vector<double>(C, 0.0));
        for (const auto& c : cand) {
            const size_t b = expert_bytes(c.l);
            // the card with the least work in this layer that still has room
            int best = -1;
            for (int d = 0; d < C; ++d)
                if (used[d] + b <= budget[d] && (best < 0 || load[c.l][d] * wt[d] < load[c.l][best] * wt[best])) best = d;
            if (best < 0) continue;
            owner[c.l][c.e] = best;
            used[best] += b;
            load[c.l][best] += (double) c.cnt + 1.0;
        }
    }

    // ---- loading ---------------------------------------------------------------------------------------------------
    void load_hc(HcW& w, const char* norm, const char* down, const char* up, const char* inject, const char* merged, int l, int dev) {
        auto nm = [&](const char* s) { return l < 0 ? std::string(s) : bname(l, s); };
        w.norm = dvec(m.get(nm(norm)));
        const Tensor* mt = merged ? m.find(nm(merged)) : nullptr;
        if (mt) w.down = upload_rows({{mt, 0, mt->ne[1]}}, dev, nm(merged));
        else {
            const Tensor& dt = m.get(nm(down));
            w.down = upload_rows({{&dt, 0, dt.ne[1]}}, dev, nm(down));
            if (inject) { const Tensor& it = m.get(nm(inject)); w.inject = upload_rows({{&it, 0, it.ne[1]}}, dev, nm(inject)); w.sep = true; }
        }
        const Tensor& ut = m.get(nm(up));
        w.up = upload_rows({{&ut, 0, ut.ne[1]}}, dev, nm(up));
    }

    void load_card(int c) {
        Card& k = cards[c];
        k.dev = c;
        CK(cudaSetDevice(c));
        CK(cudaStreamCreateWithFlags(&k.s, cudaStreamNonBlocking));
        k.epoch = dalloc<int>(1);
        k.st = dalloc<Step>(1);
        const int E = h.E, HD = h.HD;
        k.res = dalloc<float>(HD); k.xn = dalloc<float>(HD); k.gate = dalloc<float>(HD);
        k.lo_raw = dalloc<float>(1024); k.inj_raw = dalloc<float>(64); k.lo_raw2 = dalloc<float>(1024); k.inj_raw2 = dalloc<float>(64);
        k.mixed = dalloc<float>(E);
        k.gbuf = dalloc<float>(16384); k.gbuf2 = dalloc<float>(16384); k.part = dalloc<float>(E); k.blk = dalloc<float>(16384);
        k.emb = dalloc<float>(E); k.ple_emb = dalloc<float>(E); k.ple_gated = dalloc<float>(HD);
        k.loc = dalloc<float>(32768); k.bab = dalloc<float>(1024); k.convout = dalloc<float>(32768); k.gdn_o = dalloc<float>(16384);
        k.qn = dalloc<float>((size_t) h.n_head * h.hd); k.kn = dalloc<float>((size_t) h.n_kv * h.hd); k.iqn = dalloc<float>((size_t) h.n_ih * h.idx_dim);
        k.att = dalloc<float>((size_t) h.n_head * h.hd); k.gated = dalloc<float>((size_t) h.n_head * h.hd);
        k.apart = dalloc<float>((size_t) kChunks * h.n_head * (ATT_HD + 2)); k.mine = dalloc<float>((size_t) h.n_head * (ATT_HD + 2));
        k.rlog = dalloc<float>(1024); k.wts = dalloc<float>(32); k.ids = dalloc<int>((size_t) h.n_layer * h.k); k.lids = dalloc<int>(32); k.cpu_need = dalloc<int>(1);
        k.gy = dalloc<float>((size_t) h.k * h.ff); k.uy = dalloc<float>((size_t) h.k * h.ff); k.dy = dalloc<float>((size_t) h.k * E);
        k.shg_y = dalloc<float>(h.ff_sh); k.shu_y = dalloc<float>(h.ff_sh); k.ysh = dalloc<float>(E);
        // the output head's rows and the final mix
        const Tensor& ot = m.get("output.weight");
        auto [r0, nr] = split(ot.ne[1], c, C);
        k.r0_out = r0;
        k.out = upload_rows({{&ot, r0, nr}}, c, "output.weight");
        k.logits = dalloc<float>(nr);
        load_hc(k.hch, "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", nullptr, nullptr, -1, c);
        k.L.resize(h.n_layer);
        for (int l = 0; l < h.n_layer; ++l) {
            LayerC& L = k.L[l];
            load_hc(L.hca, "hc_attn_norm.weight", "hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight", "hc_attn_down_inject.weight", l, c);
            load_hc(L.hcf, "hc_ffn_norm.weight", "hc_ffn_down.weight", "hc_ffn_up.weight", "hc_ffn_inject.weight", "hc_ffn_down_inject.weight", l, c);
            if (!h.attn[l]) load_gdn(L, l, c);
            else load_attn(L, l, c);
            if (l == h.ple_layer) load_ple(L, l, c);
            // router (+ the shared expert's gate as one more row), on every card
            const Tensor& gi = m.get(bname(l, "ffn_gate_inp.weight"));
            const Tensor& gs = m.get(bname(l, "ffn_gate_inp_shexp.weight"));
            L.router = upload_rows({{&gi, 0, gi.ne[1]}, {&gs, 0, 1}}, c, bname(l, "router"));
            // the shared expert: rows of gate/up, the same columns of down
            const Tensor& sg = m.get(bname(l, "ffn_gate_shexp.weight"));
            const Tensor& su = m.get(bname(l, "ffn_up_shexp.weight"));
            const Tensor& sd = m.get(bname(l, "ffn_down_shexp.weight"));
            auto [f0, fn] = split(h.ff_sh, c, C, 32);
            L.shg = upload_rows({{&sg, f0, fn}}, c, sg.name);
            L.shu = upload_rows({{&su, f0, fn}}, c, su.name);
            L.shd = upload_cols(sd, {{f0, fn}}, c, sd.name);
        }
    }

    void load_gdn(LayerC& L, int l, int c) {
        const int sd = h.sd, nk = h.nk, ratio = h.nv / h.nk;
        auto [j0, nkl] = split(nk, c, C);
        L.nk_l = (int) nkl; L.nv_l = (int) nkl * ratio; L.ch = (2 * L.nk_l + L.nv_l) * sd;
        const Tensor* merged = T(l, "attn_qkv_gate.weight");
        const Tensor* qkv = merged ? merged : &m.get(bname(l, "attn_qkv.weight"));
        const Tensor* zt = merged ? merged : &m.get(bname(l, "attn_gate.weight"));
        const int64_t zoff = merged ? (int64_t) (2 * nk + h.nv) * sd : 0;
        std::vector<Rows> rows;
        rows.push_back({qkv, j0 * sd, nkl * sd});
        rows.push_back({qkv, (nk + j0) * sd, nkl * sd});
        for (int r = 0; r < ratio; ++r) rows.push_back({qkv, (int64_t) (2 * nk) * sd + (j0 + (int64_t) r * nk) * sd, nkl * sd});
        for (int r = 0; r < ratio; ++r) rows.push_back({zt, zoff + (j0 + (int64_t) r * nk) * sd, nkl * sd});
        L.qkvz = upload_rows(rows, c, bname(l, "qkvz(local)"));
        // beta then alpha of the local value heads
        const Tensor* bam = T(l, "ssm_beta_alpha.weight");
        std::vector<Rows> br;
        for (int pass = 0; pass < 2; ++pass)
            for (int r = 0; r < ratio; ++r) {
                if (bam) br.push_back({bam, (int64_t) pass * h.nv + j0 + (int64_t) r * nk, nkl});
                else br.push_back({&m.get(bname(l, pass ? "ssm_alpha.weight" : "ssm_beta.weight")), j0 + (int64_t) r * nk, nkl});
            }
        L.ba = upload_rows(br, c, bname(l, "beta_alpha(local)"));
        // conv weights of the local channels ([K] per channel), dt bias, A
        const Tensor& cw = m.get(bname(l, "ssm_conv1d.weight"));
        const std::vector<float> cwf = host_f32(cw);
        const int K = h.conv_k;
        std::vector<int64_t> chans;
        for (int64_t i = 0; i < nkl * sd; ++i) chans.push_back(j0 * sd + i);
        for (int64_t i = 0; i < nkl * sd; ++i) chans.push_back((nk + j0) * sd + i);
        for (int r = 0; r < ratio; ++r) for (int64_t i = 0; i < nkl * sd; ++i) chans.push_back((int64_t) (2 * nk) * sd + (j0 + (int64_t) r * nk) * sd + i);
        std::vector<float> cl;
        for (int64_t ch : chans) for (int kk = 0; kk < K; ++kk) cl.push_back(cwf[(size_t) ch * K + kk]);
        L.cw = dvec(cl);
        const std::vector<float> dtf = host_f32(m.get(bname(l, "ssm_dt.bias"))), af = host_f32(m.get(bname(l, "ssm_a")));
        std::vector<float> dl, al;
        for (int r = 0; r < ratio; ++r) for (int64_t j = j0; j < j0 + nkl; ++j) { dl.push_back(dtf[j + (int64_t) r * nk]); al.push_back(af[j + (int64_t) r * nk]); }
        L.dt = dvec(dl); L.A = dvec(al);
        L.ssm_norm = dvec(m.get(bname(l, "ssm_norm.weight")));
        std::vector<Cols> oc;
        for (int r = 0; r < ratio; ++r) oc.push_back({(j0 + (int64_t) r * nk) * sd, nkl * sd});
        L.ssm_out = upload_cols(m.get(bname(l, "ssm_out.weight")), oc, c, bname(l, "ssm_out(local)"));
        L.ring = dalloc<float>((size_t) (K - 1) * L.ch);
        L.state = dalloc<float>((size_t) L.nv_l * sd * sd);
    }

    void load_attn(LayerC& L, int l, int c) {
        const Tensor& q = m.get(bname(l, "attn_q.weight"));
        const Tensor& kt = m.get(bname(l, "attn_k.weight"));
        const Tensor& vt = m.get(bname(l, "attn_v.weight"));
        const Tensor& iq = m.get(bname(l, "indexer.q_proj.weight"));
        const Tensor& ik = m.get(bname(l, "indexer.k_proj.weight"));
        const Tensor& o = m.get(bname(l, "attn_output.weight"));
        auto [h0, hn] = split(h.n_head, c, C);
        L.r0q = h0 * 2 * h.hd;
        L.aq = upload_rows({{&q, L.r0q, hn * 2 * h.hd}}, c, q.name);
        auto sk = split(kt.ne[1], c, C, 8); L.r0k = sk.first; L.ak = upload_rows({{&kt, sk.first, sk.second}}, c, kt.name);
        auto sv = split(vt.ne[1], c, C, 8); L.r0v = sv.first; L.av = upload_rows({{&vt, sv.first, sv.second}}, c, vt.name);
        auto si = split(iq.ne[1], c, C, 8); L.r0iq = si.first; L.aiq = upload_rows({{&iq, si.first, si.second}}, c, iq.name);
        auto sj = split(ik.ne[1], c, C, 8); L.r0ik = sj.first; L.aik = upload_rows({{&ik, sj.first, sj.second}}, c, ik.name);
        auto so = split(o.ne[1], c, C, 32); L.r0o = so.first; L.ao = upload_rows({{&o, so.first, so.second}}, c, o.name);
        L.qn_w = dvec(m.get(bname(l, "attn_q_norm.weight")));
        L.kn_w = dvec(m.get(bname(l, "attn_k_norm.weight")));
        L.iqn_w = dvec(m.get(bname(l, "indexer.q_norm.weight")));
        L.ikn_w = dvec(m.get(bname(l, "indexer.k_norm.weight")));
        const size_t kvn = (size_t) local_cap * h.n_kv * h.hd;
        L.K = dalloc<__half>(kvn); L.V = dalloc<__half>(kvn);
        L.raw = dalloc<__half>((size_t) h.kpool * h.idx_dim);
        L.pooled = dalloc<__half>((size_t) max_blocks * h.idx_dim);
        L.scores = dalloc<float>(max_blocks);
        L.slots = dalloc<int>((size_t) h.top_k + 2 * h.kpool);
        L.nslots = dalloc<int>(1);
    }

    void load_ple(LayerC& L, int l, int c) {
        const Tensor& kt = m.get(bname(l, "ple_key.weight"));
        const Tensor& vt = m.get(bname(l, "ple_value.weight"));
        auto sk = split(kt.ne[1], c, C, 8); L.r0pk = sk.first; L.pk = upload_rows({{&kt, sk.first, sk.second}}, c, kt.name);
        auto sv = split(vt.ne[1], c, C, 8); L.r0pv = sv.first; L.pv = upload_rows({{&vt, sv.first, sv.second}}, c, vt.name);
        L.pn_k = dvec(m.get(bname(l, "ple_norm_key.weight")));
        L.pn_q = dvec(m.get(bname(l, "ple_norm_query.weight")));
        L.pn_c = dvec(m.get(bname(l, "ple_norm_conv.weight")));
        const Tensor& cw = m.get(bname(l, "ple_conv1d.weight"));
        L.pconv_f16 = cw.type == T_F16;
        if (cw.type != T_F16 && cw.type != T_F32) { std::fprintf(stderr, "ple_conv1d: type %s not read\n", traits(cw.type).name); std::exit(1); }
        CK(cudaMalloc(&L.pconv, cw.nbytes));
        CK(cudaMemcpy(L.pconv, cw.data, cw.nbytes, cudaMemcpyHostToDevice));
        L.pring = dalloc<float>((size_t) (h.ple_k - 1) * h.ngram * h.HD);
    }

    void load_experts(int c) {
        Card& k = cards[c];
        CK(cudaSetDevice(c));
        for (int l = 0; l < h.n_layer; ++l) {
            LayerC& L = k.L[l];
            std::vector<int> mine;
            std::vector<int> place(h.n_expert);
            // slots on every card in expert order; the table is the same on every card
            std::vector<int> next(4, 0);
            for (int e = 0; e < h.n_expert; ++e) {
                const int o = owner[l][e];
                place[e] = (o << 24) | next[o]++;
                if (o == c) mine.push_back(e);
            }
            L.place = dalloc<int>(h.n_expert);
            CK(cudaMemcpy(L.place, place.data(), place.size() * 4, cudaMemcpyHostToDevice));
            L.n_loc = (int) mine.size();
            if (mine.empty()) continue;
            const Tensor* g = T(l, "ffn_gate_exps.weight");
            const Tensor* u = T(l, "ffn_up_exps.weight");
            const Tensor* d = T(l, "ffn_down_exps.weight");
            std::vector<Rows> rg, ru, rd;
            for (int e : mine) { rg.push_back({g, (int64_t) e * h.ff, h.ff}); ru.push_back({u, (int64_t) e * h.ff, h.ff}); rd.push_back({d, (int64_t) e * h.E, h.E}); }
            L.eg = upload_rows(rg, c, g->name, (int64_t) mine.size());
            L.eu = upload_rows(ru, c, u->name, (int64_t) mine.size());
            L.ed = upload_rows(rd, c, d->name, (int64_t) mine.size());
            // an expert has one owner: its bytes are not read again
            for (int e : mine) {
                m.release_bytes(*g, (size_t) e * h.ff * g->row_bytes(), (size_t) h.ff * g->row_bytes(), lean);
                m.release_bytes(*u, (size_t) e * h.ff * u->row_bytes(), (size_t) h.ff * u->row_bytes(), lean);
                m.release_bytes(*d, (size_t) e * h.E * d->row_bytes(), (size_t) h.E * d->row_bytes(), lean);
            }
        }
    }

    // the CPU's copies as the placement makes them: how many parts (one pool on socket 1, or the rows halved over both
    // sockets above 40% of the experts) and the bytes of all parts together
    std::pair<int, size_t> cpu_layout() const {
        int count = 0;
        for (int l = 0; l < h.n_layer; ++l) for (int e = 0; e < h.n_expert; ++e) count += owner[l][e] == 3;
        const int P = (double) count / ((double) h.n_layer * h.n_expert) > 0.40 ? 2 : 1;
        size_t total = 0;
        for (int l = 0; l < h.n_layer; ++l) {
            const size_t per = 2 * (size_t) (h.ff / P) * T(l, "ffn_gate_exps.weight")->row_bytes() + (size_t) (h.E / P) * T(l, "ffn_down_exps.weight")->row_bytes();
            for (int e = 0; e < h.n_expert; ++e) if (owner[l][e] == 3) total += (per + 63) / 64 * 64;
        }
        return {P, total * P};
    }

    void load_cpu_experts() {
        cpu.tg.resize(h.n_layer); cpu.tu.resize(h.n_layer); cpu.td.resize(h.n_layer);
        cpu.off.assign(h.n_layer, std::vector<int64_t>(h.n_expert, -1));
        size_t total = 0;
        int count = 0;
        for (int l = 0; l < h.n_layer; ++l) {
            cpu.tg[l] = T(l, "ffn_gate_exps.weight"); cpu.tu[l] = T(l, "ffn_up_exps.weight"); cpu.td[l] = T(l, "ffn_down_exps.weight");
            for (int e = 0; e < h.n_expert; ++e) if (owner[l][e] == 3) ++count;
        }
        cpu.count = count;
        // AE_SKIP_CPU=1: timing only, the CPU's experts are left out (the output is wrong)
        if (count == 0 || std::getenv("AE_SKIP_CPU")) return;
        cpu.parts = cpu_layout().first;
        const int P = cpu.parts;
        for (int l = 0; l < h.n_layer; ++l) {
            const size_t per = 2 * (size_t) (h.ff / P) * cpu.tg[l]->row_bytes() + (size_t) (h.E / P) * cpu.td[l]->row_bytes();
            for (int e = 0; e < h.n_expert; ++e)
                if (owner[l][e] == 3) { cpu.off[l][e] = (int64_t) total; total += (per + 63) / 64 * 64; }
        }
        cpu.bytes = total;
        // each part's memory first touched on the socket that reads it (socket 1 for a single pool or the second half,
        // socket 0 for the first), the two at once
        {
            std::vector<std::thread> th;
            for (int p = 0; p < P; ++p)
                th.emplace_back([&, p]() {
                    pin_core(P == 1 || p == 1 ? 31 : 1);
                    const size_t sz = (total + 4095) / 4096 * 4096;
                    uint8_t* b = (uint8_t*) std::aligned_alloc(4096, sz);
                    for (size_t o = 0; o < sz; o += 4096) b[o] = 0;
                    cpu.buf[p] = b;
                });
            for (auto& t : th) t.join();
        }
        // then every expert's parts copied together, so each expert is read from the file once and its pages let go
        for (int l = 0; l < h.n_layer; ++l)
            for (int e = 0; e < h.n_expert; ++e) {
                if (cpu.off[l][e] < 0) continue;
                const size_t rg = cpu.tg[l]->row_bytes(), rd = cpu.td[l]->row_bytes();
                const int hf = h.ff / P, hn = h.E / P;
                for (int p = 0; p < P; ++p) {
                    uint8_t* dst = cpu.buf[p] + cpu.off[l][e];
                    const int64_t g0 = (int64_t) e * h.ff + (int64_t) p * hf, d0 = (int64_t) e * h.E + (int64_t) p * hn;
                    std::memcpy(dst, cpu.tg[l]->data + g0 * rg, (size_t) hf * rg);
                    std::memcpy(dst + (size_t) hf * rg, cpu.tu[l]->data + g0 * rg, (size_t) hf * rg);
                    std::memcpy(dst + 2 * (size_t) hf * rg, cpu.td[l]->data + d0 * rd, (size_t) hn * rd);
                }
                m.release_bytes(*cpu.tg[l], (size_t) e * h.ff * rg, (size_t) h.ff * rg, lean);
                m.release_bytes(*cpu.tu[l], (size_t) e * h.ff * rg, (size_t) h.ff * rg, lean);
                m.release_bytes(*cpu.td[l], (size_t) e * h.E * rd, (size_t) h.E * rd, lean);
            }
        std::vector<int> c0, c1;
        const int threads = std::getenv("AE_CPU_THREADS") ? std::atoi(std::getenv("AE_CPU_THREADS")) : 10;
        for (int i = 0; i < threads; ++i) { c0.push_back(3 + i); c1.push_back(17 + i); }
        if (P == 1) pool[0] = std::make_unique<SockPool>(c1);
        else { pool[0] = std::make_unique<SockPool>(c0); pool[1] = std::make_unique<SockPool>(c1); }
        cpu_active = true;
        cpu_thread = std::thread([this]() { cpu_member(); });
    }

    // the CPU as a 4th member of every FFN all-reduce: card 0 hands it the FFN input and the routing
    void cpu_member() {
        pin_core(16);
        const int E = h.E, ff = h.ff, P = cpu.parts, hf = ff / P, hn = E / P;
        std::vector<float> x(E), hbuf((size_t) h.k * ff), yd((size_t) h.k * E), y(E);
        int last = fin->seq;
        long spins = 0;
        while (!cpu_stop.load(std::memory_order_relaxed)) {
            if (fin->seq == last) {
                // between requests (not between layers) back off, so an idle engine does not hold a core at 100%
                if (++spins > 2000000) std::this_thread::sleep_for(std::chrono::microseconds(50));
                else _mm_pause();
                continue;
            }
            spins = 0;
            const double tc0 = now_ms();
            last = fin->seq;
            std::atomic_thread_fence(std::memory_order_acquire);
            const int l = fin->layer, e = fin->epoch;
            for (int i = 0; i < E; ++i) x[i] = fin->x[i];
            std::vector<int> ex;
            std::vector<float> wv;
            for (int j = 0; j < h.k; ++j) {
                const int id = fin->ids[j];
                if (id >= 0 && id < h.n_expert && cpu.off[l][id] >= 0) { ex.push_back(id); wv.push_back(fin->w[j]); }
            }
            const int cnt = (int) ex.size();
            if (cnt > 0) {
                const Tensor *tg = cpu.tg[l], *td = cpu.td[l];
                const size_t rg = tg->row_bytes(), rd = td->row_bytes();
                auto gu = [&](int p) {
                    return [&, p](int t) {
                        const int TT = pool[p]->n;
                        const int64_t tot = (int64_t) cnt * hf;
                        for (int64_t i = tot * t / TT; i < tot * (t + 1) / TT; ++i) {
                            const int64_t j = i / hf, rr = i % hf;
                            const uint8_t* b = cpu.buf[p] + cpu.off[l][ex[j]];
                            const float g = dot_row(tg->type, b + rr * rg, x.data(), E);
                            const float u = dot_row(tg->type, b + (size_t) hf * rg + rr * rg, x.data(), E);
                            hbuf[(size_t) j * ff + (size_t) p * hf + rr] = g / (1.f + std::exp(-g)) * u;
                        }
                    };
                };
                auto dn = [&](int p) {
                    return [&, p](int t) {
                        const int TT = pool[p]->n;
                        const int64_t tot = (int64_t) cnt * hn;
                        for (int64_t i = tot * t / TT; i < tot * (t + 1) / TT; ++i) {
                            const int64_t j = i / hn, rr = i % hn;
                            const uint8_t* b = cpu.buf[p] + cpu.off[l][ex[j]] + 2 * (size_t) hf * rg;
                            yd[(size_t) j * E + (size_t) p * hn + rr] = dot_row(td->type, b + rr * rd, hbuf.data() + (size_t) j * ff, ff);
                        }
                    };
                };
                for (int p = 0; p < P; ++p) pool[p]->start(gu(p));
                for (int p = 0; p < P; ++p) pool[p]->wait();
                for (int p = 0; p < P; ++p) pool[p]->start(dn(p));
                for (int p = 0; p < P; ++p) pool[p]->wait();
                for (int i = 0; i < E; ++i) { float v = 0.f; for (int j = 0; j < cnt; ++j) v += wv[j] * yd[(size_t) j * E + i]; y[i] = v; }
            } else {
                std::fill(y.begin(), y.end(), 0.f);
            }
            std::memcpy(sh->slot[C][e & 1], y.data(), (size_t) E * 4);
            std::atomic_thread_fence(std::memory_order_release);
            sh->flag[C] = e;
            cpu_ms += now_ms() - tc0;
            ++cpu_calls;
            cpu_experts_done += cnt;
        }
    }
    double cpu_ms = 0;
    long long cpu_calls = 0, cpu_experts_done = 0;
    bool lean = false;

    void load() {
        const double t0 = now_ms();
        C = std::min(n_cards(), 3);
        if (C != 3) std::printf("note: %d card(s); the engine is built for 3\n", C);
        cards.resize(C);
        CK(cudaHostAlloc(&sh, sizeof(ArShared), cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset((void*) sh, 0, sizeof(ArShared));
        CK(cudaHostAlloc(&fin, sizeof(FfnIn), cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset((void*) fin, 0, sizeof(FfnIn));
        CK(cudaHostAlloc(&step_h, sizeof(Step), cudaHostAllocPortable));
        CK(cudaHostAlloc(&emb_h, (size_t) h.E * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc(&ple_h, (size_t) h.E * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc(&logits_h, (size_t) h.vocab * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc(&ids_h, (size_t) h.n_layer * h.k * 4, cudaHostAllocPortable));
        std::vector<std::thread> th;
        for (int c = 0; c < C; ++c) th.emplace_back([this, c]() { load_card(c); });
        for (auto& t : th) t.join();
        // whatever is left on each card holds routed experts
        load_profile();
        const size_t margin = (size_t) (std::getenv("AE_VRAM_MARGIN_MIB") ? std::atoi(std::getenv("AE_VRAM_MARGIN_MIB")) : 600) << 20;
        std::vector<size_t> budget(C);
        for (int c = 0; c < C; ++c) {
            size_t fr = 0, tot = 0;
            CK(cudaSetDevice(c));
            CK(cudaMemGetInfo(&fr, &tot));
            budget[c] = fr > margin ? fr - margin : 0;
        }
        place_experts(budget);
        // RAM: the engine pins (mlock) only what fits in all but a reserve for the rest of the system
        // (AE_RAM_RESERVE_GIB, default 56): first the CPU's expert copies (swapped out, an expert costs 30x more), then
        // the tables read every token, the embedding and the PLE hash table (from the disk, a token's PLE rows cost
        // milliseconds); a table that does not fit is left to the page cache
        const size_t reserve = (size_t) (std::getenv("AE_RAM_RESERVE_GIB") ? std::atoi(std::getenv("AE_RAM_RESERVE_GIB")) : 56) << 30;
        const size_t ram = mem_info("MemTotal:");
        const size_t pin_budget = ram > reserve ? ram - reserve : 0;
        const size_t cpu_need = cpu_layout().second;
        const bool pin_cpu = cpu_need <= pin_budget;
        const size_t tables = tok_embd->nbytes + (ple_embd ? ple_embd->nbytes : 0);
        const bool pin_tables = (pin_cpu ? cpu_need : 0) + tables <= pin_budget;
        // lean: the file's pages leave the page cache as soon as they are read, when the file and the CPU's copies
        // together would not fit in the pinning budget (Qwen3.8-Flash-Next); a smaller model keeps its cache, so the
        // next start reads it from RAM (Swift: 15 s against 105 s)
        size_t file_bytes = 0;
        for (const auto& t : m.tensors) file_bytes += t.nbytes;
        lean = file_bytes + cpu_need > pin_budget || std::getenv("AE_LEAN");
        std::thread prefetch([this, pin_tables]() {
            m.keep_resident(*tok_embd, false);
            if (ple_embd && pin_tables) m.keep_resident(*ple_embd, false);
        });
        th.clear();
        for (int c = 0; c < C; ++c) th.emplace_back([this, c]() { load_experts(c); });
        load_cpu_experts();
        for (auto& t : th) t.join();
        int on_cards = 0;
        for (auto& v : owner) for (int o : v) on_cards += o < 3;
        // every weight is now on a card or in the CPU's own copy: only the embedding tables are read from the file
        for (const auto& t : m.tensors)
            if (&t != tok_embd && &t != ple_embd) m.release(t, lean);
        prefetch.join();
        bool locked = pin_cpu;
        if (pin_cpu)
            for (int p = 0; p < cpu.parts; ++p)
                if (cpu.buf[p] && mlock(cpu.buf[p], cpu.bytes) != 0) locked = false;
        if (cpu.count && !locked)
            std::fprintf(stderr, "note: the CPU's experts (%.1f GiB) are not locked in RAM (budget %.1f GiB); they may be swapped\n", gib((double) cpu_need), gib((double) pin_budget));
        bool tables_locked = pin_tables && m.keep_resident(*tok_embd, true);
        if (ple_embd && tables_locked) tables_locked = m.keep_resident(*ple_embd, true);
        if (!tables_locked)
            std::fprintf(stderr, "note: the embedding tables (%.1f GiB) are left to the page cache (pinning budget %.1f GiB, the CPU's experts %.1f GiB)\n",
                         gib((double) tables), gib((double) pin_budget), gib((double) cpu_need));
        load_s = (now_ms() - t0) / 1000.0;
        std::fprintf(stderr, "loaded in %.1f s: %d of %d routed experts on the cards, %d in RAM (%.1f GiB, %s)%s\n", load_s, on_cards,
                     h.n_layer * h.n_expert, cpu.count, gib((double) cpu.bytes * cpu.parts),
                     cpu.parts == 2 ? "both sockets" : "socket 1", counts_any() ? ", placed by the routing profile" : ", no routing profile yet");
        for (int c = 0; c < C; ++c) { capture(c, true); capture(c, false); }
    }
    static size_t mem_info(const char* key) {
        std::ifstream f("/proc/meminfo");
        std::string line;
        while (std::getline(f, line))
            if (line.compare(0, std::strlen(key), key) == 0) return (size_t) std::strtoull(line.c_str() + std::strlen(key), nullptr, 10) << 10;
        return 0;
    }
    bool counts_any() const { for (auto& v : counts) for (auto x : v) if (x) return true; return false; }

    // ---- one token as a graph per card ------------------------------------------------------------------------------
    static constexpr int kChunks = 32;

    // a block's output not yet added into the streams: its inject (raw) and its output
    struct Pend { const float* inj = nullptr; const float* b = nullptr; };

    // the pending combine and the mix's norm in one kernel, then down (+ inject), up on silu(lo / HC), the mix; returns
    // where the raw inject of this mix is, for its combine
    const float* hc_mix(Card& k, HcW& w, float* out, float* lo_raw, float* inj_raw, Pend& pend) {
        const int E = h.E, HC = h.HC;
        const float inv = 1.f / (float) HC;
        k_combine_rms<<<HC, 256, 0, k.s>>>(k.res, pend.inj, inv, pend.b, w.norm, k.xn, E, h.eps);
        pend = Pend{};
        gemv(w.down, k.xn, lo_raw, 1, nullptr, 0, 0, k.s);
        if (w.sep) gemv(w.inject, k.xn, inj_raw, 1, nullptr, 0, 0, k.s);
        gemv(w.up, lo_raw, k.gate, 1, nullptr, 0, 0, k.s, nullptr, inv);
        k_hc_mix<<<(E + 255) / 256, 256, 0, k.s>>>(k.xn, k.gate, E, HC, inv, out);
        return w.sep ? inj_raw : lo_raw + h.LR;
    }

    void ar(Card& k, const float* in, int n, float* out, int members) {
        ar_fused<<<1, 512, 0, k.s>>>(in, sh, k.dev, members, n, k.epoch, out);
    }

    void launch_attn_partial(Card& k, LayerC& L) {
        const int G = h.n_head / h.n_kv;
        dim3 grid(kChunks, h.n_kv);
        const float scale = 1.f / sqrtf((float) h.hd);
        if (G == 8) attn_qsa_partial<8, 4><<<grid, 256, 0, k.s>>>(L.K, L.V, k.qn, k.st, k.dev, L.slots, L.nslots, h.n_kv, scale, k.apart);
        else if (G == 12) attn_qsa_partial<12, 6><<<grid, 256, 0, k.s>>>(L.K, L.V, k.qn, k.st, k.dev, L.slots, L.nslots, h.n_kv, scale, k.apart);
        else { std::fprintf(stderr, "no attention kernel for %d query heads per KV head\n", G); std::exit(1); }
    }

    void capture(int c, bool head) {
        Card& k = cards[c];
        CK(cudaSetDevice(c));
        const int E = h.E, HC = h.HC, HD = h.HD;
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(k.s, cudaStreamCaptureModeThreadLocal));
        CK(cudaMemcpyAsync(k.st, step_h, sizeof(Step), cudaMemcpyHostToDevice, k.s));
        CK(cudaMemcpyAsync(k.emb, emb_h, (size_t) E * 4, cudaMemcpyHostToDevice, k.s));
        if (h.ple_layer >= 0) CK(cudaMemcpyAsync(k.ple_emb, ple_h, (size_t) E * 4, cudaMemcpyHostToDevice, k.s));
        k_embed<<<(HD + 255) / 256, 256, 0, k.s>>>(k.emb, k.res, E, HC);
        const float inv_hc = 1.f / (float) HC;
        Pend pend;
        for (int l = 0; l < h.n_layer; ++l) {
            LayerC& L = k.L[l];
            int* ids = k.ids + (size_t) l * h.k;
            if (l == h.ple_layer) {
                if (pend.b) k_hc_combine<<<(HD + 255) / 256, 256, 0, k.s>>>(k.res, pend.inj, inv_hc, pend.b, E, HC);
                pend = Pend{};
                CK(cudaMemsetAsync(k.gbuf, 0, (size_t) (HD + E) * 4, k.s));
                gemv(L.pk, k.ple_emb, k.gbuf + L.r0pk, 1, nullptr, 0, 0, k.s);
                gemv(L.pv, k.ple_emb, k.gbuf + HD + L.r0pv, 1, nullptr, 0, 0, k.s);
                ar(k, k.gbuf, HD + E, k.gbuf2, C);
                k_ple_gate<<<HC, 256, 0, k.s>>>(k.gbuf2, k.gbuf2 + HD, k.res, L.pn_k, L.pn_q, k.ple_gated, E, h.eps);
                k_ple_conv<<<HC, 256, 0, k.s>>>(k.ple_gated, L.pn_c, L.pconv, L.pconv_f16, L.pring, (h.ple_k - 1) * h.ngram, k.res, E, HC, h.ple_k,
                                               h.ngram, k.st, h.eps);
            }
            const float* inj_a = hc_mix(k, L.hca, k.mixed, k.lo_raw, k.inj_raw, pend);
            if (!h.attn[l]) {
                gemv(L.qkvz, k.mixed, k.loc, 1, nullptr, 0, 0, k.s);
                gemv(L.ba, k.mixed, k.bab, 1, nullptr, 0, 0, k.s);
                k_gdn_conv<<<(L.ch + 255) / 256, 256, 0, k.s>>>(k.loc, L.cw, L.ring, k.convout, L.ch, h.conv_k, k.st);
                k_gdn_step<<<L.nv_l, 256, 0, k.s>>>(k.convout, k.loc + L.ch, k.bab, k.bab + L.nv_l, L.dt, L.A, L.ssm_norm, L.state, k.gdn_o,
                                                    L.nk_l, L.nv_l, h.eps);
                gemv(L.ssm_out, k.gdn_o, k.part, 1, nullptr, 0, 0, k.s);
                ar(k, k.part, E, k.blk, C);
            } else {
                // the projections, gathered: [q|gate per head (n_head x 2hd) | k | v | indexer q | indexer k]
                const int oq = 0, ok = h.n_head * 2 * h.hd, ov = ok + h.n_kv * h.hd, oiq = ov + h.n_kv * h.hd, oik = oiq + h.n_ih * h.idx_dim;
                const int n_g = oik + h.idx_dim;
                CK(cudaMemsetAsync(k.gbuf, 0, (size_t) n_g * 4, k.s));
                gemv(L.aq, k.mixed, k.gbuf + oq + L.r0q, 1, nullptr, 0, 0, k.s);
                gemv(L.ak, k.mixed, k.gbuf + ok + L.r0k, 1, nullptr, 0, 0, k.s);
                gemv(L.av, k.mixed, k.gbuf + ov + L.r0v, 1, nullptr, 0, 0, k.s);
                gemv(L.aiq, k.mixed, k.gbuf + oiq + L.r0iq, 1, nullptr, 0, 0, k.s);
                gemv(L.aik, k.mixed, k.gbuf + oik + L.r0ik, 1, nullptr, 0, 0, k.s);
                ar(k, k.gbuf, n_g, k.gbuf2, C);
                k_norm_rope<<<h.n_head, 256, 0, k.s>>>(k.gbuf2 + oq, 2 * h.hd, k.qn, h.hd, L.qn_w, k.st, 0, h.kpool, h.n_rot, h.theta_scale, h.eps);
                k_norm_rope<<<h.n_kv, 256, 0, k.s>>>(k.gbuf2 + ok, h.hd, k.kn, h.hd, L.kn_w, k.st, 0, h.kpool, h.n_rot, h.theta_scale, h.eps);
                k_kv_write<<<4, 256, 0, k.s>>>(k.kn, k.gbuf2 + ov, L.K, L.V, k.st, c, C, h.kpool, h.n_kv * h.hd);
                k_norm_rope<<<h.n_ih, 128, 0, k.s>>>(k.gbuf2 + oiq, h.idx_dim, k.iqn, h.idx_dim, L.iqn_w, k.st, 0, h.kpool, h.n_rot, h.theta_scale, h.eps);
                k_idx_pool<<<1, 128, 0, k.s>>>(k.gbuf2 + oik, L.raw, L.pooled, L.ikn_w, k.st, h.kpool, h.n_rot, h.theta_scale, h.eps);
                k_idx_score<<<56, 256, 0, k.s>>>(k.iqn, h.n_ih, L.pooled, k.st, 1.f / sqrtf((float) h.idx_dim), L.scores);
                k_idx_select<<<1, 1024, 0, k.s>>>(L.scores, k.st, c, C, h.kpool, h.top_k / h.kpool, L.slots, L.nslots);
                launch_attn_partial(k, L);
                attn_reduce_partial<<<h.n_head, 256, 0, k.s>>>(k.apart, kChunks, h.n_head, k.mine);
                ar_publish<<<1, 256, 0, k.s>>>(k.mine, sh, c, h.n_head * (ATT_HD + 2), k.epoch);
                attn_gather_combine<<<h.n_head, 256, 0, k.s>>>(sh, C, h.n_head, k.epoch, k.att);
                k_attn_gate<<<(h.n_head * h.hd + 255) / 256, 256, 0, k.s>>>(k.att, k.gbuf2 + oq, h.hd, k.gated, h.n_head * h.hd);
                CK(cudaMemsetAsync(k.part, 0, (size_t) E * 4, k.s));
                gemv(L.ao, k.gated, k.part + L.r0o, 1, nullptr, 0, 0, k.s);
                ar(k, k.part, E, k.blk, C);
            }
            pend = Pend{inj_a, k.blk};
            // the MoE
            const float* inj_f = hc_mix(k, L.hcf, k.mixed, k.lo_raw2, k.inj_raw2, pend);
            gemv(L.router, k.mixed, k.rlog, 1, nullptr, 0, 0, k.s);
            k_route<<<1, 256, 0, k.s>>>(k.rlog, h.n_expert, h.k, ids, k.wts, L.place, c, k.lids, k.cpu_need);
            if (c == 0 && cpu_active) k_publish_ffn<<<1, 256, 0, k.s>>>(k.mixed, ids, k.wts, h.k, E, l, k.epoch, fin, k.cpu_need);
            gemv2(L.shg, L.shu, k.mixed, k.shg_y, k.shu_y, 1, nullptr, 0, k.s);
            gemv(L.shd, k.shg_y, k.ysh, 1, nullptr, 0, 0, k.s, k.shu_y);
            if (L.n_loc > 0) {
                gemv2(L.eg, L.eu, k.mixed, k.gy, k.uy, h.k, k.lids, h.ff, k.s);
                gemv(L.ed, k.gy, k.dy, h.k, k.lids, h.ff, E, k.s, k.uy);
            }
            k_moe_sum<<<(E + 255) / 256, 256, 0, k.s>>>(k.dy, k.lids, k.wts, h.k, k.ysh, k.rlog + h.n_expert, E, k.part);
            ar_fused<<<1, 512, 0, k.s>>>(k.part, sh, c, C, E, k.epoch, k.blk, 0, nullptr, nullptr, 0, cpu_active ? k.cpu_need : nullptr);
            pend = Pend{inj_f, k.blk};
        }
        // the routing of every layer, for the profile
        if (c == 0) CK(cudaMemcpyAsync(ids_h, k.ids, (size_t) h.n_layer * h.k * 4, cudaMemcpyDeviceToHost, k.s));
        if (head) {
            hc_mix(k, k.hch, k.mixed, k.lo_raw, k.inj_raw, pend);
            gemv(k.out, k.mixed, k.logits, 1, nullptr, 0, 0, k.s);
            CK(cudaMemcpyAsync(logits_h + k.r0_out, k.logits, (size_t) k.out.rows * 4, cudaMemcpyDeviceToHost, k.s));
        }
        CK(cudaStreamEndCapture(k.s, &g));
        CK(cudaGraphInstantiate(head ? &k.g_full : &k.g_nohead, g, 0));
        CK(cudaGraphDestroy(g));
    }

    // ---- a token -----------------------------------------------------------------------------------------------------
    void set_inputs(int tok) {
        Step s{};
        s.pos = pos;
        s.n_pool = (pos + 1) / h.kpool;
        s.dense = s.n_pool <= h.top_k / h.kpool;
        const int fb = (pos + 1) / h.kpool, part = (pos + 1) % h.kpool;
        for (int c = 0; c < C; ++c) s.n_local[c] = (fb / C + (c < fb % C ? 1 : 0)) * h.kpool + (part > 0 && fb % C == c ? part : 0);
        *step_h = s;
        dequant_row(*tok_embd, tok, emb_h);
        if (h.ple_layer >= 0) {
            // the n-gram hash rows: the token and up to ngram-1 before it; an EOS (or the sequence start) cuts the window
            std::vector<int64_t> cx(h.ngram);
            cx[0] = tok;
            bool cut = false;
            for (int s2 = 1; s2 < h.ngram; ++s2) {
                const int64_t t = cut || pos - s2 < 0 ? -1 : history[pos - s2];
                cut = cut || t < 0 || t == h.ple_eos;
                cx[s2] = cut ? h.ple_eos : t;
            }
            std::vector<float> row(h.ple_dim);
            for (int n = 2; n <= h.ngram; ++n) {
                uint64_t mixed = (uint64_t) cx[0] * h.mult[0];
                for (int j = 1; j < n; ++j) mixed ^= (uint64_t) cx[j] * h.mult[j];
                const int base = (n - 2) * h.per_gram;
                for (int gq = 0; gq < h.per_gram; ++gq) {
                    const int hh = base + gq;
                    const int64_t r = (int64_t) (mixed % h.vsz[hh] + h.offs[hh]);
                    dequant_row(*ple_embd, r, ple_h + (size_t) hh * h.ple_dim);
                }
            }
        }
    }

    // run token `tok` at the next position; logits to logits_h when want_logits
    void step(int tok, bool want_logits) {
        if (pos >= ctx_max) { std::fprintf(stderr, "context full (%d)\n", ctx_max); std::exit(1); }
        history.resize(pos);
        history.push_back(tok);
        set_inputs(tok);
        for (int c = 0; c < C; ++c) { CK(cudaSetDevice(c)); CK(cudaGraphLaunch(want_logits ? cards[c].g_full : cards[c].g_nohead, cards[c].s)); }
        for (int c = 0; c < C; ++c) { CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(cards[c].s)); }
        for (int l = 0; l < h.n_layer; ++l)
            for (int j = 0; j < h.k; ++j) {
                const int e = ids_h[l * h.k + j];
                if (e < 0 || e >= h.n_expert) continue;
                ++counts[l][e];
                ++picks;
                cpu_picks += owner[l][e] == 3;
            }
        ++pos;
    }

    // a new sequence: positions from 0, the recurrent states and conv histories cleared (the KV cache is overwritten)
    void reset() {
        pos = 0;
        history.clear();
        for (int c = 0; c < C; ++c) {
            CK(cudaSetDevice(c));
            for (auto& L : cards[c].L) {
                if (L.state) CK(cudaMemset(L.state, 0, (size_t) L.nv_l * h.sd * h.sd * 4));
                if (L.ring) CK(cudaMemset(L.ring, 0, (size_t) (h.conv_k - 1) * L.ch * 4));
            }
        }
    }
};

// ---- sampling ---------------------------------------------------------------------------------------------------

struct Sampler {
    float temp = 0.f, top_p = 0.95f;
    int top_k = 20;
    std::mt19937_64 rng{42};
    int operator()(const float* logits, int n) {
        int best = 0;
        for (int i = 1; i < n; ++i) if (logits[i] > logits[best]) best = i;
        if (temp <= 0.f) return best;
        // the top k in one pass: a min-heap of k (the smallest kept on top)
        const int kk = top_k > 0 ? std::min(top_k, n) : n;
        auto cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; };
        std::vector<std::pair<float, int>> c;
        c.reserve(kk);
        for (int i = 0; i < n; ++i) {
            if ((int) c.size() < kk) { c.push_back({logits[i], i}); std::push_heap(c.begin(), c.end(), cmp); }
            else if (logits[i] > c.front().first) { std::pop_heap(c.begin(), c.end(), cmp); c.back() = {logits[i], i}; std::push_heap(c.begin(), c.end(), cmp); }
        }
        std::sort(c.begin(), c.end(), cmp);
        const float mx = c[0].first;
        double sum = 0;
        std::vector<double> p(kk);
        for (int i = 0; i < kk; ++i) { p[i] = std::exp((c[i].first - mx) / temp); sum += p[i]; }
        double acc = 0;
        int keep = kk;
        for (int i = 0; i < kk; ++i) { acc += p[i] / sum; if (acc >= top_p) { keep = i + 1; break; } }
        double s2 = 0;
        for (int i = 0; i < keep; ++i) s2 += p[i];
        double r = std::uniform_real_distribution<double>(0, s2)(rng);
        for (int i = 0; i < keep; ++i) { r -= p[i]; if (r <= 0) return c[i].second; }
        return c[keep - 1].second;
    }
};

}  // namespace eng
