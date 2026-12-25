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
#include "loop.cuh"
#include "rowfile.h"
#include "shelf.h"
#include "cpu_dot.h"
#include "crew.h"
#include "round_cost.h"
#include "lora.cuh"
#include "sampler.h"
#include "tokenizer.h"

#include <fstream>
#include <functional>
#include <condition_variable>
#include <unordered_map>
#include <mutex>
#include <sys/mman.h>
#include <sys/stat.h>

namespace eng {

class Follower;   // follow.cuh

struct Hp {
    int E, HC, HD, LR, n_layer, n_head, n_kv, hd, n_rot;
    float theta_scale, eps;
    int kpool, top_k, n_ih, idx_dim;
    int nk, nv, sd, conv_k;
    int ple_layer = -1, ngram = 0, per_gram = 0, ple_heads = 0, ple_dim = 0, ple_k = 0, ple_eos = 0;
    int img_tok = -1;   // the token a picture's cells hold (ple.image_token_id): the PLE hashes it there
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
    // M-RoPE sections (llama.cpp's interleaved form): the kernels turn pair i by component i % 3, which is what the
    // sections must say for every pair (pictures place their tokens by t, h, w; text has all three equal)
    {
        auto sec = m.ivec(a + "rope.dimension_sections");
        if (!sec.empty()) {
            const int s0 = (int) sec[0], s1 = sec.size() > 1 ? (int) sec[1] : 0, s2 = sec.size() > 2 ? (int) sec[2] : 0;
            for (int i = 0; i < h.n_rot / 2; ++i) {
                const int want = i % 3;
                const int got = (i % 3 == 1 && i < 3 * s1) ? 1 : (i % 3 == 2 && i < 3 * s2) ? 2 : (i % 3 == 0 && i < 3 * s0) ? 0 : 3;
                if (got != want) { std::fprintf(stderr, "rope sections %d/%d/%d are not supported\n", s0, s1, s2); std::exit(1); }
            }
        }
    }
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
        h.img_tok = (int) m.i(a + "ple.image_token_id", -1);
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
// the reader the weights come through while a model loads (null: the mapped files)
static const Model* g_rd_model = nullptr;
static PieceReader* g_rd = nullptr;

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
    PieceReader::Batch came;
    for (const auto& p : parts) {
        const size_t from = (size_t) p.r0 * rb, n = (size_t) p.n * rb;
        if (g_rd && g_rd_model->owns(*p.t)) g_rd->add({p.t->shard, g_rd_model->place(*p.t).second + from, n, buf.data() + off, n, nullptr}, came, true);
        else std::memcpy(buf.data() + off, p.t->data + from, n);
        off += n;
    }
    if (g_rd) g_rd->wait(came);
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
    int64_t r0q = 0, r0k = 0, r0v = 0, r0iq = 0, r0ik = 0;
    int h0 = 0, hn = 0;  // this card's query heads: its columns of attn_output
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
    // LoRA adapters (lora.cuh): this card's part of each changed weight's
    LoraSlice lo[LT_N];
    // the verify step's snapshots, for a rollback: the DeltaNet state after each token but the last and the conv rows,
    // the indexer's open block, the PLE ring slots a batch overwrites
    float *snap = nullptr, *ext = nullptr, *pext = nullptr;
    __half* rsnap = nullptr;
};

struct Card {
    int dev = 0;
    cudaStream_t s = nullptr;
    cudaStream_t s2 = nullptr;              // a side branch of the graphs (the CPU member's publish runs there)
    float* hring = nullptr;                 // the final streams of the prompt's last HR positions (MTP catch-up), slot pos % HR
    float* lora_t = nullptr;                // the LoRAs' low-rank products (the batch's rows x the largest rank)
    cudaEvent_t evf = nullptr, evj = nullptr;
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
    uint8_t* arena = nullptr;   // the routed experts' allocation (Q8 experts only)
    size_t arena_bytes = 0;
    VArena varena;              // its memory when the KV can grow (can_grow): the end given back as experts leave
    uint8_t* kv_arena = nullptr;   // every attention layer's K and V, one allocation (the layer-split prefill borrows it)
    size_t kv_arena_bytes = 0, kv_used = 0;
    // the graphs, by mode (0: one pass; 1: the Loop's passes)
    cudaGraphExec_t g_full[2] = {}, g_nohead[2] = {};
    // the Loop: the extra passes' states of the core layers [pass - 1][layer - cs] (the weights are the layer's own);
    // the anchor and m_prev streams, the low-rank products, the mixer's normed input (one token, then MB rows)
    std::vector<std::vector<LayerC>> LP;
    float *anc = nullptr, *mpv = nullptr, *ltmp = nullptr, *ldn = nullptr;
    float *anc_b = nullptr, *mpv_b = nullptr, *ltmp_b = nullptr, *ldn_b = nullptr;
    // the batch (prefill): rows of MB tokens
    void* bst = nullptr;          // [token count | pad] then MB Steps
    int* b_nb = nullptr;
    Step* b_st = nullptr;
    int* epoch_b = nullptr;
    unsigned* ab_cnt = nullptr;
    float *res_b, *xn_b, *gate_b, *lo_b, *inj_b, *lo2_b, *inj2_b, *mixed_b, *emb_b, *ple_emb_b, *gbuf2_b, *part_b, *blk_b;
    float *loc_b, *bab_b, *convout_b, *qk_b, *bd_b, *os_b, *gdn_o_b;
    float *qn_b, *kn_b, *iqn_b, *scores_b, *apart_b, *mine_b, *att_b, *gated_b, *ple_gated_b;
    float *rlog_b, *wts_b, *gy_b, *uy_b, *dy_b, *shg_y_b, *shu_y_b, *ysh_b, *inj_last;
    int *slots_b, *nslots_b, *ids_b, *lids_b, *cpu_need_b, *cpu_any, *lcnt, *loff, *list;
    int ld_lo = 0, ld_inj = 1, ld_loc = 0, ld_ba = 0, ld_ch = 0, ld_os = 0, ld_sh = 0, n_g = 0;
    cudaGraphExec_t gb_full[2] = {}, gb_nohead[2] = {};
    // the verify step (speculative decoding): every token's logits; the active experts; the keep count of a rollback
    float* logits_v = nullptr;
    int *vact = nullptr, *vnact = nullptr, *keep = nullptr;
    cudaGraphExec_t gvn[2][MT_MAX + 1] = {}, groll[2] = {};   // gvn[mode][n]: the verify graph of n rows
};

// the experts beside the cards, which the CPU computes: rows of each in memory on the socket that reads them; `parts` 1
// (one pool on socket 1) or 2 (gate/up and down rows halved, each half on its socket with its own pool).  --load-mode
// says where they are: all of them in RAM, as many as a budget holds with the rest on the SSD, or in the mapped files.
struct CpuExperts {
    int parts = 1;
    std::vector<const Tensor*> tg, tu, td;    // per layer
    Shelf shelf;                              // who is in RAM, and where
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
    int ctx_max = 0, max_blocks = 0, local_cap = 0;   // ctx_max: the positions one sequence may have; local_cap: a card's KV cells, all sequences'
    // Several sequences (NS chats, set before load()) live in the engine at once: each has recurrent states of its own
    // (state sq of every state allocation) and a part of every layer's KV (kv_ctx positions of it, from local cell kb
    // on every card, its pooled keys from block pb).  The members below that describe a sequence are those of the
    // current one (cur); select() makes another one current.  A verify batch may carry rows of several.
    int NS = 1, cur = 0;
    // the KV is allocated for kv_ctx positions of the sequence and grows with it up to ctx_max (grow_kv); kv_init: the
    // positions to start with, shared out among the sequences (0: the whole context for each)
    int kv_ctx = 0, kv_init = 0;
    int kb = 0, pb = 0;
    int npb = 0;    // the blocks of kpool positions the indexer's pooled keys hold now, all sequences'
    int nblk = 0;   // the most blocks one sequence has: the scores' rows
    bool can_grow = false, cpu_pinned = false;
    int n_grows = 0;
    double grow_ms = 0;
    RoundCost cost;              // of an answer alone (gen.cuh)
    std::vector<std::vector<int>> owner;      // [layer][expert]: card 0..2, or 3 for the CPU
    std::vector<std::vector<uint32_t>> counts;
    bool cpu_round16 = false;   // (run --compare) the CPU's experts get their inputs rounded to fp16, as the tensor cores do
    // the placement as it moves (rebalance): each expert's slot on its card (-1 on the CPU), each card's slots' experts
    std::vector<std::vector<int>> slot_of;                   // [layer][expert]
    std::vector<std::vector<std::vector<int>>> at_slot;      // [card][layer][slot]
    // recent routing, decayed by half every rb_half_life tokens: what the rebalance goes by
    std::vector<std::vector<float>> recent;
    double recent_tokens = 0, rb_half_life = 2048;
    std::vector<int> lp_card;                    // the card the layer-split prefill runs each layer on (empty: none)
    bool lp_ok = true;                           // false once the KV grew into experts the layer-split prefill reads on a card
    std::function<void()> on_placement;          // after a rebalance moved experts (the layer-split prefill's tables)
    long long n_swaps = 0;
    double swap_ms = 0, rb_t_host = 0, rb_t_up = 0;
    std::string profile_path, strata_profile;
    CpuExperts cpu;
    // where the experts beside the cards are kept: --load-mode, --ram-budget (GiB; 0: what is free but a reserve)
    std::string load_mode = "auto", load_desc;
    double ram_budget = 0;
    bool mapped = false;                         // read in the mapped files
    bool ram_moves = false;                      // RAM is given back when other programs need it, and taken again
    size_t ram_limit = 0, ram_reserve = 0;
    std::unique_ptr<PieceReader> rd;             // the files, past the page cache or through it
    std::vector<char> seen;                      // mapped: an expert's pages were asked for
    std::mutex shelf_mu;                         // the shelf, when no batch is being computed
    double watch_at = 0;
    long long ssd_reads = 0;                     // experts read from the SSD because they were picked
    double ssd_ms = 0;                           // the time the CPU waited for them
    std::unique_ptr<Crew> crew;                  // the threads that compute them
    std::thread cpu_thread;
    std::atomic<bool> cpu_stop{false};
    bool cpu_active = false;
    std::vector<int> history;   // the tokens of the sequence so far
    int pos = 0;
    int mtp_lo = 0;             // the first position of the sequence whose row is in the MTP block's KV
    // pictures in the sequence: cells p0 .. p0 + n hold one each (nx x ny tokens, row by row), key identifies it; emb:
    // its tokens' input rows (host, n x E floats) while it is being read, else null
    struct ImgSpan { int p0, n, nx, ny; uint64_t key; const float* emb; };
    std::vector<ImgSpan> spans;
    // the sequences that are not current: what select() swaps
    struct Seq {
        std::vector<int> history;
        std::vector<ImgSpan> spans;
        int pos = 0, mtp_lo = 0, h_lo = 0, th_scan = 0, th_pos = INT_MAX, lmode = 0, kv_ctx = 0, kb = 0, pb = 0;
    };
    std::vector<Seq> seqs{1};
    void swap_seq(Seq& q) {
        std::swap(q.history, history); std::swap(q.spans, spans);
        std::swap(q.pos, pos); std::swap(q.mtp_lo, mtp_lo); std::swap(q.h_lo, h_lo);
        std::swap(q.th_scan, th_scan); std::swap(q.th_pos, th_pos); std::swap(q.lmode, lmode);
        std::swap(q.kv_ctx, kv_ctx); std::swap(q.kb, kb); std::swap(q.pb, pb);
    }
    void select(int i) {
        if (i == cur) return;
        swap_seq(seqs[cur]);
        cur = i;
        swap_seq(seqs[cur]);
    }
    // a sequence's position and KV without making it current
    int pos_of(int i) const { return i == cur ? pos : seqs[i].pos; }
    const std::vector<int>& history_of(int i) const { return i == cur ? history : seqs[i].history; }
    std::vector<ImgSpan>& spans_of(int i) { return i == cur ? spans : seqs[i].spans; }
    int mode_of(int i) const { return i == cur ? lmode : seqs[i].lmode; }
    // the current sequence ends at p again, once its recurrent state is put back to that position
    void back_to(int p) {
        pos = p;
        history.resize(p);
        trim_spans(p);
        h_lo = p;   // the h ring holds nothing of this sequence's end
    }
    int kv_ctx_of(int i) const { return i == cur ? kv_ctx : seqs[i].kv_ctx; }
    // the rope position (t, h, w) of cell p: a picture's tokens sit at (t0, t0 + row, t0 + col) where t0 is the
    // position its first cell would have had; after it, positions go on from t0 + max(nx, ny)
    void rope_pos(int p, int* r) const {
        int delta = 0;
        for (const auto& sp : spans) {
            if (p < sp.p0) break;
            if (p < sp.p0 + sp.n) {
                const int t0 = sp.p0 - delta, k = p - sp.p0;
                r[0] = t0; r[1] = t0 + k / sp.nx; r[2] = t0 + k % sp.nx;
                return;
            }
            delta += sp.n - std::max(sp.nx, sp.ny);
        }
        r[0] = r[1] = r[2] = p - delta;
    }
    // the input row of cell p when it is a picture's token being read, else null
    const float* img_row(int p) const {
        for (const auto& sp : spans)
            if (p >= sp.p0 && p < sp.p0 + sp.n) return sp.emb ? sp.emb + (size_t) (p - sp.p0) * h.E : nullptr;
        return nullptr;
    }
    uint64_t img_key(int p) const {
        for (const auto& sp : spans) if (p >= sp.p0 && p < sp.p0 + sp.n) return sp.key;
        return 0;
    }
    // forget the pictures from cell p on (a picture cut by p is forgotten whole)
    void trim_spans(int p) {
        while (!spans.empty() && spans.back().p0 + spans.back().n > p) spans.pop_back();
    }
    // a token's input row: the picture's row on its cells, else the token's embedding
    void input_row(int tok, int p, float* out) const {
        if (const float* r = img_row(p)) std::memcpy(out, r, (size_t) h.E * 4);
        else dequant_row(*tok_embd, tok, out);
    }
    long long picks = 0, cpu_picks = 0;   // routed experts used, and how many of them the CPU computed
    long long own_picks[4] = {};          // routed experts used, by owner (cards, then the CPU)
    const Tensor* tok_embd = nullptr;
    const Tensor* ple_embd = nullptr;
    double load_s = 0;
    // the batch (prefill)
    int MB = 128;                 // tokens a batch (AE_BATCH)
    static constexpr int kChunksB = 4;
    ArBig* ab = nullptr;
    size_t slot_n = 0;
    FfnInB* finb = nullptr;
    uint8_t* bst_h = nullptr;
    float *emb_b_h = nullptr, *ple_b_h = nullptr;
    int* ids_b_h = nullptr;
    double cpu_b_ms = 0;
    float* dbg = nullptr;   // AE_DBG (pinned host): the token's per-layer [streams | pending block | inject | attention-side mix | block]
    size_t dbg_w() const { return (size_t) h.HD + 3 * h.E + h.HC; }
    int dbg_layer = std::getenv("AE_DBG_LAYER") ? std::atoi(std::getenv("AE_DBG_LAYER")) : 0;
    long long cpu_b_calls = 0, cpu_b_experts = 0;
    // the verify step: up to MV tokens a batch (0: none); every token's logits (MV rows of vocab), the keep count
    int MV = 0;
    float* logits_v_h = nullptr;
    int* keep_h = nullptr;
    int VB = 0;     // the rows of the verify graph being captured (launch sizes; the buffers are MV rows)
    int HR = 0;     // the h ring's rows (0: none); set before load() by the MTP
    int h_lo = 0;   // the first position whose final streams are in the h ring (the ring holds h_lo .. pos - 1)
    double t_launch[4] = {}, t_sync = 0;   // host time in the decode's graph launches (per card) and waits
    long n_launch = 0;
    double t_verify[MT_MAX + 1] = {};   // host time of verify(n), by n (the rollback before it included)
    long n_verify[MT_MAX + 1] = {};
    std::function<void()> settle;        // copies still going on to the cards' experts done (the layer-split's put-back)
    // work left over from a prompt that the first token need not wait for (the layer-split's put-back is queued here):
    // whatever uses the cards next runs it first
    std::function<void()> pending;
    void flush() { if (pending) { auto f = std::move(pending); pending = nullptr; f(); } }
    std::function<void()> before_place;  // run before the routed experts are placed (what else needs the cards' memory: stream.cuh)
    std::function<void()> after_cards;   // run once the cards hold everything but the routed experts (the MTP block loads there)
    bool v_experts_pt = std::getenv("AE_V_EXPERTS") && std::string(std::getenv("AE_V_EXPERTS")) == "pt";

    // ---- the Loop adapter (loop.cuh) -------------------------------------------------------------------------------
    // Set before load(). The graphs are made for both modes: lmode 0 runs every layer once, lmode 1 the Loop's passes;
    // a sequence is computed in one mode (its extra passes' states exist only in mode 1), so switching starts afresh.
    Loop* loop = nullptr;
    Lora* lora = nullptr;  // LoRA adapters (lora.cuh), set before load()
    int lmode = 0;        // the mode the launches use
    int cmode = 0;        // the mode of the graph being captured
    int think_end = 248069;   // </think> (the tokenizer's, set by the caller)
    int n_modes() const { return loop ? 2 : 1; }
    std::vector<std::pair<int, int>> scs[2];   // sched(0), sched(1), made at load
    std::vector<std::pair<int, int>> sched(int mode) const {
        if (mode && loop) return loop->schedule();
        std::vector<std::pair<int, int>> s;
        for (int l = 0; l < h.n_layer; ++l) s.push_back({l, 0});
        return s;
    }
    int max_steps() const { return loop ? (int) loop->schedule().size() : h.n_layer; }
    LayerC& lc(Card& k, int l, int pass) { return pass ? k.LP[pass - 1][l - loop->cs] : k.L[l]; }
    // a layer's states as the current sequence has them: the layer with its state pointers moved to that sequence's
    LayerC view(const LayerC& L) const {
        LayerC v = L;
        if (v.state) { v.state += (size_t) cur * L.nv_l * h.sd * h.sd; v.ring += (size_t) cur * (h.conv_k - 1) * L.ch; }
        if (v.K) {
            const size_t o = (size_t) kb * h.n_kv * h.hd;
            v.K += o; v.V += o;
            v.raw += (size_t) cur * h.kpool * h.idx_dim;
            v.pooled += (size_t) pb * h.idx_dim;
        }
        if (v.pring) v.pring += (size_t) cur * (h.ple_k - 1) * h.ngram * h.HD;
        return v;
    }
    // the extra passes' copies take the layer's weights as they are now (the experts are placed after the copies are
    // made, and moved by a rebalance), keeping their own states
    void sync_lp(Card& k) {
        if (!loop) return;
        for (auto& P : k.LP)
            for (int i = 0; i < (int) P.size(); ++i) {
                LayerC& D = P[i];
                LayerC n = k.L[loop->cs + i];
                n.ring = D.ring; n.state = D.state;
                n.K = D.K; n.V = D.V; n.raw = D.raw; n.pooled = D.pooled; n.scores = D.scores; n.slots = D.slots; n.nslots = D.nslots;
                n.snap = D.snap; n.ext = D.ext; n.pext = D.pext; n.rsnap = D.rsnap;
                D = n;
            }
    }
    // every layer state of a card: the layers', then the extra passes'
    template <class F> void each_layer(Card& k, F f) {
        for (int l = 0; l < h.n_layer; ++l) f(k.L[l], l);
        for (auto& P : k.LP) for (int i = 0; i < (int) P.size(); ++i) f(P[i], loop->cs + i);
    }
    // the closed flag of the Step at position p (the history holds p): the sequence's first </think> at or before p
    mutable int th_scan = 0, th_pos = INT_MAX;
    int closed_at(int p) const {
        if (p < th_scan) { th_scan = p; if (th_pos >= p) th_pos = INT_MAX; }
        for (; th_scan <= p && th_scan < (int) history.size(); ++th_scan)
            if (th_pos == INT_MAX && history[th_scan] == think_end) th_pos = th_scan;
        return th_pos <= p ? 1 : 0;
    }
    // a block's LoRA (kind 0: the token mixer, 1: the MoE) of step (l, pass), when the mode has one: this card's rows of
    // its delta added into the block's partial `part` (ld E) before the all-reduce
    int loop_dbg = std::getenv("AE_LOOP_DBG") ? std::atoi(std::getenv("AE_LOOP_DBG")) : 0;   // debugging: 1 no LoRAs, 2 no mixers
    void lora_part(Card& k, int l, int pass, int kind, const float* x, float* part, const Step* st, const int* nbp, int rows, float* t) {
        if (!loop || !cmode || (loop_dbg & 1)) return;
        const int li = loop->lora(l, pass, kind);
        if (li < 0) return;
        const LoopCardW& w = loop->dev[k.dev];
        k_lr_a<<<dim3((loop->rank + 7) / 8, rows), 256, 0, k.s>>>(x, h.E, w.a[li], loop->rank, h.E, t, 256, 0, nbp);
        auto [r0, rn] = split(h.E, k.dev, C);
        const float cdv = loop->is_coda(l) ? loop->cd[l - loop->ce] : -1.f;
        k_lr_b<<<dim3((unsigned) ((rn + 7) / 8), rows), 256, 0, k.s>>>(t, 256, w.b[li], loop->rank, (int) r0, (int) rn, part, h.E, Loop::kScale, cdv, st,
                                                                      nullptr, nbp);
    }
    // the mixer of core layer l on the streams res (materialised), from m_prev
    void loop_mix(Card& k, int l, float* res, const float* mpv, float* dn, float* t, const Step* st, const int* nbp, int rows) {
        const LoopCardW& w = loop->dev[k.dev];
        const int i = l - loop->cs;
        k_loop_norm<<<rows, 256, 0, k.s>>>(res, mpv, w.w1[i], dn, h.HD, 1e-6f, nbp);
        k_lr_a<<<dim3((loop->r_mix + 7) / 8, rows), 256, 0, k.s>>>(dn, h.HD, w.ma[i], loop->r_mix, h.HD, t, 256, 1, nbp);
        k_lr_b<<<dim3((h.HD + 7) / 8, rows), 256, 0, k.s>>>(t, 256, w.mb[i], loop->r_mix, 0, h.HD, res, h.HD, 1.f, -1.f, st, w.g[i], nbp);
    }
    // before step (l, pass) of a graph: the anchor kept (pass 0 entering the core), an extra pass started from it, the
    // mixer before every core layer of an extra pass. `combine` materialises the pending block into the streams.
    template <class Comb, class Copy>
    void loop_before(Card& k, int l, int pass, float* res, float* anc, const float* mpv, float* dn, float* t, const Step* st, const int* nbp, int rows,
                     Comb combine, Copy copy) {
        if (!loop || !cmode) return;
        if (pass == 0 && l == loop->cs) { combine(); copy(res, anc); }
        if (pass >= 1) {
            combine();
            if (l == loop->cs) copy(anc, res);
            if (!(loop_dbg & 2)) loop_mix(k, l, res, mpv, dn, t, st, nbp, rows);
        }
    }
    // after step (l, pass): m_prev kept at the core's end (but after the last pass)
    template <class Comb, class Copy>
    void loop_after(int l, int pass, float* res, float* mpv, Comb combine, Copy copy) {
        if (!loop || !cmode) return;
        if (l == loop->ce - 1 && pass < loop->T - 1) { combine(); copy(res, mpv); }
    }

    // ---- LoRA adapters (lora.cuh) ------------------------------------------------------------------------------------
    // the rows (outputs) and the columns (inputs) of a weight's whole shape card c holds, in its order (empty: all), as
    // load_gdn, load_attn and the shared expert's load cut them
    void lora_rc(int l, int t, int c, std::vector<int64_t>& rows, std::vector<int64_t>& cols) const {
        auto range = [](std::vector<int64_t>& v, int64_t a, int64_t n) { for (int64_t i = 0; i < n; ++i) v.push_back(a + i); };
        const int sd = h.sd, nk = h.nk, ratio = h.nv / h.nk;
        auto [j0, nkl] = split(nk, c, C);
        switch (t) {
            case LT_QKVZ: {
                const int64_t zoff = (int64_t) (2 * nk + h.nv) * sd;
                range(rows, j0 * sd, nkl * sd);
                range(rows, (nk + j0) * sd, nkl * sd);
                for (int r = 0; r < ratio; ++r) range(rows, (int64_t) (2 * nk) * sd + (j0 + (int64_t) r * nk) * sd, nkl * sd);
                for (int r = 0; r < ratio; ++r) range(rows, zoff + (j0 + (int64_t) r * nk) * sd, nkl * sd);
                break;
            }
            case LT_BA: for (int pass = 0; pass < 2; ++pass) for (int r = 0; r < ratio; ++r) range(rows, (int64_t) pass * h.nv + j0 + (int64_t) r * nk, nkl); break;
            case LT_SSM_OUT: for (int r = 0; r < ratio; ++r) range(cols, (j0 + (int64_t) r * nk) * sd, nkl * sd); break;
            case LT_Q: { auto [h0, hn] = split(h.n_head, c, C); range(rows, h0 * 2 * h.hd, hn * 2 * h.hd); break; }
            case LT_K: case LT_V: { auto sk = split((int64_t) h.n_kv * h.hd, c, C, 8); range(rows, sk.first, sk.second); break; }
            case LT_O: { auto [h0, hn] = split(h.n_head, c, C); range(cols, h0 * h.hd, hn * h.hd); break; }
            case LT_ROUTER: break;
            case LT_SHG: case LT_SHU: { auto [f0, fn] = split(h.ff_sh, c, C, 32); range(rows, f0, fn); break; }
            default: { auto [f0, fn] = split(h.ff_sh, c, C, 32); range(cols, f0, fn); break; }   // LT_SHD
        }
    }
    // a weight's LoRA on card `dev`: the given rows and columns of the whole (whole_card: all of it)
    LoraSlice lora_slice(int l, int t, int c, int dev, bool whole_card) const {
        if (!lora || lora->L.empty()) return {};
        const LoraFull& F = lora->L[l][t];
        if (!F.R) return {};
        std::vector<int64_t> rows, cols;
        if (!whole_card) lora_rc(l, t, c, rows, cols);
        if (rows.empty()) for (int i = 0; i < F.N; ++i) rows.push_back(i);
        if (cols.empty()) for (int i = 0; i < F.K; ++i) cols.push_back(i);
        LoraSlice S;
        S.R = F.R; S.K = (int) cols.size(); S.N = (int) rows.size();
        std::vector<float> a((size_t) S.R * S.K), b((size_t) S.N * S.R);
        for (int r = 0; r < S.R; ++r) for (int k = 0; k < S.K; ++k) a[(size_t) r * S.K + k] = F.A[(size_t) r * F.K + cols[k]];
        for (int n = 0; n < S.N; ++n) for (int r = 0; r < S.R; ++r) b[(size_t) n * S.R + r] = F.B[(size_t) rows[n] * F.R + r];
        CK(cudaSetDevice(dev));
        CK(cudaMalloc(&S.A, a.size() * 4));
        CK(cudaMalloc(&S.B, b.size() * 4));
        CK(cudaMemcpy(S.A, a.data(), a.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(S.B, b.data(), b.size() * 4, cudaMemcpyHostToDevice));
        return S;
    }
    // after a weight's product into y: its LoRA, for M tokens (x2: the input is silu(x) * x2)
    void ul(Card& k, const LayerC& L, int t, const float* x, int ldx, float* y, int ldy, int M, const int* nbp, const float* x2 = nullptr) {
        if (lora) lora_apply(L.lo[t], x, x2, ldx, y, ldy, M, nbp, k.lora_t, k.s);
    }

    Engine(const Model& model, int ctx) : m(model), h(hp_of(model)) {
        ctx_max = ctx;
        if (const char* v = std::getenv("AE_VERIFY_MAX")) MV = std::max(0, std::min(MT_MAX, std::atoi(v)));
        if (const char* b = std::getenv("AE_BATCH")) MB = std::max(1, std::min(512, std::atoi(b)));
        max_blocks = (ctx + h.kpool - 1) / h.kpool + 1;
        kv_ctx = ctx;
        tok_embd = &m.get("token_embd.weight");
        ple_embd = m.find("per_layer_token_embd.weight");
    }
    ~Engine() {
        cpu_stop = true;
        if (cpu_thread.joinable()) cpu_thread.join();
        follower.reset();
        rd.reset();   // (what it still reads goes to memory of this engine)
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
        recent.assign(h.n_layer, std::vector<float>(h.n_expert, 0.f));
        hot.assign((size_t) h.n_layer * h.n_expert, 0.f);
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
        CK(cudaStreamCreateWithFlags(&k.s2, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&k.evf, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&k.evj, cudaEventDisableTiming));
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
        k.rlog = dalloc<float>(1024); k.wts = dalloc<float>(32); k.ids = dalloc<int>((size_t) max_steps() * h.k); k.lids = dalloc<int>(32); k.cpu_need = dalloc<int>(1);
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
        {
            int na = 0;
            for (int l = 0; l < h.n_layer; ++l) na += h.attn[l] ? 1 : 0;
            if (loop) for (int l = loop->cs; l < loop->ce; ++l) na += h.attn[l] ? loop->T - 1 : 0;
            k.kv_arena_bytes = (size_t) na * 2 * ((size_t) local_cap * h.n_kv * h.hd * 2 + 256);
            k.kv_arena = dalloc<uint8_t>(k.kv_arena_bytes);
            k.kv_used = 0;
        }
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
            if (lora) for (int t = 0; t < LT_N; ++t) L.lo[t] = lora_slice(l, t, c, c, false);
        }
        if (loop) {
            // the Loop's extra passes: the core layers' weights again, each with states of its own
            k.LP.assign(loop->T - 1, {});
            for (int p = 1; p < loop->T; ++p)
                for (int l = loop->cs; l < loop->ce; ++l) {
                    LayerC L = k.L[l];
                    L.snap = L.ext = L.pext = nullptr;
                    L.rsnap = nullptr;
                    if (!h.attn[l]) {
                        L.ring = dalloc<float>((size_t) NS * (h.conv_k - 1) * L.ch);
                        L.state = dalloc<float>((size_t) NS * L.nv_l * h.sd * h.sd);
                    } else alloc_attn_state(L, c);
                    k.LP[p - 1].push_back(L);
                }
            k.anc = dalloc<float>(HD); k.mpv = dalloc<float>(HD); k.ltmp = dalloc<float>(256); k.ldn = dalloc<float>(HD);
        }
        alloc_batch(k);
    }

    // the prefill's buffers on a card: MB rows of each activation
    void alloc_batch(Card& k) {
        const size_t B = (size_t) MB, E = h.E, HD = h.HD;
        if (HR > 0) k.hring = dalloc<float>((size_t) NS * HR * HD);
        k.bst = dalloc<uint8_t>(16 + B * sizeof(Step));
        k.b_nb = reinterpret_cast<int*>(k.bst);
        k.b_st = reinterpret_cast<Step*>(reinterpret_cast<uint8_t*>(k.bst) + 16);
        k.epoch_b = dalloc<int>(1);
        k.ab_cnt = dalloc<unsigned>(1);
        auto upd = [](int& v, int64_t x) { v = std::max(v, (int) x); };
        for (HcW* w : {&k.hch}) { upd(k.ld_lo, w->down.rows); if (w->sep) upd(k.ld_inj, w->inject.rows); }
        for (auto& L : k.L) {
            for (HcW* w : {&L.hca, &L.hcf}) { upd(k.ld_lo, w->down.rows); if (w->sep) upd(k.ld_inj, w->inject.rows); }
            if (L.qkvz.w) { upd(k.ld_loc, L.qkvz.rows); upd(k.ld_ba, L.ba.rows); upd(k.ld_ch, L.ch); upd(k.ld_os, (int64_t) L.nv_l * h.sd); }
            upd(k.ld_sh, L.shg.rows);
        }
        k.n_g = h.n_head * 2 * h.hd + 2 * h.n_kv * h.hd + h.n_ih * h.idx_dim + h.idx_dim;
        const size_t ng = std::max<size_t>(k.n_g, HD + E);
        int max_nk = 1, max_nv = 1;
        for (auto& L : k.L) { max_nk = std::max(max_nk, L.nk_l); max_nv = std::max(max_nv, L.nv_l); }
        k.res_b = dalloc<float>(B * HD); k.xn_b = dalloc<float>(B * HD); k.gate_b = dalloc<float>(B * HD);
        k.lo_b = dalloc<float>(B * k.ld_lo); k.inj_b = dalloc<float>(B * k.ld_inj);
        k.lo2_b = dalloc<float>(B * k.ld_lo); k.inj2_b = dalloc<float>(B * k.ld_inj);
        k.mixed_b = dalloc<float>(B * E); k.emb_b = dalloc<float>(B * E); k.ple_emb_b = dalloc<float>(B * E);
        k.gbuf2_b = dalloc<float>(B * ng);
        k.part_b = dalloc<float>(B * E); k.blk_b = dalloc<float>(B * E);
        k.loc_b = dalloc<float>(B * std::max(k.ld_loc, 1)); k.bab_b = dalloc<float>(B * std::max(k.ld_ba, 1));
        k.convout_b = dalloc<float>(B * std::max(k.ld_ch, 1));
        k.qk_b = dalloc<float>(B * 2 * max_nk * 128); k.bd_b = dalloc<float>(B * 2 * max_nv);
        k.os_b = dalloc<float>(B * std::max(k.ld_os, 1)); k.gdn_o_b = dalloc<float>(B * std::max(k.ld_os, 1));
        k.qn_b = dalloc<float>(B * h.n_head * h.hd); k.kn_b = dalloc<float>(B * h.n_kv * h.hd); k.iqn_b = dalloc<float>(B * h.n_ih * h.idx_dim);
        k.scores_b = dalloc<float>(B * nblk);
        k.slots_b = dalloc<int>(B * (h.top_k + 2 * h.kpool)); k.nslots_b = dalloc<int>(B);
        k.apart_b = dalloc<float>(B * kChunksB * h.n_head * (ATT_HD + 2)); k.mine_b = dalloc<float>(B * h.n_head * (ATT_HD + 2));
        k.att_b = dalloc<float>(B * h.n_head * h.hd); k.gated_b = dalloc<float>(B * h.n_head * h.hd);
        k.ple_gated_b = dalloc<float>(B * HD);
        k.rlog_b = dalloc<float>(B * (h.n_expert + 1)); k.wts_b = dalloc<float>(B * h.k);
        k.ids_b = dalloc<int>((size_t) max_steps() * B * h.k); k.lids_b = dalloc<int>(B * h.k);
        if (loop) { k.anc_b = dalloc<float>(B * HD); k.mpv_b = dalloc<float>(B * HD); k.ltmp_b = dalloc<float>(B * 256); k.ldn_b = dalloc<float>(B * HD); }
        if (lora && lora->Rmax) k.lora_t = dalloc<float>(std::max<size_t>(B, 1) * lora->Rmax);
        k.cpu_need_b = dalloc<int>(B); k.cpu_any = dalloc<int>(1);
        k.lcnt = dalloc<int>(1024); k.loff = dalloc<int>(1024); k.list = dalloc<int>(B * h.k);
        k.gy_b = dalloc<float>(B * h.k * h.ff); k.uy_b = dalloc<float>(B * h.k * h.ff); k.dy_b = dalloc<float>(B * h.k * E);
        k.shg_y_b = dalloc<float>(B * k.ld_sh); k.shu_y_b = dalloc<float>(B * k.ld_sh); k.ysh_b = dalloc<float>(B * E);
        k.inj_last = dalloc<float>(64);
        // split-over-columns scratch of the batch GEMM
        if (!g_gpart[k.dev]) { g_gpart_n = (size_t) 4 << 20; g_gpart[k.dev] = dalloc<float>(g_gpart_n); }
        if (MV > 1) alloc_verify(k);
    }

    void alloc_verify(Card& k) {
        const size_t V = (size_t) MV, D = 128;
        if (MV > MB) { std::fprintf(stderr, "a verify batch of %d is larger than the batch (%d)\n", MV, MB); std::exit(1); }
        k.logits_v = dalloc<float>(V * (size_t) k.out.rows);
        k.vact = dalloc<int>(V * h.k); k.vnact = dalloc<int>(1); k.keep = dalloc<int>(V);
        each_layer(k, [&](LayerC& L, int l) {
            if (!h.attn[l]) {
                L.snap = dalloc<float>((V - 1) * L.nv_l * D * D);
                L.ext = dalloc<float>(V * h.conv_k * L.ch);
            } else {
                L.rsnap = dalloc<__half>(V * (h.kpool + 1) * D);
            }
            if (l == h.ple_layer && &L == &k.L[l]) {
                L.pext = dalloc<float>(V * h.HD);
                if (MV > (h.ple_k - 1) * h.ngram) { std::fprintf(stderr, "a verify batch of %d is longer than the PLE ring\n", MV); std::exit(1); }
            }
        });
        ensure_mt(k.dev);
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
        L.ring = dalloc<float>((size_t) NS * (K - 1) * L.ch);
        L.state = dalloc<float>((size_t) NS * L.nv_l * sd * sd);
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
        L.h0 = (int) h0; L.hn = (int) hn;
        L.ao = upload_cols(o, {{h0 * h.hd, hn * h.hd}}, c, o.name);
        L.qn_w = dvec(m.get(bname(l, "attn_q_norm.weight")));
        L.kn_w = dvec(m.get(bname(l, "attn_k_norm.weight")));
        L.iqn_w = dvec(m.get(bname(l, "indexer.q_norm.weight")));
        L.ikn_w = dvec(m.get(bname(l, "indexer.k_norm.weight")));
        alloc_attn_state(L, c);
    }
    // an attention layer's KV cache (in the card's KV allocation), the indexer's open block and pooled keys
    void alloc_attn_state(LayerC& L, int c) {
        const size_t kvn = (size_t) local_cap * h.n_kv * h.hd;
        Card& kc = cards[c];
        for (__half** p : {&L.K, &L.V}) {
            *p = reinterpret_cast<__half*>(kc.kv_arena + kc.kv_used);
            kc.kv_used += (kvn * 2 + 255) / 256 * 256;
            if (kc.kv_used > kc.kv_arena_bytes) { std::fprintf(stderr, "the KV allocation is too small\n"); std::exit(1); }
        }
        L.raw = dalloc<__half>((size_t) NS * h.kpool * h.idx_dim);
        L.pooled = dalloc<__half>((size_t) npb * h.idx_dim);
        L.scores = dalloc<float>(nblk);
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
        L.pring = dalloc<float>((size_t) NS * (h.ple_k - 1) * h.ngram * h.HD);
    }

    void load_experts(int c) {
        Card& k = cards[c];
        CK(cudaSetDevice(c));
        // Q8 experts: one allocation for all of them, in layer order (gate, up, down: quants then scales)
        bool q8 = true;
        size_t ab = 0;
        for (int l = 0; l < h.n_layer; ++l) {
            int n = 0;
            for (int e = 0; e < h.n_expert; ++e) n += owner[l][e] == c;
            const char* nm[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
            for (int i = 0; i < 3; ++i) {
                const Tensor* t = T(l, nm[i]);
                if (!t || t->type != T_Q8_0) { q8 = false; continue; }
                const size_t rows = i == 2 ? h.E : h.ff, cols = t->ne[0];
                if (n) ab += arena_al((size_t) n * rows * cols) + arena_al((size_t) n * rows * (cols / 32) * 2);
            }
        }
        if (q8 && ab) {
            if (can_grow && !k.varena.alloc(c, ab)) { std::fprintf(stderr, "card %d: no room for its experts (%.2f GiB)\n", c, gib((double) ab)); std::exit(1); }
            if (can_grow) k.arena = reinterpret_cast<uint8_t*>(k.varena.va);
            else CK(cudaMalloc(&k.arena, ab));
            k.arena_bytes = ab;
            g_arena = Arena{k.arena, ab};
        }
        for (int l = 0; l < h.n_layer; ++l) {
            LayerC& L = k.L[l];
            std::vector<int> mine;
            // slots on every card in expert order at the start (a rebalance moves them); the table is the same on every card
            std::vector<int> next(4, 0);
            for (int e = 0; e < h.n_expert; ++e) {
                const int o = owner[l][e];
                if (o == c) mine.push_back(e);
            }
            {
                std::lock_guard<std::mutex> g(place_mu);
                if (slot_of.empty()) {
                    slot_of.assign(h.n_layer, std::vector<int>(h.n_expert, -1));
                    at_slot.assign(C, std::vector<std::vector<int>>(h.n_layer));
                    for (int l2 = 0; l2 < h.n_layer; ++l2) {
                        std::vector<int> nx(4, 0);
                        for (int e = 0; e < h.n_expert; ++e) {
                            const int o = owner[l2][e];
                            if (o < 3) { slot_of[l2][e] = nx[o]++; at_slot[o][l2].push_back(e); }
                        }
                    }
                }
            }
            const std::vector<int> place = place_table(l);
            if (!L.place) L.place = dalloc<int>(h.n_expert);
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
        g_arena = Arena{};
    }

    std::mutex place_mu;
    static constexpr int RB_W = 12;              // swaps a group (the host side on this many threads)
    uint8_t* rb_stage = nullptr;
    size_t rb_stage_bytes = 0;
    cudaStream_t rb_s[3] = {};
    // n of the tokens from tok_seen on picked expert e of layer l
    void note_pick(int l, int e, uint32_t n) {
        if (n == 0) return;
        counts[l][e] += n;
        recent[l][e] += (float) n;
        hot[idx(l, e)] += (float) n * hot_w;
        if (all_picks) { const uint32_t r[3] = {(uint32_t) tok_seen, (uint32_t) (l * h.n_expert + e), n}; std::fwrite(r, 4, 3, all_picks); }
    }
    void note_tokens(int n) { recent_tokens += n; tok_seen += n; if (!hot_prompt) hot_tokens += n; }
    // before the picks of a prompt of n tokens (0: after them): they come at once, layer by layer, and shall count as if its
    // tokens had come one after the other
    void note_prompt(int n) {
        hot_prompt = n > 0;
        hot_w = 1.f;
        if (n == 0) return;
        hot_tokens += n;
        cool();
        hot_w = (float) std::min(1.0, 1.44 * hot_half / n);
    }
    bool hot_prompt = false;
    void cool() {
        if (hot_tokens <= 0) return;
        const float f = (float) std::exp2(-hot_tokens / hot_half);
        for (float& v : hot) v *= f;
        hot_tokens = 0;
    }
    // experts picked of late, for follow.cuh: a pick counts half after hot_half tokens
    std::vector<float> hot;                      // [idx(l, e)]
    double hot_tokens = 0, hot_half = std::getenv("AE_FOLLOW_HALF") ? std::atof(std::getenv("AE_FOLLOW_HALF")) : 64;
    float hot_w = 1.f;
    float follow_min = std::getenv("AE_FOLLOW_MIN") ? (float) std::atof(std::getenv("AE_FOLLOW_MIN")) : 0.6f, follow_gain = std::getenv("AE_FOLLOW_GAIN") ? (float) std::atof(std::getenv("AE_FOLLOW_GAIN")) : 3.f;
    std::shared_ptr<Follower> follower;
    int follow();                                // between two rounds of an answer: experts to the cards; how many moved
    void hold_still();                           // before the cards' experts are laid out anew or lent to a prompt
    // the tables made from the placement (the layer-split prefill's), before they are needed
    bool placement_new = false;
    void placed() { if (placement_new && on_placement) on_placement(); placement_new = false; }
    long long tok_seen = 0;
    std::FILE* all_picks = std::getenv("AE_ALL_PICKS") ? std::fopen(std::getenv("AE_ALL_PICKS"), "wb") : nullptr;   // (development: tests/place_sim.cpp)
    // a layer's placement table (owner << 24 | slot on the owner; the CPU's experts slot 0)
    std::vector<int> place_table(int l) const {
        std::vector<int> place(h.n_expert);
        for (int e = 0; e < h.n_expert; ++e) place[e] = (owner[l][e] << 24) | std::max(0, owner[l][e] < 3 ? slot_of[l][e] : 0);
        return place;
    }

    // ---- moving experts (the server, between requests and during long answers) --------------------------------------
    // The CPU's most-picked experts of late go to the cards in place of the cards' least-picked: each swap writes the
    // incoming expert into the outgoing one's slot (on the card) and the outgoing one into the incoming one's record (in
    // RAM), so neither side changes size.  The cards hold about 4/5 of Swift's experts at a 64K context, and a kind of
    // text (prose, code) uses mostly its own set, so the placement the profile gave suits one kind and not the other:
    // the story prompt picked 22% of its experts from the CPU with a profile built mostly on code, 0.3% with one built on
    // prose.  Only while the engine is idle.  A layer the layer-split prefill runs on a card keeps that card's experts
    // (the prefill reads them where the decode keeps them; its copy holds the rest).  Returns the number of swaps.
    int rebalance_idle(int max_swaps, double max_ms) { return rebalance(max_swaps, max_ms); }   // while nobody waits
    bool moving() const { return false; }                                                       // (some are on their way)
    int rebalance(int max_swaps, double max_ms, bool verbose = false) {
        if (!cpu_active || max_swaps <= 0 || slot_of.empty()) return 0;
        hold_still();
        flush();
        if (settle) settle();
        const double t0 = now_ms();
        // decay: half every rb_half_life tokens since the last time
        if (recent_tokens > 0) {
            const float f = (float) std::pow(0.5, recent_tokens / rb_half_life);
            for (auto& v : recent) for (auto& x : v) x *= f;
            recent_tokens = 0;
        }
        struct Sw { int l, x, b, c; float gain; };
        std::vector<Sw> plan;
        const float min_in = 3.f;   // an incoming expert picked at least this often of late
        for (int l = 0; l < h.n_layer; ++l) {
            const Tensor* tg = T(l, "ffn_gate_exps.weight");
            const Tensor* tu = T(l, "ffn_up_exps.weight");
            const Tensor* td = T(l, "ffn_down_exps.weight");
            auto moves = [](const Tensor* t) { return t && (t->type == T_Q8_0 || t->type == T_Q6_K); };
            if (!moves(tg) || !moves(tu) || !moves(td)) continue;
            std::vector<int> in;
            for (int e = 0; e < h.n_expert; ++e) if (owner[l][e] == 3 && recent[l][e] >= min_in) in.push_back(e);
            if (in.empty()) continue;
            std::sort(in.begin(), in.end(), [&](int a, int b) { return recent[l][a] != recent[l][b] ? recent[l][a] > recent[l][b] : counts[l][a] > counts[l][b]; });
            // each card's candidates to leave, the least picked first; the card's load in the layer
            std::vector<std::vector<int>> out(C);
            std::vector<double> load(C, 0.0);
            std::vector<size_t> nx(C, 0);
            for (int c = 0; c < C; ++c) {
                if (!cards[c].L[l].eg.w) continue;
                if (!lp_card.empty() && lp_card[l] == c) continue;
                for (int e : at_slot[c][l]) { out[c].push_back(e); load[c] += recent[l][e]; }
                std::sort(out[c].begin(), out[c].end(), [&](int a, int b) { return recent[l][a] != recent[l][b] ? recent[l][a] < recent[l][b] : counts[l][a] < counts[l][b]; });
            }
            for (int x : in) {
                // the card with the least load whose next candidate is worth replacing
                int best = -1;
                for (int c = 0; c < C; ++c) {
                    if (nx[c] >= out[c].size()) continue;
                    const int b = out[c][nx[c]];
                    if (recent[l][x] < 2.f * recent[l][b] + 1.f) continue;
                    if (best < 0 || load[c] < load[best]) best = c;
                }
                if (best < 0) break;
                const int b = out[best][nx[best]++];
                load[best] += recent[l][x] - recent[l][b];
                plan.push_back({l, x, b, best, recent[l][x] - recent[l][b]});
            }
        }
        if (plan.empty()) return 0;
        // the cards' streams do not wait on plain copies: nothing may still run on them
        for (int c = 0; c < C; ++c) { CK(cudaSetDevice(c)); CK(cudaDeviceSynchronize()); }
        std::sort(plan.begin(), plan.end(), [](const Sw& a, const Sw& b) { return a.gain > b.gain; });
        if ((int) plan.size() > max_swaps) plan.resize(max_swaps);
        // the swaps in groups: the outgoing experts from their cards (when they are to have a place in RAM), then on several
        // threads the incoming ones into the cards' form and the outgoing ones into the places these leave, then the uploads
        const int W = RB_W;
        const size_t q1 = (size_t) h.ff * h.E, d1 = q1 / 32;   // one matrix at most (Q8_0)
        rb_stage_bytes = 3 * q1 + 3 * d1 * 2;
        if (!rb_stage) {   // pinned staging, one expert in the cards' form per worker, for each direction
            CK(cudaHostAlloc(&rb_stage, rb_stage_bytes * W * 2, cudaHostAllocPortable));
            for (int c = 0; c < C; ++c) { CK(cudaSetDevice(c)); CK(cudaStreamCreateWithFlags(&rb_s[c], cudaStreamNonBlocking)); }
        }
        auto stage_q = [&](int w, int i) { return rb_stage + rb_stage_bytes * w + (size_t) i * q1; };
        auto stage_d = [&](int w, int i) { return reinterpret_cast<uint16_t*>(rb_stage + rb_stage_bytes * w + 3 * q1) + (size_t) i * d1; };
        std::lock_guard<std::mutex> hold(shelf_mu);
        if (filling) for (const Sw& sw : plan) if (on_way[idx(sw.l, sw.x)] >= 0) { land(true); break; }
        std::vector<int> touched(h.n_layer, 0);
        int done = 0;
        for (size_t g0 = 0; g0 < plan.size(); g0 += W) {
            if (now_ms() - t0 > max_ms) break;
            const int n = (int) std::min<size_t>(W, plan.size() - g0);
            const double tg0 = now_ms();
            auto copies = [&](int w, bool up) {
                const Sw& sw = plan[g0 + w];
                const int sl = slot_of[sw.l][sw.b], k = up ? w : W + w;
                LayerC& L = cards[sw.c].L[sw.l];
                CK(cudaSetDevice(sw.c));
                DevMat* M[3] = {&L.eg, &L.eu, &L.ed};
                for (int i = 0; i < 3; ++i) {
                    uint8_t* wd = M[i]->w + (size_t) sl * M[i]->w_stride;
                    __half* dd = M[i]->d + (size_t) sl * M[i]->d_stride;
                    if (up) {
                        CK(cudaMemcpyAsync(wd, stage_q(k, i), M[i]->w_stride, cudaMemcpyHostToDevice, rb_s[sw.c]));
                        CK(cudaMemcpyAsync(dd, stage_d(k, i), M[i]->d_stride * 2, cudaMemcpyHostToDevice, rb_s[sw.c]));
                    } else {
                        CK(cudaMemcpyAsync(stage_q(k, i), wd, M[i]->w_stride, cudaMemcpyDeviceToHost, rb_s[sw.c]));
                        CK(cudaMemcpyAsync(stage_d(k, i), dd, M[i]->d_stride * 2, cudaMemcpyDeviceToHost, rb_s[sw.c]));
                    }
                }
            };
            auto settle_copies = [&]() { for (int c = 0; c < C; ++c) { CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(rb_s[c])); } };
            for (int w = 0; w < n; ++w) if (cpu.shelf.off[idx(plan[g0 + w].l, plan[g0 + w].x)] >= 0) copies(w, false);
            settle_copies();
            std::vector<std::thread> th;
            for (int w = 0; w < n; ++w)
                th.emplace_back([&, w]() {
                    const Sw& sw = plan[g0 + w];
                    const int l = sw.l, P = cpu.parts;
                    const bool held = cpu.shelf.off[idx(l, sw.x)] >= 0;
                    const At at = where(l, sw.x);
                    std::vector<uint8_t> own;
                    if (!held && !mapped) {   // on the SSD
                        own.resize(expert_file_bytes(l));
                        PieceReader::Batch came;
                        fetch(l, sw.x, own.data(), nullptr, came);
                        rd->wait(came);
                    }
                    const Tensor* t3[3] = {cpu.tg[l], cpu.tu[l], cpu.td[l]};
                    size_t o = 0;
                    for (int i = 0; i < 3; ++i) {
                        const int64_t rows = i == 2 ? h.E : h.ff, rp = rows / P;
                        for (int p = 0; p < P; ++p) {
                            const uint8_t* from = own.empty() ? at.m[i][p] : own.data() + o + (size_t) (p * rp) * t3[i]->row_bytes();
                            card_rows(*t3[i], from, p * rp, rp, rows, stage_q(w, i), stage_d(w, i));
                        }
                        o += (size_t) rows * t3[i]->row_bytes();
                    }
                    if (held)   // its place is free now
                        for (int i = 0; i < 3; ++i) {
                            const int64_t rows = i == 2 ? h.E : h.ff, rp = rows / P;
                            for (int p = 0; p < P; ++p) file_rows(*t3[i], const_cast<uint8_t*>(at.m[i][p]), p * rp, rp, rows, stage_q(W + w, i), stage_d(W + w, i));
                        }
                });
            for (auto& t : th) t.join();
            const double th0 = now_ms();
            rb_t_host += th0 - tg0;
            // the uploads, each card's on its own stream (the three at once)
            for (int w = 0; w < n; ++w) copies(w, true);
            settle_copies();
            rb_t_up += now_ms() - th0;
            for (int w = 0; w < n; ++w) {
                const Sw& sw = plan[g0 + w];
                const int l = sw.l, c = sw.c, sl = slot_of[l][sw.b];
                cpu.shelf.swap(idx(l, sw.x), idx(l, sw.b));
                owner[l][sw.x] = c; owner[l][sw.b] = 3;
                slot_of[l][sw.x] = sl; slot_of[l][sw.b] = -1;
                at_slot[c][l][sl] = sw.x;
                touched[l] = 1;
                ++done;
            }
        }
        for (int l = 0; l < h.n_layer; ++l) {
            if (!touched[l]) continue;
            const std::vector<int> place = place_table(l);
            for (int c = 0; c < C; ++c) { CK(cudaSetDevice(c)); CK(cudaMemcpy(cards[c].L[l].place, place.data(), place.size() * 4, cudaMemcpyHostToDevice)); }
        }
        if (done) placement_new = true;
        placed();
        n_swaps += done;
        swap_ms += now_ms() - t0;
        if (verbose) std::fprintf(stderr, "rebalance: %d swaps (of %zu planned) in %.1f ms\n", done, plan.size(), now_ms() - t0);
        return done;
    }

    // the CPU's copies as the placement makes them: how many parts (one pool on socket 1, or the rows halved over both
    // sockets above 40% of the experts) and the bytes of all parts together
    std::pair<int, size_t> cpu_layout() const {
        int count = 0;
        for (int l = 0; l < h.n_layer; ++l) for (int e = 0; e < h.n_expert; ++e) count += owner[l][e] == 3;
        // both sockets' memory and cores when the CPU holds many experts, or when tokens come in verify batches (MTP: a
        // batch's experts read at twice the bandwidth; 110 -> 124 tok/s on Swift), one socket for one-token decoding (two
        // pools' syncs cost more there: 74.6 -> 62.9 tok/s); AE_CPU_PARTS=1|2 to choose
        int P = (double) count / ((double) h.n_layer * h.n_expert) > 0.40 || MV > 1 ? 2 : 1;
        if (const char* v = std::getenv("AE_CPU_PARTS")) P = std::atoi(v) == 2 ? 2 : 1;
        size_t total = 0;
        for (int l = 0; l < h.n_layer; ++l) for (int e = 0; e < h.n_expert; ++e) if (owner[l][e] == 3) total += part_bytes(l, P);
        return {P, total * P};
    }
    int idx(int l, int e) const { return l * h.n_expert + e; }
    size_t part_bytes(int l, int P) const {   // an expert's bytes in one of P parts
        const size_t per = 2 * (size_t) (h.ff / P) * T(l, "ffn_gate_exps.weight")->row_bytes() + (size_t) (h.E / P) * T(l, "ffn_down_exps.weight")->row_bytes();
        return (per + 63) / 64 * 64;
    }
    size_t expert_file_bytes(int l) const { return 2 * (size_t) h.ff * cpu.tg[l]->row_bytes() + (size_t) h.E * cpu.td[l]->row_bytes(); }
    // where an expert's rows are: m[gate, up, down][part]
    struct At { const uint8_t* m[3][2] = {}; };
    At where(int l, int e) const {
        At a;
        const int P = cpu.parts, hf = h.ff / P, hn = h.E / P;
        const size_t rg = cpu.tg[l]->row_bytes(), rd_ = cpu.td[l]->row_bytes();
        const int64_t o = cpu.shelf.off[idx(l, e)];
        for (int p = 0; p < P; ++p) {
            if (o >= 0) {
                a.m[0][p] = cpu.shelf.buf[p] + o;
                a.m[1][p] = a.m[0][p] + (size_t) hf * rg;
                a.m[2][p] = a.m[1][p] + (size_t) hf * rg;
            } else {   // in the mapped file
                const size_t g0 = ((size_t) e * h.ff + (size_t) p * hf) * rg;
                a.m[0][p] = cpu.tg[l]->data + g0;
                a.m[1][p] = cpu.tu[l]->data + g0;
                a.m[2][p] = cpu.td[l]->data + ((size_t) e * h.E + (size_t) p * hn) * rd_;
            }
        }
        return a;
    }
    // an expert's rows asked from the files: part 0 to a, part 1 to b (b null: the whole expert, matrix by matrix, to a)
    void fetch(int l, int e, uint8_t* a, uint8_t* b, PieceReader::Batch& came, bool soon = false) {
        const int P = b ? 2 : 1;
        size_t o = 0;
        for (int i = 0; i < 3; ++i) {
            const Tensor& t = *(i == 0 ? cpu.tg[l] : i == 1 ? cpu.tu[l] : cpu.td[l]);
            const size_t rows = i == 2 ? h.E : h.ff, n = rows * t.row_bytes(), n0 = n / P;
            rd->add({t.shard, m.place(t).second + (size_t) e * n, n, a + o, n0, b ? b + o : nullptr}, came, soon);
            o += n0;
        }
    }
    void fetch_to_shelf(int l, int e, PieceReader::Batch& came, bool soon = false) {
        const int64_t o = cpu.shelf.off[idx(l, e)];
        fetch(l, e, cpu.shelf.buf[0] + o, cpu.parts == 2 ? cpu.shelf.buf[1] + o : nullptr, came, soon);
    }
    // rows r0 .. r0 + n of a matrix of `rows`, from the file's form (src: row r0) to the cards' form (quants, fp16 scales;
    // a block with a zero scale gets zero quants, as the loader does) and back
    static void card_rows(const Tensor& t, const uint8_t* src, int64_t r0, int64_t n, int64_t rows, uint8_t* q, uint16_t* d) {
        const size_t rb = t.row_bytes();
        if (t.type == T_Q8_0) {
            const int64_t nb = t.ne[0] / 32;
            for (int64_t r = 0; r < n; ++r)
                for (int64_t b = 0; b < nb; ++b) {
                    const uint8_t* p = src + (size_t) r * rb + 34 * b;
                    const size_t i = (size_t) (r0 + r) * nb + b;
                    std::memcpy(&d[i], p, 2);
                    if ((d[i] & 0x7fff) == 0) std::memset(q + 32 * i, 0, 32);
                    else std::memcpy(q + 32 * i, p + 2, 32);
                }
        } else {   // Q6_K
            const int64_t nb = t.ne[0] / 256;
            const size_t all = (size_t) rows * nb;
            for (int64_t r = 0; r < n; ++r)
                for (int64_t b = 0; b < nb; ++b) {
                    const uint8_t* p = src + (size_t) r * rb + 210 * b;
                    const size_t i = (size_t) (r0 + r) * nb + b;
                    std::memcpy(q + 128 * i, p, 128);
                    std::memcpy(q + 128 * all + 64 * i, p + 128, 64);
                    std::memcpy(q + 192 * all + 16 * i, p + 192, 16);
                    std::memcpy(&d[i], p + 208, 2);
                }
        }
    }
    static void file_rows(const Tensor& t, uint8_t* dst, int64_t r0, int64_t n, int64_t rows, const uint8_t* q, const uint16_t* d) {
        const size_t rb = t.row_bytes();
        const int64_t nb = t.ne[0] / (t.type == T_Q8_0 ? 32 : 256);
        const size_t all = (size_t) rows * nb;
        for (int64_t r = 0; r < n; ++r)
            for (int64_t b = 0; b < nb; ++b) {
                const size_t i = (size_t) (r0 + r) * nb + b;
                uint8_t* p = dst + (size_t) r * rb + (t.type == T_Q8_0 ? 34 : 210) * b;
                if (t.type == T_Q8_0) {
                    std::memcpy(p, &d[i], 2);
                    std::memcpy(p + 2, q + 32 * i, 32);
                } else {
                    std::memcpy(p, q + 128 * i, 128);
                    std::memcpy(p + 128, q + 128 * all + 64 * i, 64);
                    std::memcpy(p + 192, q + 192 * all + 16 * i, 16);
                    std::memcpy(p + 208, &d[i], 2);
                }
            }
    }

    // --load-mode: where the experts beside the cards go, decided when the cards have theirs.  need: all of them; tables:
    // the embedding tables, which are read every token
    void choose_load_mode(size_t need, size_t tables) {
        const size_t total = mem_info("MemTotal:"), avail = mem_info("MemAvailable:"), G = (size_t) 1 << 30;
        // what stays for other programs: a tenth of the RAM, 4 to 16 GiB
        ram_reserve = std::min(std::max(total / 10, 4 * G), 16 * G);
        if (const char* v = std::getenv("AE_RAM_RESERVE_GIB")) ram_reserve = (size_t) std::max(0, std::atoi(v)) * G;
        const size_t room = avail > ram_reserve ? avail - ram_reserve : 0;
        ram_limit = ram_budget > 0 ? std::min((size_t) (ram_budget * (double) G), avail) : room;
        const bool fits = need + tables <= ram_limit;
        char why[256];
        std::snprintf(why, sizeof why, "the experts beside the cards take %.1f GiB, the embedding tables %.1f; %.1f GiB of RAM is free, %.1f of it stays for other programs%s", gib((double) need),
                      gib((double) tables), gib((double) avail), gib((double) ram_reserve), ram_budget > 0 ? (", the budget is " + std::to_string((int) ram_budget) + " GiB").c_str() : "");
        std::string is = load_mode;
        if (load_mode == "auto") is = fits ? "mlock" : "dio";
        const bool all = is == "none" || is == "mlock" || (is == "dio" && fits);
        if ((is == "none" || is == "mlock") && need + tables > avail) {
            std::fprintf(stderr, "--load-mode %s holds the whole model in memory, and it does not fit: %s.  --load-mode auto (or dio) keeps what does not fit on the SSD\n", is.c_str(), why);
            std::exit(1);
        }
        mapped = is == "mmap" || is == "mmap+mlock";
        ram_moves = load_mode == "auto" || is == "dio";
        cpu_pinned = is == "mlock" || is == "mmap+mlock" || is == "dio";
        load_desc = mapped ? "in the mapped files, kept in RAM by the page cache" : all ? "in RAM" : "in RAM as far as they fit, the rest on the SSD";
        std::fprintf(stderr, "load mode %s%s: the experts beside the cards %s (%s)\n", load_mode.c_str(), load_mode == "auto" ? (" (" + is + ")").c_str() : "", load_desc.c_str(), why);
        if (all) ram_limit = std::max(ram_limit, need + tables);
        ram_tables = tables;
    }
    size_t ram_tables = 0;

    void load_cpu_experts() {
        cpu.tg.resize(h.n_layer); cpu.tu.resize(h.n_layer); cpu.td.resize(h.n_layer);
        std::vector<int> list;
        for (int l = 0; l < h.n_layer; ++l) {
            cpu.tg[l] = T(l, "ffn_gate_exps.weight"); cpu.tu[l] = T(l, "ffn_up_exps.weight"); cpu.td[l] = T(l, "ffn_down_exps.weight");
            for (int e = 0; e < h.n_expert; ++e) if (owner[l][e] == 3) list.push_back(idx(l, e));
        }
        cpu.count = (int) list.size();
        // AE_SKIP_CPU=1: timing only, the CPU's experts are left out (the output is wrong)
        if (list.empty() || std::getenv("AE_SKIP_CPU")) return;
        const int P = cpu.parts = cpu_layout().first;
        Shelf& S = cpu.shelf;
        S.parts = P;
        std::vector<size_t> size(h.n_layer);
        for (int l = 0; l < h.n_layer; ++l) size[l] = part_bytes(l, P);
        S.init(h.n_layer, h.n_expert, size);
        if (const char* v = std::getenv("AE_SHELF_HALF_LIFE")) S.half_life = std::atof(v);
        if (mapped) seen.assign((size_t) h.n_layer * h.n_expert, 0);
        else {
            // the experts the profile saw most first; address space for every expert (the KV's growth hands the CPU more), each
            // part on the socket that reads it (socket 1 for a single pool or the second half, socket 0 for the first)
            double sum = 0;
            for (auto& v : counts) for (auto x : v) sum += x;
            const double tokens = sum / ((double) h.n_layer * h.k);
            std::stable_sort(list.begin(), list.end(), [&](int a, int b) { return counts[a / h.n_expert][a % h.n_expert] > counts[b / h.n_expert][b % h.n_expert]; });
            // what the profile says an expert's use of late would be
            for (int i : list) S.heat[i] = tokens > 0 ? (float) (counts[i / h.n_expert][i % h.n_expert] / tokens * S.half_life / 0.693) : 0.f;
            const size_t room = ram_limit > ram_tables ? ram_limit - ram_tables : 0;
            const size_t n = S.fill(list, room);
            if (const char* v = std::getenv("AE_PICK_LOG"))   // (development: tests/shelf_sim.cpp)
                if ((S.log = std::fopen(v, "wb"))) {
                    const uint32_t head[4] = {(uint32_t) h.n_expert, (uint32_t) list.size(), 0, 0};
                    std::fwrite(head, 4, 4, S.log);
                    for (int i : list) { const uint32_t u = (uint32_t) i; std::fwrite(&u, 4, 1, S.log); std::fwrite(&S.heat[i], 4, 1, S.log); }
                }
            for (int p = 0; p < P; ++p)
                if (!(S.buf[p] = socket_memory(S.space(), P == 1 || p == 1 ? 1 : 0))) { std::fprintf(stderr, "no address space for the CPU's experts\n"); std::exit(1); }
            if (n < list.size())
                std::fprintf(stderr, "%zu of the %zu experts beside the cards are held in RAM (%.1f GiB), the least used %zu are read from the SSD when they are picked\n", n, list.size(),
                             gib((double) S.held()), list.size() - n);
            if (std::getenv("AE_LOAD_ALL")) {   // all of them now, in the files' order
                PieceReader::Batch came;
                for (int i = 0; i < h.n_layer * h.n_expert; ++i) if (S.off[i] >= 0) fetch_to_shelf(i / h.n_expert, i % h.n_expert, came);
                rd->wait(came);
            } else {   // the most used first, once the cards are loaded, while the engine answers already (fill)
                S.expect(list);
                on_way.assign((size_t) h.n_layer * h.n_expert, -1);
            }
            S.spare(24);   // for those that leave the cards
        }
        const int threads = std::getenv("AE_CPU_THREADS") ? std::atoi(std::getenv("AE_CPU_THREADS")) : 15;
        crew = std::make_unique<Crew>(P == 1 ? std::vector<int>() : pool_cores(0, threads), pool_cores(1, threads));
        cb_own.resize(crew->most());
        cpu_active = true;
        watch_at = now_ms() + 10000;
        cpu_thread = std::thread([this]() { cpu_member(); });
    }
    // The experts that go to RAM are read while the engine answers: some at a time, the most used first; one that a token
    // picks before it is there goes before all others.  From the thread that has the shelf.
    struct Flight { int i = -1; PieceReader::Batch came; };
    static constexpr int FLIGHTS = 24;           // about 0.2 s of a SATA SSD
    std::deque<Flight> flights;
    std::vector<int> on_way;                     // an expert's flight, else -1
    std::atomic<bool> filling{false};
    double fill_t0 = 0, fill_rate_t = 0, fill_rest = 0, fill_best = 0;
    long long fill_n = 0;
    void land(bool all) {   // those that have come (all: wait for every one)
        for (Flight& f : flights) {
            if (f.i < 0) continue;
            if (all) rd->wait(f.came);
            else if (!PieceReader::there(f.came)) continue;
            if (cpu.shelf.awaited(f.i)) cpu.shelf.came(f.i);
            on_way[f.i] = -1;
            f.i = -1;
        }
    }
    // picked before it is there: true when it was on its way already (`came` waits for it too)
    bool awaited(int i, PieceReader::Batch& came) {
        Shelf& S = cpu.shelf;
        if (!S.awaited(i)) return false;
        S.came(i);
        if (on_way[i] >= 0) { PieceReader::Batch& b = flights[on_way[i]].came; rd->hurry(b); came.also.push_back(&b); }
        else fetch_to_shelf(i / h.n_expert, i % h.n_expert, came, true);
        return true;
    }
    void fill() {
        if (!filling) return;
        std::unique_lock<std::mutex> g(shelf_mu, std::try_to_lock);
        if (!g) return;
        Shelf& S = cpu.shelf;
        const double t = now_ms();
        if (flights.empty()) { flights.resize(FLIGHTS); fill_rate_t = t; fill_n = rd->bytes; }
        land(false);
        if (rd->failed()) { std::fprintf(stderr, "the model's files cannot be read any more\n"); std::exit(1); }
        // a drive that tires (pace.h) is left alone for a while
        if (t < fill_rest) { fill_n = rd->bytes; fill_rate_t = t; }
        else if (t - fill_rate_t > 5000) {   // (everything that was read: what the tokens pick goes first)
            const double mbs = (double) (rd->bytes - fill_n) / 1e3 / (t - fill_rate_t);
            fill_best = std::max(fill_best, mbs);
            if (fill_best > 240 && mbs < 40) {
                fill_rest = t + 75000;
                std::fprintf(stderr, "the drive has fallen to %.0f MB/s (it gave %.0f): what no token has picked waits for 75 s\n", mbs, fill_best);
            }
            fill_n = rd->bytes; fill_rate_t = t;
        }
        bool any = false;
        for (int k = 0; k < FLIGHTS; ++k) {
            Flight& f = flights[k];
            while (f.i < 0 && !S.to_come.empty() && t >= fill_rest) {
                const int i = S.to_come.front();
                S.to_come.pop_front();
                if (!S.awaited(i)) continue;
                f.i = i;
                on_way[i] = k;
                const int64_t o = S.place_of(i);
                fetch(i / h.n_expert, i % h.n_expert, S.buf[0] + o, cpu.parts == 2 ? S.buf[1] + o : nullptr, f.came);
            }
            any = any || f.i >= 0;
        }
        if (any || !S.to_come.empty()) return;
        filling = false;
        std::fprintf(stderr, "the RAM is filled: %.1f GiB of experts, %.0f s after the start\n", gib((double) S.held()), (now_ms() - fill_t0) / 1000);
    }

    // the experts beside the cards locked in RAM (false: the system did not allow it)
    bool lock_experts() {
        std::lock_guard<std::mutex> hold(shelf_mu);
        bool good = true;
        if (mapped) {
            for (int l = 0; l < h.n_layer; ++l)
                for (int e = 0; e < h.n_expert; ++e)
                    if (owner[l][e] == 3)
                        for (const Tensor* t : {cpu.tg[l], cpu.tu[l], cpu.td[l]}) {
                            const size_t n = t->nbytes / h.n_expert, a = (size_t) (t->data + e * n) / 4096 * 4096, b = (size_t) (t->data + (e + 1) * n);
                            good = good && mlock((void*) a, b - a) == 0;
                        }
            return good;
        }
        for (int p = 0; p < cpu.parts; ++p)
            for (auto [a, n] : cpu.shelf.ranges()) good = good && lock_pages(cpu.shelf.buf[p] + a / 4096 * 4096, n + a % 4096);
        cpu.shelf.lock = good;
        return good;
    }
    // now and then: memory other programs need is given back (the least used experts go, and are read again when they are
    // picked), and taken again once it is free.  From the CPU member's thread.
    void ram_watch() {
        fill();
        if (!ram_moves || mapped) return;
        const double t = now_ms();
        if (t < watch_at) return;
        std::unique_lock<std::mutex> g(shelf_mu, std::try_to_lock);
        if (!g) return;
        watch_at = t + 2000;
        size_t avail = mem_info("MemAvailable:");
        size_t n = 0;
        if (filling) {   // what is still to come counts as taken
            const size_t left = cpu.shelf.left;
            if (avail < left + ram_reserve / 2 && (n = cpu.shelf.call_off(left + ram_reserve - avail)))
                std::fprintf(stderr, "other programs need RAM (%.1f GiB is free): %.1f GiB of experts stay on the SSD\n", gib((double) avail), gib((double) n));
            if (avail >= ram_reserve / 2) return;
        }
        if (avail < ram_reserve / 2) {
            n = cpu.shelf.give_back(ram_reserve - avail);
            if (n) std::fprintf(stderr, "other programs need RAM (%.1f GiB is free): %.1f GiB of experts given back, %.1f GiB still held\n", gib((double) avail), gib((double) n), gib((double) cpu.shelf.held()));
        } else if (avail > ram_reserve + ram_reserve / 2) {
            n = cpu.shelf.take_back(std::min(avail - ram_reserve - ram_reserve / 4, (size_t) 1 << 30));   // a little at a time
        }
    }

    // ---- the KV grows with the sequence -------------------------------------------------------------------------
    // The KV is allocated for kv_ctx positions (serve: --kv-initial, 64K by default), not the whole context: a 512K
    // context's KV takes about 4.5 GiB of each card, a third of the experts the cards hold at 64K, and the decode and
    // the prompts pay for every expert the CPU computes.  When a sequence needs more positions the KV doubles (up to the
    // context): the cards hand their least-picked experts to the CPU to make room (not a layer's experts on the card the
    // layer-split prefill runs it on, which that prefill reads in place; its copy in RAM holds all the others), each
    // card moves the experts it keeps down in its expert allocation (address space reserved at load, mapped in chunks:
    // the end is given back), the KV and the indexer's pooled keys move to larger allocations, the CPU's copy gets the
    // new experts appended, and every graph is captured again.  About 0.3 s a doubling.
    // With several sequences each has its own kv_ctx, and only the one that needs more grows.
    size_t kv_local(int ctx) const {
        const int mb = (ctx + h.kpool - 1) / h.kpool + 1;
        return (size_t) ((mb + C - 1) / C + 1) * h.kpool;
    }
    int blocks_of(int ctx) const { return (ctx + h.kpool - 1) / h.kpool + 1; }
    void ensure_kv(int n) { if (n > kv_ctx) grow_kv(n); }
    // every sequence's part of the KV, for the kv_ctx each has: its first local cell and pooled block, and the totals
    struct KvPlan { std::vector<int> kb, pb; int cells = 0, blocks = 0, most = 0; };
    KvPlan kv_plan(const std::vector<int>& ctx) const {
        KvPlan p;
        for (int c : ctx) {
            p.kb.push_back(p.cells); p.pb.push_back(p.blocks);
            p.cells += (int) kv_local(c);
            p.blocks += blocks_of(c);
            p.most = std::max(p.most, blocks_of(c));
        }
        return p;
    }
    void kv_apply(const std::vector<int>& ctx, const KvPlan& p) {
        for (int i = 0; i < NS; ++i) {
            if (i == cur) { kv_ctx = ctx[i]; kb = p.kb[i]; pb = p.pb[i]; }
            else { seqs[i].kv_ctx = ctx[i]; seqs[i].kb = p.kb[i]; seqs[i].pb = p.pb[i]; }
        }
        local_cap = p.cells; npb = p.blocks; nblk = p.most;
    }
    size_t expert_arena_bytes(int l, int cnt) const {
        if (cnt <= 0) return 0;
        size_t b = 0;
        const char* nm[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
        for (int i = 0; i < 3; ++i) {
            const size_t rows = i == 2 ? h.E : h.ff, cols = T(l, nm[i])->ne[0];
            b += arena_al((size_t) cnt * rows * cols) + arena_al((size_t) cnt * rows * (cols / 32) * 2);
        }
        return b;
    }
    // the least-picked experts of card c to the CPU until the card's experts take at most `room` bytes
    int evict_for(int c, size_t room, bool& lp_hit) {
        std::vector<int> n(h.n_layer, 0);
        for (int l = 0; l < h.n_layer; ++l) for (int e = 0; e < h.n_expert; ++e) n[l] += owner[l][e] == c;
        size_t sz = 0;
        for (int l = 0; l < h.n_layer; ++l) sz += expert_arena_bytes(l, n[l]);
        if (sz <= room) return 0;
        struct X { bool lpl; uint32_t cnt; float rec; int l, e; };
        std::vector<X> cand;
        for (int l = 0; l < h.n_layer; ++l)
            for (int e = 0; e < h.n_expert; ++e)
                if (owner[l][e] == c)
                    cand.push_back({!lp_card.empty() && lp_card[l] == c, counts.empty() ? 0u : counts[l][e], recent.empty() ? 0.f : recent[l][e], l, e});
        std::stable_sort(cand.begin(), cand.end(), [](const X& a, const X& b) {
            if (a.lpl != b.lpl) return !a.lpl;
            if (a.cnt != b.cnt) return a.cnt < b.cnt;
            return a.rec < b.rec;
        });
        int ev = 0;
        for (const X& x : cand) {
            if (sz <= room) break;
            sz -= expert_arena_bytes(x.l, n[x.l]);
            --n[x.l];
            sz += expert_arena_bytes(x.l, n[x.l]);
            owner[x.l][x.e] = 3;
            ++ev;
            if (x.lpl) lp_hit = true;
        }
        return ev;
    }
    // the experts the CPU gains (owner 3 now, not in `was`) appended to its copies, read from the file; the experts it
    // held stay where they are
    void cpu_append(const std::vector<std::vector<int>>& was) {
        if (std::getenv("AE_SKIP_CPU")) return;
        if (!cpu_active) { load_cpu_experts(); return; }
        std::lock_guard<std::mutex> hold(shelf_mu);
        Shelf& S = cpu.shelf;
        PieceReader::Batch came;
        S.begin();
        const size_t room = ram_limit > ram_tables ? ram_limit - ram_tables : 0;
        for (int l = 0; l < h.n_layer; ++l)
            for (int e = 0; e < h.n_expert; ++e) {
                if (owner[l][e] != 3 || was[l][e] == 3) continue;
                ++cpu.count;
                if (mapped) continue;
                const int i = idx(l, e);
                // a new place while the budget lasts (all experts in RAM: always), else the place of one that is used less
                if (S.held() + S.size_of(l) * cpu.parts <= room || (load_mode != "dio" && load_desc == "in RAM")) S.add(i);
                else S.take(i);
                if (S.off[i] >= 0) fetch_to_shelf(l, e, came);
            }
        if (rd) rd->wait(came);
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    // card c after an eviction: the experts it keeps moved down in its allocation in the same order (layer by layer:
    // gate, up, down, each quants then scales, the experts in slot order), the slots numbered again, the allocation's
    // end given back to the driver
    void compact_experts(int c) {
        Card& k = cards[c];
        CK(cudaSetDevice(c));
        const size_t SB = (size_t) 32 << 20;
        uint8_t* stage = nullptr;
        CK(cudaMalloc(&stage, SB));
        // through the stage: the target is never above the source, and both may overlap
        auto move = [&](uint8_t* dst, const uint8_t* src, size_t n) {
            if (dst == src || !n) return;
            for (size_t o = 0; o < n; o += SB) {
                const size_t b = std::min(SB, n - o);
                CK(cudaMemcpyAsync(stage, src + o, b, cudaMemcpyDeviceToDevice, k.s));
                CK(cudaMemcpyAsync(dst + o, stage, b, cudaMemcpyDeviceToDevice, k.s));
            }
        };
        size_t off = 0;
        for (int l = 0; l < h.n_layer; ++l) {
            LayerC& L = k.L[l];
            const std::vector<int>& old = at_slot[c][l];
            std::vector<int> keep_s, kept;
            for (int s2 = 0; s2 < (int) old.size(); ++s2)
                if (owner[l][old[s2]] == c) { keep_s.push_back(s2); kept.push_back(old[s2]); }
            for (DevMat* M : {&L.eg, &L.eu, &L.ed}) {
                if (!M->w) continue;
                const size_t ws = M->w_stride, ds = M->d_stride * 2;
                uint8_t* nw = k.arena + off;
                off += arena_al(kept.size() * ws);
                uint8_t* nd = k.arena + off;
                off += arena_al(kept.size() * ds);
                // runs of kept slots that stay together
                for (int part = 0; part < 2; ++part) {
                    uint8_t* base = part ? reinterpret_cast<uint8_t*>(M->d) : M->w;
                    uint8_t* to = part ? nd : nw;
                    const size_t st = part ? ds : ws;
                    for (size_t i = 0; i < keep_s.size();) {
                        size_t j = i + 1;
                        while (j < keep_s.size() && keep_s[j] == keep_s[j - 1] + 1) ++j;
                        move(to + i * st, base + (size_t) keep_s[i] * st, (j - i) * st);
                        i = j;
                    }
                }
                if (kept.empty()) *M = DevMat{};
                else {
                    M->w = nw;
                    M->d = reinterpret_cast<__half*>(nd);
                    M->mats = (int64_t) kept.size();
                    M->bytes = kept.size() * (ws + ds);
                }
            }
            at_slot[c][l] = kept;
            for (size_t i = 0; i < kept.size(); ++i) slot_of[l][kept[i]] = (int) i;
            L.n_loc = (int) kept.size();
        }
        CK(cudaStreamSynchronize(k.s));
        CK(cudaFree(stage));
        k.varena.shrink(off);
        k.arena_bytes = k.varena.mapped();
    }
    void grow_kv(int need) {
        if (!can_grow || need > ctx_max) { std::fprintf(stderr, "context full (%d)\n", need > ctx_max ? ctx_max : kv_ctx); std::exit(1); }
        const double t0 = now_ms();
        hold_still();
        int nc = kv_ctx;
        while (nc < need) nc = (int) std::min<long long>((long long) nc * 2, ctx_max);
        flush();
        if (settle) settle();
        for (int c = 0; c < C; ++c) { CK(cudaSetDevice(c)); CK(cudaDeviceSynchronize()); }
        std::vector<int> ctx_old(NS), ctx_new(NS);
        for (int i = 0; i < NS; ++i) ctx_old[i] = ctx_new[i] = kv_ctx_of(i);
        ctx_new[cur] = nc;
        const KvPlan po = kv_plan(ctx_old), pn = kv_plan(ctx_new);
        const size_t lc_old = (size_t) po.cells, lc_new = (size_t) pn.cells;
        int na = 0;
        for (int l = 0; l < h.n_layer; ++l) na += h.attn[l] ? 1 : 0;
        if (loop) for (int l = loop->cs; l < loop->ce; ++l) na += h.attn[l] ? loop->T - 1 : 0;
        const size_t kv_new = (size_t) na * 2 * (lc_new * h.n_kv * h.hd * 2 + 256);
        const int nb_new = pn.most;
        // the indexer's pooled keys and scores of every attention layer and the batch's scores, for the new blocks
        const size_t idx_more = (size_t) na * h.idx_dim * 2 * (size_t) (pn.blocks - po.blocks) + ((size_t) na * 4 + (size_t) MB * 4) * (size_t) (nb_new - nblk);
        const size_t margin = (size_t) (std::getenv("AE_VRAM_MARGIN_MIB") ? std::atoi(std::getenv("AE_VRAM_MARGIN_MIB")) : 600) << 20;
        // what each card may keep of its experts, then who goes
        std::vector<size_t> room(C, 0);
        for (int c = 0; c < C; ++c) {
            size_t fr = 0, tot = 0;
            CK(cudaSetDevice(c));
            CK(cudaMemGetInfo(&fr, &tot));
            const size_t have = fr + cards[c].arena_bytes + cards[c].kv_arena_bytes;
            room[c] = have > kv_new + idx_more + margin ? have - kv_new - idx_more - margin : 0;
        }
        const std::vector<std::vector<int>> was = owner;
        int evicted = 0;
        bool lp_hit = false;
        for (int c = 0; c < C; ++c) evicted += evict_for(c, room[c], lp_hit);
        const double t1 = now_ms();
        // the experts each card keeps moved down, the end of their allocation given back; the evicted ones' slots gone
        for (int l = 0; l < h.n_layer; ++l)
            for (int e = 0; e < h.n_expert; ++e)
                if (owner[l][e] == 3) slot_of[l][e] = -1;
        {
            std::vector<std::thread> th;
            for (int c = 0; c < C; ++c) th.emplace_back([this, c]() { compact_experts(c); });
            for (auto& t : th) t.join();
        }
        for (int l = 0; l < h.n_layer; ++l) {
            const std::vector<int> place = place_table(l);
            for (int c = 0; c < C; ++c) { CK(cudaSetDevice(c)); CK(cudaMemcpy(cards[c].L[l].place, place.data(), place.size() * 4, cudaMemcpyHostToDevice)); }
        }
        const double t2 = now_ms();
        // the KV into its larger allocation (through RAM when the two do not fit at once)
        {
            std::vector<std::thread> th;
            for (int c = 0; c < C; ++c)
                th.emplace_back([&, c]() {
                    Card& k = cards[c];
                    CK(cudaSetDevice(c));
                    const size_t ob = lc_old * h.n_kv * h.hd * 2, nbt = lc_new * h.n_kv * h.hd * 2;
                    std::vector<__half**> ptrs;
                    each_layer(k, [&](LayerC& L, int l) { if (h.attn[l]) { ptrs.push_back(&L.K); ptrs.push_back(&L.V); } });
                    uint8_t* nk = nullptr;
                    std::vector<uint8_t> host;
                    if (cudaMalloc(&nk, kv_new) != cudaSuccess) {
                        cudaGetLastError();
                        host.resize(ptrs.size() * ob);
                        for (size_t i = 0; i < ptrs.size(); ++i) CK(cudaMemcpy(host.data() + i * ob, *ptrs[i], ob, cudaMemcpyDeviceToHost));
                        CK(cudaFree(k.kv_arena));
                        k.kv_arena = nullptr;
                        CK(cudaMalloc(&nk, kv_new));
                    }
                    size_t off = 0;
                    for (size_t i = 0; i < ptrs.size(); ++i) {
                        __half* np = reinterpret_cast<__half*>(nk + off);
                        // each sequence's cells to where its part begins now
                        const size_t cb = (size_t) h.n_kv * h.hd * 2;
                        for (int q = 0; q < NS; ++q) {
                            const size_t n = kv_local(ctx_old[q]) * cb, from = (size_t) po.kb[q] * cb;
                            uint8_t* to = reinterpret_cast<uint8_t*>(np) + (size_t) pn.kb[q] * cb;
                            if (host.empty()) CK(cudaMemcpy(to, reinterpret_cast<const uint8_t*>(*ptrs[i]) + from, n, cudaMemcpyDeviceToDevice));
                            else CK(cudaMemcpy(to, host.data() + i * ob + from, n, cudaMemcpyHostToDevice));
                        }
                        *ptrs[i] = np;
                        off += (nbt + 255) / 256 * 256;
                    }
                    if (k.kv_arena) CK(cudaFree(k.kv_arena));
                    k.kv_arena = nk;
                    k.kv_arena_bytes = kv_new;
                    k.kv_used = off;
                    // the pooled keys into their larger buffers, the scores (scratch) made again for the new blocks
                    each_layer(k, [&](LayerC& L, int l) {
                        if (!h.attn[l]) return;
                        __half* np = dalloc<__half>((size_t) pn.blocks * h.idx_dim);
                        for (int q = 0; q < NS; ++q)
                            CK(cudaMemcpy(np + (size_t) pn.pb[q] * h.idx_dim, L.pooled + (size_t) po.pb[q] * h.idx_dim, (size_t) blocks_of(ctx_old[q]) * h.idx_dim * 2,
                                          cudaMemcpyDeviceToDevice));
                        CK(cudaFree(L.pooled));
                        L.pooled = np;
                        CK(cudaFree(L.scores));
                        L.scores = dalloc<float>(nb_new);
                    });
                    CK(cudaFree(k.scores_b));
                    k.scores_b = dalloc<float>((size_t) MB * nb_new);
                });
            for (auto& t : th) t.join();
        }
        const double t3 = now_ms();
        cpu_append(was);
        for (int c = 0; c < C; ++c) sync_lp(cards[c]);
        const double t4 = now_ms();
        kv_apply(ctx_new, pn);
        capture_all();
        if (lp_hit) lp_ok = false;
        placement_new = true;
        placed();
        ++n_grows;
        grow_ms += now_ms() - t0;
        int on_cards = 0;
        for (auto& v : owner) for (int o : v) on_cards += o < 3;
        const std::string who = NS > 1 ? " of chat " + std::to_string(cur) : "";
        std::fprintf(stderr, "the KV%s grew to %d positions in %.2f s (plan %.0f ms, the cards' experts moved down %.0f ms, KV %.0f ms, the CPU's new experts %.0f ms, "
                     "graphs %.0f ms): %d experts to the CPU, %d on the cards%s\n", who.c_str(), nc, (now_ms() - t0) / 1000.0, t1 - t0, t2 - t1, t3 - t2, t4 - t3,
                     now_ms() - t4, evicted, on_cards, lp_hit ? "; the layer-split prefill is off (its card's experts moved)" : "");
    }

    // the picked experts of layer l (each once; n: how many tokens picked it): those that are in RAM first in `ord`, `here`
    // of them; the others are on their way from the SSD (wait for `came`), each to a place of its own.  at[g]: expert g's rows
    struct Need { std::vector<int> ord; std::vector<At> at; int here = 0; PieceReader::Batch came; };
    void need(int l, const std::vector<int>& ex, const std::vector<int>& n, int tokens, Need& N) {
        const int G = (int) ex.size();
        N.ord.clear();
        N.at.assign(G, At{});
        Shelf& S = cpu.shelf;
        if (l == 0) S.tick(tokens);
        if (mapped) {
            for (int g = 0; g < G; ++g) {
                N.at[g] = where(l, ex[g]);
                N.ord.push_back(g);
                if (!seen[idx(l, ex[g])]) map_ahead(l, ex[g]);
            }
            N.here = G;
            return;
        }
        S.begin();
        for (int g = 0; g < G; ++g) S.touch(idx(l, ex[g]), (float) n[g]);
        for (int g = 0; g < G; ++g) if (S.off[idx(l, ex[g])] >= 0) N.ord.push_back(g);
        N.here = (int) N.ord.size();
        for (int g = 0; g < G && N.here < G; ++g) {
            const int i = idx(l, ex[g]);
            if (S.off[i] >= 0) continue;
            if (awaited(i, N.came)) { N.ord.push_back(g); continue; }
            if (S.take(i) < 0) { std::fprintf(stderr, "no place in RAM for an expert\n"); std::exit(1); }   // a layer's worth of places is always there
            fetch_to_shelf(l, ex[g], N.came, true);
            N.ord.push_back(g);
        }
        ssd_reads += G - N.here;
        for (int g = 0; g < G; ++g) N.at[g] = where(l, ex[g]);
    }
    // the same for a chunk of a long prompt (stream.cuh), by expert: at[x], and late[x] with came[x] for one on its way
    void need_each(int l, const std::vector<int>& ex, const std::vector<int>& n, int tokens, std::vector<At>& at,
                   std::vector<std::unique_ptr<PieceReader::Batch>>& came, std::vector<char>& late) {
        std::fill(late.begin(), late.end(), 0);
        Shelf& S = cpu.shelf;
        if (l == 0) S.tick(tokens);
        if (mapped) {
            for (int x : ex) {
                at[x] = where(l, x);
                if (!seen[idx(l, x)]) map_ahead(l, x);
            }
            return;
        }
        S.begin();
        for (size_t g = 0; g < ex.size(); ++g) S.touch(idx(l, ex[g]), (float) n[g]);
        for (int x : ex) {
            const int i = idx(l, x);
            if (S.off[i] >= 0) continue;
            if (awaited(i, *came[x])) { late[x] = 1; ++ssd_reads; continue; }
            if (S.take(i) < 0) { std::fprintf(stderr, "no place in RAM for an expert\n"); std::exit(1); }   // a layer's worth of places is always there
            late[x] = 1;
            fetch_to_shelf(l, x, *came[x], true);
            ++ssd_reads;
        }
        for (int x : ex) at[x] = where(l, x);
    }
    // the mapped mode: an expert's pages asked for in one go, the first time, instead of fault by fault
    void map_ahead(int l, int x) {
        seen[idx(l, x)] = 1;
        for (const Tensor* t : {cpu.tg[l], cpu.tu[l], cpu.td[l]}) {
            const size_t b = t->nbytes / h.n_expert, a = (size_t) (t->data + x * b) / 4096 * 4096;
            madvise((void*) a, (size_t) (t->data + (x + 1) * b) - a, MADV_WILLNEED);
        }
    }
    void arrive(Need& N) {
        const double t = now_ms();
        rd->wait(N.came);
        ssd_ms += now_ms() - t;
        if (rd->failed()) { std::fprintf(stderr, "the model's files cannot be read any more\n"); std::exit(1); }
    }

    // the CPU as a 4th member of every FFN all-reduce: card 0 hands it the FFN input and the routing
    void cpu_member() {
        pin_core(16);
        int last = fin->seq, last_b = finb->seq;
        long spins = 0;
        while (!cpu_stop.load(std::memory_order_relaxed)) {
            if (finb->seq != last_b) {
                spins = 0;
                last_b = finb->seq;
                std::atomic_thread_fence(std::memory_order_acquire);
                cpu_batch();
                continue;
            }
            if (fin->seq == last) {
                // between requests (not between layers) back off, so an idle engine does not hold a core at 100%
                if (++spins > 2000000) { ram_watch(); std::this_thread::sleep_for(std::chrono::microseconds(50)); }
                else _mm_pause();
                continue;
            }
            spins = 0;
            const double tc0 = now_ms();
            last = fin->seq;
            std::atomic_thread_fence(std::memory_order_acquire);
            const int l = fin->layer, e = fin->epoch;
            cb_x.resize((size_t) MB * h.E);
            std::memcpy(cb_x.data(), (const void*) fin->x, (size_t) h.E * 4);
            const long long cnt = cpu_rows(l, 1, (const int*) fin->ids, (const float*) fin->w, nullptr);
            std::memcpy(sh->slot[C][e & 1], cb_out.data(), (size_t) h.E * 4);
            std::atomic_thread_fence(std::memory_order_release);
            if (l == 0) ram_watch();   // before the flag: nobody else has the shelf now
            sh->flag[C] = e;
            cpu_ms += now_ms() - tc0;
            ++cpu_calls;
            cpu_experts_done += cnt;
        }
    }
    double cpu_ms = 0, cpu_ph[5] = {};   // the token path's time; of all: what is before, gate/up, the inner values, down, the sums
    long long cpu_calls = 0, cpu_experts_done = 0;
    bool lean = false;

    // the CPU's part of a batch's FFN: its picked experts, each read once for all the tokens that picked it; the
    // tokens' weighted sums into its slot of the batch exchange
    std::vector<float> cb_x, cb_h, cb_y, cb_out;
    Need cb_need;
    Act16 cb_xq, cb_hq;              // the experts' inputs and inner values as integers (cpu_dot.h)
    // A thread reads them from a copy of its own, made at its first piece: 17 threads on one copy took 8% longer
    struct Own { Act16 v; long round = -1; };
    std::vector<Own> cb_own;
    const Act16& own_copy(int thread, const Act16& a, int n) {
        if (n > 80) return a;   // (many tokens at once: more to copy than it saves)
        Own& o = cb_own[thread];
        if (o.round != crew->round()) { o.v.copy(a, n); o.round = crew->round(); }
        return o.v;
    }
    // runs of rows of the experts N.ord[a .. z - 1], n[g] tokens each, `rows` rows a half: pieces of about the same work,
    // some for every thread, none so short that reading it is slow
    struct RowRun { int g, r0, r1; };
    std::vector<RowRun> cb_runs;
    void cut_rows(const Need& N, int a, int z, const std::vector<int>& n, int rows) {
        double all = 0;
        for (int k = a; k < z; ++k) all += (double) rows * (3 + n[N.ord[k]]);   // reading a row costs about as much as three products
        const double piece = std::max(all / (4.0 * (cpu.parts == 2 ? std::min(crew->threads(0), crew->threads(1)) : crew->threads(1))), 32.0 * 4);
        cb_runs.clear();
        for (int k = a; k < z; ++k) {
            const int g = N.ord[k], step = std::clamp((int) (piece / (3 + n[g])) / 16 * 16, 32, 128);
            for (int r0 = 0; r0 < rows; r0 += step) cb_runs.push_back({g, r0, std::min(rows, r0 + step)});
        }
    }
    void cpu_batch() {
        const double tc0 = now_ms();
        const int l = finb->layer, e = finb->epoch, nb = finb->nb;
        cb_x.resize((size_t) std::max(nb, MB) * h.E);
        std::memcpy(cb_x.data(), (const void*) finb->x, (size_t) nb * h.E * 4);
        const long long n_items = cpu_rows(l, nb, (const int*) finb->ids, (const float*) finb->w, nullptr);
        float* dst = ab->data + ((size_t) C * 2 + (e & 1)) * slot_n;
        std::memcpy(dst, cb_out.data(), (size_t) nb * h.E * 4);
        std::atomic_thread_fence(std::memory_order_release);
        if (l == 0) ram_watch();   // before the flag: nobody else has the shelf now
        ab->flag[C] = e;
        cpu_b_ms += now_ms() - tc0;
        ++cpu_b_calls;
        cpu_b_experts += n_items;
    }
    // the CPU's experts of layer l for nb rows cb_x: ids and w have K picks a row, those of experts beside the cards (id < 0:
    // no pick) are computed, each row's weighted sum goes to cb_out.  given: where the experts' rows are, when the caller
    // has asked for them already (by expert)
    long long cpu_rows(int l, int nb, const int* ids, const float* w, const std::vector<At>* given) {
        const int K = h.k, E = h.E, ff = h.ff, P = cpu.parts, hf = ff / P, hn = E / P;
        const double t0 = now_ms();
        const size_t cap = (size_t) std::max(nb, MB);
        cb_h.resize(cap * K * ff); cb_y.resize(cap * K * E); cb_out.resize(cap * E);
        // the CPU's experts that were picked, each with its picks t*K + j in token order
        std::vector<int> group(h.n_expert, -1), gexp;
        std::vector<std::vector<int>> gpick;
        std::vector<char> mine((size_t) nb * K, 0);
        for (int i = 0; i < nb * K; ++i) {
            const int id = ids[i];
            if (id < 0 || id >= h.n_expert || owner[l][id] != 3) continue;
            if (group[id] < 0) { group[id] = (int) gexp.size(); gexp.push_back(id); gpick.emplace_back(); }
            gpick[group[id]].push_back(i);
            mine[i] = 1;
        }
        const int G = (int) gexp.size();
        if (G == 0) { std::fill(cb_out.begin(), cb_out.begin() + (std::ptrdiff_t) nb * E, 0.f); return 0; }
        long long n_items = 0;
        std::vector<int> picked;
        for (auto& v : gpick) { picked.push_back((int) v.size()); n_items += (long long) v.size(); }
        const Tensor *tg = cpu.tg[l], *td = cpu.td[l];
        const size_t rg = tg->row_bytes(), rd = td->row_bytes();
        const bool q6g = tg->type == T_Q6_K, q6d = td->type == T_Q6_K;
        cb_xq.size(nb, E, q6g);
        cb_hq.size(nb * K, ff, q6d);
        // some rows at a time, by whoever is free
        const auto each = [&](int n, int step, auto&& f) {
            const int m = (n + step - 1) / step;
            crew->run(m / 2, m - m / 2, [&](int, int p, int i) { for (int a = (i + p * (m / 2)) * step, z = std::min(n, a + step); a < z; ++a) f(a); });
        };
        const auto input = [&](int t) {
            float* x = cb_x.data() + (size_t) t * E;
            if (cpu_round16) for (int i = 0; i < E; ++i) x[i] = _cvtsh_ss(_cvtss_sh(x[i], 0));
            cb_xq.set(t, x);
        };
        if (nb > 8) each(nb, 4, input);
        else for (int t = 0; t < nb; ++t) input(t);
        if (given) {
            cb_need.at.clear(); cb_need.ord.clear();
            for (int g = 0; g < G; ++g) { cb_need.at.push_back((*given)[gexp[g]]); cb_need.ord.push_back(g); }
            cb_need.here = G;
        } else need(l, gexp, picked, nb, cb_need);
        const Need& N = cb_need;
        double t1 = now_ms();
        cpu_ph[0] += t1 - t0;
        const auto took = [&](int i) { const double t = now_ms(); cpu_ph[i] += t - t1; t1 = t; };
        // each row against all the tokens that picked the expert at once (each result as one alone)
        const auto gu = [&](int th, int p, int i) {
            const RowRun& u = cb_runs[i];
            const Act16& X = own_copy(th, cb_xq, nb);
            const std::vector<int>& pks = gpick[u.g];
            int id[64];
            float gv[64], uv[64];
            for (int r = u.r0; r < u.r1; ++r) {
                const uint8_t *rowg = N.at[u.g].m[0][p] + (size_t) r * rg, *rowu = N.at[u.g].m[1][p] + (size_t) r * rg;
                for (size_t c0 = 0; c0 < pks.size(); c0 += 64) {
                    const int n = (int) std::min<size_t>(64, pks.size() - c0);
                    for (int t = 0; t < n; ++t) id[t] = pks[c0 + t] / K;
                    dot_rows16(q6g, rowg, X, id, n, gv);
                    dot_rows16(q6g, rowu, X, id, n, uv);
                    for (int t = 0; t < n; ++t) cb_h[(size_t) pks[c0 + t] * ff + (size_t) p * hf + r] = gv[t] / (1.f + std::exp(-gv[t])) * uv[t];
                }
            }
        };
        const auto dn = [&](int th, int p, int i) {
            const RowRun& u = cb_runs[i];
            const Act16& H = own_copy(th, cb_hq, nb * K);
            const std::vector<int>& pks = gpick[u.g];
            float yv[64];
            for (int r = u.r0; r < u.r1; ++r) {
                const uint8_t* row = N.at[u.g].m[2][p] + (size_t) r * rd;
                for (size_t c0 = 0; c0 < pks.size(); c0 += 64) {
                    const int n = (int) std::min<size_t>(64, pks.size() - c0);
                    dot_rows16(q6d, row, H, pks.data() + c0, n, yv);
                    for (int t = 0; t < n; ++t) cb_y[(size_t) pks[c0 + t] * E + (size_t) p * hn + r] = yv[t];
                }
            }
        };
        for (int a = 0; a < G;) {
            if (a == N.here) { arrive(cb_need); t1 = now_ms(); }
            const int z = a < N.here ? N.here : G;
            cut_rows(N, a, z, picked, hf);
            crew->run((int) cb_runs.size(), P == 2 ? (int) cb_runs.size() : 0, gu);
            took(1);
            std::vector<int> all;
            for (int k = a; k < z; ++k) all.insert(all.end(), gpick[N.ord[k]].begin(), gpick[N.ord[k]].end());
            const auto inner = [&](int i) { cb_hq.set(all[i], cb_h.data() + (size_t) all[i] * ff); };
            if (all.size() > 8) each((int) all.size(), 4, inner);
            else for (int i = 0; i < (int) all.size(); ++i) inner(i);
            took(2);
            cut_rows(N, a, z, picked, hn);
            crew->run((int) cb_runs.size(), P == 2 ? (int) cb_runs.size() : 0, dn);
            took(3);
            a = z;
        }
        // each token's weighted sum over its picks in pick order; a thread some of the columns, of the half its socket wrote
        const auto sums = [&](int c0, int c1) {
            for (int t = 0; t < nb; ++t) {
                float* o = cb_out.data() + (size_t) t * E;
                std::fill(o + c0, o + c1, 0.f);
                for (int pk = t * K; pk < (t + 1) * K; ++pk) {
                    if (!mine[pk]) continue;
                    const float wp = w[pk];
                    const float* yv = cb_y.data() + (size_t) pk * E;
                    for (int i = c0; i < c1; ++i) o[i] += wp * yv[i];
                }
            }
        };
        if (n_items <= 4) sums(0, E);
        else {
            const int step = 160, m = (hn + step - 1) / step;
            crew->run(m, P == 2 ? m : 0, [&](int, int p, int i) { sums(p * hn + i * step, p * hn + std::min(hn, (i + 1) * step)); });
        }
        took(4);
        return n_items;
    }

    void load() {
        const double t0 = now_ms();
        C = std::min(n_cards(), 3);
        if (C != 3) std::printf("note: %d card(s); the engine is built for 3\n", C);
        cards.resize(C);
        // the KV for kv_init positions to start with, when the experts are Q8 (their one allocation a card can be made
        // again smaller)
        {
            bool q8 = true;
            for (int l = 0; l < h.n_layer; ++l)
                for (const char* nm : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"})
                    if (!T(l, nm) || T(l, nm)->type != T_Q8_0) q8 = false;
            can_grow = q8 && kv_init > 0 && kv_init < ctx_max;
            for (int c = 0; c < C && can_grow; ++c) {
                CK(cudaSetDevice(c));
                CK(cudaFree(nullptr));
                if (!VArena::supported(c)) can_grow = false;
            }
            NS = std::max(1, NS);
            seqs.resize(NS);
            const std::vector<int> ctx(NS, can_grow ? std::min(ctx_max, std::max(kv_init / NS, 4096)) : ctx_max);
            kv_apply(ctx, kv_plan(ctx));
        }
        CK(cudaHostAlloc(&sh, sizeof(ArShared), cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset((void*) sh, 0, sizeof(ArShared));
        CK(cudaHostAlloc(&fin, sizeof(FfnIn), cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset((void*) fin, 0, sizeof(FfnIn));
        CK(cudaHostAlloc(&step_h, sizeof(Step), cudaHostAllocPortable));
        CK(cudaHostAlloc(&emb_h, (size_t) h.E * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc(&ple_h, (size_t) h.E * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc(&logits_h, (size_t) h.vocab * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc(&ids_h, (size_t) max_steps() * h.k * 4, cudaHostAllocPortable));
        scs[0] = sched(0);
        scs[1] = sched(1);
        if (MV > 1) {
            CK(cudaHostAlloc(&logits_v_h, (size_t) MV * h.vocab * 4, cudaHostAllocPortable));
            CK(cudaHostAlloc(&keep_h, (size_t) MV * 4, cudaHostAllocPortable));
        }
        if (std::getenv("AE_DBG")) CK(cudaHostAlloc(&dbg, ((size_t) h.n_layer * dbg_w() + 28800) * 4, cudaHostAllocPortable));
        std::vector<std::thread> th;
        for (int c = 0; c < C; ++c) th.emplace_back([this, c]() { load_card(c); });
        for (auto& t : th) t.join();
        if (after_cards) after_cards();
        // the batch's exchange (mapped host memory: every member's slots, two parities) and the CPU's batch input
        {
            const size_t width = std::max<size_t>({(size_t) cards[0].n_g, (size_t) h.HD + h.E, (size_t) h.n_head * (ATT_HD + 2), (size_t) h.E});
            slot_n = (size_t) MB * width;
            const size_t bytes = offsetof(ArBig, data) + (size_t) (C + 1) * 2 * slot_n * 4;
            CK(cudaHostAlloc(&ab, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
            std::memset((void*) ab, 0, bytes);
            const size_t fb = offsetof(FfnInB, x) + (size_t) MB * h.E * 4;
            CK(cudaHostAlloc(&finb, fb, cudaHostAllocMapped | cudaHostAllocPortable));
            std::memset((void*) finb, 0, fb);
            CK(cudaHostAlloc(&bst_h, 16 + (size_t) MB * sizeof(Step), cudaHostAllocPortable));
            CK(cudaHostAlloc(&emb_b_h, (size_t) MB * h.E * 4, cudaHostAllocPortable));
            CK(cudaHostAlloc(&ple_b_h, (size_t) MB * h.E * 4, cudaHostAllocPortable));
            CK(cudaHostAlloc(&ids_b_h, (size_t) max_steps() * MB * h.k * 4, cudaHostAllocPortable));
            std::memset(bst_h, 0, 16 + (size_t) MB * sizeof(Step));
            std::memset(emb_b_h, 0, (size_t) MB * h.E * 4);
            std::memset(ple_b_h, 0, (size_t) MB * h.E * 4);
        }
        // whatever is left on each card holds routed experts
        load_profile();
        if (before_place) before_place();
        const size_t margin = (size_t) (std::getenv("AE_VRAM_MARGIN_MIB") ? std::atoi(std::getenv("AE_VRAM_MARGIN_MIB")) : 600) << 20;
        std::vector<size_t> budget(C);
        for (int c = 0; c < C; ++c) {
            size_t fr = 0, tot = 0;
            CK(cudaSetDevice(c));
            CK(cudaMemGetInfo(&fr, &tot));
            budget[c] = fr > margin ? fr - margin : 0;
        }
        place_experts(budget);
        // the rest is the CPU's: --load-mode says where it is kept
        const size_t cpu_need = cpu_layout().second;
        open_table();
        const bool table_ram = ple_embd && !ple_file;
        const size_t tables = tok_embd->nbytes + (table_ram ? ple_embd->nbytes : 0);
        choose_load_mode(cpu_need, tables);
        // lean: the files are read past the page cache and what was mapped leaves it, when the files and the experts in RAM
        // together would not fit (Qwen3.8-Flash-Next); a smaller model keeps its cache, so the next start reads it from RAM
        // (Swift: 15 s against 105 s)
        size_t file_bytes = 0;
        for (const auto& t : m.tensors) if (&t != ple_embd || table_ram) file_bytes += t.nbytes;
        const bool pin_tables = tables <= ram_limit && tables + cpu_need <= ram_limit;
        lean = !mapped && (file_bytes + cpu_need > ram_limit || load_mode == "dio" || std::getenv("AE_LEAN"));
        rd = std::make_unique<PieceReader>(m.paths, lean, 8);
        rd->pace.on = true;
        if (!mapped) { g_rd = rd.get(); g_rd_model = &m; }
        std::thread prefetch([this, pin_tables, table_ram]() {
            m.keep_resident(*tok_embd, false);
            if (table_ram && pin_tables) m.keep_resident(*ple_embd, false);
        });
        th.clear();
        for (int c = 0; c < C; ++c) th.emplace_back([this, c]() { load_experts(c); });
        load_cpu_experts();
        for (auto& t : th) t.join();
        int on_cards = 0;
        for (auto& v : owner) for (int o : v) on_cards += o < 3;
        g_rd = nullptr;
        rd->pace.on = false;
        if (rd->failed()) { std::fprintf(stderr, "a file of the model cannot be read\n"); std::exit(1); }
        // every weight is now on a card or in the CPU's own copy: only the embedding tables are read from the file (and in
        // the mapped mode the CPU's experts; the cards' left the mapping when they were read)
        for (const auto& t : m.tensors)
            if (&t != tok_embd && &t != ple_embd && !(mapped && t.name.find("_exps.") != std::string::npos)) m.release(t, lean);
        prefetch.join();
        if (cpu.count && cpu_pinned && !lock_experts()) {
            cpu_pinned = false;
            std::fprintf(stderr, "note: the system did not let the CPU's experts be locked in RAM (ulimit -l); they may be swapped\n");
        }
        bool tables_locked = pin_tables && load_mode != "none" && load_mode != "mmap" && m.keep_resident(*tok_embd, true);
        if (table_ram && tables_locked) tables_locked = m.keep_resident(*ple_embd, true);
        const size_t to_come = mapped ? 0 : cpu.shelf.left;
        if (!tables_locked) std::fprintf(stderr, "note: the embedding tables (%.1f GiB) are left to the page cache\n", gib((double) tables));
        load_s = (now_ms() - t0) / 1000.0;
        std::fprintf(stderr, "loaded in %.1f s: %d of %d routed experts on the cards, %d beside them (%.1f GiB%s, %s)%s%s\n", load_s, on_cards,
                     h.n_layer * h.n_expert, cpu.count, gib((double) (mapped ? cpu_need : cpu.shelf.held())), mapped ? " mapped" : cpu.shelf.held() < cpu_need ? " of them in RAM" : " in RAM",
                     cpu.parts == 2 ? "both sockets" : "socket 1", counts_any() ? ", placed by the routing profile" : ", no routing profile yet",
                     to_come ? "; these are read from now on, the most used first" : "");
        build_segs();
        for (int c = 0; c < C; ++c) sync_lp(cards[c]);
        capture_all();
        fill_t0 = t0;
        filling = to_come > 0;
    }
    // every graph of every card, in each mode (again after the KV grew: the KV and the experts moved)
    void capture_all() {
        for (cmode = 0; cmode < n_modes(); ++cmode) {
            for (int c = 0; c < C; ++c) { capture(c, true); capture(c, false); capture_batch(c, true); capture_batch(c, false); }
            if (MV > 1)
                for (int c = 0; c < C; ++c) {
                    for (VB = 1; VB <= MV; ++VB) capture_verify(c);
                    capture_roll(c);
                }
        }
        cmode = 0;
    }
    // locked in RAM as soon as they are written to (what is not there yet takes no RAM)
    static bool lock_pages(void* a, size_t n) {
#ifdef MLOCK_ONFAULT
        if (mlock2(a, n, MLOCK_ONFAULT) == 0) return true;
#endif
        return mlock(a, n) == 0;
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
        auto comb1 = [&]() { if (pend.b) k_hc_combine<<<(HD + 255) / 256, 256, 0, k.s>>>(k.res, pend.inj, inv_hc, pend.b, E, HC); pend = Pend{}; };
        auto copy1 = [&](const float* a, float* b) { CK(cudaMemcpyAsync(b, a, (size_t) HD * 4, cudaMemcpyDeviceToDevice, k.s)); };
        const auto sc = sched(cmode);
        for (size_t si = 0; si < sc.size(); ++si) {
            const int l = sc[si].first, pass = sc[si].second;
            LayerC& L = lc(k, l, pass);
            int* ids = k.ids + si * h.k;
            loop_before(k, l, pass, k.res, k.anc, k.mpv, k.ldn, k.ltmp, k.st, nullptr, 1, comb1, copy1);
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
            if (dbg && c == 0 && !pass) CK(cudaMemcpyAsync(dbg + (size_t) l * dbg_w() + HD + E + HC, k.mixed, (size_t) E * 4, cudaMemcpyDeviceToHost, k.s));
            if (!h.attn[l]) {
                gemv(L.qkvz, k.mixed, k.loc, 1, nullptr, 0, 0, k.s);
                gemv(L.ba, k.mixed, k.bab, 1, nullptr, 0, 0, k.s);
                ul(k, L, LT_QKVZ, k.mixed, E, k.loc, 0, 1, nullptr);
                ul(k, L, LT_BA, k.mixed, E, k.bab, 0, 1, nullptr);
                k_gdn_conv<<<(L.ch + 255) / 256, 256, 0, k.s>>>(k.loc, L.cw, L.ring, k.convout, L.ch, h.conv_k, k.st);
                k_gdn_step<<<L.nv_l, 256, 0, k.s>>>(k.convout, k.loc + L.ch, k.bab, k.bab + L.nv_l, L.dt, L.A, L.ssm_norm, L.state, k.gdn_o,
                                                    L.nk_l, L.nv_l, h.eps, k.st);
                if (dbg && c == 0 && l == dbg_layer && !pass) {   // AE_DBG: the DeltaNet's insides at one layer (card 0's heads)
                    float* o = dbg + (size_t) h.n_layer * dbg_w();
                    CK(cudaMemcpyAsync(o, k.loc, L.qkvz.rows * 4, cudaMemcpyDeviceToHost, k.s));
                    CK(cudaMemcpyAsync(o + 16384, k.bab, L.ba.rows * 4, cudaMemcpyDeviceToHost, k.s));
                    CK(cudaMemcpyAsync(o + 16384 + 128, k.convout, (size_t) L.ch * 4, cudaMemcpyDeviceToHost, k.s));
                    CK(cudaMemcpyAsync(o + 16384 + 128 + 8192, k.gdn_o, (size_t) L.nv_l * h.sd * 4, cudaMemcpyDeviceToHost, k.s));
                }
                gemv(L.ssm_out, k.gdn_o, k.part, 1, nullptr, 0, 0, k.s);
                ul(k, L, LT_SSM_OUT, k.gdn_o, 0, k.part, 0, 1, nullptr);
                lora_part(k, l, pass, 0, k.mixed, k.part, k.st, nullptr, 1, k.ltmp);
                ar(k, k.part, E, k.blk, C);
            } else {
                // the projections, gathered: [q|gate per head (n_head x 2hd) | k | v | indexer q | indexer k]
                const int oq = 0, ok = h.n_head * 2 * h.hd, ov = ok + h.n_kv * h.hd, oiq = ov + h.n_kv * h.hd, oik = oiq + h.n_ih * h.idx_dim;
                const int n_g = oik + h.idx_dim;
                CK(cudaMemsetAsync(k.gbuf, 0, (size_t) n_g * 4, k.s));
                gemv(L.aq, k.mixed, k.gbuf + oq + L.r0q, 1, nullptr, 0, 0, k.s);
                gemv(L.ak, k.mixed, k.gbuf + ok + L.r0k, 1, nullptr, 0, 0, k.s);
                gemv(L.av, k.mixed, k.gbuf + ov + L.r0v, 1, nullptr, 0, 0, k.s);
                ul(k, L, LT_Q, k.mixed, E, k.gbuf + oq + L.r0q, 0, 1, nullptr);
                ul(k, L, LT_K, k.mixed, E, k.gbuf + ok + L.r0k, 0, 1, nullptr);
                ul(k, L, LT_V, k.mixed, E, k.gbuf + ov + L.r0v, 0, 1, nullptr);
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
                // this card's heads, through its columns of the output projection: a partial of every row
                attn_gather_combine<<<L.hn, 256, 0, k.s>>>(sh, C, h.n_head, k.epoch, k.att, L.h0);
                k_attn_gate<<<(L.hn * h.hd + 255) / 256, 256, 0, k.s>>>(k.att, k.gbuf2 + oq + (size_t) L.h0 * 2 * h.hd, h.hd, k.gated, L.hn * h.hd);
                gemv(L.ao, k.gated, k.part, 1, nullptr, 0, 0, k.s);
                ul(k, L, LT_O, k.gated, 0, k.part, 0, 1, nullptr);
                lora_part(k, l, pass, 0, k.mixed, k.part, k.st, nullptr, 1, k.ltmp);
                ar(k, k.part, E, k.blk, C);
            }
            pend = Pend{inj_a, k.blk};
            if (dbg && c == 0 && !pass) CK(cudaMemcpyAsync(dbg + (size_t) l * dbg_w() + HD + E + HC + E, k.blk, (size_t) E * 4, cudaMemcpyDeviceToHost, k.s));
            // the MoE
            const float* inj_f = hc_mix(k, L.hcf, k.mixed, k.lo_raw2, k.inj_raw2, pend);
            gemv(L.router, k.mixed, k.rlog, 1, nullptr, 0, 0, k.s);
            ul(k, L, LT_ROUTER, k.mixed, E, k.rlog, 0, 1, nullptr);
            k_route<<<1, 256, 0, k.s>>>(k.rlog, h.n_expert, h.k, ids, k.wts, L.place, c, k.lids, k.cpu_need);
            const bool side = c == 0 && cpu_active;   // the publish on a side branch, joined before the all-reduce (which moves the epoch on)
            if (side) {
                fork_side(k);
                k_publish_ffn<<<1, 256, 0, k.s2>>>(k.mixed, ids, k.wts, h.k, E, l, k.epoch, fin, k.cpu_need);
            }
            gemv2(L.shg, L.shu, k.mixed, k.shg_y, k.shu_y, 1, nullptr, 0, k.s);
            ul(k, L, LT_SHG, k.mixed, E, k.shg_y, 0, 1, nullptr);
            ul(k, L, LT_SHU, k.mixed, E, k.shu_y, 0, 1, nullptr);
            gemv(L.shd, k.shg_y, k.ysh, 1, nullptr, 0, 0, k.s, k.shu_y);
            ul(k, L, LT_SHD, k.shg_y, 0, k.ysh, 0, 1, nullptr, k.shu_y);
            if (L.n_loc > 0) {
                gemv2(L.eg, L.eu, k.mixed, k.gy, k.uy, h.k, k.lids, h.ff, k.s);
                gemv(L.ed, k.gy, k.dy, h.k, k.lids, h.ff, E, k.s, k.uy);
            }
            k_moe_sum<<<(E + 255) / 256, 256, 0, k.s>>>(k.dy, k.lids, k.wts, h.k, k.ysh, k.rlog + h.n_expert, E, k.part);
            lora_part(k, l, pass, 1, k.mixed, k.part, k.st, nullptr, 1, k.ltmp);
            if (side) join_side(k);
            ar_fused<<<1, 512, 0, k.s>>>(k.part, sh, c, C, E, k.epoch, k.blk, 0, nullptr, nullptr, 0, cpu_active ? k.cpu_need : nullptr);
            pend = Pend{inj_f, k.blk};
            loop_after(l, pass, k.res, k.mpv, comb1, copy1);
            if (dbg && c == 0 && !pass) {   // AE_DBG: each layer's streams, pending block and inject of the token, for comparisons
                float* o = dbg + (size_t) l * dbg_w();
                CK(cudaMemcpyAsync(o, k.res, (size_t) HD * 4, cudaMemcpyDeviceToHost, k.s));
                CK(cudaMemcpyAsync(o + HD, k.blk, (size_t) E * 4, cudaMemcpyDeviceToHost, k.s));
                CK(cudaMemcpyAsync(o + HD + E, inj_f, (size_t) HC * 4, cudaMemcpyDeviceToHost, k.s));
            }
        }
        // the routing of every layer, for the profile
        if (c == 0) CK(cudaMemcpyAsync(ids_h, k.ids, sc.size() * h.k * 4, cudaMemcpyDeviceToHost, k.s));
        if (head) {
            hc_mix(k, k.hch, k.mixed, k.lo_raw, k.inj_raw, pend);
            gemv(k.out, k.mixed, k.logits, 1, nullptr, 0, 0, k.s);
            CK(cudaMemcpyAsync(logits_h + k.r0_out, k.logits, (size_t) k.out.rows * 4, cudaMemcpyDeviceToHost, k.s));
        }
        CK(cudaStreamEndCapture(k.s, &g));
        cudaGraphExec_t& gx = head ? k.g_full[cmode] : k.g_nohead[cmode];
        if (gx) CK(cudaGraphExecDestroy(gx));
        CK(cudaGraphInstantiate(&gx, g, 0));
        CK(cudaGraphDestroy(g));
    }

    // ---- a batch of tokens (the prefill) as a graph per card ------------------------------------------------------
    // The same layer as capture(), over the batch's rows; the token count is read on the card, so one graph serves
    // every batch of up to MB tokens.  head: the output head on the batch's last token.

    struct PendB { const float* inj = nullptr; int ld = 0; const float* b = nullptr; };

    // the batch's all-gathers: the q (without the gate) / k / v / indexer rows of the attention layers, the PLE
    // layer's key and value rows
    AgSegs ag_qkv{}, ag_ple{};
    void agb(Card& k, float* buf, int ld, const AgSegs& sg) {
        ag_publish<<<56, 256, 0, k.s>>>(buf, ld, ab, slot_n, k.dev, sg, k.b_nb, k.epoch_b, k.ab_cnt);
        ag_gather<<<56, 256, 0, k.s>>>(buf, ld, ab, slot_n, k.dev, C, sg, k.b_nb, k.epoch_b);
        ab_next<<<1, 1, 0, k.s>>>(k.epoch_b);
    }
    static void seg_add(AgSegs& sg, int c, int64_t off, int64_t len) {
        if (len <= 0) return;
        if (sg.n[c] >= AG_MAXSEG || off % 4 || len % 4) { std::fprintf(stderr, "all-gather segments: %lld+%lld does not fit\n", (long long) off, (long long) len); std::exit(1); }
        sg.off[c][sg.n[c]] = (int) off; sg.len[c][sg.n[c]] = (int) len; sg.coff[c][sg.n[c]] = sg.w[c];
        sg.w[c] += (int) len; ++sg.n[c];
    }
    void build_segs() {
        const int ok = h.n_head * 2 * h.hd, ov = ok + h.n_kv * h.hd, oiq = ov + h.n_kv * h.hd, oik = oiq + h.n_ih * h.idx_dim;
        for (int c = 0; c < C; ++c) {
            auto [h0, hn] = split(h.n_head, c, C);
            for (int64_t hh = h0; hh < h0 + hn; ++hh) seg_add(ag_qkv, c, hh * 2 * h.hd, h.hd);
            auto sk = split((int64_t) h.n_kv * h.hd, c, C, 8); seg_add(ag_qkv, c, ok + sk.first, sk.second);
            auto sv = split((int64_t) h.n_kv * h.hd, c, C, 8); seg_add(ag_qkv, c, ov + sv.first, sv.second);
            auto si = split((int64_t) h.n_ih * h.idx_dim, c, C, 8); seg_add(ag_qkv, c, oiq + si.first, si.second);
            auto sj = split((int64_t) h.idx_dim, c, C, 8); seg_add(ag_qkv, c, oik + sj.first, sj.second);
        }
        if (h.ple_layer >= 0) {
            const int64_t nk = m.get(bname(h.ple_layer, "ple_key.weight")).ne[1], nv = m.get(bname(h.ple_layer, "ple_value.weight")).ne[1];
            for (int c = 0; c < C; ++c) {
                auto sk = split(nk, c, C, 8); seg_add(ag_ple, c, sk.first, sk.second);
                auto sv = split(nv, c, C, 8); seg_add(ag_ple, c, h.HD + sv.first, sv.second);
            }
        }
        // the gathers must cover what the cards computed: check against the loaded splits
        for (int c = 0; c < C; ++c)
            for (int l = 0; l < h.n_layer; ++l) {
                const LayerC& L = cards[c].L[l];
                if (h.attn[l] && (L.h0 * 2 * h.hd != L.r0q)) { std::fprintf(stderr, "all-gather segments disagree with the split\n"); std::exit(1); }
            }
    }

    void arb(Card& k, const float* in, int width, float* out, const int* extra) {
        ab_publish<<<56, 256, 0, k.s>>>(in, ab, slot_n, k.dev, width, k.b_nb, k.epoch_b, k.ab_cnt);
        ab_gather<<<56, 256, 0, k.s>>>(in, ab, slot_n, k.dev, C, width, k.b_nb, k.epoch_b, out, extra);
        ab_next<<<1, 1, 0, k.s>>>(k.epoch_b);
    }

    PendB hc_mix_b(Card& k, HcW& w, float* out, float* lo, float* inj, PendB& pend) {
        const int E = h.E, HC = h.HC, HD = h.HD;
        const float inv = 1.f / (float) HC;
        k_combine_rms<<<dim3(HC, MB), 256, 0, k.s>>>(k.res_b, pend.inj, inv, pend.b, w.norm, k.xn_b, E, h.eps, pend.ld, k.b_nb);
        pend = PendB{};
        const int ldl = (int) w.down.rows;
        gemm(w.down, k.xn_b, HD, lo, ldl, k.b_nb, MB, k.s);
        if (w.sep) gemm(w.inject, k.xn_b, HD, inj, (int) w.inject.rows, k.b_nb, MB, k.s);
        gemm(w.up, lo, ldl, k.gate_b, HD, k.b_nb, MB, k.s, nullptr, inv);
        k_hc_mix<<<dim3((E + 255) / 256, MB), 256, 0, k.s>>>(k.xn_b, k.gate_b, E, HC, inv, out, k.b_nb);
        return w.sep ? PendB{inj, (int) w.inject.rows, nullptr} : PendB{lo + h.LR, ldl, nullptr};
    }

    // one layer over the batch's rows (k.*_b, k.b_nb of them), launched on k.s; graphs capture it (capture_batch), long
    // prompts run it with the row buffers standing for a part of a larger chunk (stream.cuh).
    // batch_front: everything up to the router's logits; pend: the block before's output, not yet added into the streams.
    // Returns the FFN mix's inject, for the FFN's output
    PendB batch_front(Card& k, int l, int pass, PendB pend) {
        const int c = k.dev, E = h.E, HC = h.HC, HD = h.HD;
        const int* nbp = k.b_nb;
        const Step* st = k.b_st;
        const float inv_hc = 1.f / (float) HC;
        const int nr = h.n_expert + 1;
        auto combb = [&]() { batch_combine(k, pend); };
        auto copyb = [&](const float* a, float* b) { batch_copy(k, a, b); };
        LayerC& L = lc(k, l, pass);
        loop_before(k, l, pass, k.res_b, k.anc_b, k.mpv_b, k.ldn_b, k.ltmp_b, st, nbp, MB, combb, copyb);
        if (l == h.ple_layer) {
            if (pend.b) k_hc_combine<<<dim3((HD + 255) / 256, MB), 256, 0, k.s>>>(k.res_b, pend.inj, inv_hc, pend.b, E, HC, pend.ld, nbp);
            pend = PendB{};
            const int ldp = HD + E;
            gemm(L.pk, k.ple_emb_b, E, k.gbuf2_b + L.r0pk, ldp, nbp, MB, k.s);
            gemm(L.pv, k.ple_emb_b, E, k.gbuf2_b + HD + L.r0pv, ldp, nbp, MB, k.s);
            agb(k, k.gbuf2_b, ldp, ag_ple);
            k_ple_gate<<<dim3(HC, MB), 256, 0, k.s>>>(k.gbuf2_b, k.gbuf2_b + HD, k.res_b, L.pn_k, L.pn_q, k.ple_gated_b, E, h.eps, ldp, nbp);
            k_ple_conv_b<<<HC, 256, 0, k.s>>>(k.ple_gated_b, L.pn_c, L.pconv, L.pconv_f16, L.pring, (h.ple_k - 1) * h.ngram, k.res_b, E, HC,
                                              h.ple_k, h.ngram, st, h.eps, nbp);
        }
        const PendB inj_a = hc_mix_b(k, L.hca, k.mixed_b, k.lo_b, k.inj_b, pend);
        if (!h.attn[l]) {
            const int lq = (int) L.qkvz.rows, lba = (int) L.ba.rows, lo = L.nv_l * h.sd;
            gemm(L.qkvz, k.mixed_b, E, k.loc_b, lq, nbp, MB, k.s);
            gemm(L.ba, k.mixed_b, E, k.bab_b, lba, nbp, MB, k.s);
            ul(k, L, LT_QKVZ, k.mixed_b, E, k.loc_b, lq, MB, nbp);
            ul(k, L, LT_BA, k.mixed_b, E, k.bab_b, lba, MB, nbp);
            k_gdn_conv_b<<<(L.ch + 255) / 256, 256, 0, k.s>>>(k.loc_b, lq, L.cw, L.ring, k.convout_b, L.ch, h.conv_k, st, nbp);
            k_gdn_prep_b<<<dim3(L.nk_l, MB), 128, 0, k.s>>>(k.convout_b, L.ch, k.bab_b, k.bab_b + L.nv_l, lba, L.dt, L.A, k.qk_b, k.bd_b,
                                                            L.nk_l, L.nv_l, h.eps, nbp);
            k_gdn_rec_b<<<dim3(L.nv_l, 8), 256, 0, k.s>>>(k.qk_b, k.convout_b, L.ch, k.bd_b, L.state, k.os_b, L.nk_l, L.nv_l, st, nbp);
            k_gdn_out_b<<<dim3(L.nv_l, MB), 128, 0, k.s>>>(k.os_b, k.loc_b + L.ch, lq, L.ssm_norm, k.gdn_o_b, L.nv_l, h.eps, nbp);
            gemm(L.ssm_out, k.gdn_o_b, lo, k.part_b, E, nbp, MB, k.s);
            ul(k, L, LT_SSM_OUT, k.gdn_o_b, lo, k.part_b, E, MB, nbp);
            lora_part(k, l, pass, 0, k.mixed_b, k.part_b, st, nbp, MB, k.ltmp_b);
            arb(k, k.part_b, E, k.blk_b, nullptr);
        } else {
            const int oq = 0, ok = h.n_head * 2 * h.hd, ov = ok + h.n_kv * h.hd, oiq = ov + h.n_kv * h.hd, oik = oiq + h.n_ih * h.idx_dim;
            const int n_g = oik + h.idx_dim, SC = h.top_k + 2 * h.kpool;
            const int nq = h.n_head * h.hd, lpart = kChunksB * h.n_head * (ATT_HD + 2), lmine = h.n_head * (ATT_HD + 2);
            gemm(L.aq, k.mixed_b, E, k.gbuf2_b + oq + L.r0q, n_g, nbp, MB, k.s);
            gemm(L.ak, k.mixed_b, E, k.gbuf2_b + ok + L.r0k, n_g, nbp, MB, k.s);
            gemm(L.av, k.mixed_b, E, k.gbuf2_b + ov + L.r0v, n_g, nbp, MB, k.s);
            ul(k, L, LT_Q, k.mixed_b, E, k.gbuf2_b + oq + L.r0q, n_g, MB, nbp);
            ul(k, L, LT_K, k.mixed_b, E, k.gbuf2_b + ok + L.r0k, n_g, MB, nbp);
            ul(k, L, LT_V, k.mixed_b, E, k.gbuf2_b + ov + L.r0v, n_g, MB, nbp);
            gemm(L.aiq, k.mixed_b, E, k.gbuf2_b + oiq + L.r0iq, n_g, nbp, MB, k.s);
            gemm(L.aik, k.mixed_b, E, k.gbuf2_b + oik + L.r0ik, n_g, nbp, MB, k.s);
            agb(k, k.gbuf2_b, n_g, ag_qkv);
            k_norm_rope<<<dim3(h.n_head, MB), 256, 0, k.s>>>(k.gbuf2_b + oq, 2 * h.hd, k.qn_b, h.hd, L.qn_w, st, 0, h.kpool, h.n_rot, h.theta_scale,
                                                             h.eps, n_g, nq, nbp);
            k_norm_rope<<<dim3(h.n_kv, MB), 256, 0, k.s>>>(k.gbuf2_b + ok, h.hd, k.kn_b, h.hd, L.kn_w, st, 0, h.kpool, h.n_rot, h.theta_scale,
                                                           h.eps, n_g, h.n_kv * h.hd, nbp);
            k_kv_write<<<dim3(4, MB), 256, 0, k.s>>>(k.kn_b, k.gbuf2_b + ov, L.K, L.V, st, c, C, h.kpool, h.n_kv * h.hd, h.n_kv * h.hd, n_g, nbp);
            k_norm_rope<<<dim3(h.n_ih, MB), 128, 0, k.s>>>(k.gbuf2_b + oiq, h.idx_dim, k.iqn_b, h.idx_dim, L.iqn_w, st, 0, h.kpool, h.n_rot,
                                                           h.theta_scale, h.eps, n_g, h.n_ih * h.idx_dim, nbp);
            k_idx_pool_b<<<1, 128, 0, k.s>>>(k.gbuf2_b + oik, n_g, L.raw, L.pooled, L.ikn_w, st, h.kpool, h.n_rot, h.theta_scale, h.eps, nbp);
            k_idx_score<<<dim3(56, MB), 256, 0, k.s>>>(k.iqn_b, h.n_ih, L.pooled, st, 1.f / sqrtf((float) h.idx_dim), k.scores_b,
                                                       h.n_ih * h.idx_dim, (size_t) nblk, nbp);
            k_idx_select<<<MB, 1024, 0, k.s>>>(k.scores_b, st, c, C, h.kpool, h.top_k / h.kpool, k.slots_b, k.nslots_b, (size_t) nblk, SC, nbp);
            const int G = h.n_head / h.n_kv;
            const dim3 grid(kChunksB, h.n_kv, MB);
            const float scale = 1.f / sqrtf((float) h.hd);
            if (G == 8)
                attn_qsa_partial<8, 4><<<grid, 256, 0, k.s>>>(L.K, L.V, k.qn_b, st, c, k.slots_b, k.nslots_b, h.n_kv, scale, k.apart_b, nq, SC,
                                                              (size_t) lpart, nbp);
            else if (G == 12)
                attn_qsa_partial<12, 6><<<grid, 256, 0, k.s>>>(L.K, L.V, k.qn_b, st, c, k.slots_b, k.nslots_b, h.n_kv, scale, k.apart_b, nq, SC,
                                                               (size_t) lpart, nbp);
            else { std::fprintf(stderr, "no attention kernel for %d query heads per KV head\n", G); std::exit(1); }
            attn_reduce_partial<<<dim3(h.n_head, MB), 256, 0, k.s>>>(k.apart_b, kChunksB, h.n_head, k.mine_b, (size_t) lpart, (size_t) lmine, nbp);
            ab_publish<<<56, 256, 0, k.s>>>(k.mine_b, ab, slot_n, c, lmine, nbp, k.epoch_b, k.ab_cnt);
            ab_attn_combine<<<dim3(L.hn, MB), 256, 0, k.s>>>(ab, slot_n, C, c, h.n_head, L.h0, k.mine_b, nbp, k.epoch_b, k.att_b);
            ab_next<<<1, 1, 0, k.s>>>(k.epoch_b);
            const int nqo = L.hn * h.hd;
            k_attn_gate<<<dim3((nqo + 255) / 256, MB), 256, 0, k.s>>>(k.att_b, k.gbuf2_b + oq + (size_t) L.h0 * 2 * h.hd, h.hd, k.gated_b, nqo, n_g, nbp);
            gemm(L.ao, k.gated_b, nqo, k.part_b, E, nbp, MB, k.s);
            ul(k, L, LT_O, k.gated_b, nqo, k.part_b, E, MB, nbp);
            lora_part(k, l, pass, 0, k.mixed_b, k.part_b, st, nbp, MB, k.ltmp_b);
            arb(k, k.part_b, E, k.blk_b, nullptr);
        }
        pend = PendB{inj_a.inj, inj_a.ld, k.blk_b};
        // the MoE
        const PendB inj_f = hc_mix_b(k, L.hcf, k.mixed_b, k.lo2_b, k.inj2_b, pend);
        gemm(L.router, k.mixed_b, E, k.rlog_b, nr, nbp, MB, k.s);
        ul(k, L, LT_ROUTER, k.mixed_b, E, k.rlog_b, nr, MB, nbp);
        return inj_f;
    }
    void batch_combine(Card& k, PendB& pend) {
        if (pend.b) k_hc_combine<<<dim3((h.HD + 255) / 256, MB), 256, 0, k.s>>>(k.res_b, pend.inj, 1.f / (float) h.HC, pend.b, h.E, h.HC, pend.ld, k.b_nb);
        pend = PendB{};
    }
    void batch_copy(Card& k, const float* a, float* b) { k_copy_rows<<<dim3((h.HD + 255) / 256, MB), 256, 0, k.s>>>(a, b, h.HD, k.b_nb); }
    // the shared expert's part of this card (k.ysh_b)
    void batch_shared(Card& k, const LayerC& L) {
        const int E = h.E;
        const int* nbp = k.b_nb;
        const int fn = (int) L.shg.rows;
        gemm(L.shg, k.mixed_b, E, k.shg_y_b, fn, nbp, MB, k.s);
        gemm(L.shu, k.mixed_b, E, k.shu_y_b, fn, nbp, MB, k.s);
        ul(k, L, LT_SHG, k.mixed_b, E, k.shg_y_b, fn, MB, nbp);
        ul(k, L, LT_SHU, k.mixed_b, E, k.shu_y_b, fn, MB, nbp);
        gemm(L.shd, k.shg_y_b, fn, k.ysh_b, E, nbp, MB, k.s, k.shu_y_b);
        ul(k, L, LT_SHD, k.shg_y_b, fn, k.ysh_b, E, MB, nbp, k.shu_y_b);
    }
    // after the last layer: the final streams of the MTP's window, and with head the output head on the last row
    void batch_tail(Card& k, const PendB& pend, bool head) {
        const int E = h.E, HC = h.HC, HD = h.HD;
        const int* nbp = k.b_nb;
        if (HR > 0) k_h_ring<<<dim3(HC, MB), 256, 0, k.s>>>(k.res_b, k.blk_b, pend.inj, pend.ld, E, HC, k.b_st, nbp, 0, 0, k.hring, HR);
        if (head) {
            // the last token's streams and pending block into the one-token buffers, then the head as in capture()
            k_pick_last<<<32, 256, 0, k.s>>>(k.res_b, k.blk_b, pend.inj, pend.ld, HD, E, HC, nbp, k.res, k.blk, k.inj_last);
            Pend p1{k.inj_last, k.blk};
            hc_mix(k, k.hch, k.mixed, k.lo_raw, k.inj_raw, p1);
            gemv(k.out, k.mixed, k.logits, 1, nullptr, 0, 0, k.s);
            CK(cudaMemcpyAsync(logits_h + k.r0_out, k.logits, (size_t) k.out.rows * 4, cudaMemcpyDeviceToHost, k.s));
        }
    }

    void capture_batch(int c, bool head) {
        Card& k = cards[c];
        CK(cudaSetDevice(c));
        const int E = h.E, HC = h.HC, HD = h.HD, K = h.k;
        const int* nbp = k.b_nb;
        const Step* st = k.b_st;
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(k.s, cudaStreamCaptureModeThreadLocal));
        CK(cudaMemcpyAsync(k.bst, bst_h, 16 + (size_t) MB * sizeof(Step), cudaMemcpyHostToDevice, k.s));
        CK(cudaMemcpyAsync(k.emb_b, emb_b_h, (size_t) MB * E * 4, cudaMemcpyHostToDevice, k.s));
        if (h.ple_layer >= 0) CK(cudaMemcpyAsync(k.ple_emb_b, ple_b_h, (size_t) MB * E * 4, cudaMemcpyHostToDevice, k.s));
        k_embed<<<dim3((HD + 255) / 256, MB), 256, 0, k.s>>>(k.emb_b, k.res_b, E, HC, nbp);
        const int nr = h.n_expert + 1;
        PendB pend;
        auto combb = [&]() { batch_combine(k, pend); };
        auto copyb = [&](const float* a, float* b) { batch_copy(k, a, b); };
        const auto sc = sched(cmode);
        for (size_t si = 0; si < sc.size(); ++si) {
            const int l = sc[si].first, pass = sc[si].second;
            LayerC& L = lc(k, l, pass);
            int* ids = k.ids_b + si * MB * K;
            const PendB inj_f = batch_front(k, l, pass, pend);
            k_route<<<MB, 256, 0, k.s>>>(k.rlog_b, h.n_expert, K, ids, k.wts_b, L.place, c, k.lids_b, k.cpu_need_b, nr, nbp);
            if (cpu_active) {
                k_any<<<1, 256, 0, k.s>>>(k.cpu_need_b, nbp, k.cpu_any);
                if (c == 0) {
                    k_publish_ffn_b<<<56, 256, 0, k.s>>>(k.mixed_b, ids, k.wts_b, K, E, finb, k.cpu_any, nbp);
                    k_publish_ffn_b_go<<<1, 1, 0, k.s>>>(finb, l, k.epoch_b, k.cpu_any, nbp);
                }
            }
            batch_shared(k, L);
            if (L.n_loc > 0) {
                if (L.n_loc > 1024) { std::fprintf(stderr, "layer %d: %d experts on card %d (the batch handles 1024)\n", l, L.n_loc, c); std::exit(1); }
                k_moe_lists<<<1, 256, (size_t) MB * K * 4, k.s>>>(k.lids_b, K, nbp, L.n_loc, k.lcnt, k.loff, k.list);
                gemm(L.eg, k.mixed_b, E, k.gy_b, h.ff, nbp, MB, k.s, nullptr, 0.f, k.list, k.loff, k.lcnt, K, L.n_loc);
                gemm(L.eu, k.mixed_b, E, k.uy_b, h.ff, nbp, MB, k.s, nullptr, 0.f, k.list, k.loff, k.lcnt, K, L.n_loc);
                gemm(L.ed, k.gy_b, h.ff, k.dy_b, E, nbp, MB, k.s, k.uy_b, 0.f, k.list, k.loff, k.lcnt, 1, L.n_loc);
            }
            k_moe_sum<<<dim3((E + 255) / 256, MB), 256, 0, k.s>>>(k.dy_b, k.lids_b, k.wts_b, K, k.ysh_b, k.rlog_b + h.n_expert, E, k.part_b, nr, nbp);
            lora_part(k, l, pass, 1, k.mixed_b, k.part_b, st, nbp, MB, k.ltmp_b);
            arb(k, k.part_b, E, k.blk_b, cpu_active ? k.cpu_any : nullptr);
            pend = PendB{inj_f.inj, inj_f.ld, k.blk_b};
            loop_after(l, pass, k.res_b, k.mpv_b, combb, copyb);
        }
        if (c == 0) CK(cudaMemcpyAsync(ids_b_h, k.ids_b, sc.size() * MB * K * 4, cudaMemcpyDeviceToHost, k.s));
        batch_tail(k, pend, head);
        CK(cudaStreamEndCapture(k.s, &g));
        cudaGraphExec_t& gx = head ? k.gb_full[cmode] : k.gb_nohead[cmode];
        if (gx) CK(cudaGraphExecDestroy(gx));
        CK(cudaGraphInstantiate(&gx, g, 0));
        CK(cudaGraphDestroy(g));
    }

    // ---- the verify step (speculative decoding) ---------------------------------------------------------------------
    // Up to MV tokens at the next positions in one graph a card: the token graph's kernels and orders (multi-token GEMVs
    // that give each token the one-token GEMV's bits, the one-token attention's 32 chunks) over the batch's rows, the
    // head on every row.  Snapshots of the recurrent states and rings let accept() drop the tail.
    void hc_mix_v(Card& k, HcW& w, float* out, float* lo, float* inj, PendB& pend, PendB& made) {
        const int E = h.E, HC = h.HC, HD = h.HD;
        const float inv = 1.f / (float) HC;
        k_combine_rms<<<dim3(HC, VB), 256, 0, k.s>>>(k.res_b, pend.inj, inv, pend.b, w.norm, k.xn_b, E, h.eps, pend.ld, k.b_nb);
        pend = PendB{};
        const int ldl = (int) w.down.rows;
        gemv_mt_l(w.down, k.xn_b, HD, lo, ldl, k.b_nb, VB, k.s);
        if (w.sep) gemv_mt_l(w.inject, k.xn_b, HD, inj, (int) w.inject.rows, k.b_nb, VB, k.s);
        gemv_mt_l(w.up, lo, ldl, k.gate_b, HD, k.b_nb, VB, k.s, nullptr, inv);
        k_hc_mix<<<dim3((E + 255) / 256, VB), 256, 0, k.s>>>(k.xn_b, k.gate_b, E, HC, inv, out, k.b_nb);
        made = w.sep ? PendB{inj, (int) w.inject.rows, nullptr} : PendB{lo + h.LR, ldl, nullptr};
    }

    // the verify graph's exchanges: one kernel each (abv_fused / agv_fused / abv_attn)
    // a side branch of the graph being captured: fork_side, launches on k.s2, join_side
    void fork_side(Card& k) { CK(cudaEventRecord(k.evf, k.s)); CK(cudaStreamWaitEvent(k.s2, k.evf, 0)); }
    void join_side(Card& k) { CK(cudaEventRecord(k.evj, k.s2)); CK(cudaStreamWaitEvent(k.s, k.evj, 0)); }
    void arv(Card& k, const float* in, int width, float* out, const int* extra) {
        const int G = (size_t) VB * width <= 8192 ? 1 : 4;
        abv_fused<<<G, 512, 0, k.s>>>(in, ab, slot_n, k.dev, C, width, k.b_nb, k.epoch_b, out, extra, k.ab_cnt);
    }
    void agv(Card& k, float* buf, int ld, const AgSegs& sg) {
        agv_fused<<<4, 512, 0, k.s>>>(buf, ld, ab, slot_n, k.dev, C, sg, k.b_nb, k.epoch_b, k.ab_cnt);
    }

    void capture_verify(int c) {
        Card& k = cards[c];
        CK(cudaSetDevice(c));
        const int E = h.E, HC = h.HC, HD = h.HD, K = h.k;
        const int* nbp = k.b_nb;
        const Step* st = k.b_st;
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(k.s, cudaStreamCaptureModeThreadLocal));
        CK(cudaMemcpyAsync(k.bst, bst_h, 16 + (size_t) VB * sizeof(Step), cudaMemcpyHostToDevice, k.s));
        CK(cudaMemcpyAsync(k.emb_b, emb_b_h, (size_t) VB * E * 4, cudaMemcpyHostToDevice, k.s));
        if (h.ple_layer >= 0) CK(cudaMemcpyAsync(k.ple_emb_b, ple_b_h, (size_t) VB * E * 4, cudaMemcpyHostToDevice, k.s));
        k_embed<<<dim3((HD + 255) / 256, VB), 256, 0, k.s>>>(k.emb_b, k.res_b, E, HC, nbp);
        const float inv_hc = 1.f / (float) HC;
        const int nr = h.n_expert + 1;
        PendB pend;
        auto combb = [&]() { if (pend.b) k_hc_combine<<<dim3((HD + 255) / 256, VB), 256, 0, k.s>>>(k.res_b, pend.inj, inv_hc, pend.b, E, HC, pend.ld, nbp); pend = PendB{}; };
        auto copyb = [&](const float* a, float* b) { k_copy_rows<<<dim3((HD + 255) / 256, VB), 256, 0, k.s>>>(a, b, HD, nbp); };
        const auto sc = sched(cmode);
        for (size_t si = 0; si < sc.size(); ++si) {
            const int l = sc[si].first, pass = sc[si].second;
            LayerC& L = lc(k, l, pass);
            loop_before(k, l, pass, k.res_b, k.anc_b, k.mpv_b, k.ldn_b, k.ltmp_b, st, nbp, VB, combb, copyb);
            if (l == h.ple_layer) {
                if (pend.b) k_hc_combine<<<dim3((HD + 255) / 256, VB), 256, 0, k.s>>>(k.res_b, pend.inj, inv_hc, pend.b, E, HC, pend.ld, nbp);
                pend = PendB{};
                const int ldp = HD + E;
                gemv_mt_l(L.pk, k.ple_emb_b, E, k.gbuf2_b + L.r0pk, ldp, nbp, VB, k.s);
                gemv_mt_l(L.pv, k.ple_emb_b, E, k.gbuf2_b + HD + L.r0pv, ldp, nbp, VB, k.s);
                agv(k, k.gbuf2_b, ldp, ag_ple);
                k_ple_gate<<<dim3(HC, VB), 256, 0, k.s>>>(k.gbuf2_b, k.gbuf2_b + HD, k.res_b, L.pn_k, L.pn_q, k.ple_gated_b, E, h.eps, ldp, nbp);
                k_ple_conv_b<<<HC, 256, 0, k.s>>>(k.ple_gated_b, L.pn_c, L.pconv, L.pconv_f16, L.pring, (h.ple_k - 1) * h.ngram, k.res_b, E, HC,
                                                  h.ple_k, h.ngram, st, h.eps, nbp, L.pext);
            }
            PendB inj_a;
            hc_mix_v(k, L.hca, k.mixed_b, k.lo_b, k.inj_b, pend, inj_a);
            if (!h.attn[l]) {
                const int lq = (int) L.qkvz.rows, lba = (int) L.ba.rows, lo = L.nv_l * h.sd;
                gemv_mt_l(L.qkvz, k.mixed_b, E, k.loc_b, lq, nbp, VB, k.s);
                gemv_mt_l(L.ba, k.mixed_b, E, k.bab_b, lba, nbp, VB, k.s);
                ul(k, L, LT_QKVZ, k.mixed_b, E, k.loc_b, lq, VB, nbp);
                ul(k, L, LT_BA, k.mixed_b, E, k.bab_b, lba, VB, nbp);
                k_gdn_conv_b<<<(L.ch + 255) / 256, 256, 0, k.s>>>(k.loc_b, lq, L.cw, L.ring, k.convout_b, L.ch, h.conv_k, st, nbp, L.ext);
                k_gdn_prep_b<<<dim3(L.nk_l, VB), 128, 0, k.s>>>(k.convout_b, L.ch, k.bab_b, k.bab_b + L.nv_l, lba, L.dt, L.A, k.qk_b, k.bd_b,
                                                                L.nk_l, L.nv_l, h.eps, nbp);
                k_gdn_rec_b<<<dim3(L.nv_l, 8), 256, 0, k.s>>>(k.qk_b, k.convout_b, L.ch, k.bd_b, L.state, k.os_b, L.nk_l, L.nv_l, st, nbp, L.snap);
                k_gdn_out_b<<<dim3(L.nv_l, VB), 128, 0, k.s>>>(k.os_b, k.loc_b + L.ch, lq, L.ssm_norm, k.gdn_o_b, L.nv_l, h.eps, nbp);
                gemv_mt_l(L.ssm_out, k.gdn_o_b, lo, k.part_b, E, nbp, VB, k.s);
                ul(k, L, LT_SSM_OUT, k.gdn_o_b, lo, k.part_b, E, VB, nbp);
                lora_part(k, l, pass, 0, k.mixed_b, k.part_b, st, nbp, VB, k.ltmp_b);
                arv(k, k.part_b, E, k.blk_b, nullptr);
            } else {
                const int oq = 0, ok = h.n_head * 2 * h.hd, ov = ok + h.n_kv * h.hd, oiq = ov + h.n_kv * h.hd, oik = oiq + h.n_ih * h.idx_dim;
                const int n_g = oik + h.idx_dim, SC = h.top_k + 2 * h.kpool;
                const int nq = h.n_head * h.hd, lpart = kChunks * h.n_head * (ATT_HD + 2), lmine = h.n_head * (ATT_HD + 2);
                gemv_mt_l(L.aq, k.mixed_b, E, k.gbuf2_b + oq + L.r0q, n_g, nbp, VB, k.s);
                gemv_mt_l(L.ak, k.mixed_b, E, k.gbuf2_b + ok + L.r0k, n_g, nbp, VB, k.s);
                gemv_mt_l(L.av, k.mixed_b, E, k.gbuf2_b + ov + L.r0v, n_g, nbp, VB, k.s);
                ul(k, L, LT_Q, k.mixed_b, E, k.gbuf2_b + oq + L.r0q, n_g, VB, nbp);
                ul(k, L, LT_K, k.mixed_b, E, k.gbuf2_b + ok + L.r0k, n_g, VB, nbp);
                ul(k, L, LT_V, k.mixed_b, E, k.gbuf2_b + ov + L.r0v, n_g, VB, nbp);
                gemv_mt_l(L.aiq, k.mixed_b, E, k.gbuf2_b + oiq + L.r0iq, n_g, nbp, VB, k.s);
                gemv_mt_l(L.aik, k.mixed_b, E, k.gbuf2_b + oik + L.r0ik, n_g, nbp, VB, k.s);
                agv(k, k.gbuf2_b, n_g, ag_qkv);
                k_norm_rope<<<dim3(h.n_head, VB), 256, 0, k.s>>>(k.gbuf2_b + oq, 2 * h.hd, k.qn_b, h.hd, L.qn_w, st, 0, h.kpool, h.n_rot, h.theta_scale,
                                                                 h.eps, n_g, nq, nbp);
                k_norm_rope<<<dim3(h.n_kv, VB), 256, 0, k.s>>>(k.gbuf2_b + ok, h.hd, k.kn_b, h.hd, L.kn_w, st, 0, h.kpool, h.n_rot, h.theta_scale,
                                                               h.eps, n_g, h.n_kv * h.hd, nbp);
                k_kv_write<<<dim3(4, VB), 256, 0, k.s>>>(k.kn_b, k.gbuf2_b + ov, L.K, L.V, st, c, C, h.kpool, h.n_kv * h.hd, h.n_kv * h.hd, n_g, nbp);
                k_norm_rope<<<dim3(h.n_ih, VB), 128, 0, k.s>>>(k.gbuf2_b + oiq, h.idx_dim, k.iqn_b, h.idx_dim, L.iqn_w, st, 0, h.kpool, h.n_rot,
                                                               h.theta_scale, h.eps, n_g, h.n_ih * h.idx_dim, nbp);
                k_idx_pool_b<<<1, 128, 0, k.s>>>(k.gbuf2_b + oik, n_g, L.raw, L.pooled, L.ikn_w, st, h.kpool, h.n_rot, h.theta_scale, h.eps, nbp, L.rsnap);
                k_idx_score<<<dim3(56, VB), 256, 0, k.s>>>(k.iqn_b, h.n_ih, L.pooled, st, 1.f / sqrtf((float) h.idx_dim), k.scores_b,
                                                           h.n_ih * h.idx_dim, (size_t) nblk, nbp);
                k_idx_select<<<VB, 1024, 0, k.s>>>(k.scores_b, st, c, C, h.kpool, h.top_k / h.kpool, k.slots_b, k.nslots_b, (size_t) nblk, SC, nbp);
                const int G = h.n_head / h.n_kv;
                const dim3 grid(kChunks, h.n_kv, VB);
                const float scale = 1.f / sqrtf((float) h.hd);
                if (G == 8)
                    attn_qsa_partial<8, 4><<<grid, 256, 0, k.s>>>(L.K, L.V, k.qn_b, st, c, k.slots_b, k.nslots_b, h.n_kv, scale, k.apart_b, nq, SC,
                                                                  (size_t) lpart, nbp);
                else if (G == 12)
                    attn_qsa_partial<12, 6><<<grid, 256, 0, k.s>>>(L.K, L.V, k.qn_b, st, c, k.slots_b, k.nslots_b, h.n_kv, scale, k.apart_b, nq, SC,
                                                                   (size_t) lpart, nbp);
                else { std::fprintf(stderr, "no attention kernel for %d query heads per KV head\n", G); std::exit(1); }
                attn_reduce_partial<<<dim3(h.n_head, VB), 256, 0, k.s>>>(k.apart_b, kChunks, h.n_head, k.mine_b, (size_t) lpart, (size_t) lmine, nbp);
                abv_attn<<<4, 256, 0, k.s>>>(ab, slot_n, C, c, h.n_head, L.h0, L.hn, k.mine_b, nbp, k.epoch_b, k.att_b, k.ab_cnt);
                const int nqo = L.hn * h.hd;
                k_attn_gate<<<dim3((nqo + 255) / 256, VB), 256, 0, k.s>>>(k.att_b, k.gbuf2_b + oq + (size_t) L.h0 * 2 * h.hd, h.hd, k.gated_b, nqo, n_g, nbp);
                gemv_mt_l(L.ao, k.gated_b, nqo, k.part_b, E, nbp, VB, k.s);
                ul(k, L, LT_O, k.gated_b, nqo, k.part_b, E, VB, nbp);
                lora_part(k, l, pass, 0, k.mixed_b, k.part_b, st, nbp, VB, k.ltmp_b);
                arv(k, k.part_b, E, k.blk_b, nullptr);
            }
            pend = PendB{inj_a.inj, inj_a.ld, k.blk_b};
            // the MoE
            PendB inj_f;
            hc_mix_v(k, L.hcf, k.mixed_b, k.lo2_b, k.inj2_b, pend, inj_f);
            int* ids = k.ids_b + si * MB * K;
            gemv_mt_l(L.router, k.mixed_b, E, k.rlog_b, nr, nbp, VB, k.s);
            ul(k, L, LT_ROUTER, k.mixed_b, E, k.rlog_b, nr, VB, nbp);
            k_route<<<VB, 256, 0, k.s>>>(k.rlog_b, h.n_expert, K, ids, k.wts_b, L.place, c, k.lids_b, k.cpu_need_b, nr, nbp);
            const bool side = c == 0 && cpu_active;   // the publish on a side branch, joined before the all-reduce
            if (cpu_active) {
                k_any<<<1, 256, 0, k.s>>>(k.cpu_need_b, nbp, k.cpu_any);
                if (side) {
                    fork_side(k);
                    k_publish_ffn_b<<<8, 256, 0, k.s2>>>(k.mixed_b, ids, k.wts_b, K, E, finb, k.cpu_any, nbp);
                    k_publish_ffn_b_go<<<1, 1, 0, k.s2>>>(finb, l, k.epoch_b, k.cpu_any, nbp);
                }
            }
            const int fn = (int) L.shg.rows;
            gemv_mt_l(L.shg, k.mixed_b, E, k.shg_y_b, fn, nbp, VB, k.s, nullptr, 0.f);
            gemv_mt_l(L.shu, k.mixed_b, E, k.shu_y_b, fn, nbp, VB, k.s, nullptr, 0.f);
            ul(k, L, LT_SHG, k.mixed_b, E, k.shg_y_b, fn, VB, nbp);
            ul(k, L, LT_SHU, k.mixed_b, E, k.shu_y_b, fn, VB, nbp);
            gemv_mt_l(L.shd, k.shg_y_b, fn, k.ysh_b, E, nbp, VB, k.s, k.shu_y_b);
            ul(k, L, LT_SHD, k.shg_y_b, fn, k.ysh_b, E, VB, nbp, k.shu_y_b);
            if (L.n_loc > 0) {
                if (L.n_loc > 1024) { std::fprintf(stderr, "layer %d: %d experts on card %d (the batch handles 1024)\n", l, L.n_loc, c); std::exit(1); }
                if (v_experts_pt) {   // the token path's way: every pick a block row, gate and up in one launch
                    gemv_pt_e(L.eg, &L.eu, k.mixed_b, E, K, nullptr, k.gy_b, k.uy_b, h.ff, k.lids_b, nbp, K, VB * K, k.s);
                    gemv_pt_e(L.ed, nullptr, k.gy_b, h.ff, 1, k.uy_b, k.dy_b, nullptr, E, k.lids_b, nbp, K, VB * K, k.s);
                } else {
                    k_moe_lists_v<<<1, 256, 0, k.s>>>(k.lids_b, K, nbp, L.n_loc, k.lcnt, k.loff, k.list, k.vact, k.vnact);
                    gemv_mt_grouped(L.eg, k.mixed_b, E, nullptr, k.gy_b, h.ff, k.vact, k.vnact, k.list, k.loff, k.lcnt, K, VB * K, VB, k.s);
                    gemv_mt_grouped(L.eu, k.mixed_b, E, nullptr, k.uy_b, h.ff, k.vact, k.vnact, k.list, k.loff, k.lcnt, K, VB * K, VB, k.s);
                    gemv_mt_grouped(L.ed, k.gy_b, h.ff, k.uy_b, k.dy_b, E, k.vact, k.vnact, k.list, k.loff, k.lcnt, 1, VB * K, VB, k.s);
                }
            }
            k_moe_sum<<<dim3((E + 255) / 256, VB), 256, 0, k.s>>>(k.dy_b, k.lids_b, k.wts_b, K, k.ysh_b, k.rlog_b + h.n_expert, E, k.part_b, nr, nbp);
            lora_part(k, l, pass, 1, k.mixed_b, k.part_b, st, nbp, VB, k.ltmp_b);
            if (side) join_side(k);
            arv(k, k.part_b, E, k.blk_b, cpu_active ? k.cpu_any : nullptr);
            pend = PendB{inj_f.inj, inj_f.ld, k.blk_b};
            loop_after(l, pass, k.res_b, k.mpv_b, combb, copyb);
        }
        if (c == 0) CK(cudaMemcpyAsync(ids_b_h, k.ids_b, sc.size() * MB * K * 4, cudaMemcpyDeviceToHost, k.s));
        // the head on every row; res_b then holds each token's final streams (the MTP head's input)
        PendB made;
        hc_mix_v(k, k.hch, k.mixed_b, k.lo_b, k.inj_b, pend, made);
        gemv_mt_l(k.out, k.mixed_b, E, k.logits_v, (int) k.out.rows, nbp, VB, k.s);
        CK(cudaMemcpy2DAsync(logits_v_h + k.r0_out, (size_t) h.vocab * 4, k.logits_v, (size_t) k.out.rows * 4, (size_t) k.out.rows * 4, (size_t) VB,
                             cudaMemcpyDeviceToHost, k.s));
        CK(cudaStreamEndCapture(k.s, &g));
        if (k.gvn[cmode][VB]) CK(cudaGraphExecDestroy(k.gvn[cmode][VB]));
        CK(cudaGraphInstantiate(&k.gvn[cmode][VB], g, 0));
        CK(cudaGraphDestroy(g));
    }

    // the rollback: the keep counts in, then every layer's states and rings put back to each run's token keep - 1
    void capture_roll(int c) {
        Card& k = cards[c];
        CK(cudaSetDevice(c));
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(k.s, cudaStreamCaptureModeThreadLocal));
        CK(cudaMemcpyAsync(k.keep, keep_h, (size_t) MV * 4, cudaMemcpyHostToDevice, k.s));
        each_layer(k, [&](LayerC& L, int l) {
            if (!cmode && &L != &k.L[l]) return;
            if (!h.attn[l]) k_roll_gdn<<<56, 256, 0, k.s>>>(L.state, L.snap, (size_t) L.nv_l * 128 * 128, L.ring, L.ext, L.ch, h.conv_k, k.b_st, k.b_nb, k.keep);
            else k_roll_raw<<<1, 128, 0, k.s>>>(L.raw, L.rsnap, h.kpool, k.b_st, k.b_nb, k.keep);
            if (l == h.ple_layer && &L == &k.L[l]) k_roll_ple<<<32, 256, 0, k.s>>>(L.pring, L.pext, (h.ple_k - 1) * h.ngram, h.HD, k.b_st, k.b_nb, k.keep);
        });
        CK(cudaStreamEndCapture(k.s, &g));
        if (k.groll[cmode]) CK(cudaGraphExecDestroy(k.groll[cmode]));
        CK(cudaGraphInstantiate(&k.groll[cmode], g, 0));
        CK(cudaGraphDestroy(g));
    }

    // One verify batch: for each run tokens toks[0 .. n) at sequence seq's next positions (each sequence in one run at
    // most, all in the same Loop mode); every token's logits to logits_v_h + (r0 + t) * vocab, r0 the run's first row
    // (set here).  The positions do not move until accept().
    struct Run { int seq = 0; const int* toks = nullptr; int n = 0; int r0 = 0; };
    std::vector<Run> v_runs;   // the last verify batch's
    void verify(std::vector<Run>& runs) {
        flush();
        int n = 0;
        for (auto& r : runs) {
            if (r.n < 1) { std::fprintf(stderr, "verify: an empty run\n"); std::exit(1); }
            r.r0 = n;
            n += r.n;
        }
        if (n < 1 || n > MV) { std::fprintf(stderr, "verify: %d tokens (at most %d)\n", n, MV); std::exit(1); }
        for (const auto& r : runs) {   // the KV first: when it grows every sequence's part moves
            select(r.seq);
            if (pos + r.n > ctx_max) { std::fprintf(stderr, "context full (%d)\n", ctx_max); std::exit(1); }
            ensure_kv(pos + r.n);
        }
        *reinterpret_cast<int*>(bst_h) = n;
        Step* sts = reinterpret_cast<Step*>(bst_h + 16);
        for (const auto& r : runs) {
            select(r.seq);
            history.resize(pos);
            for (int t = 0; t < r.n; ++t) {
                const int p = pos + t, q = r.r0 + t;
                history.push_back(r.toks[t]);
                sts[q] = make_step(p);
                sts[q].r0 = r.r0; sts[q].rn = r.n;
                dequant_row(*tok_embd, r.toks[t], emb_b_h + (size_t) q * h.E);
            }
            if (h.ple_layer >= 0) ple_fill(r.toks, pos, r.n, ple_b_h + (size_t) r.r0 * h.E);
        }
        v_mode = lmode;
        const double tv = now_ms();
        for (int c = 0; c < C; ++c) {
            const double t0 = now_ms();
            CK(cudaSetDevice(c));
            CK(cudaGraphLaunch(cards[c].gvn[v_mode][n], cards[c].s));
            t_launch[c] += now_ms() - t0;
        }
        ++n_launch;
        const double t1 = now_ms();
        for (int c = 0; c < C; ++c) { CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(cards[c].s)); }
        t_sync += now_ms() - t1;
        t_verify[n] += now_ms() - tv;
        ++n_verify[n];
        v_runs = runs;
    }
    int v_mode = 0;   // the last verify batch's Loop mode
    // the first n_keep[i] tokens of the last verify batch's run i stay: the sequences' positions move on by them, the
    // states roll back where fewer than all stay (the rollback runs on the cards' streams; the next graph there follows it)
    void accept(const std::vector<int>& n_keep) {
        if (n_keep.size() != v_runs.size()) { std::fprintf(stderr, "accept: %zu runs of %zu\n", n_keep.size(), v_runs.size()); std::exit(1); }
        const auto& S = scs[v_mode];
        bool roll = false;
        for (size_t i = 0; i < v_runs.size(); ++i) {
            const Run& r = v_runs[i];
            const int kp = n_keep[i];
            if (kp < 1 || kp > r.n) { std::fprintf(stderr, "accept: %d of %d\n", kp, r.n); std::exit(1); }
            for (size_t si = 0; si < S.size(); ++si)
                for (int t = r.r0, l = S[si].first; t < r.r0 + kp; ++t)
                    for (int j = 0; j < h.k; ++j) {
                        const int e = ids_b_h[(si * MB + t) * h.k + j];
                        if (e < 0 || e >= h.n_expert) continue;
                        note_pick(l, e, 1);
                        ++picks;
                        cpu_picks += owner[l][e] == 3;
                        ++own_picks[owner[l][e]];
                    }
            keep_h[r.r0] = kp;
            roll |= kp < r.n;
        }
        if (roll) for (int c = 0; c < C; ++c) { CK(cudaSetDevice(c)); CK(cudaGraphLaunch(cards[c].groll[v_mode], cards[c].s)); }
        for (size_t i = 0; i < v_runs.size(); ++i) {
            select(v_runs[i].seq);
            pos += n_keep[i];
            note_tokens(n_keep[i]);
            history.resize(pos);
        }
        v_runs.clear();
    }
    // the same for the current sequence alone
    void verify(const int* toks, int n) {
        std::vector<Run> r(1);
        r[0].seq = cur; r[0].toks = toks; r[0].n = n;
        verify(r);
    }
    void accept(int n_keep) { accept(std::vector<int>(1, n_keep)); }

    // the prompt's tokens from the next position on, a batch of up to MB at a time; logits of the last token to
    // logits_h when want_logits
    std::atomic<int> prefill_done{0};   // the tokens of the call that are through (another thread may look)
    Meter meter;                        // the same for the layer-split prefill, in its steps
    void prefill(const std::vector<int>& toks, bool want_logits) {
        prefill_done.store(0, std::memory_order_relaxed);
        flush();
        if (pos + (int) toks.size() > ctx_max) { std::fprintf(stderr, "context full (%d)\n", ctx_max); std::exit(1); }
        ensure_kv(pos + (int) toks.size());
        const double t_start = now_ms();
        const int p_start = pos;
        size_t i = 0;
        std::unique_ptr<PleAhead> rows;   // the table's rows from the SSD, ahead of the batches
        if (h.ple_layer >= 0 && ple_file) rows = std::make_unique<PleAhead>(*this, toks.data(), pos, (int) toks.size(), MB, 8);
        while (i < toks.size()) {
            const int nb = (int) std::min<size_t>((size_t) MB, toks.size() - i);
            if (pos + nb > ctx_max) { std::fprintf(stderr, "context full (%d)\n", ctx_max); std::exit(1); }
            *reinterpret_cast<int*>(bst_h) = nb;
            Step* sts = reinterpret_cast<Step*>(bst_h + 16);
            for (int t = 0; t < nb; ++t) {
                const int tok = toks[i + t], p = pos + t;
                history.resize(p);
                history.push_back(tok);
                sts[t] = make_step(p);
                sts[t].rn = nb;
                input_row(tok, p, emb_b_h + (size_t) t * h.E);
                if (h.ple_layer >= 0 && !rows) ple_rows(tok, p, ple_b_h + (size_t) t * h.E);
            }
            if (rows) {
                const uint8_t* raw = rows->get((int) (i / MB));
                for (int t = 0; t < nb; ++t) ple_dequant(raw + (size_t) t * ple_token_bytes(), ple_b_h + (size_t) t * h.E);
            }
            const bool last = i + nb == toks.size();
            for (int c = 0; c < C; ++c) {
                CK(cudaSetDevice(c));
                CK(cudaGraphLaunch(last && want_logits ? cards[c].gb_full[lmode] : cards[c].gb_nohead[lmode], cards[c].s));
            }
            for (int c = 0; c < C; ++c) { CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(cards[c].s)); }
            const auto& S = scs[lmode];
            for (size_t si = 0; si < S.size(); ++si)
                for (int t = 0, l = S[si].first; t < nb; ++t)
                    for (int j = 0; j < h.k; ++j) {
                        const int e = ids_b_h[(si * MB + t) * h.k + j];
                        if (e < 0 || e >= h.n_expert) continue;
                        note_pick(l, e, 1);
                        ++picks;
                        cpu_picks += owner[l][e] == 3;
                        ++own_picks[owner[l][e]];
                    }
            pos += nb;
            i += nb;
            prefill_done.store((int) i, std::memory_order_relaxed);
            note_tokens(nb);
            // a line every 16,384 tokens on long prompts
            if (toks.size() >= 32768 && (i / MB) % std::max(1, 16384 / MB) == 0 && i < toks.size())
                std::fprintf(stderr, "prefill: %zu of %zu tokens, %.0f s\n", i, toks.size(), (now_ms() - t_start) / 1000.0);
        }
        h_lo = std::max(p_start, pos - HR);
    }

    // ---- a token -----------------------------------------------------------------------------------------------------
    Step make_step(int p) const {
        Step s{};
        s.pos = p;
        s.n_pool = (p + 1) / h.kpool;
        s.dense = s.n_pool <= h.top_k / h.kpool;
        const int fb = (p + 1) / h.kpool, part = (p + 1) % h.kpool;
        for (int c = 0; c < C; ++c) s.n_local[c] = (fb / C + (c < fb % C ? 1 : 0)) * h.kpool + (part > 0 && fb % C == c ? part : 0);
        rope_pos(p, s.rp);
        rope_pos((p / h.kpool) * h.kpool, s.bp);
        s.closed = closed_at(p);
        s.sq = cur; s.kb = kb; s.pb = pb;
        s.r0 = 0; s.rn = 1;
        return s;
    }
    // the n-gram hash rows of token `tok` at position p: the token and up to ngram-1 before it (from history); an EOS (or
    // the sequence start) cuts the window
    // the table's rows for the token at place p of a text; at(q): the token at place q, asked only for q <= p
    template <class At> void ple_index(At&& at, int p, int64_t* rows) const {
        int64_t cx[16];
        cx[0] = at(p);
        bool cut = false;
        for (int s2 = 1; s2 < h.ngram; ++s2) {
            const int64_t t = cut || p - s2 < 0 ? -1 : at(p - s2);
            cut = cut || t < 0 || t == h.ple_eos;
            cx[s2] = cut ? h.ple_eos : t;
        }
        for (int n = 2; n <= h.ngram; ++n) {
            uint64_t mixed = (uint64_t) cx[0] * h.mult[0];
            for (int j = 1; j < n; ++j) mixed ^= (uint64_t) cx[j] * h.mult[j];
            const int base = (n - 2) * h.per_gram;
            for (int gq = 0; gq < h.per_gram; ++gq) rows[base + gq] = (int64_t) (mixed % h.vsz[base + gq] + h.offs[base + gq]);
        }
    }
    int ple_heads() const { return (h.ngram - 1) * h.per_gram; }
    size_t ple_token_bytes() const { return (size_t) ple_heads() * ple_embd->row_bytes(); }
    void ple_dequant(const uint8_t* raw, float* out) const {
        for (int g = 0; g < ple_heads(); ++g) dequant_bytes(*ple_embd, raw + (size_t) g * ple_embd->row_bytes(), out + (size_t) g * h.ple_dim);
    }
    // rows of the table that stays on the SSD; should the disk not give them, the file's mapping may still
    // the decode's waits for them add up in table_ms (a prompt's rows come from a thread of their own: PleAhead)
    mutable double table_ms = 0;
    void ple_read(const int64_t* rows, size_t n, uint8_t* raw) const {
        if (ple_file->read(rows, n, raw)) return;
        static std::atomic<bool> told{false};
        if (!told.exchange(true)) std::fprintf(stderr, "note: the n-gram table could not be read directly from the disk; trying it through the page cache\n");
        const size_t rb = ple_embd->row_bytes();
        for (size_t i = 0; i < n; ++i) std::memcpy(raw + i * rb, ple_embd->data + (size_t) rows[i] * rb, rb);
    }
    void ple_rows(int tok, int p, float* out) const {
        int64_t r[256];
        ple_index([&](int q) { return q == p ? tok : history[q]; }, p, r);
        if (ple_file) {
            std::vector<uint8_t> raw(ple_token_bytes());
            const double t0 = now_ms();
            ple_read(r, (size_t) ple_heads(), raw.data());
            table_ms += now_ms() - t0;
            ple_dequant(raw.data(), out);
        } else for (int g = 0; g < ple_heads(); ++g) dequant_row(*ple_embd, r[g], out + (size_t) g * h.ple_dim);
    }
    // the same for toks[0..n) at p, p + 1, ..: all their rows at once
    void ple_fill(const int* toks, int p, int n, float* out) const {
        if (!ple_file) { for (int t = 0; t < n; ++t) ple_rows(toks[t], p + t, out + (size_t) t * h.E); return; }
        const int H = ple_heads();
        std::vector<int64_t> r((size_t) n * H);
        for (int t = 0; t < n; ++t) ple_index([&](int q) { return q >= p ? toks[q - p] : history[q]; }, p + t, r.data() + (size_t) t * H);
        std::vector<uint8_t> raw((size_t) n * ple_token_bytes());
        const double t0 = now_ms();
        ple_read(r.data(), r.size(), raw.data());
        table_ms += now_ms() - t0;
        for (int t = 0; t < n; ++t) ple_dequant(raw.data() + (size_t) t * ple_token_bytes(), out + (size_t) t * h.E);
    }
    // the token at place p will be run soon (a draft, or the token just drawn): start reading its rows
    template <class At> void ple_soon(At&& at, int p) const {
        if (!ple_file) return;
        int64_t r[256];
        ple_index(at, p, r);
        ple_file->ahead(r, (size_t) ple_heads());
    }

    // --offload-ngram-table: the table stays on the SSD, read past the page cache
    bool table_ssd = false;
    std::unique_ptr<RowFile> ple_file;
    void open_table() {
        ple_file.reset();
        if (!table_ssd) return;
        if (!ple_embd) { std::fprintf(stderr, "note: --offload-ngram-table: this model has no n-gram table\n"); return; }
        const auto [path, at] = m.place(*ple_embd);
        const char* v = std::getenv("AE_TABLE_CACHE_MIB");
        ple_file = std::make_unique<RowFile>(path, at, ple_embd->row_bytes(), (size_t) (v ? std::max(0, std::atoi(v)) : 256) << 20);
        if (ple_file->ok())
            std::fprintf(stderr, "the n-gram table (%.1f GiB) stays on the SSD: %d rows of %zu bytes a token, read directly; %.0f MiB of RAM for the rows read last\n",
                         gib((double) ple_embd->nbytes), ple_heads(), ple_embd->row_bytes(), ple_file->cache_bytes() / 1048576.0);
        else {
            std::fprintf(stderr, "note: --offload-ngram-table: %s cannot be read past the page cache (%s): the table is read through it\n", path.c_str(), ple_file->why().c_str());
            ple_file.reset();
        }
    }
    // a prompt's rows of the table, read in pieces of `step` tokens by a thread of its own, at most W pieces ahead
    struct PleAhead {
        const Engine& e;
        const int* toks;
        const int p0, n, step, W;
        std::vector<int> before;   // the tokens in front of the prompt that its first rows depend on (history moves on meanwhile)
        std::vector<std::unique_ptr<uint8_t[]>> buf;
        std::mutex mu;
        std::condition_variable cv;
        int made = 0, used = 0;
        bool stop = false;
        std::thread th;
        PleAhead(const Engine& en, const int* t, int p, int cnt, int st, int w) : e(en), toks(t), p0(p), n(cnt), step(st), W(std::min(w, (cnt + st - 1) / st)) {
            for (int q = std::max(0, p - (e.h.ngram - 1)); q < p; ++q) before.push_back(e.history[q]);
            for (int i = 0; i < W; ++i) buf.emplace_back(new uint8_t[(size_t) step * e.ple_token_bytes()]);
            th = std::thread([this]() { work(); });
        }
        ~PleAhead() {
            { std::lock_guard<std::mutex> l(mu); stop = true; }
            cv.notify_all();
            th.join();
        }
        void work() {
            const int H = e.ple_heads(), b0 = p0 - (int) before.size();
            std::vector<int64_t> r((size_t) step * H);
            for (int k = 0; k * step < n; ++k) {
                {
                    std::unique_lock<std::mutex> l(mu);
                    cv.wait(l, [&] { return stop || k < used + W; });
                    if (stop) return;
                }
                const int c0 = k * step, nc = std::min(step, n - c0);
                for (int t = 0; t < nc; ++t)
                    e.ple_index([&](int q) { return q >= p0 ? toks[q - p0] : before[q - b0]; }, p0 + c0 + t, r.data() + (size_t) t * H);
                e.ple_read(r.data(), (size_t) nc * H, buf[k % W].get());
                { std::lock_guard<std::mutex> l(mu); made = k + 1; }
                cv.notify_all();
            }
        }
        // piece k's bytes; the pieces are asked for in order, and the one before k is given back
        const uint8_t* get(int k) {
            std::unique_lock<std::mutex> l(mu);
            used = k;
            cv.notify_all();
            cv.wait(l, [&] { return made > k; });
            return buf[k % W].get();
        }
    };

    void set_inputs(int tok) {
        *step_h = make_step(pos);
        dequant_row(*tok_embd, tok, emb_h);
        if (h.ple_layer >= 0) ple_rows(tok, pos, ple_h);
    }

    // run token `tok` at the next position; logits to logits_h when want_logits
    void step(int tok, bool want_logits) {
        flush();
        if (pos >= ctx_max) { std::fprintf(stderr, "context full (%d)\n", ctx_max); std::exit(1); }
        ensure_kv(pos + 1);
        history.resize(pos);
        history.push_back(tok);
        set_inputs(tok);
        for (int c = 0; c < C; ++c) {
            const double t0 = now_ms();
            CK(cudaSetDevice(c));
            CK(cudaGraphLaunch(want_logits ? cards[c].g_full[lmode] : cards[c].g_nohead[lmode], cards[c].s));
            t_launch[c] += now_ms() - t0;
        }
        ++n_launch;
        const double t1 = now_ms();
        for (int c = 0; c < C; ++c) { CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(cards[c].s)); }
        t_sync += now_ms() - t1;
        const auto& S = scs[lmode];
        for (size_t si = 0; si < S.size(); ++si)
            for (int j = 0, l = S[si].first; j < h.k; ++j) {
                const int e = ids_h[si * h.k + j];
                if (e < 0 || e >= h.n_expert) continue;
                note_pick(l, e, 1);
                ++picks;
                cpu_picks += owner[l][e] == 3;
                    ++own_picks[owner[l][e]];
            }
        ++pos;
        note_tokens(1);
    }

    // the current sequence takes sequence `from`'s first n positions: their KV, the indexer's keys of their blocks, the
    // tokens and pictures.  The recurrent states are not copied: a snapshot of `from` at n goes in after this.
    void copy_prefix(int from, int n) {
        if (from == cur) return;
        flush();
        ensure_kv(n);
        const Seq& q = seqs[from];
        const int nb = (n + h.kpool - 1) / h.kpool;
        const size_t rowB = (size_t) h.n_kv * h.hd;
        for (int c = 0; c < C; ++c) {
            Card& k = cards[c];
            CK(cudaSetDevice(c));
            const size_t cells = nb > c ? (size_t) ((nb - c + C - 1) / C) * h.kpool : 0;
            each_layer(k, [&](LayerC& L, int l) {
                if (!h.attn[l]) return;
                if (cells)
                    for (__half* p : {L.K, L.V})
                        CK(cudaMemcpyAsync(p + (size_t) kb * rowB, p + (size_t) q.kb * rowB, cells * rowB * 2, cudaMemcpyDeviceToDevice, k.s));
                CK(cudaMemcpyAsync(L.pooled + (size_t) pb * h.idx_dim, L.pooled + (size_t) q.pb * h.idx_dim, (size_t) (n / h.kpool) * h.idx_dim * 2,
                                   cudaMemcpyDeviceToDevice, k.s));
            });
        }
        for (int c = 0; c < C; ++c) { CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(cards[c].s)); }
        history.assign(q.history.begin(), q.history.begin() + n);
        spans = q.spans;
        for (auto& sp : spans) sp.emb = nullptr;
        trim_spans(n);
        th_scan = 0; th_pos = INT_MAX;
        pos = n;
        h_lo = n;
        lmode = q.lmode;
    }

    // the current sequence anew: positions from 0, its recurrent states and conv histories cleared (the KV cache is overwritten)
    void reset() {
        flush();
        pos = 0;
        history.clear();
        spans.clear();
        th_scan = 0; th_pos = INT_MAX;
        for (int c = 0; c < C; ++c) {
            CK(cudaSetDevice(c));
            each_layer(cards[c], [&](LayerC& L, int) {
                const LayerC v = view(L);
                if (v.state) CK(cudaMemset(v.state, 0, (size_t) L.nv_l * h.sd * h.sd * 4));
                if (v.ring) CK(cudaMemset(v.ring, 0, (size_t) (h.conv_k - 1) * L.ch * 4));
            });
        }
    }
};

}  // namespace eng
