// autumn-engine: the dense Qwen3.5 models (GGUF architecture qwen35: 0.8B, 2B, 4B ...) on one card.
//
// All weights stay on the card as fp16.  A prompt is read NB tokens at a time, every layer over the whole piece; an
// answer's steps carry a few rows (the last token of every chat that answers, and drafts) through the same kernels.  The
// host fills the next piece's inputs while the card works on the one before.
//
// Several chats live side by side: each has its recurrent states, conv rings and a part of the KV cells of its own.
#pragma once
#include "base.cuh"
#include "dequant.h"
#include "gguf.h"
#include "meter.cuh"
#include "ngram.h"
#include "q35_layer.cuh"
#include "sampler.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <functional>
#include <immintrin.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace q35 {

using ae::Model;
using ae::Tensor;

struct Hp {
    int n_layer = 0, E = 0, F = 0, nh = 0, nkv = 0, nk = 0, nv = 0, pairs = 0, vocab = 0, img_tok = -1;
    float eps = 1e-6f, theta = 1e7f;
    std::vector<char> attn;   // a layer is full attention, not DeltaNet
    int ratio() const { return nh / nkv; }
    int ch() const { return (2 * nk + nv) * 128; }                              // the conv's channels
    int in_rows(int l) const { return attn[l] ? nh * 512 + 2 * nkv * 256 : ch() + nv * 128 + 2 * nv; }
    int out_cols(int l) const { return attn[l] ? nh * 256 : nv * 128; }
};

// what the engine cannot run is said in one line, before anything is loaded
inline Hp read_hp(const Model& m) {
    const std::string a = m.arch + ".";
    const auto need = [](bool ok, const std::string& what) { if (!ok) throw std::runtime_error("this model cannot be run: " + what); };
    Hp h;
    h.n_layer = (int) m.i(a + "block_count") - (int) m.i(a + "nextn_predict_layers", 0);
    h.E = (int) m.i(a + "embedding_length");
    h.F = (int) m.i(a + "feed_forward_length");
    h.nh = (int) m.i(a + "attention.head_count");
    h.nkv = (int) m.i(a + "attention.head_count_kv");
    h.nk = (int) m.i(a + "ssm.group_count", 16);
    h.nv = (int) m.i(a + "ssm.time_step_rank", 16);
    h.pairs = (int) m.i(a + "rope.dimension_count", 64) / 2;
    h.eps = (float) m.f(a + "attention.layer_norm_rms_epsilon", 1e-6);
    h.theta = (float) m.f(a + "rope.freq_base", 1e7);
    need(m.i(a + "expert_count", 0) <= 0, "its layers have experts, and only the dense Qwen3.5 models are built in");
    need(m.i(a + "attention.key_length") == 256 && m.i(a + "attention.value_length") == 256, "its attention heads are not 256 wide");
    need(m.i(a + "ssm.conv_kernel", 4) == 4 && m.i(a + "ssm.state_size", 128) == 128, "its recurrent layers have another shape");
    need(h.nkv > 0 && h.nh % h.nkv == 0 && h.nk > 0 && h.nv % h.nk == 0 && h.E % 256 == 0 && h.F % 256 == 0, "its widths are not built in");
    const auto rec = m.ivec(a + "attention.recurrent_layers");
    const int every = (int) m.i(a + "full_attention_interval", 4);
    for (int l = 0; l < h.n_layer; ++l) h.attn.push_back(rec.size() > (size_t) l ? rec[l] == 0 : (l + 1) % every == 0);
    const Tensor* out = m.find("output.weight");
    h.vocab = (int) (out ? *out : m.get("token_embd.weight")).ne[1];
    return h;
}

template <class T> static T* on_card(size_t n) {
    T* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T));
    if (e == cudaErrorMemoryAllocation) throw std::runtime_error("the card's memory is full (" + std::to_string(n * sizeof(T) >> 20) + " MiB more were needed): a smaller -c, fewer chats (--parallel), or another program that holds it closed");
    CK(e);
    return p;
}
template <class T> static T* on_host(size_t n) {
    T* p = nullptr;
    CK(cudaHostAlloc(&p, std::max<size_t>(n, 1) * sizeof(T), cudaHostAllocPortable));
    return p;
}

struct Layer {
    bool attn = false;
    int in_rows = 0, out_cols = 0;
    float *w1 = nullptr, *w2 = nullptr;                                        // the norms before the mixer and the FFN
    __half *in = nullptr, *out = nullptr, *gu = nullptr, *down = nullptr;       // the mixer's inputs merged, its output; gate and up merged, down
    float *cw = nullptr, *dt = nullptr, *A = nullptr, *norm = nullptr;          // DeltaNet
    float *state = nullptr, *ring = nullptr;                                    // every chat's, one after the other
    float *save = nullptr, *rows = nullptr;                                     // a verify batch's: the states after each row, the rows for the ring
    float *qw = nullptr, *kw = nullptr;                                         // attention
    __half *K = nullptr, *V = nullptr;                                          // [chat][kv head][cell][256]
};

struct Engine {
    const Model& m;
    Hp h;
    int dev = 0, C = 1;
    struct Card { cudaStream_t s = nullptr; };
    std::vector<Card> cards{1};
    int ctx_max = 0, kv_ctx = 0;
    int NB = 1024;              // tokens of a prompt read at once
    static constexpr int MV = eng::ROWS_MAX;
    std::vector<Layer> L;
    __half* head = nullptr;     // the output matrix (the embedding's when the file has none)
    float* w_end = nullptr;
    float* inv = nullptr;
    const Tensor* tok_embd = nullptr;
    size_t bytes_dev = 0;
    double load_s = 0;

    // the work buffers, NB rows
    float *x = nullptr, *y = nullptr, *logits = nullptr, *part = nullptr;
    __half *hb = nullptr, *ob = nullptr, *gb = nullptr, *Qb = nullptr;
    float *gq = nullptr, *gk = nullptr, *gv = nullptr, *go = nullptr, *gg = nullptr, *gbeta = nullptr;
    int* pos_d = nullptr;
    float2* cs = nullptr;
    // the inputs on their way to the card: two pieces' worth
    float* emb_h[2] = {nullptr, nullptr};
    int* pos_h[2] = {nullptr, nullptr};
    cudaEvent_t ev[2];
    float *logits_h = nullptr, *logits_v_h = nullptr;

    // ---- the chats ----
    // pictures in a chat: cells p0 .. p0 + n hold one each (nx x ny tokens, row by row), key identifies it; emb: its
    // tokens' input rows (host, n x E floats) while it is being read, else null
    struct ImgSpan { int p0, n, nx, ny; uint64_t key; const float* emb; };
    struct Seq { std::vector<int> history; std::vector<ImgSpan> spans; int pos = 0; };
    int NS = 1, cur = 0;
    std::vector<Seq> seqs;
    int pos_of(int i) const { return seqs[i].pos; }
    const std::vector<int>& history_of(int i) const { return seqs[i].history; }
    std::vector<ImgSpan>& spans_of(int i) { return seqs[i].spans; }
    int mode_of(int) const { return 0; }
    void select(int i) { cur = i; }
    void trim_spans(int p) { auto& sp = seqs[cur].spans; while (!sp.empty() && sp.back().p0 + sp.back().n > p) sp.pop_back(); }
    void back_to(int p) {
        seqs[cur].pos = p;
        seqs[cur].history.resize(p);
        trim_spans(p);
    }
    // the rope position (t, h, w) of cell p: a picture's tokens sit at (t0, t0 + row, t0 + col) where t0 is the
    // position its first cell would have had; after it, positions go on from t0 + max(nx, ny)
    void rope_pos(const Seq& q, int p, int* r) const {
        int delta = 0;
        for (const auto& sp : q.spans) {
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
    void input_row(const Seq& q, int tok, int p, float* out) const {
        for (const auto& sp : q.spans)
            if (p >= sp.p0 && p < sp.p0 + sp.n && sp.emb) { std::memcpy(out, sp.emb + (size_t) (p - sp.p0) * h.E, (size_t) h.E * 4); return; }
        ae::dequant_row(*tok_embd, tok, out);
    }

    // ---- what the server asks every engine, of what this one has not (experts, a Loop adapter, a KV that grows) ----
    std::atomic<int> prefill_done{0};
    ae::Meter meter;
    void* loop = nullptr;
    int lmode = 0, n_grows = 0;
    double grow_ms = 0, cpu_b_ms = 0, table_ms = 0;
    long long cpu_b_experts = 0, picks = 0, cpu_picks = 0, n_swaps = 0;
    int follow() { return 0; }
    int rebalance_idle(int, double) { return 0; }
    bool moving() const { return false; }
    double t_verify[MV + 1] = {};
    long n_verify[MV + 1] = {};

    Engine(const Model& model, int ctx) : m(model), h(read_hp(model)), ctx_max(ctx), kv_ctx(ctx) {}

    // ---- loading ----
    // rows of one or more matrices as one fp16 matrix on the card
    __half* put(const std::vector<const Tensor*>& ts, int cols, int rows, __half* pin[2], size_t pin_rows_bytes) {
        int64_t have = 0;
        for (auto* t : ts) {
            if (t->ne[0] != cols) throw std::runtime_error(t->name + " has another width than the model's settings say");
            have += t->rows();
        }
        if (have != rows) throw std::runtime_error(ts[0]->name + " has another height than the model's settings say");
        __half* d = on_card<__half>((size_t) rows * cols);
        bytes_dev += (size_t) rows * cols * 2;
        const int64_t step = std::max<int64_t>(1, pin_rows_bytes / ((size_t) cols * 2));
        int k = 0;
        for (int64_t r0 = 0; r0 < rows; r0 += step, k ^= 1) {
            const int64_t n = std::min<int64_t>(step, rows - r0);
            CK(cudaEventSynchronize(ev[k]));
            const int nt = (int) std::min<int64_t>(std::max(1u, std::min(16u, std::thread::hardware_concurrency())), n);
            std::vector<std::thread> th;
            std::atomic<bool> bad{false};
            for (int w = 0; w < nt; ++w)
                th.emplace_back([&, w] {
                    std::vector<float> f((size_t) cols + 8);
                    const __m256 lim = _mm256_set1_ps(65504.f), sign = _mm256_set1_ps(-0.f);
                    int over = 0;
                    for (int64_t r = r0 + n * w / nt; r < r0 + n * (w + 1) / nt; ++r) {
                        int64_t at = r;
                        size_t i = 0;
                        while (at >= ts[i]->rows()) at -= ts[i++]->rows();
                        ae::dequant_row(*ts[i], at, f.data());
                        __half* to = pin[k] + (size_t) (r - r0) * cols;
                        for (int c = 0; c < cols; c += 8) {   // (the widths are multiples of 256)
                            const __m256 v = _mm256_loadu_ps(f.data() + c);
                            over |= _mm256_movemask_ps(_mm256_cmp_ps(_mm256_andnot_ps(sign, v), lim, _CMP_NLE_UQ));
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(to + c), _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
                        }
                    }
                    if (over) bad = true;
                });
            for (auto& t : th) t.join();
            if (bad) throw std::runtime_error(ts[0]->name + " has values that fp16 cannot hold");
            CK(cudaMemcpyAsync(d + (size_t) r0 * cols, pin[k], (size_t) n * cols * 2, cudaMemcpyHostToDevice, cards[0].s));
            CK(cudaEventRecord(ev[k], cards[0].s));
        }
        return d;
    }
    float* vec(const std::string& name, int n) {
        const Tensor& t = m.get(name);
        if (t.ne[0] * t.rows() != n) throw std::runtime_error(name + " has another size than the model's settings say");
        std::vector<float> v(n);
        for (int64_t r = 0; r < t.rows(); ++r) ae::dequant_row(t, r, v.data() + r * t.ne[0]);
        float* d = on_card<float>(n);
        CK(cudaMemcpy(d, v.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
        return d;
    }

    size_t state_n() const { return (size_t) h.nv * 128 * 128; }
    size_t ring_n() const { return (size_t) 3 * h.ch(); }
    size_t kv_n() const { return (size_t) h.nkv * ctx_max * 256; }   // a chat's keys (or values) of a layer

    void load() {
        const double t0 = now_ms();
        CK(cudaSetDevice(dev));
        CK(cudaStreamCreateWithFlags(&cards[0].s, cudaStreamNonBlocking));
        for (auto& e : ev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming | cudaEventBlockingSync));
        seqs.resize(NS);
        tok_embd = &m.get("token_embd.weight");
        if (tok_embd->ne[0] != h.E) throw std::runtime_error("token_embd.weight has another width than the model's settings say");
        constexpr size_t PIN = (size_t) 64 << 20;
        __half* pin[2] = {on_host<__half>(PIN / 2), on_host<__half>(PIN / 2)};
        const int E = h.E, F = h.F;
        L.resize(h.n_layer);
        for (int l = 0; l < h.n_layer; ++l) {
            Layer& k = L[l];
            const std::string p = "blk." + std::to_string(l) + ".";
            const auto T = [&](const char* nm) { return &m.get(p + nm); };
            k.attn = h.attn[l];
            k.in_rows = h.in_rows(l);
            k.out_cols = h.out_cols(l);
            k.w1 = vec(p + "attn_norm.weight", E);
            k.w2 = vec(p + (m.find(p + "post_attention_norm.weight") ? "post_attention_norm.weight" : "ffn_norm.weight"), E);
            if (k.attn) {
                k.in = put({T("attn_q.weight"), T("attn_k.weight"), T("attn_v.weight")}, E, k.in_rows, pin, PIN);
                k.out = put({T("attn_output.weight")}, k.out_cols, E, pin, PIN);
                k.qw = vec(p + "attn_q_norm.weight", 256);
                k.kw = vec(p + "attn_k_norm.weight", 256);
                k.K = on_card<__half>(kv_n() * NS);
                k.V = on_card<__half>(kv_n() * NS);
                bytes_dev += kv_n() * NS * 4;
            } else {
                k.in = put({T("attn_qkv.weight"), T("attn_gate.weight"), T("ssm_beta.weight"), T("ssm_alpha.weight")}, E, k.in_rows, pin, PIN);
                k.out = put({T("ssm_out.weight")}, k.out_cols, E, pin, PIN);
                k.cw = vec(p + "ssm_conv1d.weight", h.ch() * 4);
                k.dt = vec(p + "ssm_dt.bias", h.nv);
                k.A = vec(p + "ssm_a", h.nv);
                k.norm = vec(p + "ssm_norm.weight", 128);
                k.state = on_card<float>(state_n() * NS);
                k.ring = on_card<float>(ring_n() * NS);
                CK(cudaMemset(k.state, 0, state_n() * NS * 4));
                CK(cudaMemset(k.ring, 0, ring_n() * NS * 4));
                k.save = on_card<float>(state_n() * MV);
                k.rows = on_card<float>((size_t) 4 * MV * h.ch());
                bytes_dev += (state_n() * (NS + MV) + ring_n() * NS + (size_t) 4 * MV * h.ch()) * 4;
            }
            k.gu = put({T("ffn_gate.weight"), T("ffn_up.weight")}, E, 2 * F, pin, PIN);
            k.down = put({T("ffn_down.weight")}, F, E, pin, PIN);
        }
        w_end = vec("output_norm.weight", E);
        const Tensor* out = m.find("output.weight");
        head = put({out ? out : tok_embd}, E, h.vocab, pin, PIN);
        CK(cudaStreamSynchronize(cards[0].s));
        for (auto* p : pin) CK(cudaFreeHost(p));

        const size_t N = NB;
        int in_max = 0, out_max = 0;
        for (const auto& k : L) { in_max = std::max(in_max, k.in_rows); out_max = std::max(out_max, k.out_cols); }
        const size_t before = bytes_dev;
        const auto buf = [&](auto*& p, size_t n) { p = on_card<std::remove_reference_t<decltype(*p)>>(n); bytes_dev += n * sizeof(*p); };
        buf(x, N * E); buf(y, N * in_max); buf(hb, N * E); buf(ob, N * out_max); buf(gb, N * 3 * F);
        buf(Qb, N * h.nh * 256);
        buf(gq, N * h.nk * 128); buf(gk, N * h.nk * 128); buf(gv, N * h.nv * 128); buf(go, N * h.nv * 128);
        buf(gg, N * h.nv); buf(gbeta, N * h.nv);
        buf(pos_d, N * 3); buf(cs, N * h.pairs);
        buf(logits, (size_t) MV * h.vocab);
        buf(part, (size_t) SPLIT_ROWS * h.nh * SEGS * 258);
        (void) before;
        std::vector<float> iv(h.pairs);
        for (int i = 0; i < h.pairs; ++i) iv[i] = (float) (1.0 / std::pow((double) h.theta, (double) i / h.pairs));
        inv = on_card<float>(h.pairs);
        CK(cudaMemcpy(inv, iv.data(), iv.size() * 4, cudaMemcpyHostToDevice));
        for (int i = 0; i < 2; ++i) { emb_h[i] = on_host<float>(N * E); pos_h[i] = on_host<int>(N * 3); }
        logits_h = on_host<float>(h.vocab);
        logits_v_h = on_host<float>((size_t) MV * h.vocab);
        CK(cudaFuncSetAttribute(k_att<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, att_shared(8)));
        CK(cudaFuncSetAttribute(k_att<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, att_shared(8)));
        load_s = (now_ms() - t0) / 1000;
    }

    // ---- a piece of the text through the layers ----
    // rows r0 .. r0 + n of the batch: chat seq's tokens from cell p0 on
    struct Part { int seq, p0, n, r0; };
    static constexpr int SEGS = 48, SPLIT_ROWS = 32;   // up to that many tokens the keys are read in up to SEGS pieces side by side

    template <int EPI> void mul(const __half* W, int R, int K, const __half* X, int ldx, void* Y, int ldy, int n) {
        cudaStream_t s = cards[0].s;
        if (n <= 32) {
            const Mul a{W, R, K, X, ldx, Y, ldy, n};
            const int g = (R + 31) / 32;
            if (n <= 8) k_mul_few<1, EPI><<<g, 256, 0, s>>>(a);
            else if (n <= 16) k_mul_few<2, EPI><<<g, 256, 0, s>>>(a);
            else k_mul_few<4, EPI><<<g, 256, 0, s>>>(a);
            return;
        }
        using namespace ae::vis;
        const GemmArgs a{X, ldx, W, K, n, R, K, nullptr, Y, ldy, nullptr, 0, 0, 0};
        k_gemm<EPI, false><<<dim3((R + GBN - 1) / GBN, (n + GBM - 1) / GBM), 256, GST * (GBM + GBN) * 64, s>>>(a);
    }

    // the rows in x (n of them), through every layer
    void layers(const std::vector<Part>& parts, int n, bool verify) {
        cudaStream_t s = cards[0].s;
        const int E = h.E, F = h.F, n8 = (n + 7) / 8;
        (void) n8;
        k_rope_cs<<<(n * h.pairs + 255) / 256, 256, 0, s>>>(pos_d, inv, cs, n, h.pairs);
        for (int l = 0; l < h.n_layer; ++l) {
            Layer& k = L[l];
            k_rms16<<<n, 128, 0, s>>>(x, k.w1, hb, E, h.eps);
            mul<ae::vis::EP_F32>(k.in, k.in_rows, E, hb, E, y, k.in_rows, n);
            for (size_t i = 0; i < parts.size(); ++i) {
                const Part& p = parts[i];
                const size_t r0 = p.r0;
                if (k.attn) {
                    Att a{};
                    a.Y = y + r0 * k.in_rows; a.ldy = k.in_rows; a.n = p.n; a.nh = h.nh; a.nkv = h.nkv; a.ratio = h.ratio(); a.p0 = p.p0;
                    a.qw = k.qw; a.kw = k.kw; a.cs = cs + r0 * h.pairs; a.pairs = h.pairs;
                    a.Q = Qb + r0 * h.nh * 256;
                    a.K = k.K + kv_n() * p.seq; a.V = k.V + kv_n() * p.seq; a.far = (size_t) ctx_max * 256;
                    a.out = ob + r0 * k.out_cols;
                    a.eps = h.eps; a.sl2 = 1.4426950408889634f / 16.f;
                    k_att_in<<<dim3(h.nh + 2 * h.nkv, (p.n + 7) / 8), 128, 0, s>>>(a);
                    const int rows = p.n * a.ratio, keys = p.p0 + p.n;
                    if (p.n <= SPLIT_ROWS && rows <= QT && keys > 2 * KT) {
                        const int tiles = (keys + KT - 1) / KT;
                        a.nseg = std::min(SEGS, tiles);
                        a.seg = (tiles + a.nseg - 1) / a.nseg * KT;
                        a.part = part + r0 * h.nh * SEGS * 258;
                        const int w = (rows + 15) / 16;
                        k_att<true><<<dim3(a.nseg, h.nkv), w * 32, att_shared(w), s>>>(a);
                        k_att_join<<<dim3(rows, h.nkv), 128, 0, s>>>(a);
                    } else {
                        const int w = std::min(8, (rows + 15) / 16);
                        k_att<false><<<dim3((rows + QT - 1) / QT, h.nkv), w * 32, att_shared(w), s>>>(a);
                    }
                } else {
                    Gdn a{};
                    a.Y = y + r0 * k.in_rows; a.ldy = k.in_rows; a.n = p.n; a.nk = h.nk; a.nv = h.nv;
                    a.cw = k.cw; a.dt = k.dt; a.A = k.A; a.norm = k.norm;
                    a.ring = k.ring + ring_n() * p.seq;
                    a.q = gq + r0 * h.nk * 128; a.k = gk + r0 * h.nk * 128; a.v = gv + r0 * h.nv * 128; a.o = go + r0 * h.nv * 128;
                    a.g = gg + r0 * h.nv; a.b = gbeta + r0 * h.nv;
                    a.state = k.state + state_n() * p.seq;
                    const bool keep = verify && p.n > 1;
                    a.save = keep ? k.save + state_n() * r0 : nullptr;
                    a.rows = keep ? k.rows + (r0 + 3 * i) * h.ch() : nullptr;
                    a.out = ob + r0 * k.out_cols;
                    a.eps = h.eps;
                    const dim3 g(std::max(h.nk, h.nv), (p.n + 7) / 8);
                    k_gdn_in<<<g, 128, 0, s>>>(a);
                    k_gdn_run<<<h.nv * GD_PARTS, 256, 0, s>>>(a);
                    k_gdn_out<<<g, 128, 0, s>>>(a);
                }
            }
            mul<ae::vis::EP_RES>(k.out, E, k.out_cols, ob, k.out_cols, x, E, n);
            k_rms16<<<n, 128, 0, s>>>(x, k.w2, hb, E, h.eps);
            mul<ae::vis::EP_F16>(k.gu, 2 * F, E, hb, E, gb, 2 * F, n);
            __half* hh = gb + (size_t) n * 2 * F;
            k_glu<<<dim3((F / 2 + 255) / 256, n), 256, 0, s>>>(gb, hh, F);
            mul<ae::vis::EP_RES>(k.down, E, F, hh, F, x, E, n);
        }
        CK(cudaGetLastError());
    }
    // the logits of rows r0 .. r0 + n to host memory
    void read_out(int r0, int n, float* to) {
        cudaStream_t s = cards[0].s;
        k_rms16<<<n, 128, 0, s>>>(x + (size_t) r0 * h.E, w_end, hb, h.E, h.eps);
        mul<ae::vis::EP_F32>(head, h.vocab, h.E, hb, h.E, logits, h.vocab, n);
        CK(cudaMemcpyAsync(to, logits, (size_t) n * h.vocab * 4, cudaMemcpyDeviceToHost, s));
    }
    // the inputs of piece buffer b, n rows, to the card
    void send(int b, int n) {
        cudaStream_t s = cards[0].s;
        CK(cudaMemcpyAsync(x, emb_h[b], (size_t) n * h.E * 4, cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(pos_d, pos_h[b], (size_t) n * 12, cudaMemcpyHostToDevice, s));
    }

    // the prompt's tokens from the current chat's end on; logits of the last one to logits_h when wanted
    void prefill(const std::vector<int>& toks, bool want) {
        Seq& q = seqs[cur];
        const int T = (int) toks.size();
        prefill_done.store(0, std::memory_order_relaxed);
        if (q.pos + T > ctx_max) { std::fprintf(stderr, "context full (%d)\n", ctx_max); std::exit(1); }
        CK(cudaSetDevice(dev));
        q.history.resize(q.pos);
        int ends[2] = {0, 0}, b = 0;
        for (int at = 0; at < T; b ^= 1) {
            const int n = std::min(NB, T - at);
            CK(cudaEventSynchronize(ev[b]));   // the piece before the last is through
            if (ends[b]) prefill_done.store(ends[b], std::memory_order_relaxed);
            q.history.insert(q.history.end(), toks.begin() + at, toks.begin() + at + n);
            for (int t = 0; t < n; ++t) {
                input_row(q, toks[at + t], q.pos + t, emb_h[b] + (size_t) t * h.E);
                rope_pos(q, q.pos + t, pos_h[b] + 3 * t);
            }
            send(b, n);
            layers({{cur, q.pos, n, 0}}, n, false);
            q.pos += n;
            at += n;
            if (want && at == T) read_out(n - 1, 1, logits_h);
            CK(cudaEventRecord(ev[b], cards[0].s));
            ends[b] = at;
        }
        CK(cudaStreamSynchronize(cards[0].s));
        prefill_done.store(T, std::memory_order_relaxed);
    }

    // one verify batch: for each run tokens toks[0 .. n) at chat seq's next positions (each chat in one run at most);
    // every token's logits to logits_v_h + (r0 + t) * vocab, r0 the run's first row (set here).  The positions do not move
    // until accept()
    struct Run { int seq = 0; const int* toks = nullptr; int n = 0; int r0 = 0; };
    std::vector<Run> v_runs;
    void verify(std::vector<Run>& runs) {
        const double t0 = now_ms();
        CK(cudaSetDevice(dev));
        std::vector<Part> parts;
        int n = 0;
        CK(cudaEventSynchronize(ev[0]));
        for (auto& r : runs) {
            Seq& q = seqs[r.seq];
            r.r0 = n;
            if (r.n < 1 || n + r.n > MV) { std::fprintf(stderr, "verify: a run of %d tokens after %d (at most %d in all)\n", r.n, n, MV); std::exit(1); }
            if (q.pos + r.n > ctx_max) { std::fprintf(stderr, "context full (%d)\n", ctx_max); std::exit(1); }
            q.history.resize(q.pos);
            for (int t = 0; t < r.n; ++t, ++n) {
                q.history.push_back(r.toks[t]);
                ae::dequant_row(*tok_embd, r.toks[t], emb_h[0] + (size_t) n * h.E);
                rope_pos(q, q.pos + t, pos_h[0] + 3 * n);
            }
            parts.push_back({r.seq, q.pos, r.n, r.r0});
        }
        send(0, n);
        layers(parts, n, true);
        read_out(0, n, logits_v_h);
        CK(cudaEventRecord(ev[0], cards[0].s));
        CK(cudaStreamSynchronize(cards[0].s));
        v_runs = runs;
        t_verify[n] += now_ms() - t0;
        ++n_verify[n];
    }
    // the first n_keep[i] tokens of run i stay; where fewer than all do, the states go back to the last that stays
    void accept(const std::vector<int>& n_keep) {
        CK(cudaSetDevice(dev));
        for (size_t i = 0; i < v_runs.size(); ++i) {
            const Run& r = v_runs[i];
            const int kp = n_keep[i];
            if (kp < 1 || kp > r.n) { std::fprintf(stderr, "accept: %d of %d\n", kp, r.n); std::exit(1); }
            if (kp < r.n)
                for (auto& k : L) {
                    if (k.attn) continue;
                    CK(cudaMemcpyAsync(k.state + state_n() * r.seq, k.save + state_n() * (r.r0 + kp - 1), state_n() * 4, cudaMemcpyDeviceToDevice, cards[0].s));
                    CK(cudaMemcpyAsync(k.ring + ring_n() * r.seq, k.rows + (size_t) (r.r0 + 3 * i + kp) * h.ch(), ring_n() * 4, cudaMemcpyDeviceToDevice, cards[0].s));
                }
            seqs[r.seq].pos += kp;
            seqs[r.seq].history.resize(seqs[r.seq].pos);
        }
        v_runs.clear();
    }
    void verify(const int* toks, int n) {
        std::vector<Run> r(1);
        r[0].seq = cur; r[0].toks = toks; r[0].n = n;
        verify(r);
    }
    void accept(int n_keep) { accept(std::vector<int>(1, n_keep)); }

    // the current chat takes chat `from`'s first n positions: their KV, tokens and pictures.  The recurrent states are not
    // copied: a snapshot of `from` at n goes in after this
    void copy_prefix(int from, int n) {
        if (from == cur) return;
        CK(cudaSetDevice(dev));
        for (auto& k : L)
            if (k.attn)
                for (__half* p : {k.K, k.V})
                    for (int v = 0; v < h.nkv; ++v)
                        CK(cudaMemcpyAsync(p + kv_n() * cur + (size_t) v * ctx_max * 256, p + kv_n() * from + (size_t) v * ctx_max * 256, (size_t) n * 512,
                                           cudaMemcpyDeviceToDevice, cards[0].s));
        Seq& q = seqs[cur];
        const Seq& o = seqs[from];
        q.history.assign(o.history.begin(), o.history.begin() + n);
        q.spans = o.spans;
        for (auto& sp : q.spans) sp.emb = nullptr;
        q.pos = n;
        trim_spans(n);
    }
    // the current chat anew
    void reset() {
        CK(cudaSetDevice(dev));
        seqs[cur] = Seq{};
        for (auto& k : L) {
            if (k.attn) continue;
            CK(cudaMemsetAsync(k.state + state_n() * cur, 0, state_n() * 4, cards[0].s));
            CK(cudaMemsetAsync(k.ring + ring_n() * cur, 0, ring_n() * 4, cards[0].s));
        }
    }
};

struct Drafter { double ms_catchup = 0; };   // these models have no block of their own for drafts

// An answer: a token a round, and with the prompt lookup up to `ngram` drafts more (what followed the last three tokens
// where they came before): a tool call spells its names and tags as the calls before it did, and a batch of eight rows
// takes hardly longer than one (the weights are read from the card's memory once either way).
struct Generator {
    Engine& e;
    eng::Sampler& smp;
    int slot = 0;
    int draft = 0, draft_s = 0;          // (the MTP block's, which there is none of)
    float min_p = 0, min_p_s = 0;
    int ngram = Engine::MV - 1, cap = Engine::MV;
    std::function<void(const float*, int)> on_logits;
    eng::GenStats st;
    bool go = false;
    std::vector<float> dr_p;

    Generator(Engine& en, Drafter*, eng::Sampler& s) : e(en), smp(s) {}

    bool begin(int n, std::function<bool(int)> cb) {
        st = eng::GenStats{};
        on_token = std::move(cb);
        n_max = n;
        produced = 0;
        go = false;
        dr.clear();
        dr_p.clear();
        if (n_max <= 0) return false;
        smp.at = 0;
        t = smp(e.logits_h, e.h.vocab);
        smp.note(t);
        go = emit(e.logits_h, t);
        return go;
    }
    void warm() { seq.clear(); ng.clear(); if (go) drafts(); }
    const std::vector<int>& rows() {
        toks.assign(1, t);
        toks.insert(toks.end(), dr.begin(), dr.end());
        return toks;
    }
    void trim(int n) { if ((int) dr.size() > n) { dr.resize(n); dr_p.resize(n); } }
    bool round() {
        if (!go) return false;
        e.select(slot);
        rows();
        e.verify(toks.data(), (int) toks.size());
        e.accept(absorb(0));
        return advance(0);
    }
    // after a batch with this answer's rows() from row r0 on: the kept drafts handed out; how many rows stay
    int absorb(int r0) {
        const int V = e.h.vocab, D = (int) dr.size();
        ++st.by_drafts[D];
        n_acc = 0;
        for (;;) {
            bool ok = false;
            smp.at = produced + n_acc;
            next = smp.spec(e.logits_v_h + (size_t) (r0 + n_acc) * V, V, n_acc < D ? toks[n_acc + 1] : -1, ok);
            if (!ok) break;
            smp.note(toks[n_acc + 1]);
            ++n_acc;
        }
        smp.note(next);
        ++st.rounds;
        st.drafted += D; st.accepted += n_acc;
        if (D) { ++st.ngram_rounds; st.ngram_drafted += D; st.ngram_accepted += n_acc; }
        for (int i = 0; i < D && i <= n_acc; ++i) keep_rate += 0.1f * ((i < n_acc ? 1.f : 0.f) - keep_rate);
        for (int i = 0; i < n_acc; ++i)
            if (!emit(e.logits_v_h + (size_t) (r0 + i) * V, toks[i + 1])) { go = false; return i + 2; }
        return n_acc + 1;
    }
    bool advance(int r0) {
        if (!go) return false;
        go = emit(e.logits_v_h + (size_t) (r0 + n_acc) * e.h.vocab, next);
        if (!go) return false;
        t = next;
        drafts();
        return true;
    }
    void generate(int n, const std::function<bool(int)>& cb) {
        begin(n, cb);
        warm();
        while (go) round();
    }

private:
    std::function<bool(int)> on_token;
    int n_max = 0, produced = 0, t = 0, next = 0, n_acc = 0;
    float keep_rate = 0.7f;
    std::vector<int> dr, toks, seq;   // seq: the chat's tokens and the one not fed yet
    eng::Ngram ng;
    bool emit(const float* row, int tk) {
        if (on_logits) on_logits(row, tk);
        ++produced;
        return on_token(tk) && produced < n_max;
    }
    void drafts() {
        dr.clear();
        dr_p.clear();
        const int most = std::min({ngram, cap, Engine::MV - 1, n_max - produced - 1});
        if (most <= 0) return;
        const std::vector<int>& hi = e.history_of(slot);
        seq.resize(std::min(seq.size(), hi.size()));   // (it only grew: what it holds, the history begins with)
        seq.insert(seq.end(), hi.begin() + seq.size(), hi.end());
        seq.push_back(t);
        ng.sync(seq);
        ng.find(seq, most, 3, dr);
        dr_p.assign(dr.size(), std::min(0.98f, std::max(0.2f, keep_rate)));
    }
};

}  // namespace q35
