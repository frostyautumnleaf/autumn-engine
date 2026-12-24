// autumn-engine: the next-token (MTP) block as the draft model of speculative decoding.
//
// The block (llama.cpp's qwen4exp graph_mtp): h = the trunk's streams after its last layer (before the head's mixer),
// h_norm = rms(h) * hnorm over all HC * E values, e_norm = rms(embedding of the token) * enorm, each stream
// eh_proj [e_norm ; h_norm stream], then a hyper-connected attention + MoE layer, then its own head mixer before the
// trunk's output head.  The MTP row at position q reads (token q, the trunk's h at q - 1); a draft step chains the
// block's own output streams as the next step's h.
//
// Here the block runs on the 3 cards as one more layer: its mixers, K/V and eh_proj on every card, its query heads and
// output projection columns, shared expert rows and routed experts split over the cards (two exchanges a step), its
// head over each card's third of the vocabulary (each card hands the host its best (logit, token)).  Attention is dense
// over a window of the last W positions (a ring of W positions on every card; the trunk's indexer is not used): it
// changes the drafts only, never the output, which the verify step decides.  The routed experts are kept as Q8_0
// (converted at load when the file has them in BF16).
#pragma once
#include "engine.cuh"

namespace eng {

// the h rows of an MTP batch into hin: from (0) the verify batch's rows, (1) the block's own last output, (2) the token
// path's streams (after a prefill's or a step's head), (3) the h ring (the prefill's rows: row t at position p reads
// the streams of position p - 1); (1) and (2) are one row.  hdr[1] = from | the verify batch's first row of these << 8
__global__ void k_mtp_hsel(const int* hdr, const Step* st, const float* res_b, const float* hout, const float* res1, const float* ring, int HR,
                           float* hin, int HD) {
    const int t = blockIdx.y, nb = hdr[0], from = hdr[1] & 255, r0 = hdr[1] >> 8;
    if (t >= nb) return;
    const float* src = from == 0 ? res_b + (size_t) (r0 + t) * HD : from == 1 ? hout : from == 2 ? res1
                     : ring + ((size_t) st[t].sq * HR + (st[t].pos - 1) % HR) * HD;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < HD; i += gridDim.x * blockDim.x) hin[(size_t) t * HD + i] = src[i];
}

// per row: the eh_proj inputs of its HC streams, [rms(emb) * enorm ; (rms(h) * hnorm) of the stream], rows of 2E
__global__ void k_mtp_in(const int* nbp, const float* emb, const float* hin, const float* enorm, const float* hnorm, float* ehin, int E, int HC,
                         float eps) {
    const int t = blockIdx.x;
    if (t >= *nbp) return;
    const float* e = emb + (size_t) t * E;
    const float* hh = hin + (size_t) t * E * HC;
    float se = 0.f, sh = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) se += e[i] * e[i];
    for (int i = threadIdx.x; i < E * HC; i += blockDim.x) sh += hh[i] * hh[i];
    se = block_sum(se);
    sh = block_sum(sh);
    const float re = 1.f / sqrtf(se / (float) E + eps), rh = 1.f / sqrtf(sh / (float) (E * HC) + eps);
    float* o = ehin + (size_t) t * HC * 2 * E;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float ev = (e[i] * re) * enorm[i];
        for (int s = 0; s < HC; ++s) {
            o[(size_t) s * 2 * E + i] = ev;
            o[(size_t) s * 2 * E + E + i] = (hh[(size_t) s * E + i] * rh) * hnorm[(size_t) s * E + i];
        }
    }
}

// each row's K (normed, roped) and V into its sequence's ring at slot pos % W (rows of n = n_kv * hd)
__global__ void k_mtp_kv(const int* nbp, const Step* st, const float* kn, const float* v, __half* K, __half* V, int W, int n) {
    const int t = blockIdx.x;
    if (t >= *nbp) return;
    const size_t slot = (size_t) st[t].sq * W + st[t].pos % W;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        K[slot * n + i] = __float2half(kn[(size_t) t * n + i]);
        V[slot * n + i] = __float2half(v[(size_t) t * n + i]);
    }
}

// dense attention over the window: block (j, t) is this card's query head h0 + j of row t, over positions
// max(0, p - span + 1) .. p; 8 warps take every 8th position (online softmax each), then merge.  hd = 256: a lane holds 8.
__global__ void __launch_bounds__(256) k_mtp_attn(const int* nbp, const Step* st, const float* qn, const __half* K, const __half* V, int W,
                                                  int span, int hn, int h0, int G, int n_kv, float scale, float* att) {
    constexpr int HDIM = 256, NW = 8;
    __shared__ float sm_m[NW], sm_l[NW], sm_acc[NW][HDIM];
    const int j = blockIdx.x, t = blockIdx.y;
    if (t >= *nbp) return;
    const int p = st[t].pos, kvh = (h0 + j) / G;
    K += (size_t) st[t].sq * W * n_kv * HDIM;
    V += (size_t) st[t].sq * W * n_kv * HDIM;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float* q = qn + ((size_t) t * hn + j) * HDIM + lane * 8;
    float qv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = q[i] * scale;
    float m = -1e30f, l = 0.f, acc[8] = {};
    // span = W - NB: the ring's oldest slots may hold rejected drafts' rows; nbp[3]: the first position this sequence wrote
    const int q0 = max(nbp[3], p - span + 1);
    for (int pos = q0 + warp; pos <= p; pos += NW) {
        const size_t off = ((size_t) (pos % W) * n_kv + kvh) * HDIM + lane * 8;
        const uint4 kw = *reinterpret_cast<const uint4*>(K + off);
        const __half2* k2 = reinterpret_cast<const __half2*>(&kw);
        float d = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) { const float2 f = __half22float2(k2[i]); d += qv[2 * i] * f.x + qv[2 * i + 1] * f.y; }
        d = warp_sum(d);
        const float mn = fmaxf(m, d), c = __expf(m - mn), e = __expf(d - mn);
        l = l * c + e;
        const uint4 vw = *reinterpret_cast<const uint4*>(V + off);
        const __half2* v2 = reinterpret_cast<const __half2*>(&vw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(v2[i]);
            acc[2 * i] = acc[2 * i] * c + e * f.x;
            acc[2 * i + 1] = acc[2 * i + 1] * c + e * f.y;
        }
        m = mn;
    }
    if (lane == 0) { sm_m[warp] = m; sm_l[warp] = l; }
#pragma unroll
    for (int i = 0; i < 8; ++i) sm_acc[warp][lane * 8 + i] = acc[i];
    __syncthreads();
    float M = -1e30f;
    for (int w = 0; w < NW; ++w) M = fmaxf(M, sm_m[w]);
    float L = 0.f;
    for (int w = 0; w < NW; ++w) L += sm_l[w] * __expf(sm_m[w] - M);
    for (int i = threadIdx.x; i < HDIM; i += blockDim.x) {
        float s = 0.f;
        for (int w = 0; w < NW; ++w) s += sm_acc[w][i] * __expf(sm_m[w] - M);
        att[((size_t) t * hn + j) * HDIM + i] = s / L;
    }
}

// row nb - 1 of src (rows of n) to dst
__global__ void k_last_row(const int* nbp, const float* src, int n, float* dst) {
    const float* s = src + (size_t) (*nbp - 1) * n;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = s[i];
}

// the best logit of this card's rows (one block of 1024): (value, global token id, sum of exp(logit - value)), ties to
// the lower id
__global__ void k_argmax_part(const float* logits, int n, int r0, float* best) {
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ float smax;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x) if (logits[i] > bv) { bv = logits[i]; bi = i; }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { sv[w] = bv; si[w] = bi; }
    __syncthreads();
    if (w == 0) {
        bv = lane < (int) (blockDim.x >> 5) ? sv[lane] : -INFINITY;
        bi = lane < (int) (blockDim.x >> 5) ? si[lane] : 0x7fffffff;
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { best[0] = bv; reinterpret_cast<int*>(best)[1] = bi + r0; smax = bv; }
    }
    __syncthreads();
    float se = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) se += __expf(logits[i] - smax);
    se = block_sum(se);
    if (threadIdx.x == 0) best[2] = se;
}

// the K largest logits of this card's rows (one block of 1024; K read on the card, 0: nothing), most likely first,
// ties to the lower id: (value, global token id) pairs, id -1 past the rows. Round j takes the largest after round
// j - 1's pick in the order (value down, id up), so nothing is marked. NPT > 0: the rows held in registers (n at most
// NPT * 1024)
template <int NPT>
__global__ void __launch_bounds__(1024) k_topk_part(const float* logits, int n, int r0, const int* kp, float* out) {
    const int K = *kp;
    if (K <= 0) return;
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ float pv;
    __shared__ int pi;
    float v[NPT > 0 ? NPT : 1];
    if (NPT > 0) {
#pragma unroll
        for (int q = 0; q < NPT; ++q) {
            const int i = threadIdx.x + q * 1024;
            v[q] = i < n ? logits[i] : -INFINITY;
        }
    }
    float lv = INFINITY;
    int li = -1;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int j = 0; j < K; ++j) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        auto take = [&](float x, int i) {
            if ((x < lv || (x == lv && i > li)) && (x > bv || (x == bv && i < bi))) { bv = x; bi = i; }
        };
        if (NPT > 0) {
#pragma unroll
            for (int q = 0; q < NPT; ++q) { const int i = threadIdx.x + q * 1024; if (i < n) take(v[q], i); }
        } else {
            for (int i = threadIdx.x; i < n; i += 1024) take(logits[i], i);
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[w] = bv; si[w] = bi; }
        __syncthreads();
        if (w == 0) {
            bv = sv[lane];
            bi = si[lane];
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                pv = bv;
                pi = bi;
                out[2 * j] = bv;
                reinterpret_cast<int*>(out)[2 * j + 1] = bi < n ? bi + r0 : -1;
            }
        }
        __syncthreads();
        lv = pv;
        li = pi;
    }
}

// rows of a tensor as GGUF Q8_0 blocks (the tensor's own bytes when it is Q8_0, else dequantized and quantized)
static void q8_rows(const Tensor& t, int64_t r0, int64_t n, uint8_t* out) {
    const int64_t cols = t.ne[0];
    const size_t rb = (size_t) (cols / 32) * 34;
    if (t.type == T_Q8_0) { std::memcpy(out, t.data + (size_t) r0 * rb, (size_t) n * rb); return; }
    std::vector<float> row(cols);
    for (int64_t r = 0; r < n; ++r) {
        dequant_row(t, r0 + r, row.data());
        uint8_t* o = out + (size_t) r * rb;
        for (int64_t b = 0; b < cols / 32; ++b) {
            float amax = 0.f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(row[b * 32 + i]));
            const float d = amax / 127.f, id = d > 0.f ? 1.f / d : 0.f;
            const __half dh = __float2half(d);
            std::memcpy(o + b * 34, &dh, 2);
            for (int i = 0; i < 32; ++i) reinterpret_cast<int8_t*>(o + b * 34 + 2)[i] = (int8_t) std::lround(row[b * 32 + i] * id);
        }
    }
}

struct MtpC {
    HcW hca, hcf, hch;
    DevMat eh, aq, ak, av, ao, router, shg, shu, shd, eg, eu, ed, dh;   // dh: this card's rows of the draft head
    int dh0 = 0;                                                       // the first token id of dh
    float *enorm = nullptr, *hnorm = nullptr, *qn_w = nullptr, *kn_w = nullptr;
    int h0 = 0, hn = 0, n_loc = 0;
    int* place = nullptr;
    __half *K = nullptr, *V = nullptr;
    // rows of up to NB
    int* hdr = nullptr;      // [rows | h source | rows * HC | the first MTP position of the sequence] then NB Steps
    Step* st = nullptr;
    float *emb, *hin, *ehin, *res, *xn, *gate, *lo, *inj, *lo2, *inj2, *mixed, *qg, *qn, *kraw, *kn, *vraw, *att, *gated, *part, *blk;
    float *rlog, *wts, *gy, *uy, *dy, *shg_y, *shu_y, *ysh, *hout, *mlast, *logits, *best;
    float* top = nullptr;    // the card's top candidates (k_topk_part)
    int* topk_d = nullptr;   // how many (from the host's topk_h at each launch)
    int *ids, *lids, *cpu_need;
    cudaGraphExec_t g[MT_MAX + 1] = {};   // g[n]: the graph of n rows
};

struct Mtp {
    Engine& e;
    const Model& src;   // the file the block is read from (the model itself, or an MTP file)
    int il = 0;         // its block index in that file
    int NB = MT_MAX;    // rows a launch, at most
    int RB = 0;         // the rows of the graph being captured
    int W = 2048;       // the attention window
    int VS = 0;         // the draft head's vocabulary: the first VS token ids (0: all)
    int catchup = 256;  // prompt positions the block runs over after a prefill (the ring's size)
    std::vector<MtpC> mc;
    int* hdr_h = nullptr;   // pinned: the header and the Steps
    float* emb_h = nullptr;
    float* best_h = nullptr;   // per card: (value, token)
    // a sampled draft's distribution: each run also returns the head's `topk` most likely tokens (at most TOPK; 0:
    // none, the greedy drafts' case), merged over the cards into `top` (logit, token), most likely first
    static constexpr int TOPK = 32;
    int topk = 0;
    int* topk_h = nullptr;
    float* top_h = nullptr;
    std::vector<std::pair<float, int>> top;
    double ms_run = 0;
    long long runs = 0, rows_run = 0;

    Mtp(Engine& eng_, const Model& s) : e(eng_), src(s) {
        const std::string a = src.arch + ".";
        il = (int) src.i(a + "block_count") - (int) src.i(a + "nextn_predict_layers", 0);
        if (src.i(a + "nextn_predict_layers", 0) < 1 || !src.find(bn("nextn.eh_proj.weight"))) {
            std::fprintf(stderr, "%s: no next-token (MTP) block\n", src.paths[0].c_str());
            std::exit(1);
        }
        if (il != e.h.n_layer || (int) src.i(a + "embedding_length") != e.h.E || (int) src.i(a + "hyper_connection.count") != e.h.HC ||
            (int) src.i(a + "attention.head_count") != e.h.n_head || (int) src.i(a + "expert_count") != e.h.n_expert) {
            std::fprintf(stderr, "%s: the MTP block does not fit this model\n", src.paths[0].c_str());
            std::exit(1);
        }
        if (const char* w = std::getenv("AE_MTP_WINDOW")) W = std::max(16, std::atoi(w));
        if (const char* v = std::getenv("AE_MTP_CATCHUP")) catchup = std::max(0, std::atoi(v));
        catchup = std::min(catchup, W - MT_MAX);
        e.HR = std::max(catchup, MT_MAX);
        VS = 65536;
        if (const char* v = std::getenv("AE_MTP_VOCAB")) VS = std::max(0, std::atoi(v));
        if (VS <= 0 || VS >= e.h.vocab) VS = 0;
        if (e.h.hd != 256) { std::fprintf(stderr, "the MTP attention is written for 256-wide heads\n"); std::exit(1); }
        if (const Tensor* o = src.find("output.weight"); o && &src != &e.m) {
            const Tensor& mo = e.m.get("output.weight");
            if (o->type != mo.type || o->ne != mo.ne || std::memcmp(o->data, mo.data, 1 << 16) != 0 ||
                std::memcmp(o->data + o->nbytes - (1 << 16), mo.data + mo.nbytes - (1 << 16), 1 << 16) != 0)
                std::fprintf(stderr, "note: the MTP file's output head differs from the model's; the model's is used\n");
        }
    }
    std::string bn(const char* s) const { return "blk." + std::to_string(il) + "." + s; }
    const Tensor& T(const char* s) const { return src.get(bn(s)); }
    const Tensor* Tf(const char* s) const { return src.find(bn(s)); }

    void load_hc(HcW& w, const char* norm, const char* down, const char* up, const char* inject, const char* merged, int dev) {
        w.norm = dvec(T(norm));
        const Tensor* mt = merged ? Tf(merged) : nullptr;
        if (mt) w.down = upload_rows({{mt, 0, mt->ne[1]}}, dev, mt->name);
        else {
            const Tensor& dt = T(down);
            w.down = upload_rows({{&dt, 0, dt.ne[1]}}, dev, dt.name);
            if (inject) { const Tensor& it = T(inject); w.inject = upload_rows({{&it, 0, it.ne[1]}}, dev, it.name); w.sep = true; }
        }
        const Tensor& ut = T(up);
        w.up = upload_rows({{&ut, 0, ut.ne[1]}}, dev, ut.name);
    }

    // a stack of experts' rows as one Q8_0 upload
    DevMat upload_experts(const Tensor& t, const std::vector<int>& ids, int64_t rows, int dev) {
        const size_t rb = (size_t) (t.ne[0] / 32) * 34;
        std::vector<uint8_t> buf((size_t) ids.size() * rows * rb);
        for (size_t i = 0; i < ids.size(); ++i) q8_rows(t, (int64_t) ids[i] * rows, rows, buf.data() + i * rows * rb);
        Tensor tmp;
        tmp.name = t.name; tmp.type = T_Q8_0; tmp.data = buf.data(); tmp.nbytes = buf.size();
        tmp.ne = {t.ne[0], rows, (int64_t) ids.size()};
        DevMat dm = upload(tmp, dev, 0, (int64_t) ids.size(), 0, rows);
        dm.name = t.name;
        return dm;
    }

    // every card's part of the block (before the trunk's experts take what is left of the memory)
    void load() {
        const double t0 = now_ms();
        NB = MT_MAX;   // the catch-up's runs; the verify rows (at most MV) fit
        const auto& h = e.h;
        mc.resize(e.C);
        std::vector<int> owner(h.n_expert);
        for (int x = 0; x < h.n_expert; ++x) owner[x] = x % e.C;
        std::vector<std::thread> th;
        for (int c = 0; c < e.C; ++c)
            th.emplace_back([this, c, &owner]() {
                const auto& h = e.h;
                MtpC& m = mc[c];
                CK(cudaSetDevice(c));
                load_hc(m.hca, "hc_attn_norm.weight", "hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight", "hc_attn_down_inject.weight", c);
                load_hc(m.hcf, "hc_ffn_norm.weight", "hc_ffn_down.weight", "hc_ffn_up.weight", "hc_ffn_inject.weight", "hc_ffn_down_inject.weight", c);
                load_hc(m.hch, "nextn.hc_head_norm.weight", "nextn.hc_head_down.weight", "nextn.hc_head_up.weight", nullptr, nullptr, c);
                const Tensor& eh = T("nextn.eh_proj.weight");
                m.eh = upload_rows({{&eh, 0, eh.ne[1]}}, c, eh.name);
                m.enorm = dvec(T("nextn.enorm.weight"));
                m.hnorm = dvec(T("nextn.hnorm.weight"));
                const Tensor& q = T("attn_q.weight");
                const Tensor& kt = T("attn_k.weight");
                const Tensor& vt = T("attn_v.weight");
                const Tensor& o = T("attn_output.weight");
                auto [h0, hn] = split(h.n_head, c, e.C);
                m.h0 = (int) h0; m.hn = (int) hn;
                m.aq = upload_rows({{&q, h0 * 2 * h.hd, hn * 2 * h.hd}}, c, q.name);
                m.ak = upload_rows({{&kt, 0, kt.ne[1]}}, c, kt.name);
                m.av = upload_rows({{&vt, 0, vt.ne[1]}}, c, vt.name);
                m.ao = upload_cols(o, {{h0 * h.hd, hn * h.hd}}, c, o.name);
                m.qn_w = dvec(T("attn_q_norm.weight"));
                m.kn_w = dvec(T("attn_k_norm.weight"));
                const Tensor& gi = T("ffn_gate_inp.weight");
                const Tensor& gs = T("ffn_gate_inp_shexp.weight");
                m.router = upload_rows({{&gi, 0, gi.ne[1]}, {&gs, 0, 1}}, c, bn("router"));
                const Tensor& sg = T("ffn_gate_shexp.weight");
                const Tensor& su = T("ffn_up_shexp.weight");
                const Tensor& sd = T("ffn_down_shexp.weight");
                auto [f0, fn] = split(h.ff_sh, c, e.C, 32);
                m.shg = upload_rows({{&sg, f0, fn}}, c, sg.name);
                m.shu = upload_rows({{&su, f0, fn}}, c, su.name);
                m.shd = upload_cols(sd, {{f0, fn}}, c, sd.name);
                // the routed experts: every card its share, as Q8_0
                std::vector<int> mine, place(h.n_expert);
                std::vector<int> next(4, 0);
                for (int x = 0; x < h.n_expert; ++x) {
                    place[x] = (owner[x] << 24) | next[owner[x]]++;
                    if (owner[x] == c) mine.push_back(x);
                }
                m.place = dalloc<int>(h.n_expert);
                CK(cudaMemcpy(m.place, place.data(), place.size() * 4, cudaMemcpyHostToDevice));
                m.n_loc = (int) mine.size();
                m.eg = upload_experts(T("ffn_gate_exps.weight"), mine, h.ff, c);
                m.eu = upload_experts(T("ffn_up_exps.weight"), mine, h.ff, c);
                m.ed = upload_experts(T("ffn_down_exps.weight"), mine, h.E, c);
                // the window ring and the rows' buffers
                const size_t kvn = (size_t) e.NS * W * h.n_kv * h.hd;
                m.K = dalloc<__half>(kvn); m.V = dalloc<__half>(kvn);
                const size_t B = (size_t) NB, E = h.E, HD = h.HD;
                m.hdr = dalloc<int>(4 + B * sizeof(Step) / 4);
                m.st = reinterpret_cast<Step*>(m.hdr + 4);
                int ld_lo = (int) std::max(m.hca.down.rows, std::max(m.hcf.down.rows, m.hch.down.rows));
                int ld_inj = (int) std::max<int64_t>(1, std::max(m.hca.inject.rows, m.hcf.inject.rows));
                m.emb = dalloc<float>(B * E); m.hin = dalloc<float>(B * HD); m.ehin = dalloc<float>(B * HD * 2);
                m.res = dalloc<float>(B * HD); m.xn = dalloc<float>(B * HD); m.gate = dalloc<float>(B * HD);
                m.lo = dalloc<float>(B * ld_lo); m.inj = dalloc<float>(B * ld_inj); m.lo2 = dalloc<float>(B * ld_lo); m.inj2 = dalloc<float>(B * ld_inj);
                m.mixed = dalloc<float>(B * E);
                m.qg = dalloc<float>(B * hn * 2 * h.hd); m.qn = dalloc<float>(B * hn * h.hd);
                m.kraw = dalloc<float>(B * h.n_kv * h.hd); m.kn = dalloc<float>(B * h.n_kv * h.hd); m.vraw = dalloc<float>(B * h.n_kv * h.hd);
                m.att = dalloc<float>(B * hn * h.hd); m.gated = dalloc<float>(B * hn * h.hd);
                m.part = dalloc<float>(B * E); m.blk = dalloc<float>(B * E);
                m.rlog = dalloc<float>(B * (h.n_expert + 1)); m.wts = dalloc<float>(B * h.k);
                m.ids = dalloc<int>(B * h.k); m.lids = dalloc<int>(B * h.k); m.cpu_need = dalloc<int>(B);
                m.gy = dalloc<float>(B * h.k * h.ff); m.uy = dalloc<float>(B * h.k * h.ff); m.dy = dalloc<float>(B * h.k * E);
                m.shg_y = dalloc<float>(B * fn); m.shu_y = dalloc<float>(B * fn); m.ysh = dalloc<float>(B * E);
                m.hout = dalloc<float>(HD); m.mlast = dalloc<float>(E);
                if (VS > 0) {   // the draft head: the first VS ids of the model's head, a third on each card
                    const Tensor& ot = e.m.get("output.weight");
                    auto [v0, vn] = split(VS, c, e.C, 32);
                    m.dh = upload_rows({{&ot, v0, vn}}, c, "mtp.draft_head");
                    m.dh0 = (int) v0;
                } else {
                    m.dh = e.cards[c].out;
                    m.dh0 = (int) e.cards[c].r0_out;
                }
                m.logits = dalloc<float>(m.dh.rows); m.best = dalloc<float>(4);
                m.top = dalloc<float>(2 * TOPK); m.topk_d = dalloc<int>(1);
                ensure_mt(c);
            });
        for (auto& t : th) t.join();
        CK(cudaHostAlloc(&hdr_h, 16 + (size_t) NB * sizeof(Step), cudaHostAllocPortable));
        CK(cudaHostAlloc(&emb_h, (size_t) NB * h.E * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc(&best_h, (size_t) e.C * 4 * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc(&topk_h, 4, cudaHostAllocPortable));
        CK(cudaHostAlloc(&top_h, (size_t) e.C * 2 * TOPK * 4, cudaHostAllocPortable));
        *topk_h = 0;
        std::memset(hdr_h, 0, 16 + (size_t) NB * sizeof(Step));
        size_t bytes = 0;
        for (auto& m : mc)
            for (const DevMat* d : {&m.eh, &m.aq, &m.ak, &m.av, &m.ao, &m.router, &m.shg, &m.shu, &m.shd, &m.eg, &m.eu, &m.ed, &m.hca.down, &m.hca.up,
                                    &m.hca.inject, &m.hcf.down, &m.hcf.up, &m.hcf.inject, &m.hch.down, &m.hch.up})
                bytes += d->bytes;
        if (VS > 0) for (auto& m : mc) bytes += m.dh.bytes;
        std::fprintf(stderr, "MTP block (%s, block %d): %.2f GiB on the cards, window %d, draft head over %d ids, loaded in %.1f s\n",
                     &src == &e.m ? "in the model" : src.paths[0].c_str(), il, gib((double) bytes), W, VS > 0 ? VS : e.h.vocab, (now_ms() - t0) / 1000.0);
    }

    void mix(Card& k, MtpC& m, HcW& w, float* lo, float* inj, Engine::PendB& pend, Engine::PendB& made) {
        const auto& h = e.h;
        const int E = h.E, HC = h.HC, HD = h.HD;
        const float inv = 1.f / (float) HC;
        k_combine_rms<<<dim3(HC, RB), 256, 0, k.s>>>(m.res, pend.inj, inv, pend.b, w.norm, m.xn, E, h.eps, pend.ld, m.hdr);
        pend = Engine::PendB{};
        const int ldl = (int) w.down.rows;
        gemv_mt_l(w.down, m.xn, HD, lo, ldl, m.hdr, RB, k.s);
        if (w.sep) gemv_mt_l(w.inject, m.xn, HD, inj, (int) w.inject.rows, m.hdr, RB, k.s);
        gemv_mt_l(w.up, lo, ldl, m.gate, HD, m.hdr, RB, k.s, nullptr, inv);
        k_hc_mix<<<dim3((E + 255) / 256, RB), 256, 0, k.s>>>(m.xn, m.gate, E, HC, inv, m.mixed, m.hdr);
        made = w.sep ? Engine::PendB{inj, (int) w.inject.rows, nullptr} : Engine::PendB{lo + h.LR, ldl, nullptr};
    }
    void exch(Card& k, const float* in, float* out) {
        const int G = (size_t) RB * e.h.E <= 8192 ? 1 : 4;
        abv_fused<<<G, 512, 0, k.s>>>(in, e.ab, e.slot_n, k.dev, e.C, e.h.E, mc[k.dev].hdr, k.epoch_b, out, nullptr, k.ab_cnt);
    }

    void capture(int c) {
        Card& k = e.cards[c];
        MtpC& m = mc[c];
        const auto& h = e.h;
        const int E = h.E, HC = h.HC, HD = h.HD, K = h.k, nr = h.n_expert + 1;
        CK(cudaSetDevice(c));
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(k.s, cudaStreamCaptureModeThreadLocal));
        CK(cudaMemcpyAsync(m.hdr, hdr_h, 16 + (size_t) RB * sizeof(Step), cudaMemcpyHostToDevice, k.s));
        CK(cudaMemcpyAsync(m.topk_d, topk_h, 4, cudaMemcpyHostToDevice, k.s));
        CK(cudaMemcpyAsync(m.emb, emb_h, (size_t) RB * E * 4, cudaMemcpyHostToDevice, k.s));
        k_mtp_hsel<<<dim3(8, RB), 256, 0, k.s>>>(m.hdr, m.st, k.res_b, m.hout, k.res, k.hring, e.HR, m.hin, HD);
        k_mtp_in<<<RB, 512, 0, k.s>>>(m.hdr, m.emb, m.hin, m.enorm, m.hnorm, m.ehin, E, HC, h.eps);
        gemv_pt_l(m.eh, m.ehin, 2 * E, m.res, E, m.hdr + 2, RB * HC, k.s);
        // attention
        Engine::PendB pend, inj_a, inj_f, made;
        mix(k, m, m.hca, m.lo, m.inj, pend, inj_a);
        const int lq = m.hn * 2 * h.hd, lkv = h.n_kv * h.hd;
        gemv_mt_l(m.aq, m.mixed, E, m.qg, lq, m.hdr, RB, k.s);
        gemv_mt_l(m.ak, m.mixed, E, m.kraw, lkv, m.hdr, RB, k.s);
        gemv_mt_l(m.av, m.mixed, E, m.vraw, lkv, m.hdr, RB, k.s);
        k_norm_rope<<<dim3(m.hn, RB), 256, 0, k.s>>>(m.qg, 2 * h.hd, m.qn, h.hd, m.qn_w, m.st, 0, h.kpool, h.n_rot, h.theta_scale, h.eps, lq, m.hn * h.hd, m.hdr);
        k_norm_rope<<<dim3(h.n_kv, RB), 256, 0, k.s>>>(m.kraw, h.hd, m.kn, h.hd, m.kn_w, m.st, 0, h.kpool, h.n_rot, h.theta_scale, h.eps, lkv, lkv, m.hdr);
        k_mtp_kv<<<RB, 256, 0, k.s>>>(m.hdr, m.st, m.kn, m.vraw, m.K, m.V, W, lkv);
        k_mtp_attn<<<dim3(m.hn, RB), 256, 0, k.s>>>(m.hdr, m.st, m.qn, m.K, m.V, W, W - NB, m.hn, m.h0, h.n_head / h.n_kv, h.n_kv, 1.f / sqrtf((float) h.hd), m.att);
        const int nqo = m.hn * h.hd;
        k_attn_gate<<<dim3((nqo + 255) / 256, RB), 256, 0, k.s>>>(m.att, m.qg, h.hd, m.gated, nqo, lq, m.hdr);
        gemv_mt_l(m.ao, m.gated, nqo, m.part, E, m.hdr, RB, k.s);
        exch(k, m.part, m.blk);
        pend = Engine::PendB{inj_a.inj, inj_a.ld, m.blk};
        // the MoE
        mix(k, m, m.hcf, m.lo2, m.inj2, pend, inj_f);
        gemv_mt_l(m.router, m.mixed, E, m.rlog, nr, m.hdr, RB, k.s);
        k_route<<<RB, 256, 0, k.s>>>(m.rlog, h.n_expert, K, m.ids, m.wts, m.place, c, m.lids, m.cpu_need, nr, m.hdr);
        const int fn = (int) m.shg.rows;
        gemv_mt_l(m.shg, m.mixed, E, m.shg_y, fn, m.hdr, RB, k.s);
        gemv_mt_l(m.shu, m.mixed, E, m.shu_y, fn, m.hdr, RB, k.s);
        gemv_mt_l(m.shd, m.shg_y, fn, m.ysh, E, m.hdr, RB, k.s, m.shu_y);
        if (m.n_loc > 0) {
            gemv_pt_e(m.eg, &m.eu, m.mixed, E, K, nullptr, m.gy, m.uy, h.ff, m.lids, m.hdr, K, RB * K, k.s);
            gemv_pt_e(m.ed, nullptr, m.gy, h.ff, 1, m.uy, m.dy, nullptr, E, m.lids, m.hdr, K, RB * K, k.s);
        }
        k_moe_sum<<<dim3((E + 255) / 256, RB), 256, 0, k.s>>>(m.dy, m.lids, m.wts, K, m.ysh, m.rlog + h.n_expert, E, m.part, nr, m.hdr);
        exch(k, m.part, m.blk);
        pend = Engine::PendB{inj_f.inj, inj_f.ld, m.blk};
        // the head: the last row's streams are the next step's h; its mix through this card's rows of the output head
        mix(k, m, m.hch, m.lo, m.inj, pend, made);
        k_last_row<<<8, 256, 0, k.s>>>(m.hdr, m.res, HD, m.hout);
        k_last_row<<<2, 256, 0, k.s>>>(m.hdr, m.mixed, E, m.mlast);
        gemv(m.dh, m.mlast, m.logits, 1, nullptr, 0, 0, k.s);
        k_argmax_part<<<1, 1024, 0, k.s>>>(m.logits, (int) m.dh.rows, m.dh0, m.best);
        CK(cudaMemcpyAsync(best_h + 4 * c, m.best, 12, cudaMemcpyDeviceToHost, k.s));
        if (m.dh.rows <= 24 * 1024) k_topk_part<24><<<1, 1024, 0, k.s>>>(m.logits, (int) m.dh.rows, m.dh0, m.topk_d, m.top);
        else k_topk_part<0><<<1, 1024, 0, k.s>>>(m.logits, (int) m.dh.rows, m.dh0, m.topk_d, m.top);
        CK(cudaMemcpyAsync(top_h + (size_t) 2 * TOPK * c, m.top, (size_t) 2 * TOPK * 4, cudaMemcpyDeviceToHost, k.s));
        CK(cudaStreamEndCapture(k.s, &g));
        CK(cudaGraphInstantiate(&m.g[RB], g, 0));
        CK(cudaGraphDestroy(g));
    }
    void capture_all() {
        for (int c = 0; c < e.C; ++c)
            for (RB = 1; RB <= NB; ++RB) capture(c);
    }

    // n rows: tokens toks at positions pos0 .., their h from `from` (0: the verify batch's rows 0 .. n - 1; 1: the
    // block's last output; 2: the token path's streams; 1 and 2: one row); the draft for the position after the last,
    // and its probability under the draft head (prob, when given).  The rows are the engine's current sequence's; r0: its
    // first row in the verify batch (from 0)
    int run(const int* toks, int n, int pos0, int from, float* prob = nullptr, int r0 = 0) {
        e.flush();
        const double t0 = now_ms();
        if (n < 1 || n > NB) { std::fprintf(stderr, "MTP: %d rows (at most %d)\n", n, NB); std::exit(1); }
        hdr_h[0] = n; hdr_h[1] = from | r0 << 8; hdr_h[2] = n * e.h.HC; hdr_h[3] = e.mtp_lo;
        *topk_h = std::min(std::max(topk, 0), TOPK);
        Step* st = reinterpret_cast<Step*>(hdr_h + 4);
        for (int t = 0; t < n; ++t) {
            st[t] = e.make_step(pos0 + t);
            e.input_row(toks[t], pos0 + t, emb_h + (size_t) t * e.h.E);
        }
        for (int c = 0; c < e.C; ++c) { CK(cudaSetDevice(c)); CK(cudaGraphLaunch(mc[c].g[n], e.cards[c].s)); }
        for (int c = 0; c < e.C; ++c) { CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(e.cards[c].s)); }
        float bv = -INFINITY;
        int bi = 0;
        for (int c = 0; c < e.C; ++c) {
            const float v = best_h[4 * c];
            const int i = reinterpret_cast<const int*>(best_h)[4 * c + 1];
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
        top.clear();
        if (*topk_h > 0) {
            for (int c = 0; c < e.C; ++c)
                for (int j = 0; j < *topk_h; ++j) {
                    const int id = reinterpret_cast<const int*>(top_h)[2 * TOPK * c + 2 * j + 1];
                    if (id >= 0) top.push_back({top_h[2 * TOPK * c + 2 * j], id});
                }
            std::sort(top.begin(), top.end(), [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
            if ((int) top.size() > *topk_h) top.resize(*topk_h);
        }
        if (prob) {
            double se = 0;
            for (int c = 0; c < e.C; ++c) se += (double) best_h[4 * c + 2] * std::exp((double) best_h[4 * c] - bv);
            *prob = (float) (1.0 / se);
        }
        ms_run += now_ms() - t0;
        ++runs;
        rows_run += n;
        return bi;
    }

    // after a prefill (the engine at position P = e.pos, the h ring holding e.h_lo .. P - 1): the block's rows of the
    // prompt's last positions (token q with the trunk's streams of q - 1), so its attention has them; returns the rows run
    int catch_up() {
        const int P = e.pos;
        const int q0 = std::max(e.h_lo + 1, P - catchup);
        e.mtp_lo = std::min(q0, P);
        if (catchup <= 0 || q0 >= P) { e.mtp_lo = P; return 0; }
        const double t0 = now_ms();
        const int tk = topk;   // nothing is drawn from these runs
        topk = 0;
        for (int q = q0; q < P; q += NB) {
            const int n = std::min(NB, P - q);
            run(e.history.data() + q, n, q, 3);
        }
        topk = tk;
        ms_catchup += now_ms() - t0;
        return P - q0;
    }
    double ms_catchup = 0;
};

}  // namespace eng
