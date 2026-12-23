// The layer-split prefill.  A prompt's layers run whole on one card each (the decode splits every layer over the
// three cards and meets in an all-reduce per block, ~2.8 MB of PCIe traffic a token): a card takes a chunk of the
// prompt through its own layers and hands the residual streams to the next card.  The weights a card runs are streamed
// layer by layer from a pinned copy in RAM made at load time (the BF16 matrices as fp16, the Q8_0 ones in the cards'
// layout); the GEMMs run on the tensor cores (tc.cuh).  At the end the cards' decode state is written in the decode's
// layout: each attention layer's KV cache split by blocks of kpool positions (block b on card b % 3), the indexer's
// pooled keys on every card, each DeltaNet layer's state and conv history split by key heads, the PLE history on every
// card.  Included at the end of engine.cuh.
#pragma once

namespace ae {

__device__ int block_sum_i(int v) {
    __shared__ int sh[32];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = (int) (blockDim.x >> 5);
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    int r = 0;
    for (int i = 0; i < nw; ++i) r += sh[i];
    return r;
}

// how many of the n*K picks chose expert blockIdx.x
__global__ void k_lp_count(const int* ids, const int* nbp, int K, int* cnt) {
    const int e = blockIdx.x, n = *nbp * K;
    int c = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) c += ids[i] == e;
    c = block_sum_i(c);
    if (threadIdx.x == 0) cnt[e] = c;
}
// each expert's first item, the grouped GEMM's token tiles (tiles of bn), the routing profile
__global__ void k_lp_offsets(const int* cnt, int G, int bn, int* off, int* tstart, unsigned* prof) {
    if (threadIdx.x != 0) return;
    int a = 0, t = 0;
    for (int e = 0; e < G; ++e) {
        off[e] = a; tstart[e] = t;
        a += cnt[e]; t += (cnt[e] + bn - 1) / bn;
        if (prof) prof[e] += (unsigned) cnt[e];
    }
    tstart[G] = t;
}
// expert blockIdx.x's picks t*K + j, in order
__global__ void k_lp_fill(const int* ids, const int* nbp, int K, const int* off, int* list) {
    const int e = blockIdx.x, n = *nbp * K;
    int base = off[e];
    for (int i0 = 0; i0 < n; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        const int f = i < n && ids[i] == e;
        int tot;
        const int r = block_scan(f, &tot);
        if (f) list[base + r] = i;
        base += tot;
    }
}

// one card's attention partial, finished: out = acc / l of each head
__global__ void k_attn_finish(const float* mine, size_t ld_mine, int n_q, float* out, int ld_out, const int* nbp) {
    const int h = blockIdx.x, t = blockIdx.y;
    if (t >= *nbp) return;
    const float* p = mine + t * ld_mine + (size_t) h * (ATT_HD + 2);
    const float L = p[1];
    for (int i = threadIdx.x; i < ATT_HD; i += blockDim.x) out[(size_t) t * ld_out + (size_t) h * ATT_HD + i] = p[2 + i] / L;
}

// n_cols values of each token's row (the pending inject logits, kept for the next layer)
__global__ void k_lp_keep(const float* src, int ld_src, float* dst, int n_cols, const int* nbp) {
    const int t = blockIdx.x;
    if (t >= *nbp) return;
    if ((int) threadIdx.x < n_cols) dst[(size_t) t * n_cols + threadIdx.x] = src[(size_t) t * ld_src + threadIdx.x];
}

// The PLE conv over a batch, every token at once (k_ple_conv_b walks them): x = rms(gated_s) * w_conv ...
__global__ void k_ple_x(const float* gated, const float* wc, float* xs, int E, float eps, const int* nbp) {
    const int s = blockIdx.x, t = blockIdx.y;
    if (t >= *nbp) return;
    const int HD = E * (int) gridDim.x;
    const float* g = gated + (size_t) t * HD + (size_t) s * E;
    float ss = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) ss += g[i] * g[i];
    ss = block_sum(ss);
    const float r = 1.f / sqrtf(ss / (float) E + eps);
    for (int i = threadIdx.x; i < E; i += blockDim.x) xs[(size_t) t * HD + (size_t) s * E + i] = (g[i] * r) * wc[(size_t) s * E + i];
}
// ... then res += gated + silu(the dilated causal conv over x), positions before the batch from the ring ...
__global__ void k_ple_apply(const float* gated, const float* xs, const void* cw, int cw_f16, const float* ring, int hist, float* res, int HD, int K,
                            int dil, const Step* st, const int* nbp) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= HD || t >= *nbp) return;
    const int p0 = st[0].pos, p = st[t].pos;
    float acc = 0.f;
    for (int k = 0; k < K; ++k) {
        const int back = (K - 1 - k) * dil, q = p - back;
        const float xv = q < 0 ? 0.f : (q >= p0 ? xs[(size_t) (q - p0) * HD + c] : ring[(size_t) (q % hist) * HD + c]);
        const float w = cw_f16 ? __half2float(reinterpret_cast<const __half*>(cw)[(size_t) c * K + k]) : reinterpret_cast<const float*>(cw)[(size_t) c * K + k];
        acc += w * xv;
    }
    res[(size_t) t * HD + c] = res[(size_t) t * HD + c] + (gated[(size_t) t * HD + c] + silu_f(acc));
}
// ... and the ring keeps the batch's last `hist` positions
__global__ void k_ple_ring(const float* xs, float* ring, int hist, int HD, const Step* st, const int* nbp) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= HD) return;
    const int n = *nbp, p0 = st[0].pos;
    for (int q = max(p0, p0 + n - hist); q < p0 + n; ++q) ring[(size_t) (q % hist) * HD + c] = xs[(size_t) (q - p0) * HD + c];
}

// The indexer's pooled keys of the blocks a batch completes, one block of 128 threads each (k_idx_pool_b walks the
// tokens): the raw keys as fp16 (positions before the batch from the open block's slots), their mean RMS-normed and
// roped to the block's first position ...
__global__ void k_idx_pool_lp(const float* ik, int ld_ik, const __half* raw, __half* pooled, const float* w, const Step* st, int kpool, int n_rot,
                              float theta_scale, float eps, const int* nbp) {
    constexpr int D = 128;
    __shared__ float y[D];
    const int n = *nbp, p0 = st[0].pos, t = threadIdx.x;
    const int b = p0 / kpool + (int) blockIdx.x, last = b * kpool + kpool - 1;
    if (last < p0 || last >= p0 + n) return;
    float s = 0.f;
    for (int m = 0; m < kpool; ++m) {
        const int q = b * kpool + m;
        s += q >= p0 ? __half2float(__float2half(ik[(size_t) (q - p0) * ld_ik + t])) : __half2float(raw[(size_t) m * D + t]);
    }
    s *= 1.f / (float) kpool;
    const float ss = block_sum(s * s);
    const float r = 1.f / sqrtf(ss / (float) D + eps);
    y[t] = (s * r) * w[t];
    __syncthreads();
    const int p = b * kpool, half = n_rot / 2;
    float o = y[t];
    if (t < n_rot) {
        const int i = t < half ? t : t - half;
        float theta = (float) p;
        for (int k = 0; k < i; ++k) theta *= theta_scale;
        const float c = cosf(theta), sn = sinf(theta);
        o = t < half ? y[t] * c - y[t + half] * sn : y[t - half] * sn + y[t] * c;
    }
    pooled[(size_t) b * D + t] = __float2half(o);
}
// ... then the open block's raw keys after the batch (one block of 128)
__global__ void k_idx_raw_lp(const float* ik, int ld_ik, __half* raw, const Step* st, int kpool, const int* nbp) {
    const int n = *nbp, p0 = st[0].pos, t = threadIdx.x, end = p0 + n;
    for (int q = max(p0, (end / kpool) * kpool); q < end; ++q) raw[(size_t) (q % kpool) * 128 + t] = __float2half(ik[(size_t) (q - p0) * ld_ik + t]);
}

}  // namespace ae

namespace eng {

static size_t lp_al(size_t x) { return (x + 255) / 256 * 256; }

// rows [r0, r0 + n) of t as fp16 (BF16, F16, F32 sources)
static void lp_put_f16(uint8_t* dst, const Tensor& t, int64_t r0, int64_t n) {
    const int64_t cols = t.ne[0];
    uint16_t* o = reinterpret_cast<uint16_t*>(dst);
    for (int64_t r = 0; r < n; ++r, o += cols) {
        const uint8_t* src = t.data + (size_t) (r0 + r) * t.row_bytes();
        if (t.type == T_F16) { std::memcpy(o, src, (size_t) cols * 2); continue; }
        for (int64_t k = 0; k < cols; k += 8) {
            __m256 v;
            if (t.type == T_BF16) {
                const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 2 * k));
                v = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16));
            } else {
                v = _mm256_loadu_ps(reinterpret_cast<const float*>(src) + k);
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o + k), _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
        }
    }
}
// rows [r0, r0 + n) of a Q8_0 tensor: the quants (q, n x cols) and the block scales (d, n x cols/32), as the cards hold them
static void lp_put_q8(uint8_t* q, uint8_t* d, const Tensor& t, int64_t r0, int64_t n) {
    const int64_t cols = t.ne[0], nb = cols / 32;
    for (int64_t r = 0; r < n; ++r) {
        const uint8_t* p = t.data + (size_t) (r0 + r) * t.row_bytes();
        for (int64_t b = 0; b < nb; ++b) {
            std::memcpy(d + ((size_t) r * nb + b) * 2, p + 34 * b, 2);
            // a block with a zero scale adds nothing; its quants are zeroed (the GEMM carries its sums in units of the
            // block's scale and takes a zero scale as 1); the file does hold such blocks with nonzero quants
            const uint16_t dv = (uint16_t) (p[34 * b] | (p[34 * b + 1] << 8));
            if ((dv & 0x7fff) == 0) std::memset(q + (size_t) r * cols + 32 * b, 0, 32);
            else std::memcpy(q + (size_t) r * cols + 32 * b, p + 34 * b + 2, 32);
        }
    }
}

struct LpMat { size_t off = 0, doff = 0; int type = -1; int64_t rows = 0, cols = 0; };
struct LpPart { const Tensor* t; int64_t r0, n; };

struct LpLayer {
    uint8_t* host = nullptr;      // the pinned copy: the dense matrices, then the experts
    size_t bytes = 0, exp_off = 0, exp_stride = 0;
    size_t eg_q = 0, eg_d = 0, eu_q = 0, eu_d = 0, ed_q = 0, ed_d = 0;
    int exp_type = W_Q8;
    std::vector<std::pair<LpMat*, std::vector<LpPart>>> fill;
    LpMat qkvz, ba, ssm_out, aq, ak, av, aiq, aik, ao, pk, pv, shg, shu, shd, hca_down, hca_inj, hcf_down, hcf_inj, hca_up, hcf_up;
    int card = 0;
    // on its card: the full DeltaNet conv weights, dt bias, A, state and conv history; the attention layer's KV of every
    // position in order; the expert tables (the streamed slot's addresses)
    float *cw = nullptr, *dt = nullptr, *A = nullptr, *state = nullptr, *ring = nullptr;
    int ch = 0;
    __half *K = nullptr, *V = nullptr;
    size_t kv_cap = 0;
    const uint8_t** pw[2][3] = {};   // [slot][gate, up, down]: each expert's quants and scales in that slot
    const __half** pd[2][3] = {};
};

struct LpDev {
    int dev = 0;
    cudaStream_t s = nullptr, cs = nullptr;
    uint8_t* slot[2] = {nullptr, nullptr};
    cudaEvent_t loaded[2] = {}, freed[2] = {};
    std::vector<int> layers;       // every layer this card runs
    std::vector<int> runs;         // this prompt's layer runs in order (over all chunks): the weight stream's order
    int issued = 0, next_run = 0;
    Step* st = nullptr;
    int* cnt = nullptr;
    float *res = nullptr, *pblk = nullptr, *pinj = nullptr, *emb = nullptr, *ple = nullptr;
    float *xn = nullptr, *lo = nullptr, *lo2 = nullptr, *inj = nullptr, *inj2 = nullptr, *gate = nullptr, *mixed = nullptr, *blk = nullptr;
    float *rlog = nullptr, *wts = nullptr, *shg_y = nullptr, *shu_y = nullptr, *ysh = nullptr;
    __half *xh = nullptr, *xh2 = nullptr;
    int *place = nullptr, *ids = nullptr, *lids = nullptr, *cpu_need = nullptr, *ecnt = nullptr, *eoff = nullptr, *etst = nullptr, *list = nullptr;
    uint8_t* region = nullptr;
    size_t region_bytes = 0;
    unsigned* prof = nullptr;
};

struct Lp {
    Engine& e;
    const Hp& h;
    std::vector<LpLayer> L;
    std::vector<LpDev> D;
    std::vector<cudaGraphExec_t> heads;   // per decode card: the output head alone
    // the pipeline: contiguous groups of layers, each run by one card; a chunk of the prompt goes through them in order
    struct Group { int card; std::vector<int> layers; bool ple = false; };
    std::vector<Group> G;
    int R = 2;                             // the inputs ring (chunks prepared ahead)
    std::vector<cudaEvent_t> emb_done, ple_done;
    std::vector<float*> stg;               // per group boundary and chunk parity: a chunk's streams, pending block, inject
    std::vector<cudaEvent_t> sent, consumed;
    int max_chunks = 1;
    int ncards = 1, N = 4096, S = 2048, A = 256;
    size_t slot_bytes = 0, total = 0;
    bool ready = false;
    // host staging
    Step* steps_h = nullptr;
    float *emb_h = nullptr, *ple_h = nullptr, *row_h = nullptr;   // emb_h, ple_h: R chunks each
    int* cnt_h = nullptr;
    uint8_t* stage = nullptr;
    size_t stage_bytes = 0;
    double ms_chunks = 0, ms_handover = 0;
    int dbg_last = -1;   // AE_DBG: the last token's row in the last chunk

    static constexpr int CNT_SUB = 1, CNT_PICK = 64, CNT_MICRO = 128, CNT_N = 128 + 64 * 64;

    explicit Lp(Engine& en) : e(en), h(en.h) {}

    std::string bname(int l, const char* s) const { return "blk." + std::to_string(l) + "." + s; }
    const Tensor* T(int l, const char* s) const { return e.m.find(bname(l, s)); }

    // ---- the RAM copy ---------------------------------------------------------------------------------------------
    bool add(LpLayer& Y, size_t& o, LpMat& M, std::vector<LpPart> parts) {
        const Tensor* t0 = parts.at(0).t;
        int64_t rows = 0;
        for (auto& p : parts) {
            if (!p.t || p.t->type != t0->type || p.t->ne[0] != t0->ne[0]) return false;
            rows += p.n;
        }
        if (t0->type == T_Q8_0) M.type = W_Q8;
        else if (t0->type == T_BF16 || t0->type == T_F16 || t0->type == T_F32) M.type = W_F16;
        else return false;
        M.rows = rows; M.cols = t0->ne[0];
        if (M.cols % 32) return false;
        M.off = o;
        o += lp_al((size_t) rows * M.cols * (M.type == W_Q8 ? 1 : 2));
        if (M.type == W_Q8) { M.doff = o; o += lp_al((size_t) rows * (M.cols / 32) * 2); }
        Y.fill.push_back({&M, std::move(parts)});
        return true;
    }
    static std::vector<LpPart> all(const Tensor* t) { return {LpPart{t, 0, t ? t->rows() : 0}}; }

    bool layout(int l, LpLayer& Y) {
        size_t o = 0;
        bool ok = true;
        if (!h.attn[l]) {
            const Tensor* merged = T(l, "attn_qkv_gate.weight");
            if (merged) ok &= add(Y, o, Y.qkvz, all(merged));
            else ok &= add(Y, o, Y.qkvz, {LpPart{T(l, "attn_qkv.weight"), 0, (int64_t) (2 * h.nk + h.nv) * h.sd}, LpPart{T(l, "attn_gate.weight"), 0, (int64_t) h.nv * h.sd}});
            const Tensor* bam = T(l, "ssm_beta_alpha.weight");
            if (bam) ok &= add(Y, o, Y.ba, all(bam));
            else ok &= add(Y, o, Y.ba, {LpPart{T(l, "ssm_beta.weight"), 0, h.nv}, LpPart{T(l, "ssm_alpha.weight"), 0, h.nv}});
            ok &= add(Y, o, Y.ssm_out, all(T(l, "ssm_out.weight")));
        } else {
            ok &= add(Y, o, Y.aq, all(T(l, "attn_q.weight")));
            ok &= add(Y, o, Y.ak, all(T(l, "attn_k.weight")));
            ok &= add(Y, o, Y.av, all(T(l, "attn_v.weight")));
            ok &= add(Y, o, Y.aiq, all(T(l, "indexer.q_proj.weight")));
            ok &= add(Y, o, Y.aik, all(T(l, "indexer.k_proj.weight")));
            ok &= add(Y, o, Y.ao, all(T(l, "attn_output.weight")));
        }
        if (l == h.ple_layer) {
            ok &= add(Y, o, Y.pk, all(T(l, "ple_key.weight")));
            ok &= add(Y, o, Y.pv, all(T(l, "ple_value.weight")));
        }
        ok &= add(Y, o, Y.shg, all(T(l, "ffn_gate_shexp.weight")));
        ok &= add(Y, o, Y.shu, all(T(l, "ffn_up_shexp.weight")));
        ok &= add(Y, o, Y.shd, all(T(l, "ffn_down_shexp.weight")));
        for (int f = 0; f < 2; ++f) {
            const char* pre = f ? "hc_ffn_" : "hc_attn_";
            LpMat& dn = f ? Y.hcf_down : Y.hca_down;
            LpMat& ij = f ? Y.hcf_inj : Y.hca_inj;
            LpMat& up = f ? Y.hcf_up : Y.hca_up;
            const Tensor* mt = T(l, (std::string(pre) + "down_inject.weight").c_str());
            if (mt) ok &= add(Y, o, dn, all(mt));
            else {
                ok &= add(Y, o, dn, all(T(l, (std::string(pre) + "down.weight").c_str())));
                ok &= add(Y, o, ij, all(T(l, (std::string(pre) + "inject.weight").c_str())));
            }
            ok &= add(Y, o, up, all(T(l, (std::string(pre) + "up.weight").c_str())));
        }
        if (!ok) return false;
        // the experts, one record each: gate | up | down (quants then scales)
        const Tensor* g = T(l, "ffn_gate_exps.weight");
        const Tensor* u = T(l, "ffn_up_exps.weight");
        const Tensor* d = T(l, "ffn_down_exps.weight");
        if (!g || !u || !d || g->type != T_Q8_0 || u->type != T_Q8_0 || d->type != T_Q8_0) return false;
        Y.exp_off = o;
        size_t r = 0;
        Y.eg_q = r; r += lp_al((size_t) h.ff * h.E); Y.eg_d = r; r += lp_al((size_t) h.ff * (h.E / 32) * 2);
        Y.eu_q = r; r += lp_al((size_t) h.ff * h.E); Y.eu_d = r; r += lp_al((size_t) h.ff * (h.E / 32) * 2);
        Y.ed_q = r; r += lp_al((size_t) h.E * h.ff); Y.ed_d = r; r += lp_al((size_t) h.E * (h.ff / 32) * 2);
        Y.exp_stride = r;
        Y.bytes = o + r * h.n_expert;
        return true;
    }

    void fill_layer(int l) {
        LpLayer& Y = L[l];
        for (auto& [M, parts] : Y.fill) {
            size_t ro = 0;
            for (auto& p : parts) {
                if (M->type == W_Q8) lp_put_q8(Y.host + M->off + ro * M->cols, Y.host + M->doff + ro * (M->cols / 32) * 2, *p.t, p.r0, p.n);
                else lp_put_f16(Y.host + M->off + ro * M->cols * 2, *p.t, p.r0, p.n);
                ro += (size_t) p.n;
            }
        }
        const Tensor* g = T(l, "ffn_gate_exps.weight");
        const Tensor* u = T(l, "ffn_up_exps.weight");
        const Tensor* d = T(l, "ffn_down_exps.weight");
        for (int x = 0; x < h.n_expert; ++x) {
            uint8_t* rec = Y.host + Y.exp_off + (size_t) x * Y.exp_stride;
            lp_put_q8(rec + Y.eg_q, rec + Y.eg_d, *g, (int64_t) x * h.ff, h.ff);
            lp_put_q8(rec + Y.eu_q, rec + Y.eu_d, *u, (int64_t) x * h.ff, h.ff);
            lp_put_q8(rec + Y.ed_q, rec + Y.ed_d, *d, (int64_t) x * h.E, h.E);
        }
    }

    // the layout of every layer and which card runs it; false if a tensor has a type the copy does not take
    bool plan(int cards) {
        ncards = cards;
        L.resize(h.n_layer);
        total = 0;
        for (int l = 0; l < h.n_layer; ++l) {
            if (!layout(l, L[l])) { std::fprintf(stderr, "layer-split prefill: layer %d has a tensor it does not take; off\n", l); return false; }
            total += L[l].bytes;
            slot_bytes = std::max(slot_bytes, L[l].bytes);
        }
        // groups of contiguous layers balanced by cost (AE_LP_COST_ATTN: an attention layer against a DeltaNet one), V
        // groups a card (AE_LP_V) taken in turn by the cards; AE_LP_SPLIT=13,27 gives the cuts instead
        const int V = std::max(1, std::getenv("AE_LP_V") ? std::atoi(std::getenv("AE_LP_V")) : 1);
        const double ca = std::getenv("AE_LP_COST_ATTN") ? std::atof(std::getenv("AE_LP_COST_ATTN")) : 2.0;
        std::vector<int> cut;
        if (const char* s = std::getenv("AE_LP_SPLIT")) {
            for (const char* p = s; *p;) { cut.push_back(std::atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; }
        } else {
            const int ng = cards * V;
            double tot = 0;
            for (int l = 0; l < h.n_layer; ++l) tot += h.attn[l] ? ca : 1.0;
            double cum = 0;
            for (int l = 0; l < h.n_layer && (int) cut.size() < ng - 1; ++l) {
                const double c1 = cum + (h.attn[l] ? ca : 1.0), want = tot * (double) (cut.size() + 1) / ng;
                // cut before layer l if that lands nearer the share than after it
                if (c1 >= want) { if (want - cum < c1 - want && l > (cut.empty() ? 0 : cut.back())) cut.push_back(l); else cut.push_back(l + 1); }
                cum = c1;
            }
        }
        G.clear();
        for (int l = 0, gi = 0; l < h.n_layer; ++l) {
            while (gi < (int) cut.size() && l >= cut[gi]) ++gi;
            if ((int) G.size() <= gi) G.resize(gi + 1);
            G[gi].layers.push_back(l);
        }
        G.erase(std::remove_if(G.begin(), G.end(), [](const Group& g) { return g.layers.empty(); }), G.end());
        for (size_t gi = 0; gi < G.size(); ++gi) {
            G[gi].card = (int) (gi % cards);
            for (int l : G[gi].layers) { L[l].card = G[gi].card; if (l == h.ple_layer) G[gi].ple = true; }
        }
        std::string desc;
        for (auto& g : G) desc += " " + std::to_string(g.layers.front()) + "-" + std::to_string(g.layers.back()) + ":card" + std::to_string(g.card);
        std::fprintf(stderr, "layer-split prefill: groups%s\n", desc.c_str());
        return true;
    }

    // the pinned copies, each layer's on the NUMA node of the card that runs it, filled by several threads at once
    void build() {
        const double t0 = now_ms();
        std::atomic<int> next{0};
        std::vector<std::thread> th;
        const int nth = 12;
        for (int i = 0; i < nth; ++i)
            th.emplace_back([&, i]() {
                for (int l; (l = next++) < h.n_layer;) {
                    const int node = L[l].card == 2 ? 1 : 0;
                    pin_core(node ? 20 + (i % 10) : 4 + (i % 10));
                    CK(cudaSetDevice(L[l].card));
                    CK(cudaHostAlloc(&L[l].host, L[l].bytes, cudaHostAllocPortable));
                    fill_layer(l);
                }
            });
        for (auto& t : th) t.join();
        std::fprintf(stderr, "layer-split prefill: %.1f GiB copy in RAM made in %.1f s (%d card%s)\n", gib((double) total), (now_ms() - t0) / 1000.0,
                     ncards, ncards > 1 ? "s" : "");
    }

    // ---- the cards' buffers ----------------------------------------------------------------------------------------
    template <class T> static T* bump(uint8_t*& p, size_t n) { T* r = reinterpret_cast<T*>(p); p += lp_al(n * sizeof(T)); return r; }

    size_t region_need() const {
        const size_t s = (size_t) S, K = (size_t) h.k;
        const size_t lq = (size_t) (2 * h.nk + 2 * h.nv) * h.sd, ch = (size_t) (2 * h.nk + h.nv) * h.sd, nvd = (size_t) h.nv * h.sd;
        const size_t gdn = lp_al(s * lq * 4) + lp_al(s * 2 * h.nv * 4) + lp_al(s * ch * 4) + lp_al(s * 2 * h.nk * 128 * 4) + lp_al(s * 2 * h.nv * 4) +
                           2 * lp_al(s * nvd * 4);
        const size_t n_g = (size_t) h.n_head * 2 * h.hd + 2 * h.n_kv * h.hd + h.n_ih * h.idx_dim + h.idx_dim, nq = (size_t) h.n_head * h.hd;
        const size_t SC = (size_t) h.top_k + 2 * h.kpool, lpart = (size_t) Engine::kChunksB * h.n_head * (ATT_HD + 2);
        const size_t att = lp_al(s * n_g * 4) + lp_al(s * nq * 4) + lp_al(s * h.n_kv * h.hd * 4) + lp_al(s * h.n_ih * h.idx_dim * 4) + 2 * lp_al(s * nq * 4) +
                           lp_al((size_t) A * e.max_blocks * 4) + lp_al((size_t) A * SC * 4) + lp_al((size_t) A * 4) + lp_al((size_t) A * lpart * 4) +
                           lp_al((size_t) A * h.n_head * (ATT_HD + 2) * 4);
        const size_t moe = 2 * lp_al(s * K * h.ff * 4) + lp_al(s * K * h.ff * 2) + lp_al(s * K * h.E * 4);
        const size_t ple = (h.ple_layer >= 0) ? lp_al(s * (h.HD + h.E) * 4) + 2 * lp_al(s * h.HD * 4) : 0;
        return std::max({gdn, att, moe, ple});
    }

    void alloc_dev(LpDev& d) {
        CK(cudaSetDevice(d.dev));
        CK(cudaStreamCreateWithFlags(&d.s, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&d.cs, cudaStreamNonBlocking));
        for (int i = 0; i < 2; ++i) {
            CK(cudaMalloc(&d.slot[i], slot_bytes));
            CK(cudaEventCreateWithFlags(&d.loaded[i], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&d.freed[i], cudaEventDisableTiming));
        }
        const size_t n = (size_t) N, s = (size_t) S, E = h.E, HD = h.HD, K = h.k;
        int ldl = 1, ldi = 1;
        for (auto& Y : L) { ldl = std::max<int>(ldl, (int) std::max(Y.hca_down.rows, Y.hcf_down.rows)); ldi = std::max<int>(ldi, (int) std::max(Y.hca_inj.rows, Y.hcf_inj.rows)); }
        d.st = dalloc<Step>(n);
        d.cnt = dalloc<int>(CNT_N);
        d.res = dalloc<float>(n * HD); d.pblk = dalloc<float>(n * E); d.pinj = dalloc<float>(n * h.HC);
        d.emb = dalloc<float>(n * E); d.ple = dalloc<float>(h.ple_layer >= 0 ? n * E : 1);
        d.xn = dalloc<float>(s * HD); d.gate = dalloc<float>(s * HD);
        d.lo = dalloc<float>(s * ldl); d.lo2 = dalloc<float>(s * ldl); d.inj = dalloc<float>(s * ldi); d.inj2 = dalloc<float>(s * ldi);
        d.mixed = dalloc<float>(s * E); d.blk = dalloc<float>(s * E);
        d.xh = dalloc<__half>(s * HD);
        d.xh2 = dalloc<__half>(s * std::max<size_t>({(size_t) h.LR, (size_t) h.ff_sh, 512}));
        d.rlog = dalloc<float>(s * (h.n_expert + 1)); d.wts = dalloc<float>(s * K);
        d.shg_y = dalloc<float>(s * h.ff_sh); d.shu_y = dalloc<float>(s * h.ff_sh); d.ysh = dalloc<float>(s * E);
        std::vector<int> place(h.n_expert);
        for (int x = 0; x < h.n_expert; ++x) place[x] = x;   // every expert on this card, slot = expert
        d.place = dalloc<int>(h.n_expert);
        CK(cudaMemcpy(d.place, place.data(), place.size() * 4, cudaMemcpyHostToDevice));
        d.ids = dalloc<int>(s * K); d.lids = dalloc<int>(s * K); d.cpu_need = dalloc<int>(s);
        d.ecnt = dalloc<int>(h.n_expert); d.eoff = dalloc<int>(h.n_expert); d.etst = dalloc<int>(h.n_expert + 1); d.list = dalloc<int>(s * K);
        d.region_bytes = region_need();
        d.region = dalloc<uint8_t>(d.region_bytes);
        d.prof = dalloc<unsigned>((size_t) h.n_layer * h.n_expert);
        // the layers' own state and their expert tables for either slot
        for (size_t i = 0; i < d.layers.size(); ++i) {
            const int l = d.layers[i];
            LpLayer& Y = L[l];
            if (!h.attn[l]) {
                Y.ch = (2 * h.nk + h.nv) * h.sd;
                const Tensor& cw = e.m.get(bname(l, "ssm_conv1d.weight"));
                Y.cw = dvec(host_f32(cw));
                Y.dt = dvec(host_f32(e.m.get(bname(l, "ssm_dt.bias"))));
                Y.A = dvec(host_f32(e.m.get(bname(l, "ssm_a"))));
                Y.state = dalloc<float>((size_t) h.nv * h.sd * h.sd);
                Y.ring = dalloc<float>((size_t) (h.conv_k - 1) * Y.ch);
            }
            const size_t qo[3] = {Y.eg_q, Y.eu_q, Y.ed_q}, dof[3] = {Y.eg_d, Y.eu_d, Y.ed_d};
            for (int sl = 0; sl < 2; ++sl)
            for (int mtx = 0; mtx < 3; ++mtx) {
                const uint8_t* base = d.slot[sl] + Y.exp_off;
                std::vector<const uint8_t*> pw(h.n_expert);
                std::vector<const __half*> pd(h.n_expert);
                for (int x = 0; x < h.n_expert; ++x) {
                    pw[x] = base + (size_t) x * Y.exp_stride + qo[mtx];
                    pd[x] = reinterpret_cast<const __half*>(base + (size_t) x * Y.exp_stride + dof[mtx]);
                }
                CK(cudaMalloc(&Y.pw[sl][mtx], h.n_expert * sizeof(void*)));
                CK(cudaMalloc(&Y.pd[sl][mtx], h.n_expert * sizeof(void*)));
                CK(cudaMemcpy(Y.pw[sl][mtx], pw.data(), h.n_expert * sizeof(void*), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(Y.pd[sl][mtx], pd.data(), h.n_expert * sizeof(void*), cudaMemcpyHostToDevice));
            }
        }
    }

    // the card's VRAM the prefill needs (the two layer slots, the buffers, the layers' state), before any allocation
    size_t dev_need(const LpDev& d) const {
        const size_t n = (size_t) N, s = (size_t) S, E = h.E, HD = h.HD, K = h.k;
        size_t b = 2 * slot_bytes + region_need();
        b += n * (HD + 2 * E + h.HC + E) * 4 + s * (2 * HD + 2 * E + 4 * 264 + (h.n_expert + 1) + K + 2 * h.ff_sh + E) * 4 + s * (HD + 512) * 2;
        for (int l : d.layers) if (!h.attn[l]) b += (size_t) h.nv * h.sd * h.sd * 4 + (size_t) 4 * (2 * h.nk + h.nv) * h.sd * 4 * 2;
        return b + ((size_t) 64 << 20);
    }

    bool init(int cards) {
        if (!plan(cards)) return false;
        if (const char* v = std::getenv("AE_LP_CHUNK")) N = std::max(256, std::atoi(v));
        if (const char* v = std::getenv("AE_LP_SUB")) S = std::max(1, std::atoi(v));
        S = std::min(S, N);
        D.resize(cards);
        for (int c = 0; c < cards; ++c) D[c].dev = c;
        for (int l = 0; l < h.n_layer; ++l) D[L[l].card].layers.push_back(l);
        for (auto& d : D) {
            size_t fr = 0, tot = 0;
            CK(cudaSetDevice(d.dev));
            CK(cudaMemGetInfo(&fr, &tot));
            const size_t need = dev_need(d);
            if (need + ((size_t) 256 << 20) > fr) {
                std::fprintf(stderr, "layer-split prefill: card %d has %.2f GiB free, needs %.2f GiB; off\n", d.dev, gib((double) fr), gib((double) need));
                return false;
            }
        }
        build();
        for (auto& d : D) alloc_dev(d);
        // the output head alone on each card: the last token's streams and pending block are put in the one-token buffers
        heads.resize(e.C);
        for (int c = 0; c < e.C; ++c) {
            Card& k = e.cards[c];
            CK(cudaSetDevice(c));
            cudaGraph_t g;
            CK(cudaStreamBeginCapture(k.s, cudaStreamCaptureModeThreadLocal));
            Engine::Pend p1{k.inj_last, k.blk};
            e.hc_mix(k, k.hch, k.mixed, k.lo_raw, k.inj_raw, p1);
            gemv(k.out, k.mixed, k.logits, 1, nullptr, 0, 0, k.s);
            CK(cudaMemcpyAsync(e.logits_h + k.r0_out, k.logits, (size_t) k.out.rows * 4, cudaMemcpyDeviceToHost, k.s));
            CK(cudaStreamEndCapture(k.s, &g));
            CK(cudaGraphInstantiate(&heads[c], g, 0));
            CK(cudaGraphDestroy(g));
        }
        CK(cudaHostAlloc(&steps_h, (size_t) e.ctx_max * sizeof(Step), cudaHostAllocPortable));
        R = (int) G.size() + 1;
        max_chunks = (e.ctx_max + N - 1) / N;
        CK(cudaHostAlloc(&emb_h, (size_t) N * h.E * 4 * R, cudaHostAllocPortable));
        CK(cudaHostAlloc(&ple_h, (size_t) N * h.E * 4 * R, cudaHostAllocPortable));
        CK(cudaHostAlloc(&cnt_h, (size_t) CNT_N * 4 * max_chunks, cudaHostAllocPortable));
        emb_done.resize(R); ple_done.resize(R);
        int ple_card = 0;
        for (auto& g : G) if (g.ple) ple_card = g.card;
        for (int r = 0; r < R; ++r) {
            CK(cudaSetDevice(G[0].card)); CK(cudaEventCreateWithFlags(&emb_done[r], cudaEventDisableTiming));
            CK(cudaSetDevice(ple_card)); CK(cudaEventCreateWithFlags(&ple_done[r], cudaEventDisableTiming));
        }
        const size_t sw = (size_t) N * (h.HD + h.E + h.HC);
        for (size_t gi = 0; gi + 1 < G.size(); ++gi)
            for (int par = 0; par < 2; ++par) {
                float* b = nullptr;
                CK(cudaHostAlloc(&b, sw * 4, cudaHostAllocPortable));
                stg.push_back(b);
                cudaEvent_t ev;
                CK(cudaSetDevice(G[gi].card)); CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)); sent.push_back(ev);
                CK(cudaSetDevice(G[gi + 1].card)); CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)); consumed.push_back(ev);
            }
        CK(cudaHostAlloc(&row_h, (size_t) (h.HD + h.E + h.HC) * 4, cudaHostAllocPortable));
        stage_bytes = std::max<size_t>((size_t) ((e.ctx_max + h.kpool - 1) / h.kpool / e.C + 2) * h.kpool * h.n_kv * h.hd * 2,
                                       std::max<size_t>((size_t) h.nv * h.sd * h.sd * 4, (size_t) (h.ple_k > 1 ? (h.ple_k - 1) * h.ngram : 1) * h.HD * 4));
        stage_bytes = std::max(stage_bytes, (size_t) e.max_blocks * h.idx_dim * 2);
        CK(cudaHostAlloc(&stage, stage_bytes, cudaHostAllocPortable));
        ready = true;
        return true;
    }

    // ---- a layer over a batch of the chunk -----------------------------------------------------------------------
    void mm(LpDev& d, const uint8_t* base, const LpMat& M, const __half* X, int x_ld, float* Y, int y_ld, const int* nb, int n) {
        tc::Args a;
        a.w = base + M.off;
        a.d = M.type == W_Q8 ? reinterpret_cast<const __half*>(base + M.doff) : nullptr;
        a.R = (int) M.rows; a.K = (int) M.cols;
        a.X = X; a.x_ld = x_ld; a.Y = Y; a.y_ld = y_ld; a.nbp = nb; a.n_static = n;
        gemm_h(M.type, a, (unsigned) ((n + 127) / 128), d.s, 128);
    }

    Engine::PendB hc_mix(LpDev& d, const HcW& w, const uint8_t* base, const LpMat& down, const LpMat& inj, const LpMat& up, float* res,
                         Engine::PendB pend, float* lo, float* injb, float* out, const int* nb, int n) {
        const int E = h.E, HC = h.HC, HD = h.HD, LR = h.LR;
        const float inv = 1.f / (float) HC;
        k_combine_rms<<<dim3(HC, n), 256, 0, d.s>>>(res, pend.inj, inv, pend.b, w.norm, d.xn, E, h.eps, pend.ld, nb);
        to_half(d.xn, HD, d.xh, HD, HD, nb, n, d.s);
        const int ldl = (int) down.rows;
        mm(d, base, down, d.xh, HD, lo, ldl, nb, n);
        if (w.sep) mm(d, base, inj, d.xh, HD, injb, (int) inj.rows, nb, n);
        to_half(lo, ldl, d.xh2, LR, LR, nb, n, d.s, nullptr, inv);
        mm(d, base, up, d.xh2, LR, d.gate, HD, nb, n);
        k_hc_mix<<<dim3((E + 255) / 256, n), 256, 0, d.s>>>(d.xn, d.gate, E, HC, inv, out, nb);
        return w.sep ? Engine::PendB{injb, (int) inj.rows, nullptr} : Engine::PendB{lo + LR, ldl, nullptr};
    }

    // tokens [s0, s0 + n) of the chunk through layer l; j: the batch's index in the chunk (its counts on the card)
    void layer(LpDev& d, int l, int sl, int s0, int n, int j) {
        LpLayer& Y = L[l];
        LayerC& LC = e.cards[d.dev].L[l];
        const uint8_t* base = d.slot[sl];
        const int E = h.E, HC = h.HC, HD = h.HD, K = h.k, nr = h.n_expert + 1;
        const float inv_hc = 1.f / (float) HC;
        const int* nb = d.cnt + CNT_SUB + j;
        const int* npk = d.cnt + CNT_PICK + j;
        float* res = d.res + (size_t) s0 * HD;
        const Step* st = d.st + s0;
        Engine::PendB pend = l == 0 ? Engine::PendB{} : Engine::PendB{d.pinj + (size_t) s0 * HC, HC, d.pblk + (size_t) s0 * E};
        uint8_t* rp = d.region;
        if (l == h.ple_layer) {
            if (pend.b) k_hc_combine<<<dim3((HD + 255) / 256, n), 256, 0, d.s>>>(res, pend.inj, inv_hc, pend.b, E, HC, pend.ld, nb);
            pend = Engine::PendB{};
            const int ldp = HD + E;
            float* g = bump<float>(rp, (size_t) S * ldp);
            float* gated = bump<float>(rp, (size_t) S * HD);
            float* xs = bump<float>(rp, (size_t) S * HD);
            to_half(d.ple + (size_t) s0 * E, E, d.xh, E, E, nb, n, d.s);
            mm(d, base, Y.pk, d.xh, E, g, ldp, nb, n);
            mm(d, base, Y.pv, d.xh, E, g + HD, ldp, nb, n);
            k_ple_gate<<<dim3(HC, n), 256, 0, d.s>>>(g, g + HD, res, LC.pn_k, LC.pn_q, gated, E, h.eps, ldp, nb);
            const int hist = (h.ple_k - 1) * h.ngram;
            k_ple_x<<<dim3(HC, n), 256, 0, d.s>>>(gated, LC.pn_c, xs, E, h.eps, nb);
            k_ple_apply<<<dim3((HD + 255) / 256, n), 256, 0, d.s>>>(gated, xs, LC.pconv, LC.pconv_f16, LC.pring, hist, res, HD, h.ple_k, h.ngram, st, nb);
            k_ple_ring<<<(HD + 255) / 256, 256, 0, d.s>>>(xs, LC.pring, hist, HD, st, nb);
            rp = d.region;
        }
        const Engine::PendB inj_a = hc_mix(d, LC.hca, base, Y.hca_down, Y.hca_inj, Y.hca_up, res, pend, d.lo, d.inj, d.mixed, nb, n);
        const bool dbg_here = e.dbg && dbg_last >= s0 && dbg_last < s0 + n;
        float* dbg_o = dbg_here ? e.dbg + (size_t) l * e.dbg_w() : nullptr;
        if (dbg_here) CK(cudaMemcpyAsync(dbg_o + HD + E + HC, d.mixed + (size_t) (dbg_last - s0) * E, (size_t) E * 4, cudaMemcpyDeviceToHost, d.s));
        to_half(d.mixed, E, d.xh, E, E, nb, n, d.s);
        if (!h.attn[l]) {
            const int lq = (int) Y.qkvz.rows, lba = (int) Y.ba.rows, nk = h.nk, nv = h.nv, nvd = nv * h.sd;
            float* loc = bump<float>(rp, (size_t) S * lq);
            float* bab = bump<float>(rp, (size_t) S * 2 * nv);
            float* convout = bump<float>(rp, (size_t) S * Y.ch);
            float* qk = bump<float>(rp, (size_t) S * 2 * nk * 128);
            float* bd = bump<float>(rp, (size_t) S * 2 * nv);
            float* os = bump<float>(rp, (size_t) S * nvd);
            float* go = bump<float>(rp, (size_t) S * nvd);
            mm(d, base, Y.qkvz, d.xh, E, loc, lq, nb, n);
            mm(d, base, Y.ba, d.xh, E, bab, lba, nb, n);
            k_gdn_conv_b<<<(Y.ch + 255) / 256, 256, 0, d.s>>>(loc, lq, Y.cw, Y.ring, convout, Y.ch, h.conv_k, st, nb);
            k_gdn_prep_b<<<dim3(nk, n), 128, 0, d.s>>>(convout, Y.ch, bab, bab + nv, lba, Y.dt, Y.A, qk, bd, nk, nv, h.eps, nb);
            k_gdn_rec_b<<<dim3(nv, 8), 256, 0, d.s>>>(qk, convout, Y.ch, bd, Y.state, os, nk, nv, nb);
            k_gdn_out_b<<<dim3(nv, n), 128, 0, d.s>>>(os, loc + Y.ch, lq, LC.ssm_norm, go, nv, h.eps, nb);
            if (dbg_here && l == e.dbg_layer) {
                float* o = e.dbg + (size_t) h.n_layer * e.dbg_w();
                const size_t t = (size_t) (dbg_last - s0);
                CK(cudaMemcpyAsync(o, loc + t * lq, (size_t) lq * 4, cudaMemcpyDeviceToHost, d.s));
                CK(cudaMemcpyAsync(o + 16384, bab + t * lba, (size_t) lba * 4, cudaMemcpyDeviceToHost, d.s));
                CK(cudaMemcpyAsync(o + 16384 + 128, convout + t * Y.ch, (size_t) Y.ch * 4, cudaMemcpyDeviceToHost, d.s));
                CK(cudaMemcpyAsync(o + 16384 + 128 + 8192, go + t * nvd, (size_t) nvd * 4, cudaMemcpyDeviceToHost, d.s));
            }
            to_half(go, nvd, d.xh, nvd, nvd, nb, n, d.s);
            mm(d, base, Y.ssm_out, d.xh, nvd, d.blk, E, nb, n);
        } else {
            const int oq = 0, ok = h.n_head * 2 * h.hd, ov = ok + h.n_kv * h.hd, oiq = ov + h.n_kv * h.hd, oik = oiq + h.n_ih * h.idx_dim;
            const int n_g = oik + h.idx_dim, nq = h.n_head * h.hd, nkv = h.n_kv * h.hd, niq = h.n_ih * h.idx_dim;
            const int SC = h.top_k + 2 * h.kpool, lpart = Engine::kChunksB * h.n_head * (ATT_HD + 2), lmine = h.n_head * (ATT_HD + 2);
            float* g = bump<float>(rp, (size_t) S * n_g);
            float* qn = bump<float>(rp, (size_t) S * nq);
            float* kn = bump<float>(rp, (size_t) S * nkv);
            float* iqn = bump<float>(rp, (size_t) S * niq);
            float* att = bump<float>(rp, (size_t) S * nq);
            float* gated = bump<float>(rp, (size_t) S * nq);
            float* scores = bump<float>(rp, (size_t) A * e.max_blocks);
            int* slots = bump<int>(rp, (size_t) A * SC);
            int* nslots = bump<int>(rp, (size_t) A);
            float* apart = bump<float>(rp, (size_t) A * lpart);
            float* mine = bump<float>(rp, (size_t) A * lmine);
            mm(d, base, Y.aq, d.xh, E, g + oq, n_g, nb, n);
            mm(d, base, Y.ak, d.xh, E, g + ok, n_g, nb, n);
            mm(d, base, Y.av, d.xh, E, g + ov, n_g, nb, n);
            mm(d, base, Y.aiq, d.xh, E, g + oiq, n_g, nb, n);
            mm(d, base, Y.aik, d.xh, E, g + oik, n_g, nb, n);
            k_norm_rope<<<dim3(h.n_head, n), 256, 0, d.s>>>(g + oq, 2 * h.hd, qn, h.hd, LC.qn_w, st, 0, h.kpool, h.n_rot, h.theta_scale, h.eps, n_g, nq, nb);
            k_norm_rope<<<dim3(h.n_kv, n), 256, 0, d.s>>>(g + ok, h.hd, kn, h.hd, LC.kn_w, st, 0, h.kpool, h.n_rot, h.theta_scale, h.eps, n_g, nkv, nb);
            k_kv_write<<<dim3(4, n), 256, 0, d.s>>>(kn, g + ov, Y.K, Y.V, st, 0, 1, h.kpool, nkv, nkv, n_g, nb);
            k_norm_rope<<<dim3(h.n_ih, n), 128, 0, d.s>>>(g + oiq, h.idx_dim, iqn, h.idx_dim, LC.iqn_w, st, 0, h.kpool, h.n_rot, h.theta_scale, h.eps, n_g,
                                                         niq, nb);
            k_idx_pool_lp<<<n / h.kpool + 2, 128, 0, d.s>>>(g + oik, n_g, LC.raw, LC.pooled, LC.ikn_w, st, h.kpool, h.n_rot, h.theta_scale, h.eps, nb);
            k_idx_raw_lp<<<1, 128, 0, d.s>>>(g + oik, n_g, LC.raw, st, h.kpool, nb);
            const float scale = 1.f / sqrtf((float) h.hd);
            const int G = h.n_head / h.n_kv;
            for (int a0 = 0, m = 0; a0 < n; a0 += A, ++m) {
                const int an = std::min(A, n - a0);
                const int* nba = d.cnt + CNT_MICRO + j * 64 + m;
                k_idx_score<<<dim3(56, an), 256, 0, d.s>>>(iqn + (size_t) a0 * niq, h.n_ih, LC.pooled, st + a0, 1.f / sqrtf((float) h.idx_dim), scores, niq,
                                                           (size_t) e.max_blocks, nba);
                k_idx_select<<<an, 1024, 0, d.s>>>(scores, st + a0, 0, 1, h.kpool, h.top_k / h.kpool, slots, nslots, (size_t) e.max_blocks, SC, nba);
                const dim3 grid(Engine::kChunksB, h.n_kv, an);
                if (G == 8)
                    attn_qsa_partial<8, 4><<<grid, 256, 0, d.s>>>(Y.K, Y.V, qn + (size_t) a0 * nq, st + a0, 0, slots, nslots, h.n_kv, scale, apart, nq, SC,
                                                                  (size_t) lpart, nba);
                else
                    attn_qsa_partial<12, 6><<<grid, 256, 0, d.s>>>(Y.K, Y.V, qn + (size_t) a0 * nq, st + a0, 0, slots, nslots, h.n_kv, scale, apart, nq, SC,
                                                                   (size_t) lpart, nba);
                attn_reduce_partial<<<dim3(h.n_head, an), 256, 0, d.s>>>(apart, Engine::kChunksB, h.n_head, mine, (size_t) lpart, (size_t) lmine, nba);
                k_attn_finish<<<dim3(h.n_head, an), 256, 0, d.s>>>(mine, (size_t) lmine, h.n_head, att + (size_t) a0 * nq, nq, nba);
            }
            k_attn_gate<<<dim3((nq + 255) / 256, n), 256, 0, d.s>>>(att, g + oq, h.hd, gated, nq, n_g, nb);
            to_half(gated, nq, d.xh, nq, nq, nb, n, d.s);
            mm(d, base, Y.ao, d.xh, nq, d.blk, E, nb, n);
        }
        // the MoE
        if (dbg_here) CK(cudaMemcpyAsync(dbg_o + HD + 2 * E + HC, d.blk + (size_t) (dbg_last - s0) * E, (size_t) E * 4, cudaMemcpyDeviceToHost, d.s));
        pend = Engine::PendB{inj_a.inj, inj_a.ld, d.blk};
        const Engine::PendB inj_f = hc_mix(d, LC.hcf, base, Y.hcf_down, Y.hcf_inj, Y.hcf_up, res, pend, d.lo2, d.inj2, d.mixed, nb, n);
        gemm(LC.router, d.mixed, E, d.rlog, nr, nb, n, d.s);
        k_route<<<n, 256, 0, d.s>>>(d.rlog, h.n_expert, K, d.ids, d.wts, d.place, 0, d.lids, d.cpu_need, nr, nb);
        k_lp_count<<<h.n_expert, 256, 0, d.s>>>(d.ids, nb, K, d.ecnt);
        k_lp_offsets<<<1, 32, 0, d.s>>>(d.ecnt, h.n_expert, 64, d.eoff, d.etst, d.prof + (size_t) l * h.n_expert);
        k_lp_fill<<<h.n_expert, 256, 0, d.s>>>(d.ids, nb, K, d.eoff, d.list);
        to_half(d.mixed, E, d.xh, E, E, nb, n, d.s);
        const int fs = (int) Y.shg.rows;
        mm(d, base, Y.shg, d.xh, E, d.shg_y, fs, nb, n);
        mm(d, base, Y.shu, d.xh, E, d.shu_y, fs, nb, n);
        to_half(d.shg_y, fs, d.xh2, fs, fs, nb, n, d.s, d.shu_y);
        mm(d, base, Y.shd, d.xh2, fs, d.ysh, E, nb, n);
        {
            rp = d.region;
            const size_t P = (size_t) n * K;
            float* gy = bump<float>(rp, (size_t) S * K * h.ff);
            float* uy = bump<float>(rp, (size_t) S * K * h.ff);
            __half* hh = bump<__half>(rp, (size_t) S * K * h.ff);
            float* dy = bump<float>(rp, (size_t) S * K * E);
            const unsigned tiles = (unsigned) ((P + 63) / 64 + h.n_expert);
            tc::Args a;
            a.cnt = d.ecnt; a.off = d.eoff; a.tstart = d.etst; a.G = h.n_expert; a.list = d.list;
            a.wz = Y.pw[sl][0]; a.dz = Y.pd[sl][0]; a.R = h.ff; a.K = E; a.X = d.xh; a.x_ld = E; a.Y = gy; a.y_ld = h.ff; a.xdiv = K;
            gemm_h(W_Q8, a, tiles, d.s, 64);
            a.wz = Y.pw[sl][1]; a.dz = Y.pd[sl][1]; a.Y = uy;
            gemm_h(W_Q8, a, tiles, d.s, 64);
            to_half(gy, h.ff, hh, h.ff, h.ff, npk, (int) P, d.s, uy);
            a.wz = Y.pw[sl][2]; a.dz = Y.pd[sl][2]; a.R = E; a.K = h.ff; a.X = hh; a.x_ld = h.ff; a.Y = dy; a.y_ld = E; a.xdiv = 1;
            gemm_h(W_Q8, a, tiles, d.s, 64);
            k_moe_sum<<<dim3((E + 255) / 256, n), 256, 0, d.s>>>(dy, d.lids, d.wts, K, d.ysh, d.rlog + h.n_expert, E, d.pblk + (size_t) s0 * E, nr, nb);
        }
        k_lp_keep<<<n, 32, 0, d.s>>>(inj_f.inj, inj_f.ld, d.pinj + (size_t) s0 * HC, HC, nb);
    }

    // ---- the prompt ----------------------------------------------------------------------------------------------
    Step step_of(int p) const {
        Step s{};
        s.pos = p;
        s.n_pool = (p + 1) / h.kpool;
        s.dense = s.n_pool <= h.top_k / h.kpool;
        s.n_local[0] = p + 1;   // one card holds every position
        return s;
    }

    void ensure_kv(int P) {
        const size_t cap = (size_t) (P + h.kpool - 1) / h.kpool * h.kpool;
        for (int l = 0; l < h.n_layer; ++l) {
            if (!h.attn[l] || L[l].kv_cap >= cap) continue;
            LpLayer& Y = L[l];
            CK(cudaSetDevice(Y.card));
            if (Y.K) { CK(cudaFree(Y.K)); CK(cudaFree(Y.V)); }
            const size_t c2 = std::max(cap, (size_t) 4096);
            CK(cudaMalloc(&Y.K, c2 * h.n_kv * h.hd * 2));
            CK(cudaMalloc(&Y.V, c2 * h.n_kv * h.hd * 2));
            Y.kv_cap = c2;
        }
    }

    // the weights of the card's i-th layer run of the prompt into slot i % 2, once the run two before is done
    void stream(LpDev& d, int i) {
        const int l = d.runs[i], sl = i % 2;
        CK(cudaStreamWaitEvent(d.cs, d.freed[sl], 0));
        CK(cudaMemcpyAsync(d.slot[sl], L[l].host, L[l].bytes, cudaMemcpyHostToDevice, d.cs));
        CK(cudaEventRecord(d.loaded[sl], d.cs));
    }

    bool run(const std::vector<int>& toks, bool want_logits) {
        if (!ready || e.pos != 0 || toks.empty()) return false;
        const double t0 = now_ms();
        const int P = (int) toks.size(), E = h.E, HD = h.HD;
        if (P > e.ctx_max) { std::fprintf(stderr, "context full (%d)\n", e.ctx_max); std::exit(1); }
        ensure_kv(P);
        e.history.assign(toks.begin(), toks.end());
        for (int p = 0; p < P; ++p) steps_h[p] = step_of(p);
        for (auto& d : D) {
            CK(cudaSetDevice(d.dev));
            for (int l : d.layers) {
                if (L[l].state) { CK(cudaMemsetAsync(L[l].state, 0, (size_t) h.nv * h.sd * h.sd * 4, d.s)); CK(cudaMemsetAsync(L[l].ring, 0, (size_t) (h.conv_k - 1) * L[l].ch * 4, d.s)); }
            }
            CK(cudaMemsetAsync(d.prof, 0, (size_t) h.n_layer * h.n_expert * 4, d.s));
            for (int i = 0; i < 2; ++i) CK(cudaEventRecord(d.freed[i], d.s));
        }
        const int nchunks = (P + N - 1) / N, NG = (int) G.size();
        if (nchunks > max_chunks) { std::fprintf(stderr, "layer-split prefill: %d chunks (room for %d)\n", nchunks, max_chunks); std::exit(1); }
        // the per-chunk token counts on the cards: the chunk, its batches, their picks, the attention's micro-batches
        for (int k = 0; k < nchunks; ++k) {
            int* cb = cnt_h + (size_t) k * CNT_N;
            const int nc = std::min(N, P - k * N);
            std::memset(cb, 0, CNT_N * 4);
            cb[0] = nc;
            for (int j = 0, s0 = 0; s0 < nc; ++j, s0 += S) {
                const int n = std::min(S, nc - s0);
                cb[CNT_SUB + j] = n; cb[CNT_PICK + j] = n * h.k;
                for (int a0 = 0, m = 0; a0 < n; a0 += A, ++m) cb[CNT_MICRO + j * 64 + m] = std::min(A, n - a0);
            }
        }
        // the work: (chunk, group) in wavefront order (chunk + group, the later group first), so every card's stream
        // takes its items in an order that never waits on an item queued behind it
        struct Item { int k, g; };
        std::vector<Item> items;
        for (int k = 0; k < nchunks; ++k) for (int g = 0; g < NG; ++g) items.push_back({k, g});
        std::stable_sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.k + a.g != b.k + b.g ? a.k + a.g < b.k + b.g : a.g > b.g; });
        for (auto& d : D) { d.runs.clear(); d.issued = d.next_run = 0; }
        for (auto& it : items) for (int l : G[it.g].layers) D[G[it.g].card].runs.push_back(l);
        for (auto& d : D) if (!d.runs.empty()) { CK(cudaSetDevice(d.dev)); stream(d, d.issued++); }
        const size_t sw = (size_t) N * (HD + E + h.HC);
        for (const Item& it : items) {
            const int k = it.k, g = it.g, c0 = k * N, nc = std::min(N, P - c0), r = k % R, par = k % 2;
            LpDev& d = D[G[g].card];
            CK(cudaSetDevice(d.dev));
            float* eb = emb_h + (size_t) r * N * E;
            float* pb = ple_h + (size_t) r * N * E;
            if (g == 0) {   // the chunk's inputs, into the ring slot chunk k - R used
                CK(cudaEventSynchronize(emb_done[r]));
                CK(cudaEventSynchronize(ple_done[r]));
                for (int t = 0; t < nc; ++t) {
                    dequant_row(*e.tok_embd, toks[c0 + t], eb + (size_t) t * E);
                    if (h.ple_layer >= 0) e.ple_rows(toks[c0 + t], c0 + t, pb + (size_t) t * E);
                }
            }
            CK(cudaMemcpyAsync(d.st, steps_h + c0, (size_t) nc * sizeof(Step), cudaMemcpyHostToDevice, d.s));
            CK(cudaMemcpyAsync(d.cnt, cnt_h + (size_t) k * CNT_N, CNT_N * 4, cudaMemcpyHostToDevice, d.s));
            if (g == 0) {
                CK(cudaMemcpyAsync(d.emb, eb, (size_t) nc * E * 4, cudaMemcpyHostToDevice, d.s));
                CK(cudaEventRecord(emb_done[r], d.s));
                k_embed<<<dim3((HD + 255) / 256, nc), 256, 0, d.s>>>(d.emb, d.res, E, h.HC, d.cnt);
            } else {   // the chunk's state from the group before
                const int b = (g - 1) * 2 + par;
                const float* src = stg[b];
                CK(cudaStreamWaitEvent(d.s, sent[b], 0));
                CK(cudaMemcpyAsync(d.res, src, (size_t) nc * HD * 4, cudaMemcpyHostToDevice, d.s));
                CK(cudaMemcpyAsync(d.pblk, src + (size_t) N * HD, (size_t) nc * E * 4, cudaMemcpyHostToDevice, d.s));
                CK(cudaMemcpyAsync(d.pinj, src + (size_t) N * (HD + E), (size_t) nc * h.HC * 4, cudaMemcpyHostToDevice, d.s));
                CK(cudaEventRecord(consumed[b], d.s));
            }
            if (G[g].ple) {
                CK(cudaMemcpyAsync(d.ple, pb, (size_t) nc * E * 4, cudaMemcpyHostToDevice, d.s));
                CK(cudaEventRecord(ple_done[r], d.s));
            }
            dbg_last = k == nchunks - 1 ? nc - 1 : -1;
            for (int l : G[g].layers) {
                const int i = d.next_run++, sl = i % 2;
                if (d.issued < (int) d.runs.size()) stream(d, d.issued++);
                CK(cudaStreamWaitEvent(d.s, d.loaded[sl], 0));
                for (int j = 0, s0 = 0; s0 < nc; ++j, s0 += S) layer(d, l, sl, s0, std::min(S, nc - s0), j);
                CK(cudaEventRecord(d.freed[sl], d.s));
                if (e.dbg && k == nchunks - 1) {   // AE_DBG: the last token's state after the layer
                    const int t = nc - 1;
                    float* o = e.dbg + (size_t) l * e.dbg_w();
                    CK(cudaMemcpyAsync(o, d.res + (size_t) t * HD, (size_t) HD * 4, cudaMemcpyDeviceToHost, d.s));
                    CK(cudaMemcpyAsync(o + HD, d.pblk + (size_t) t * E, (size_t) E * 4, cudaMemcpyDeviceToHost, d.s));
                    CK(cudaMemcpyAsync(o + HD + E, d.pinj + (size_t) t * h.HC, (size_t) h.HC * 4, cudaMemcpyDeviceToHost, d.s));
                }
            }
            if (g + 1 < NG) {   // to the next group, once it has taken chunk k - 2 from this staging buffer
                const int b = g * 2 + par;
                float* dst = stg[b];
                CK(cudaStreamWaitEvent(d.s, consumed[b], 0));
                CK(cudaMemcpyAsync(dst, d.res, (size_t) nc * HD * 4, cudaMemcpyDeviceToHost, d.s));
                CK(cudaMemcpyAsync(dst + (size_t) N * HD, d.pblk, (size_t) nc * E * 4, cudaMemcpyDeviceToHost, d.s));
                CK(cudaMemcpyAsync(dst + (size_t) N * (HD + E), d.pinj, (size_t) nc * h.HC * 4, cudaMemcpyDeviceToHost, d.s));
                CK(cudaEventRecord(sent[b], d.s));
            }
        }
        (void) sw;
        for (auto& dd : D) { CK(cudaSetDevice(dd.dev)); CK(cudaStreamSynchronize(dd.s)); }
        const double t1 = now_ms();
        ms_chunks = t1 - t0;
        handover(P);
        // the last token through the head: its streams and pending block on every card, then each card's rows
        if (want_logits) {
            const int t = (P - 1) % N;
            LpDev& d = D[G.back().card];
            CK(cudaSetDevice(d.dev));
            CK(cudaMemcpy(row_h, d.res + (size_t) t * HD, (size_t) HD * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(row_h + HD, d.pblk + (size_t) t * E, (size_t) E * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(row_h + HD + E, d.pinj + (size_t) t * h.HC, (size_t) h.HC * 4, cudaMemcpyDeviceToHost));
            for (int c = 0; c < e.C; ++c) {
                Card& k = e.cards[c];
                CK(cudaSetDevice(c));
                CK(cudaMemcpyAsync(k.res, row_h, (size_t) HD * 4, cudaMemcpyHostToDevice, k.s));
                CK(cudaMemcpyAsync(k.blk, row_h + HD, (size_t) E * 4, cudaMemcpyHostToDevice, k.s));
                CK(cudaMemcpyAsync(k.inj_last, row_h + HD + E, (size_t) h.HC * 4, cudaMemcpyHostToDevice, k.s));
                CK(cudaGraphLaunch(heads[c], k.s));
            }
            for (int c = 0; c < e.C; ++c) { CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(e.cards[c].s)); }
        }
        // the routing profile
        std::vector<unsigned> pr((size_t) h.n_layer * h.n_expert);
        for (auto& dd : D) {
            CK(cudaSetDevice(dd.dev));
            CK(cudaMemcpy(pr.data(), dd.prof, pr.size() * 4, cudaMemcpyDeviceToHost));
            for (int l : dd.layers)
                for (int x = 0; x < h.n_expert; ++x) {
                    const unsigned v = pr[(size_t) l * h.n_expert + x];
                    e.counts[l][x] += v;
                    e.picks += v;
                    e.cpu_picks += e.owner[l][x] == 3 ? v : 0;
                }
        }
        e.pos = P;
        ms_handover = now_ms() - t1;
        if (std::getenv("AE_LP_VERBOSE"))
            std::fprintf(stderr, "layer-split prefill: %d tokens, chunks of %d, batches of %d: layers %.0f ms, hand-over and head %.0f ms\n", P, N, S, ms_chunks,
                         ms_handover);
        return true;
    }

    // the decode's state from the layers' full state: KV by blocks, DeltaNet heads and conv channels by card, the
    // indexer's keys and the PLE history on every card
    void handover(int P) {
        const int C = e.C, kp = h.kpool, D_ = h.sd;
        const size_t rowB = (size_t) h.n_kv * h.hd * 2;
        const int nblk = (P + kp - 1) / kp, npool = P / kp;
        for (int l = 0; l < h.n_layer; ++l) {
            LpLayer& Y = L[l];
            const int own = Y.card;
            if (h.attn[l]) {
                for (int c = 0; c < C; ++c) {
                    const int cnt = nblk > c ? (nblk - c + C - 1) / C : 0;
                    if (!cnt) continue;
                    for (int kv = 0; kv < 2; ++kv) {
                        const __half* src = (kv ? Y.V : Y.K) + (size_t) c * kp * (rowB / 2);
                        CK(cudaSetDevice(own));
                        CK(cudaMemcpy2D(stage, (size_t) kp * rowB, src, (size_t) C * kp * rowB, (size_t) kp * rowB, (size_t) cnt, cudaMemcpyDeviceToHost));
                        CK(cudaSetDevice(c));
                        __half* dst = kv ? e.cards[c].L[l].V : e.cards[c].L[l].K;
                        CK(cudaMemcpy(dst, stage, (size_t) cnt * kp * rowB, cudaMemcpyHostToDevice));
                    }
                }
                CK(cudaSetDevice(own));
                CK(cudaMemcpy(stage, e.cards[own].L[l].pooled, (size_t) npool * h.idx_dim * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(stage + (size_t) npool * h.idx_dim * 2, e.cards[own].L[l].raw, (size_t) kp * h.idx_dim * 2, cudaMemcpyDeviceToHost));
                for (int c = 0; c < C; ++c) {
                    if (c == own) continue;
                    CK(cudaSetDevice(c));
                    CK(cudaMemcpy(e.cards[c].L[l].pooled, stage, (size_t) npool * h.idx_dim * 2, cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(e.cards[c].L[l].raw, stage + (size_t) npool * h.idx_dim * 2, (size_t) kp * h.idx_dim * 2, cudaMemcpyHostToDevice));
                }
            } else {
                // the state: card c's value heads r * nk + j0 .. j0 + nkl for each r
                const int ratio = h.nv / h.nk;
                CK(cudaSetDevice(own));
                CK(cudaMemcpy(stage, Y.state, (size_t) h.nv * D_ * D_ * 4, cudaMemcpyDeviceToHost));
                std::vector<float> ring((size_t) (h.conv_k - 1) * Y.ch);
                CK(cudaMemcpy(ring.data(), Y.ring, ring.size() * 4, cudaMemcpyDeviceToHost));
                const float* sf = reinterpret_cast<const float*>(stage);
                for (int c = 0; c < C; ++c) {
                    auto [j0, nkl] = split(h.nk, c, C);
                    LayerC& LCc = e.cards[c].L[l];
                    CK(cudaSetDevice(c));
                    for (int r = 0; r < ratio; ++r)
                        CK(cudaMemcpy(LCc.state + (size_t) r * nkl * D_ * D_, sf + (size_t) (r * h.nk + j0) * D_ * D_, (size_t) nkl * D_ * D_ * 4,
                                      cudaMemcpyHostToDevice));
                    // conv channels as load_gdn lists them
                    std::vector<int64_t> chans;
                    for (int64_t i = 0; i < nkl * D_; ++i) chans.push_back(j0 * D_ + i);
                    for (int64_t i = 0; i < nkl * D_; ++i) chans.push_back((h.nk + j0) * D_ + i);
                    for (int r = 0; r < ratio; ++r) for (int64_t i = 0; i < nkl * D_; ++i) chans.push_back((int64_t) (2 * h.nk) * D_ + (j0 + (int64_t) r * h.nk) * D_ + i);
                    std::vector<float> rl((size_t) (h.conv_k - 1) * LCc.ch);
                    for (int sl = 0; sl < h.conv_k - 1; ++sl)
                        for (size_t i = 0; i < chans.size(); ++i) rl[(size_t) sl * LCc.ch + i] = ring[(size_t) sl * Y.ch + chans[i]];
                    CK(cudaMemcpy(LCc.ring, rl.data(), rl.size() * 4, cudaMemcpyHostToDevice));
                }
            }
            if (l == h.ple_layer) {
                const size_t n = (size_t) (h.ple_k - 1) * h.ngram * h.HD * 4;
                CK(cudaSetDevice(own));
                CK(cudaMemcpy(stage, e.cards[own].L[l].pring, n, cudaMemcpyDeviceToHost));
                for (int c = 0; c < C; ++c) {
                    if (c == own) continue;
                    CK(cudaSetDevice(c));
                    CK(cudaMemcpy(e.cards[c].L[l].pring, stage, n, cudaMemcpyHostToDevice));
                }
            }
        }
    }
};

static Lp* lp_make(Engine& e) {
    const char* v = std::getenv("AE_LP");
    if (!v || std::atoi(v) == 0) return nullptr;
    const int cards = std::getenv("AE_LP_CARDS") ? std::max(1, std::min(e.C, std::atoi(std::getenv("AE_LP_CARDS")))) : e.C;
    Lp* lp = new Lp(e);
    if (!lp->init(cards)) { delete lp; return nullptr; }
    return lp;
}
static bool lp_run(Lp* lp, const std::vector<int>& toks, bool want_logits) { return lp && lp->run(toks, want_logits); }

}  // namespace eng
