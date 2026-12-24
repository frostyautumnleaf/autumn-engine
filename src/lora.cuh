// autumn-engine: LoRA adapters, in the GGUF format llama.cpp reads (general.type "adapter", adapter.type "lora",
// adapter.lora.alpha; for a weight W of the model the pair W.lora_a, ne [n_in, r], and W.lora_b, ne [r, n_out]).
// W x becomes W x + s B (A x), s = scale * alpha / r (scale alone when alpha is 0); several adapters add up.
//
// The weights a LoRA may change: a DeltaNet layer's attn_qkv_gate (or attn_qkv and attn_gate), ssm_beta_alpha (or
// ssm_beta and ssm_alpha) and ssm_out; an attention layer's attn_q, attn_k, attn_v and attn_output; every layer's
// router (ffn_gate_inp, ffn_gate_inp_shexp) and shared expert (ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp). Others (the routed experts,
// the indexer, the hyper-connections, the embeddings, the head) are refused. The shared expert's gate
// (ffn_gate_inp_shexp, one output) is the router's last row here.
//
// On the cards in float, split the way the weight is: a weight whose outputs are split over the cards keeps all of A
// on each card and the card's rows of B (in the card's order of its outputs); one whose inputs are split (the cards'
// partial sums added up after) keeps the card's columns of A and all of B, so each card adds B (A_c x_c) into its
// partial. The layer-split prefill runs whole layers on one card: there the whole of A and B.
#pragma once
#include "gguf.h"
#include "layer.cuh"

#include <array>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace eng {
using namespace ae;

enum LoraT { LT_QKVZ, LT_BA, LT_SSM_OUT, LT_Q, LT_K, LT_V, LT_O, LT_ROUTER, LT_SHG, LT_SHU, LT_SHD, LT_N };
static const char* const kLoraName[LT_N] = {"attn_qkv_gate", "ssm_beta_alpha", "ssm_out",        "attn_q",         "attn_k",        "attn_v",
                                            "attn_output",   "ffn_gate_inp",   "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"};

// a LoRA on one card: t = A x (the scale is in A), y += B t; A [R][K], B [N][R], float
struct LoraSlice { float* A = nullptr; float* B = nullptr; int R = 0, K = 0, N = 0; };

// y[tok][n] (+)= sum_k W[n][k] x[tok][k], a warp an output (few tokens); x2: the input is silu(x) * x2
__global__ void k_lora_gemv(const float* X, const float* X2, int ldx, const float* W, int K, float* Y, int ldy, int N, int acc, const int* nbp) {
    const int tok = blockIdx.y;
    if (nbp && tok >= *nbp) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = blockIdx.x * 8 + warp;
    if (n >= N) return;
    const float* x = X + (size_t) tok * ldx;
    const float* x2 = X2 ? X2 + (size_t) tok * ldx : nullptr;
    const float* w = W + (size_t) n * K;
    float s = 0.f;
    for (int k = lane; k < K; k += 32) {
        float v = x[k];
        if (x2) v = v / (1.f + expf(-v)) * x2[k];
        s += w[k] * v;
    }
    s = warp_sum(s);
    if (lane == 0) {
        float* y = Y + (size_t) tok * ldy + n;
        *y = acc ? *y + s : s;
    }
}

// the same for many tokens: tiles of 64 tokens x 64 outputs, k in steps of 16 through shared memory, 4 x 4 a thread
__global__ __launch_bounds__(256) void k_lora_tile(const float* X, const float* X2, int ldx, const float* W, int K, float* Y, int ldy, int M, int N,
                                                   int acc, const int* nbp) {
    const int Mv = nbp ? min(M, *nbp) : M;
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    if (m0 >= Mv) return;
    __shared__ float xs[16][68], ws[16][68];
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    float a[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int i = threadIdx.x; i < 1024; i += 256) {
            const int r = i >> 4, kk = i & 15, m = m0 + r, k = k0 + kk, n = n0 + r;
            float v = 0.f;
            if (m < Mv && k < K) {
                v = X[(size_t) m * ldx + k];
                if (X2) v = v / (1.f + expf(-v)) * X2[(size_t) m * ldx + k];
            }
            xs[kk][r] = v;
            ws[kk][r] = (n < N && k < K) ? W[(size_t) n * K + k] : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float xv[4], wv[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { xv[i] = xs[kk][ty * 4 + i]; wv[i] = ws[kk][tx * 4 + i]; }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) a[i][j] += xv[i] * wv[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int m = m0 + ty * 4 + i, n = n0 + tx * 4 + j;
            if (m < Mv && n < N) {
                float* y = Y + (size_t) m * ldy + n;
                *y = acc ? *y + a[i][j] : a[i][j];
            }
        }
}

static void lora_mm(const float* X, const float* X2, int ldx, const float* W, int K, float* Y, int ldy, int M, int N, int acc, const int* nbp, cudaStream_t s) {
    if (M <= 8) k_lora_gemv<<<dim3((N + 7) / 8, M), 256, 0, s>>>(X, X2, ldx, W, K, Y, ldy, N, acc, nbp);
    else k_lora_tile<<<dim3((N + 63) / 64, (M + 63) / 64), 256, 0, s>>>(X, X2, ldx, W, K, Y, ldy, M, N, acc, nbp);
}
// y (+)= B (A x) for M tokens (nbp: how many, on the card); t: room for M x R floats
static void lora_apply(const LoraSlice& S, const float* x, const float* x2, int ldx, float* y, int ldy, int M, const int* nbp, float* t, cudaStream_t s) {
    if (!S.A) return;
    lora_mm(x, x2, ldx, S.A, S.K, t, S.R, M, S.R, 0, nbp, s);
    lora_mm(t, nullptr, S.R, S.B, S.R, y, ldy, M, S.N, 1, nbp, s);
}

// a weight's LoRA over its whole shape, every adapter's ranks one after the other: A [R][K] with each adapter's
// scale in it, B [N][R] (an adapter of a part of the weight, as attn_gate of attn_qkv_gate, has zeros in the rest)
struct LoraFull { std::vector<float> A, B; int R = 0, K = 0, N = 0; };

struct Lora {
    struct Spec { std::string path; float scale = 1.f; };
    std::vector<Spec> specs;
    std::vector<std::array<LoraFull, LT_N>> L;   // by layer
    int Rmax = 0, pairs = 0;
    std::string summary;

    // the weight's whole shape: outputs N, inputs K
    template <class H> static void shape(const H& h, int t, int& N, int& K) {
        const int qkv = (2 * h.nk + h.nv) * h.sd;
        switch (t) {
            case LT_QKVZ: N = qkv + h.nv * h.sd; K = h.E; break;
            case LT_BA: N = 2 * h.nv; K = h.E; break;
            case LT_SSM_OUT: N = h.E; K = h.nv * h.sd; break;
            case LT_Q: N = h.n_head * 2 * h.hd; K = h.E; break;
            case LT_K: case LT_V: N = h.n_kv * h.hd; K = h.E; break;
            case LT_O: N = h.E; K = h.n_head * h.hd; break;
            case LT_ROUTER: N = h.n_expert + 1; K = h.E; break;   // the router's rows and the shared expert's gate
            case LT_SHG: case LT_SHU: N = h.ff_sh; K = h.E; break;
            default: N = h.E; K = h.ff_sh; break;   // LT_SHD
        }
    }
    // a LoRA's weight name (after "blk.N.", before ".weight"): its target and the rows of the target it covers
    template <class H> static bool target(const H& h, const std::string& w, int& t, int& r0, int& nr) {
        const int qkv = (2 * h.nk + h.nv) * h.sd;
        int N, K;
        auto set = [&](int tt, int a, int n) { t = tt; r0 = a; nr = n; return true; };
        if (w == "ffn_gate_inp") return set(LT_ROUTER, 0, h.n_expert);
        if (w == "ffn_gate_inp_shexp") return set(LT_ROUTER, h.n_expert, 1);
        for (int i = 0; i < LT_N; ++i) if (w == kLoraName[i]) { shape(h, i, N, K); return set(i, 0, N); }
        if (w == "attn_qkv") return set(LT_QKVZ, 0, qkv);
        if (w == "attn_gate") return set(LT_QKVZ, qkv, h.nv * h.sd);
        if (w == "ssm_beta") return set(LT_BA, 0, h.nv);
        if (w == "ssm_alpha") return set(LT_BA, h.nv, h.nv);
        return false;
    }

    template <class H> bool load(const H& h, std::string& err) {
        struct Piece { int r0, nr, r; std::vector<float> A, B; };   // A [r][K] scaled, B [nr][r]
        std::vector<std::array<std::vector<Piece>, LT_N>> pc(h.n_layer);
        std::string desc;
        int skipped = 0;
        for (const Spec& sp : specs) {
            std::unique_ptr<Model> f;
            try { f = std::make_unique<Model>(sp.path); } catch (const std::exception& e) { err = sp.path + ": " + e.what(); return false; }
            if (f->s("general.type") != "adapter" || f->s("adapter.type") != "lora") { err = sp.path + ": not a LoRA adapter (general.type adapter, adapter.type lora)"; return false; }
            const double alpha = f->f("adapter.lora.alpha", 0.0);
            int n = 0, rank = 0;
            for (const Tensor& ta : f->tensors) {
                const std::string& name = ta.name;
                const std::string suf = ".weight.lora_a";
                if (name.size() <= suf.size() || name.compare(name.size() - suf.size(), suf.size(), suf) != 0) {
                    if (name.size() > 7 && name.compare(name.size() - 7, 7, ".lora_b") == 0) continue;
                    err = sp.path + ": " + name + " is not a LoRA tensor (.weight.lora_a / .weight.lora_b)";
                    return false;
                }
                const std::string base = name.substr(0, name.size() - suf.size());
                const Tensor* tb = f->find(base + ".weight.lora_b");
                if (!tb) { err = sp.path + ": " + base + " has lora_a without lora_b"; return false; }
                int l = -1, pos = 0;
                if (std::sscanf(base.c_str(), "blk.%d.%n", &l, &pos) != 1 || pos <= 0) { err = sp.path + ": a LoRA on " + base + " (only the layers' weights)"; return false; }
                if (l >= h.n_layer) { ++skipped; continue; }   // the MTP block's: the draft model's own, left as it is
                const std::string w = base.substr((size_t) pos);
                int t, r0, nr;
                if (!target(h, w, t, r0, nr)) { err = sp.path + ": a LoRA on " + base + ", which this engine does not take"; return false; }
                const bool gdn = t == LT_QKVZ || t == LT_BA || t == LT_SSM_OUT, att = t == LT_Q || t == LT_K || t == LT_V || t == LT_O;
                if ((gdn && h.attn[l]) || (att && !h.attn[l])) { err = sp.path + ": " + base + " is not a weight of layer " + std::to_string(l); return false; }
                int N, K;
                shape(h, t, N, K);
                auto ne1 = [](const Tensor& x) { return x.ne.size() > 1 ? x.ne[1] : (int64_t) 1; };
                if (ta.ne.size() > 2 || tb->ne.size() > 2 || ta.ne[0] != K || ne1(*tb) != nr || ne1(ta) != tb->ne[0]) {
                    err = sp.path + ": " + base + ": lora_a [" + std::to_string(ta.ne[0]) + ", " + std::to_string(ne1(ta)) + "], lora_b [" + std::to_string(tb->ne[0]) +
                          ", " + std::to_string(ne1(*tb)) + "] do not fit the weight's " + std::to_string(K) + " inputs and " + std::to_string(nr) +
                          " outputs (another base model?)";
                    return false;
                }
                const int r = (int) ne1(ta);
                const float s = sp.scale * (float) (alpha != 0.0 ? alpha / r : 1.0);
                Piece p{r0, nr, r, std::vector<float>((size_t) r * K), std::vector<float>((size_t) nr * r)};
                for (int i = 0; i < r; ++i) dequant_row(ta, i, p.A.data() + (size_t) i * K);
                for (float& v : p.A) v *= s;
                for (int i = 0; i < nr; ++i) dequant_row(*tb, i, p.B.data() + (size_t) i * r);
                pc[l][t].push_back(std::move(p));
                ++n;
                rank = std::max(rank, r);
            }
            char b[256];
            std::snprintf(b, sizeof b, "%s%s (scale %g, alpha %g, rank %d, %d weights)", desc.empty() ? "" : "; ", sp.path.substr(sp.path.find_last_of('/') + 1).c_str(),
                          sp.scale, alpha, rank, n);
            desc += b;
        }
        L.assign(h.n_layer, {});
        Rmax = pairs = 0;
        for (int l = 0; l < h.n_layer; ++l)
            for (int t = 0; t < LT_N; ++t) {
                auto& ps = pc[l][t];
                if (ps.empty()) continue;
                LoraFull& F = L[l][t];
                shape(h, t, F.N, F.K);
                for (auto& p : ps) F.R += p.r;
                F.A.assign((size_t) F.R * F.K, 0.f);
                F.B.assign((size_t) F.N * F.R, 0.f);
                int c0 = 0;
                for (auto& p : ps) {
                    std::copy(p.A.begin(), p.A.end(), F.A.begin() + (size_t) c0 * F.K);
                    for (int i = 0; i < p.nr; ++i)
                        for (int j = 0; j < p.r; ++j) F.B[(size_t) (p.r0 + i) * F.R + c0 + j] = p.B[(size_t) i * p.r + j];
                    c0 += p.r;
                }
                if (F.R > 2048) {   // the layer-split prefill's scratch holds 8,192 floats a token
                    err = "the LoRAs on blk." + std::to_string(l) + "." + kLoraName[t] + " add up to rank " + std::to_string(F.R) + ", more than 2,048";
                    return false;
                }
                Rmax = std::max(Rmax, F.R);
                ++pairs;
            }
        summary = "LoRA " + desc + ": " + std::to_string(pairs) + " weights changed" + (skipped ? ", " + std::to_string(skipped) + " of the MTP block's left out" : "");
        return true;
    }
};

}  // namespace eng
