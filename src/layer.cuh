// autumn-engine: the Qwen4 (qwen4exp) layer math for one decode token, as kernels.
//
// What a layer does (llama.cpp src/models/qwen4exp.cpp is the reference; the order of operations follows it):
//   the residual is HC parallel streams of n_embd (hyper-connections); a "mix" turns them into one input:
//     xn = per-stream RMS norm * gamma;  lo = silu(W_down xn / HC);  inject = W_inject xn / HC;  gate = W_up lo
//     mixed = mean over streams of xn * sigmoid(gate)
//   the block (gated DeltaNet, or gated attention with the QSA indexer, then the MoE) reads `mixed`, and its output b
//   goes back into every stream: res_s += 2 sigmoid(inject_s) * b.
#pragma once
#include "kernels.cuh"

namespace ae {

// what a token's graph reads that changes from token to token (copied to the card at the start of the graph)
struct Step {
    int pos;          // the token's position
    int n_pool;       // complete blocks of kpool positions, this token included
    int dense;        // 1: every complete block is attended (n_pool <= top_k / kpool); 0: the indexer picks them
    int n_local[4];   // positions each card holds in its part of every attention layer's KV cache, this token included
};

__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float silu_f(float x) { return x / (1.f + expf(-x)); }

// a sum over the block (blockDim.x a multiple of 32); every thread gets the same bits
__device__ float block_sum(float v) {
    __shared__ float sh[32];
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = (int) (blockDim.x >> 5);
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < nw; ++i) r += sh[i];
    return r;
}

// ---- the residual streams ------------------------------------------------------------------------------------------

// every stream starts as the token's embedding
__global__ void k_embed(const float* emb, float* res, int E, int HC) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < E * HC) res[i] = emb[i % E];
}

// RMS norm of each group of n (one block a group): y = x / sqrt(mean x^2 + eps) * w[g*w_stride + i]
__global__ void k_rms(const float* x, const float* w, int w_stride, float* y, int n, float eps) {
    const float* xg = x + (size_t) blockIdx.x * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xg[i] * xg[i];
    ss = block_sum(ss);
    const float r = 1.f / sqrtf(ss / (float) n + eps);
    const float* wg = w ? w + (size_t) blockIdx.x * w_stride : nullptr;
    float* yg = y + (size_t) blockIdx.x * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) yg[i] = wg ? (xg[i] * r) * wg[i] : xg[i] * r;
}

// The pending combine of the block before, then the RMS norm of each stream (one block a stream): res_s += b * 2
// sigmoid(inject_s / HC), xn_s = rms(res_s) * w_s.  b null: the norm only.
__global__ void k_combine_rms(float* res, const float* inject_raw, float inv, const float* b, const float* w, float* xn, int E, float eps) {
    const int s = blockIdx.x;
    float* xg = res + (size_t) s * E;
    float ss = 0.f;
    if (b) {
        const float wt = 2.f * sigm(inject_raw[s] * inv);
        for (int i = threadIdx.x; i < E; i += blockDim.x) { const float r = xg[i] + b[i] * wt; xg[i] = r; ss += r * r; }
    } else {
        for (int i = threadIdx.x; i < E; i += blockDim.x) ss += xg[i] * xg[i];
    }
    ss = block_sum(ss);
    const float r = 1.f / sqrtf(ss / (float) E + eps);
    const float* wg = w + (size_t) s * E;
    float* yg = xn + (size_t) s * E;
    for (int i = threadIdx.x; i < E; i += blockDim.x) yg[i] = (xg[i] * r) * wg[i];
}

// mixed = (sum over streams of xn * sigmoid(gate)) / HC
__global__ void k_hc_mix(const float* xn, const float* gate, int E, int HC, float inv, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= E) return;
    float acc = xn[i] * sigm(gate[i]);
    for (int s = 1; s < HC; ++s) acc += xn[(size_t) s * E + i] * sigm(gate[(size_t) s * E + i]);
    out[i] = acc * inv;
}

// res_s += b * 2 sigmoid(inject_s / HC) (where no norm follows at once: before the PLE layer)
__global__ void k_hc_combine(float* res, const float* inject_raw, float inv, const float* b, int E, int HC) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= E * HC) return;
    const float w = 2.f * sigm(inject_raw[idx / E] * inv);
    res[idx] = res[idx] + b[idx % E] * w;
}

// ---- PLE: the n-gram hash embedding of one layer ------------------------------------------------------------------

// one block per stream s: key_s and the residual stream normed, their dot / sqrt(E) gives a gate; gated = value * gate
__global__ void k_ple_gate(const float* key, const float* value, const float* res, const float* wk, const float* wq, float* gated,
                           int E, float eps) {
    const int s = blockIdx.x;
    const float* k = key + (size_t) s * E;
    const float* q = res + (size_t) s * E;
    float sk = 0.f, sq = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) { sk += k[i] * k[i]; sq += q[i] * q[i]; }
    sk = block_sum(sk);
    sq = block_sum(sq);
    const float rk = 1.f / sqrtf(sk / (float) E + eps), rq = 1.f / sqrtf(sq / (float) E + eps);
    float d = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) d += ((k[i] * rk) * wk[(size_t) s * E + i]) * ((q[i] * rq) * wq[(size_t) s * E + i]);
    d = block_sum(d) * (1.f / sqrtf((float) E));
    const float mag = sqrtf(fmaxf(fabsf(d), 1e-6f));
    const float sg = d > 0.f ? 1.f : d < 0.f ? -1.f : 0.f;
    const float g = sigm(sg * mag);
    for (int i = threadIdx.x; i < E; i += blockDim.x) gated[(size_t) s * E + i] = value[i] * g;
}

// one block per stream: x = rms(gated_s) * w_conv; a depthwise causal conv over the last (K-1)*dil tokens' x, dilated
// by dil; res += gated + silu(conv). The history is a ring of `hist` slots of HC*E, slot = position % hist.
__global__ void k_ple_conv(const float* gated, const float* wc, const void* cw, int cw_f16, float* ring, int hist, float* res, int E,
                           int HC, int K, int dil, const Step* st, float eps) {
    const int s = blockIdx.x, HD = E * HC, t = st->pos;
    const float* g = gated + (size_t) s * E;
    float ss = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) ss += g[i] * g[i];
    ss = block_sum(ss);
    const float r = 1.f / sqrtf(ss / (float) E + eps);
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const int c = s * E + i;
        const float x = (g[i] * r) * wc[c];
        float acc = 0.f;
        for (int k = 0; k < K; ++k) {
            const int back = (K - 1 - k) * dil;
            const float xv = back == 0 ? x : (t - back < 0 ? 0.f : ring[(size_t) ((t - back) % hist) * HD + c]);
            const float w = cw_f16 ? __half2float(reinterpret_cast<const __half*>(cw)[(size_t) c * K + k]) : reinterpret_cast<const float*>(cw)[(size_t) c * K + k];
            acc += w * xv;
        }
        ring[(size_t) (t % hist) * HD + c] = x;   // slot t % hist held t - hist, read above
        res[c] = res[c] + (g[i] + silu_f(acc));
    }
}

// ---- gated DeltaNet (the recurrent layers) -------------------------------------------------------------------------

// conv over the last K inputs of each channel (a ring of K-1 slots), then silu
__global__ void k_gdn_conv(const float* x, const float* cw, float* ring, float* out, int ch, int K, const Step* st) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    const int t = st->pos, H = K - 1;
    float acc = 0.f;
    for (int k = 0; k < K; ++k) {
        const int back = K - 1 - k;
        const float xv = back == 0 ? x[c] : (t - back < 0 ? 0.f : ring[(size_t) ((t - back) % H) * ch + c]);
        acc += cw[(size_t) c * K + k] * xv;
    }
    ring[(size_t) (t % H) * ch + c] = x[c];
    out[c] = silu_f(acc);
}

// One block per (local) value head, 8 warps. conv: [q (nk heads) | k (nk) | v (nv)] x 128; value head h reads key head
// h % nk. q and k are L2-normed; the state M (128 x 128, row j = what value j keeps) decays by exp(g), learns
// delta = (v - M k) * beta, and is read with q / sqrt(128). The output is RMS-normed, times the norm weight and
// sigmoid(z).
__global__ void __launch_bounds__(256) k_gdn_step(const float* conv, const float* z, const float* beta_raw, const float* alpha_raw,
                                                  const float* dt_bias, const float* A, const float* norm_w, float* state, float* out,
                                                  int nk, int nv, float eps) {
    constexpr int D = 128;
    const int h = blockIdx.x, kh = h % nk;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ __align__(16) float qs[D], ks[D];
    __shared__ float os[D];
    const float* q = conv + (size_t) kh * D;
    const float* k = conv + (size_t) (nk + kh) * D;
    const float* v = conv + (size_t) (2 * nk) * D + (size_t) h * D;
    const float qv = threadIdx.x < D ? q[threadIdx.x] : 0.f, kv = threadIdx.x < D ? k[threadIdx.x] : 0.f;
    const float sq = block_sum(qv * qv), sk = block_sum(kv * kv);
    // L2 norm as ggml forms it: rms_norm(x, eps/n) / sqrt(n)
    const float inv_sqrt_d = 1.f / sqrtf((float) D);
    const float rq = 1.f / sqrtf(sq / (float) D + eps / (float) D), rk = 1.f / sqrtf(sk / (float) D + eps / (float) D);
    if (threadIdx.x < D) { qs[threadIdx.x] = (qv * rq) * inv_sqrt_d; ks[threadIdx.x] = (kv * rk) * inv_sqrt_d; }
    __syncthreads();
    const float beta = sigm(beta_raw[h]);
    const float a = alpha_raw[h] + dt_bias[h];
    const float sp = a > 20.f ? a : log1pf(expf(a));
    const float decay = expf(sp * A[h]);
    const float4 kk = reinterpret_cast<const float4*>(ks)[lane], qq = reinterpret_cast<const float4*>(qs)[lane];
    float* S = state + (size_t) h * D * D;
    for (int j = warp; j < D; j += 8) {
        float4 m = reinterpret_cast<float4*>(S + (size_t) j * D)[lane];
        m.x *= decay; m.y *= decay; m.z *= decay; m.w *= decay;
        const float dk = warp_sum(m.x * kk.x + m.y * kk.y + m.z * kk.z + m.w * kk.w);
        const float delta = (v[j] - dk) * beta;
        m.x += kk.x * delta; m.y += kk.y * delta; m.z += kk.z * delta; m.w += kk.w * delta;
        const float o = warp_sum(m.x * qq.x + m.y * qq.y + m.z * qq.z + m.w * qq.w);
        reinterpret_cast<float4*>(S + (size_t) j * D)[lane] = m;
        if (lane == 0) os[j] = o * inv_sqrt_d;
    }
    __syncthreads();
    const float o = threadIdx.x < D ? os[threadIdx.x] : 0.f;
    const float ss = block_sum(o * o);
    const float r = 1.f / sqrtf(ss / (float) D + eps);
    if (threadIdx.x < D) out[(size_t) h * D + threadIdx.x] = ((o * r) * norm_w[threadIdx.x]) * sigm(z[(size_t) h * D + threadIdx.x]);
}

// ---- gated attention with the QSA indexer --------------------------------------------------------------------------

// per head (one block): y = rms(x) * w, then NEOX rope of the first n_rot values at position p (pos_mode 0: the token's
// position; 1: the first position of its block of kpool). theta_i = p * theta_scale^i, multiplied up as ggml does.
__global__ void k_norm_rope(const float* src, int src_stride, float* dst, int hd, const float* w, const Step* st, int pos_mode, int kpool,
                            int n_rot, float theta_scale, float eps) {
    __shared__ float y[512];
    const float* x = src + (size_t) blockIdx.x * src_stride;
    float ss = 0.f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) ss += x[i] * x[i];
    ss = block_sum(ss);
    const float r = 1.f / sqrtf(ss / (float) hd + eps);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) y[i] = (x[i] * r) * w[i];
    __syncthreads();
    const int p = pos_mode == 0 ? st->pos : (st->pos / kpool) * kpool;
    const int half = n_rot / 2;
    float* d = dst + (size_t) blockIdx.x * hd;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        if (i < half) {
            float theta = (float) p;
            for (int k = 0; k < i; ++k) theta *= theta_scale;
            const float c = cosf(theta), s = sinf(theta);
            const float x0 = y[i], x1 = y[i + half];
            d[i] = x0 * c - x1 * s;
            d[i + half] = x0 * s + x1 * c;
        } else if (i >= n_rot) {
            d[i] = y[i];
        }
    }
}

// the token's K and V into the KV cache of the card that holds its block (block b = pos / kpool lives on card b % C,
// at local slot (b / C) * kpool + pos % kpool)
__global__ void k_kv_write(const float* k, const float* v, __half* K, __half* V, const Step* st, int card, int C, int kpool, int n) {
    const int b = st->pos / kpool;
    if (b % C != card) return;
    const size_t slot = (size_t) (b / C) * kpool + st->pos % kpool;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        K[slot * n + i] = __float2half(k[i]);
        V[slot * n + i] = __float2half(v[i]);
    }
}

// The indexer key (128 threads, one block): the raw key goes into the open block's slot (fp16, as the cache holds it);
// when the token completes the block, the block's pooled key is the mean of its raw keys, RMS-normed, roped to the
// block's first position, stored fp16.
__global__ void k_idx_pool(const float* ik, __half* raw, __half* pooled, const float* w, const Step* st, int kpool, int n_rot,
                           float theta_scale, float eps) {
    constexpr int D = 128;
    __shared__ float y[D];
    const int t = threadIdx.x, pos = st->pos;
    raw[(size_t) (pos % kpool) * D + t] = __float2half(ik[t]);
    if (pos % kpool != kpool - 1) return;
    float s = __half2float(raw[t]);
    for (int m = 1; m < kpool; ++m) s += __half2float(raw[(size_t) m * D + t]);
    s *= 1.f / (float) kpool;
    const float ss = block_sum(s * s);
    const float r = 1.f / sqrtf(ss / (float) D + eps);
    y[t] = (s * r) * w[t];
    __syncthreads();
    const int p = (pos / kpool) * kpool, half = n_rot / 2;
    float o = y[t];
    if (t < n_rot) {
        const int i = t < half ? t : t - half;
        float theta = (float) p;
        for (int k = 0; k < i; ++k) theta *= theta_scale;
        const float c = cosf(theta), sn = sinf(theta);
        o = t < half ? y[t] * c - y[t + half] * sn : y[t - half] * sn + y[t] * c;
    }
    pooled[(size_t) (pos / kpool) * D + t] = __float2half(o);
}

// score of every complete block: sum over the indexer heads of relu(q_h . pooled_b) * w (only when the indexer picks)
__global__ void k_idx_score(const float* q, int n_h, const __half* pooled, const Step* st, float w, float* score) {
    if (st->dense) return;
    __shared__ __align__(16) float qs[8 * 128];
    for (int i = threadIdx.x; i < n_h * 128; i += blockDim.x) qs[i] = q[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const int n = st->n_pool;
    for (int b = blockIdx.x * nw + warp; b < n; b += gridDim.x * nw) {
        const uint2 raw = reinterpret_cast<const uint2*>(pooled + (size_t) b * 128)[lane];
        const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x)), k23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        float sc = 0.f;
        for (int h = 0; h < n_h; ++h) {
            const float4 qq = reinterpret_cast<const float4*>(qs + h * 128)[lane];
            const float d = warp_sum(k01.x * qq.x + k01.y * qq.y + k23.x * qq.z + k23.y * qq.w);
            sc += fmaxf(d, 0.f) * w;
        }
        if (lane == 0) score[b] = sc;
    }
}

// exclusive prefix sum over the block (1024 threads), returning this thread's offset and the total
__device__ int block_scan(int v, int* total) {
    __shared__ int ws[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = (int) (blockDim.x >> 5);
    int x = v;
    for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    __syncthreads();
    if (lane == 31) ws[warp] = x;
    __syncthreads();
    int before = 0, all = 0;
    for (int i = 0; i < nw; ++i) { if (i < warp) before += ws[i]; all += ws[i]; }
    *total = all;
    return before + x - v;
}

// The positions this card attends (one block of 1024 threads). Dense: nothing to do (the attention reads the card's
// first n_local slots). Otherwise the top `n_top` blocks by score (ties: the lower block first), then this card's share:
// its picked blocks' slots in order, then the open block's positions if that block is on this card.
__global__ void __launch_bounds__(1024) k_idx_select(const float* score, const Step* st, int card, int C, int kpool, int n_top,
                                                     int* slots, int* n_slots) {
    if (st->dense) return;
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix_s, need_s;
    const int n = st->n_pool;
    const unsigned* bits = reinterpret_cast<const unsigned*>(score);   // the scores are >= 0: their bits sort as they do
    // radix select of the n_top-th largest value, 8 bits at a time from the top
    unsigned prefix = 0, mask = 0, need = (unsigned) n_top;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const unsigned b = bits[i];
            if ((b & mask) == prefix) atomicAdd(&hist[(b >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned acc = 0;
            int d = 255;
            for (; d > 0; --d) { if (acc + hist[d] >= need) break; acc += hist[d]; }
            prefix_s = prefix | ((unsigned) d << shift);
            need_s = need - acc;
        }
        __syncthreads();
        prefix = prefix_s; need = need_s; mask |= 255u << shift;
        __syncthreads();
    }
    // prefix: the threshold value's bits; need: how many blocks equal to it are taken (the lowest first)
    const int per = (n + (int) blockDim.x - 1) / (int) blockDim.x, i0 = threadIdx.x * per, i1 = min(n, i0 + per);
    int eq = 0;
    for (int i = i0; i < i1; ++i) eq += bits[i] == prefix;
    int tot;
    const int eq_before = block_scan(eq, &tot);
    // this card's picks in block order: blocks above the threshold, and the first `need` equal ones
    int mine = 0, e = eq_before;
    for (int i = i0; i < i1; ++i) {
        const bool pick = bits[i] > prefix || (bits[i] == prefix && (unsigned) e++ < need);
        if (pick && i % C == card) ++mine;
    }
    const int off = block_scan(mine, &tot);
    e = eq_before;
    int w = off * kpool;
    for (int i = i0; i < i1; ++i) {
        const bool pick = bits[i] > prefix || (bits[i] == prefix && (unsigned) e++ < need);
        if (pick && i % C == card)
            for (int r = 0; r < kpool; ++r) slots[w++] = (i / C) * kpool + r;
    }
    if (threadIdx.x == 0) {
        int cnt = tot * kpool;
        const int pos = st->pos, ob = pos / kpool;
        if ((pos + 1) % kpool != 0 && ob % C == card)   // the open block: its positions up to this token
            for (int r = 0; r <= pos % kpool; ++r) slots[cnt++] = (ob / C) * kpool + r;
        *n_slots = cnt;
    }
}

// Attention partials over this card's attended slots (dense: its first n_local slots; else the picked list), the same
// lean kernel as attn_decode_partial2 with the chunk worked out from the count on the card: grid (chunks, n_kv).
template <int G, int HG>
__global__ void __launch_bounds__(256) attn_qsa_partial(const __half* __restrict__ K, const __half* __restrict__ V, const float* __restrict__ q,
                                                        const Step* st, int card, const int* __restrict__ slots, const int* n_slots, int n_kv,
                                                        float scale, float* __restrict__ part) {
    constexpr int NG = G / HG, WPG = 8 / NG, HP = HG <= 4 ? 4 : HG <= 8 ? 8 : 16, B = HP == 4 ? 2 : HP == 8 ? 3 : 4;
    static_assert(G % HG == 0 && 8 % (G / HG) == 0, "the head groups must split the 8 warps evenly");
    const bool dense = st->dense;
    const int n = dense ? st->n_local[card] : *n_slots;
    const int chunk = (n + (int) gridDim.x - 1) / (int) gridDim.x;
    const int c = blockIdx.x, kvh = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int hg = warp % NG, wi = warp / NG;
    __shared__ __align__(16) float qs[G][ATT_HD];
    __shared__ float wm[8][HG], wl[8][HG];
    __shared__ float wacc[8][ATT_HD];
    for (int i = threadIdx.x; i < G * ATT_HD; i += blockDim.x) qs[i / ATT_HD][i % ATT_HD] = q[(size_t) (kvh * G + i / ATT_HD) * ATT_HD + i % ATT_HD];
    __syncthreads();
    auto owner = [](int j) { int l = 0;
#pragma unroll
        for (int k = 0; k < B; ++k) l |= ((j >> (B - 1 - k)) & 1) << (4 - k);
        return l; };
    auto slot = [&](int t) { return dense ? t : slots[t]; };
    float m_own = -1e30f, l_own = 0.f;
    float acc[HG][8];
#pragma unroll
    for (int j = 0; j < HG; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[j][i] = 0.f;
    const int start = c * chunk, end = min(n, start + chunk);
    uint4 kn = make_uint4(0, 0, 0, 0), vn = kn;
    if (start + wi < end) {
        const size_t s0 = (size_t) slot(start + wi);
        kn = __ldg(reinterpret_cast<const uint4*>(K + (s0 * n_kv + kvh) * ATT_HD + lane * 8));
        vn = __ldg(reinterpret_cast<const uint4*>(V + (s0 * n_kv + kvh) * ATT_HD + lane * 8));
    }
    for (int t = start + wi; t < end; t += WPG) {
        const uint4 kv = kn, vv = vn;
        if (t + WPG < end) {
            const size_t s1 = (size_t) slot(t + WPG);
            kn = __ldg(reinterpret_cast<const uint4*>(K + (s1 * n_kv + kvh) * ATT_HD + lane * 8));
            vn = __ldg(reinterpret_cast<const uint4*>(V + (s1 * n_kv + kvh) * ATT_HD + lane * 8));
        }
        const __half2* k2 = reinterpret_cast<const __half2*>(&kv);
        const __half2* v2 = reinterpret_cast<const __half2*>(&vv);
        float kf[8], vf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 a = __half22float2(k2[j]), b = __half22float2(v2[j]);
            kf[2 * j] = a.x; kf[2 * j + 1] = a.y; vf[2 * j] = b.x; vf[2 * j + 1] = b.y;
        }
        float sc[HP];
#pragma unroll
        for (int j = 0; j < HP; ++j) {
            float d = 0.f;
            if (j < HG) {
                const float4* qq = reinterpret_cast<const float4*>(&qs[hg * HG + j][lane * 8]);
                float4 q0 = qq[0], q1 = qq[1];
                d = kf[0] * q0.x + kf[1] * q0.y + kf[2] * q0.z + kf[3] * q0.w + kf[4] * q1.x + kf[5] * q1.y + kf[6] * q1.z + kf[7] * q1.w;
            }
            sc[j] = d;
        }
#pragma unroll
        for (int nn = HP, off = 16; nn > 1; nn >>= 1, off >>= 1) {
            const bool up = lane & off;
#pragma unroll
            for (int i = 0; i < nn / 2; ++i) {
                float send = up ? sc[i] : sc[i + nn / 2], keep = up ? sc[i + nn / 2] : sc[i];
                sc[i] = keep + __shfl_xor_sync(0xffffffffu, send, off);
            }
        }
#pragma unroll
        for (int off = 16 / HP; off > 0; off >>= 1) sc[0] += __shfl_xor_sync(0xffffffffu, sc[0], off);
        const float s = sc[0] * scale;
        const float mn = fmaxf(m_own, s);
        const float a = expf(m_own - mn), p = expf(s - mn);
        l_own = l_own * a + p;
        m_own = mn;
#pragma unroll
        for (int j = 0; j < HG; ++j) {
            const float aj = __shfl_sync(0xffffffffu, a, owner(j)), pj = __shfl_sync(0xffffffffu, p, owner(j));
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[j][i] = acc[j][i] * aj + pj * vf[i];
        }
    }
    for (int j = 0; j < HG; ++j) {
        const float mj = __shfl_sync(0xffffffffu, m_own, owner(j)), lj = __shfl_sync(0xffffffffu, l_own, owner(j));
        if (lane == 0) { wm[warp][j] = mj; wl[warp][j] = lj; }
#pragma unroll
        for (int i = 0; i < 8; ++i) wacc[warp][lane * 8 + i] = acc[j][i];
        __syncthreads();
        for (int idx = threadIdx.x; idx < NG * ATT_HD; idx += blockDim.x) {
            const int g2 = idx / ATT_HD, i = idx % ATT_HD;
            float M = -1e30f;
            for (int w = g2; w < 8; w += NG) M = fmaxf(M, wm[w][j]);
            float sum = 0.f;
            for (int w = g2; w < 8; w += NG) sum += wacc[w][i] * expf(wm[w][j] - M);
            part[((size_t) (c * n_kv * G) + kvh * G + g2 * HG + j) * (ATT_HD + 2) + 2 + i] = sum;
        }
        if (threadIdx.x < NG) {
            const int g2 = threadIdx.x;
            float M = -1e30f, L = 0.f;
            for (int w = g2; w < 8; w += NG) M = fmaxf(M, wm[w][j]);
            for (int w = g2; w < 8; w += NG) L += wl[w][j] * expf(wm[w][j] - M);
            float* o = part + ((size_t) (c * n_kv * G) + kvh * G + g2 * HG + j) * (ATT_HD + 2);
            o[0] = M; o[1] = L;
        }
        __syncthreads();
    }
}

// attention output times sigmoid of the gate (the second half of each head's 2*hd rows of attn_q)
__global__ void k_attn_gate(const float* att, const float* qg, int hd, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int h = i / hd, j = i % hd;
    out[i] = att[i] * sigm(qg[(size_t) h * 2 * hd + hd + j]);
}

// ---- the MoE ---------------------------------------------------------------------------------------------------

// the larger of two (value, expert) pairs: ties go to the lower expert
__device__ __forceinline__ void warp_argmax(float& v, int& i) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, i, o);
        if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
    }
}

// The router (one block of 256 threads): the top k of n logits (ties: the lower expert), their weights the softmax over
// the k (the softmax over all n, renormalised over the k, is the same); then this card's slot of each picked expert, or
// -1 (place: owner << 24 | slot on the owner), and whether the CPU (owner 3) holds any, so it joins the all-reduce.
// Each warp takes its top k of n/8 logits, then warp 0 the top k of those 8k.
__global__ void __launch_bounds__(256) k_route(const float* logits, int n, int k, int* ids, float* weights, const int* place, int card,
                                               int* lids, int* cpu_need) {
    __shared__ float cv[8 * 16];
    __shared__ int ci[8 * 16];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int span = (n + 7) / 8, e0 = warp * span, e1 = min(n, e0 + span);
    float v[4]; int vi[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int e = e0 + lane + 32 * r;
        vi[r] = e;
        v[r] = e < e1 ? logits[e] : -INFINITY;
    }
    for (int j = 0; j < k; ++j) {
        float bv = -INFINITY; int bi = 0x7fffffff;
#pragma unroll
        for (int r = 0; r < 4; ++r) if (v[r] > bv || (v[r] == bv && vi[r] < bi)) { bv = v[r]; bi = vi[r]; }
        warp_argmax(bv, bi);
#pragma unroll
        for (int r = 0; r < 4; ++r) if (vi[r] == bi) v[r] = -INFINITY;
        if (lane == 0) { cv[warp * k + j] = bv; ci[warp * k + j] = bi; }
    }
    __syncthreads();
    if (warp != 0) return;
    float c[3]; int cidx[3];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        const int s = lane + 32 * r;
        c[r] = s < 8 * k ? cv[s] : -INFINITY;
        cidx[r] = s < 8 * k ? ci[s] : 0x7fffffff;
    }
    int my_id = -1;
    float my_l = 0.f, top = 0.f;
    for (int j = 0; j < k; ++j) {
        float bv = -INFINITY; int bi = 0x7fffffff;
#pragma unroll
        for (int r = 0; r < 3; ++r) if (c[r] > bv || (c[r] == bv && cidx[r] < bi)) { bv = c[r]; bi = cidx[r]; }
        warp_argmax(bv, bi);
#pragma unroll
        for (int r = 0; r < 3; ++r) if (cidx[r] == bi) c[r] = -INFINITY;
        if (j == 0) top = bv;
        if (lane == j) { my_id = bi; my_l = bv; }
    }
    const float p = lane < k ? expf(my_l - top) : 0.f;
    const float sum = warp_sum(p);
    const int pl = lane < k ? place[my_id] : 0;
    const unsigned any = __ballot_sync(0xffffffffu, lane < k && (pl >> 24) == 3);
    if (lane < k) {
        ids[lane] = my_id;
        weights[lane] = p / sum;
        lids[lane] = (pl >> 24) == card ? (pl & 0xffffff) : -1;
    }
    if (lane == 0) *cpu_need = any != 0;
}

// this card's part of the FFN: its picked experts weighted, plus its slice of the shared expert times sigmoid(gate)
__global__ void k_moe_sum(const float* y, const int* lids, const float* w, int k, const float* ysh, const float* sg_logit, int E, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= E) return;
    float acc = 0.f;
    for (int j = 0; j < k; ++j) if (lids[j] >= 0) acc += w[j] * y[(size_t) j * E + i];
    out[i] = acc + ysh[i] * sigm(*sg_logit);
}

// the FFN input and routing for the CPU member (card 0 writes it; the CPU answers in the all-reduce's slot)
struct FfnIn {
    volatile int seq;
    volatile int layer, epoch, pad;
    int ids[32];
    float w[32];
    float x[16384];
};

__global__ void k_publish_ffn(const float* x, const int* ids, const float* w, int k, int E, int layer, const int* epoch, FfnIn* f,
                              const int* cpu_need) {
    if (!*cpu_need) return;   // no expert of the CPU's: it sits this layer out
    for (int i = threadIdx.x; i < E; i += blockDim.x) f->x[i] = x[i];
    if (threadIdx.x < k) { f->ids[threadIdx.x] = ids[threadIdx.x]; f->w[threadIdx.x] = w[threadIdx.x]; }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        f->layer = layer;
        f->epoch = *epoch + 1;
        __threadfence_system();
        f->seq = f->seq + 1;
    }
}

}  // namespace ae
