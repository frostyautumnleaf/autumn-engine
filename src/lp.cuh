// The layer-split prefill.  A prompt's layers run whole on one card each (the decode splits every layer over the
// three cards and meets in an all-reduce per block, ~2.8 MB of PCIe traffic a token): a card takes a chunk of the
// prompt through its own layers and hands the residual streams to the next card.  The weights a card runs are streamed
// layer by layer from a pinned copy in RAM made at load time (the BF16 matrices as fp16, the Q8_0 ones in the cards'
// layout); the GEMMs run on the tensor cores (tc.cuh).  The experts a card's decode already holds for its layers are
// used where they are; for the prompt the card borrows the VRAM of the decode's experts of the layers other cards run
// (its buffers, its KV, and as many of its layers' other experts as fit, put once a prompt; the rest come with each
// layer's run), and puts those experts back from the copy as each layer finishes.  At the end the cards' decode state
// is written in the decode's layout: each attention layer's KV cache split by blocks of kpool positions (block b on
// card b % 3), the indexer's pooled keys on every card, each DeltaNet layer's state and conv history split by key
// heads, the PLE history on every card.  Included at the end of engine.cuh.
#pragma once
#include <condition_variable>
#include <mutex>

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
__global__ void k_attn_finish(const float* mine, size_t ld_mine, int n_q, float* out, int ld_out, const int* nbp, int recip = 0) {
    const int h = blockIdx.x, t = blockIdx.y;
    if (t >= *nbp) return;
    const float* p = mine + t * ld_mine + (size_t) h * (ATT_HD + 2);
    const float L = p[1], R = 1.f / L;
    for (int i = threadIdx.x; i < ATT_HD; i += blockDim.x) out[(size_t) t * ld_out + (size_t) h * ATT_HD + i] = recip ? p[2 + i] * R : p[2 + i] / L;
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
    const int half = n_rot / 2;
    float o = y[t];
    if (t < n_rot) {
        const int i = t < half ? t : t - half;
        float theta = (float) st[last - p0].bp[i % 3];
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

// DeltaNet recurrence over a batch for the layer-split prefill: grid (nv, 128 / (8 * RW)), 8 warps; each warp keeps RW
// rows of a head's state in registers (a lane four columns of each) and walks the tokens with the rows' updates
// interleaved and the next token's q, k, v, beta and decay loaded ahead.  The same operations on each row as gdn_row
// (k_gdn_rec_b, k_gdn_step), so the same results.
template <int RW>
__global__ void __launch_bounds__(256) k_gdn_rec_lp(const float* __restrict__ qk, const float* __restrict__ conv, int ld_conv,
                                                    const float* __restrict__ bd, float* state, float* __restrict__ os, int nk, int nv,
                                                    const int* nbp) {
    constexpr int D = 128;
    const int h = blockIdx.x, kh = h % nk;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j0 = (blockIdx.y * 8 + warp) * RW;
    const float inv_sqrt_d = 1.f / sqrtf((float) D);
    float* S = state + (size_t) h * D * D;
    float4 m[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) m[r] = reinterpret_cast<float4*>(S + (size_t) (j0 + r) * D)[lane];
    const int nb = *nbp;
    auto ld = [&](int t, float4& qq, float4& kk, float& beta, float& decay, float* v) {
        const float* row = qk + (size_t) t * 2 * nk * D;
        qq = __ldg(reinterpret_cast<const float4*>(row + (size_t) kh * D) + lane);
        kk = __ldg(reinterpret_cast<const float4*>(row + (size_t) (nk + kh) * D) + lane);
        beta = __ldg(bd + (size_t) t * 2 * nv + h);
        decay = __ldg(bd + (size_t) t * 2 * nv + nv + h);
        const float* vp = conv + (size_t) t * ld_conv + (size_t) (2 * nk) * D + (size_t) h * D + j0;
#pragma unroll
        for (int r = 0; r < RW; ++r) v[r] = __ldg(vp + r);
    };
    float4 qn, kn;
    float bn = 0.f, dn = 0.f, vn[RW];
    if (nb > 0) ld(0, qn, kn, bn, dn, vn);
    for (int t = 0; t < nb; ++t) {
        const float4 qq = qn, kk = kn;
        const float beta = bn, decay = dn;
        float v[RW];
#pragma unroll
        for (int r = 0; r < RW; ++r) v[r] = vn[r];
        if (t + 1 < nb) ld(t + 1, qn, kn, bn, dn, vn);
        float dk[RW];
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            m[r].x *= decay; m[r].y *= decay; m[r].z *= decay; m[r].w *= decay;
            dk[r] = m[r].x * kk.x + m[r].y * kk.y + m[r].z * kk.z + m[r].w * kk.w;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int r = 0; r < RW; ++r) dk[r] += __shfl_xor_sync(0xffffffffu, dk[r], o);
        float ov[RW];
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const float delta = (v[r] - dk[r]) * beta;
            m[r].x += kk.x * delta; m[r].y += kk.y * delta; m[r].z += kk.z * delta; m[r].w += kk.w * delta;
            ov[r] = m[r].x * qq.x + m[r].y * qq.y + m[r].z * qq.z + m[r].w * qq.w;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int r = 0; r < RW; ++r) ov[r] += __shfl_xor_sync(0xffffffffu, ov[r], o);
        if (lane < RW) {
            float x = ov[0];
#pragma unroll
            for (int r = 1; r < RW; ++r) if (lane == r) x = ov[r];
            os[(size_t) t * nv * D + (size_t) h * D + j0 + lane] = x * inv_sqrt_d;
        }
    }
#pragma unroll
    for (int r = 0; r < RW; ++r) reinterpret_cast<float4*>(S + (size_t) (j0 + r) * D)[lane] = m[r];
}

// DeltaNet recurrence, half a state row a thread: grid (nv, 128 / RB), RB rows x 2 threads a block.  Thread (row j,
// half hf) keeps columns 8i + 4hf .. 8i + 4hf + 3 (i < 16) of row j in registers; a token costs it 64 columns of the
// decay, the k and q dot products and the update, and one shuffle per dot product.  q, k, v, beta and decay come
// through shared memory, TT tokens at a time.  The dot products are added in gdn_row's order (its lane l is float4 l
// of the row: thread hf holds lanes 2i + hf, so the warp's xor tree 16, 8, 4, 2, 1 is i^8, i^4, i^2, i^1, then hf):
// the same bits as k_gdn_rec_b and the decode.
template <int RB, int TT>
__global__ void __launch_bounds__(RB * 2) k_gdn_rec_h(const float* __restrict__ qk, const float* __restrict__ conv, int ld_conv,
                                                      const float* __restrict__ bd, float* state, float* __restrict__ os, int nk, int nv,
                                                      const int* nbp) {
    constexpr int D = 128, NT = RB * 2;
    __shared__ __align__(16) float sq[TT][D], sk[TT][D], sv[TT][RB], sb[TT], sd[TT];
    const int h = blockIdx.x, kh = h % nk, r0 = blockIdx.y * RB;
    const int tid = threadIdx.x, j = tid >> 1, hf = tid & 1;
    const float inv_sqrt_d = 1.f / sqrtf((float) D);
    float* S = state + (size_t) h * D * D + (size_t) (r0 + j) * D;
    float m[64];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float4 x = reinterpret_cast<const float4*>(S)[2 * i + hf];
        m[4 * i] = x.x; m[4 * i + 1] = x.y; m[4 * i + 2] = x.z; m[4 * i + 3] = x.w;
    }
    const int nb = *nbp;
    for (int t0 = 0; t0 < nb; t0 += TT) {
        const int tn = min(TT, nb - t0);
        __syncthreads();
        for (int idx = tid; idx < tn * (D / 4) * 2; idx += NT) {
            const int tt = idx / (D / 2), w = idx % (D / 2), isk = w >= D / 4, c4 = w % (D / 4);
            const float* row = qk + (size_t) (t0 + tt) * 2 * nk * D + (size_t) (isk ? nk + kh : kh) * D;
            reinterpret_cast<float4*>(isk ? sk[tt] : sq[tt])[c4] = __ldg(reinterpret_cast<const float4*>(row) + c4);
        }
        for (int idx = tid; idx < tn * RB; idx += NT) {
            const int tt = idx / RB, r = idx % RB;
            sv[tt][r] = __ldg(conv + (size_t) (t0 + tt) * ld_conv + (size_t) (2 * nk) * D + (size_t) h * D + r0 + r);
        }
        for (int tt = tid; tt < tn; tt += NT) { sb[tt] = __ldg(bd + (size_t) (t0 + tt) * 2 * nv + h); sd[tt] = __ldg(bd + (size_t) (t0 + tt) * 2 * nv + nv + h); }
        __syncthreads();
        auto tree = [](float* q) {
#pragma unroll
            for (int w = 8; w > 0; w >>= 1)
#pragma unroll
                for (int i = 0; i < w; ++i) q[i] = q[i] + q[i + w];
            return q[0] + __shfl_xor_sync(0xffffffffu, q[0], 1);
        };
        for (int tt = 0; tt < tn; ++tt) {
            const float decay = sd[tt], beta = sb[tt];
            float q[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float4 kk = reinterpret_cast<const float4*>(sk[tt])[2 * i + hf];
                m[4 * i] *= decay; m[4 * i + 1] *= decay; m[4 * i + 2] *= decay; m[4 * i + 3] *= decay;
                q[i] = m[4 * i] * kk.x + m[4 * i + 1] * kk.y + m[4 * i + 2] * kk.z + m[4 * i + 3] * kk.w;
            }
            const float dk = tree(q);
            const float delta = (sv[tt][j] - dk) * beta;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float4 kk = reinterpret_cast<const float4*>(sk[tt])[2 * i + hf];
                const float4 qq = reinterpret_cast<const float4*>(sq[tt])[2 * i + hf];
                m[4 * i] += kk.x * delta; m[4 * i + 1] += kk.y * delta; m[4 * i + 2] += kk.z * delta; m[4 * i + 3] += kk.w * delta;
                q[i] = m[4 * i] * qq.x + m[4 * i + 1] * qq.y + m[4 * i + 2] * qq.z + m[4 * i + 3] * qq.w;
            }
            const float o = tree(q);
            if (hf == 0) os[(size_t) (t0 + tt) * nv * D + (size_t) h * D + r0 + j] = o * inv_sqrt_d;
        }
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) reinterpret_cast<float4*>(S)[2 * i + hf] = make_float4(m[4 * i], m[4 * i + 1], m[4 * i + 2], m[4 * i + 3]);
}

// DeltaNet conv over a batch, every token at once: out[t][c] = silu(sum_k cw[c][k] x[t - (K-1-k)][c]), positions before
// the batch from the ring (K-1 slots, slot = position % (K-1)); TT tokens a thread
template <int TT>
__global__ void k_gdn_conv_lp(const float* __restrict__ x, int ld_x, const float* __restrict__ cw, const float* __restrict__ ring,
                              float* __restrict__ out, int ch, int K, const Step* st, const int* nbp) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t0 = blockIdx.y * TT;
    const int nb = *nbp, H = K - 1, p0 = st[0].pos;
    if (c >= ch || t0 >= nb) return;
    float w[8];
    for (int k = 0; k < K; ++k) w[k] = cw[(size_t) c * K + k];
    for (int t = t0; t < min(nb, t0 + TT); ++t) {
        const int p = p0 + t;
        float acc = 0.f;
        for (int k = 0; k < K; ++k) {
            const int back = K - 1 - k, q = p - back;
            const float xv = back == 0 ? x[(size_t) t * ld_x + c]
                                       : (q < 0 ? 0.f : (q >= p0 ? x[(size_t) (q - p0) * ld_x + c] : ring[(size_t) (q % H) * ch + c]));
            acc += w[k] * xv;
        }
        out[(size_t) t * ch + c] = silu_f(acc);
    }
}
// ... then the ring keeps the batch's last K-1 inputs
__global__ void k_gdn_ring_lp(const float* __restrict__ x, int ld_x, float* ring, int ch, int K, const Step* st, const int* nbp) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    const int nb = *nbp, H = K - 1, p0 = st[0].pos;
    for (int q = max(p0, p0 + nb - H); q < p0 + nb; ++q) ring[(size_t) (q % H) * ch + c] = x[(size_t) (q - p0) * ld_x + c];
}

__device__ __forceinline__ unsigned lp_h2u(__half2 v) { return *reinterpret_cast<unsigned*>(&v); }
__device__ __forceinline__ unsigned lp_movt(unsigned a) {
    unsigned d;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(d) : "r"(a));
    return d;
}

// Sparse attention of a batch's tokens on the tensor cores (the layer-split prefill; 8 query heads a kv head, head size
// 256).  Block (kv head, token), 4 warps; warp w takes the token's picked keys in blocks of 16: w, w + 4, ...
// Scores: S^T (16 keys x 8 heads) = K (16 x 256) Q^T with q split into fp16 hi + lo (float accuracy) and fp32 sums;
// then O^T (256 x 8) += V^T P^T with P split the same way.  The head dims are taken in a permuted
// order so that each lane reads whole 16-byte pieces of the key and value rows: for the scores lane (g, t) holds dims
// 64t .. 64t + 63 (mma step s: 64t + 4s .. 64t + 4s + 3); for the output dims 32g .. 32g + 31 (m-tile j: rows g and
// g + 8 are dims 32g + 2j and 32g + 2j + 1).  P^T's C fragments become B fragments by movmatrix.  The four warps'
// (max, sum, O) are merged at the end and out = O / sum.
__global__ void __launch_bounds__(128, 2) attn_tc(const __half* __restrict__ K, const __half* __restrict__ V, const float* __restrict__ q,
                                                   const Step* st, const int* __restrict__ slots, const int* n_slots, int n_kv, float scale,
                                                   float* __restrict__ out, int ld_q, int ld_slots, int ld_out, const int* nbp) {
    constexpr int D = 256, G = 8;
    const int kvh = blockIdx.x, tk = blockIdx.y;
    if (tk >= *nbp) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const bool dense = st[tk].dense;
    const int n = dense ? st[tk].n_local[0] : n_slots[tk];
    const int* sl = slots + (size_t) tk * ld_slots;
    unsigned qh[16][2], ql[16][2];
    float inv0, inv1;   // the score scale of heads 2t, 2t + 1 (q is scaled by a power of 2 a head so that its lo halves stay normal)
    {
        const float* qp = q + (size_t) tk * ld_q + (size_t) (kvh * G + g) * D + 64 * t;
        float amax = 0.f;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(qp + 4 * s));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const float qs = amax > 0.f ? ldexpf(1.f, 14 - ilogbf(amax)) : 1.f;
        inv0 = scale / __shfl_sync(0xffffffffu, qs, 8 * t);
        inv1 = scale / __shfl_sync(0xffffffffu, qs, 8 * t + 4);
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            float4 v = __ldg(reinterpret_cast<const float4*>(qp + 4 * s));
            v.x *= qs; v.y *= qs; v.z *= qs; v.w *= qs;
            const __half2 h0 = __floats2half2_rn(v.x, v.y), h1 = __floats2half2_rn(v.z, v.w);
            const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            qh[s][0] = lp_h2u(h0); qh[s][1] = lp_h2u(h1);
            ql[s][0] = lp_h2u(__floats2half2_rn(v.x - f0.x, v.y - f0.y)); ql[s][1] = lp_h2u(__floats2half2_rn(v.z - f1.x, v.w - f1.y));
        }
    }
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;   // heads 2t, 2t + 1 (l: this lane's keys only)
    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    const int nblk = (n + 15) / 16;
    auto slot = [&](int i) { return i < n ? (dense ? i : sl[i]) : 0; };
    for (int b = warp; b < nblk; b += 4) {
        const int k0 = b * 16;
        const bool va = k0 + g < n, vb = k0 + g + 8 < n;
        const __half* kra = K + ((size_t) slot(k0 + g) * n_kv + kvh) * D + 64 * t;
        const __half* krb = K + ((size_t) slot(k0 + g + 8) * n_kv + kvh) * D + 64 * t;
        float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            uint4 ra[4], rb[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ra[i] = __ldg(reinterpret_cast<const uint4*>(kra + 32 * hf) + i);
                rb[i] = __ldg(reinterpret_cast<const uint4*>(krb + 32 * hf) + i);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int s = hf * 8 + i * 2 + e;
                    unsigned a[4];
                    a[0] = e ? ra[i].z : ra[i].x; a[2] = e ? ra[i].w : ra[i].y;
                    a[1] = e ? rb[i].z : rb[i].x; a[3] = e ? rb[i].w : rb[i].y;
                    // each step's products from zero, then added in fp32 (the tensor cores truncate as they add into a running sum)
                    float u[4] = {0.f, 0.f, 0.f, 0.f};
                    tc::mma(u, a, ql[s][0], ql[s][1]);
                    tc::mma(u, a, qh[s][0], qh[s][1]);
                    c[0] += u[0]; c[1] += u[1]; c[2] += u[2]; c[3] += u[3];
                }
        }
        const float s0 = va ? c[0] * inv0 : -INFINITY, s1 = va ? c[1] * inv1 : -INFINITY;
        const float s2 = vb ? c[2] * inv0 : -INFINITY, s3 = vb ? c[3] * inv1 : -INFINITY;
        float mx0 = fmaxf(s0, s2), mx1 = fmaxf(s1, s3);
#pragma unroll
        for (int off = 4; off < 32; off <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));
        }
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float a0 = expf(m0 - mn0), a1 = expf(m1 - mn1);
        const float p0 = expf(s0 - mn0), p1 = expf(s1 - mn1), p2 = expf(s2 - mn0), p3 = expf(s3 - mn1);
        l0 = l0 * a0 + (p0 + p2);
        l1 = l1 * a1 + (p1 + p3);
        m0 = mn0; m1 = mn1;
        // P (times 1024, so that the lo halves stay normal) split into fp16 hi + lo as q is: float accuracy
        const float P0 = p0 * 1024.f, P1 = p1 * 1024.f, P2 = p2 * 1024.f, P3 = p3 * 1024.f;
        const __half2 h01 = __floats2half2_rn(P0, P1), h23 = __floats2half2_rn(P2, P3);
        const float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
        const unsigned pb0 = lp_movt(lp_h2u(h01)), pb1 = lp_movt(lp_h2u(h23));
        const unsigned pl0 = lp_movt(lp_h2u(__floats2half2_rn(P0 - f01.x, P1 - f01.y))), pl1 = lp_movt(lp_h2u(__floats2half2_rn(P2 - f23.x, P3 - f23.y)));
        const __half* vr[4];
        vr[0] = V + ((size_t) slot(k0 + 2 * t) * n_kv + kvh) * D + 32 * g;
        vr[1] = V + ((size_t) slot(k0 + 2 * t + 1) * n_kv + kvh) * D + 32 * g;
        vr[2] = V + ((size_t) slot(k0 + 2 * t + 8) * n_kv + kvh) * D + 32 * g;
        vr[3] = V + ((size_t) slot(k0 + 2 * t + 9) * n_kv + kvh) * D + 32 * g;
#pragma unroll
        for (int hv = 0; hv < 2; ++hv) {
            uint4 w[4][2];
#pragma unroll
            for (int r = 0; r < 4; ++r) { w[r][0] = __ldg(reinterpret_cast<const uint4*>(vr[r] + 16 * hv)); w[r][1] = __ldg(reinterpret_cast<const uint4*>(vr[r] + 16 * hv) + 1); }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned* w0 = reinterpret_cast<const unsigned*>(&w[0][j / 4]);
                const unsigned* w1 = reinterpret_cast<const unsigned*>(&w[1][j / 4]);
                const unsigned* w2 = reinterpret_cast<const unsigned*>(&w[2][j / 4]);
                const unsigned* w3 = reinterpret_cast<const unsigned*>(&w[3][j / 4]);
                unsigned a[4];
                a[0] = __byte_perm(w0[j % 4], w1[j % 4], 0x5410);   // (key 2t, key 2t+1) at dim 2j
                a[1] = __byte_perm(w0[j % 4], w1[j % 4], 0x7632);   // ... at dim 2j + 1
                a[2] = __byte_perm(w2[j % 4], w3[j % 4], 0x5410);
                a[3] = __byte_perm(w2[j % 4], w3[j % 4], 0x7632);
                float u[4] = {0.f, 0.f, 0.f, 0.f};   // this block's part from zero, then o = o * alpha + part in fp32
                tc::mma(u, a, pl0, pl1);
                tc::mma(u, a, pb0, pb1);
                float* oj = o[8 * hv + j];
                oj[0] = fmaf(oj[0], a0, u[0]); oj[1] = fmaf(oj[1], a1, u[1]); oj[2] = fmaf(oj[2], a0, u[2]); oj[3] = fmaf(oj[3], a1, u[3]);
            }
        }
    }
    // the warps merged
    __shared__ float sm_m[4][G], sm_l[4][G];
    __shared__ __align__(16) float sm_o[4][G][D];
#pragma unroll
    for (int off = 4; off < 32; off <<= 1) { l0 += __shfl_xor_sync(0xffffffffu, l0, off); l1 += __shfl_xor_sync(0xffffffffu, l1, off); }
    if (g == 0) { sm_m[warp][2 * t] = m0; sm_m[warp][2 * t + 1] = m1; sm_l[warp][2 * t] = l0; sm_l[warp][2 * t + 1] = l1; }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        sm_o[warp][2 * t][32 * g + 2 * j] = o[j][0];
        sm_o[warp][2 * t + 1][32 * g + 2 * j] = o[j][1];
        sm_o[warp][2 * t][32 * g + 2 * j + 1] = o[j][2];
        sm_o[warp][2 * t + 1][32 * g + 2 * j + 1] = o[j][3];
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < G * D; idx += blockDim.x) {
        const int hh = idx / D, dd = idx % D;
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; ++w) M = fmaxf(M, sm_m[w][hh]);
        float L = 0.f, O = 0.f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float f = sm_m[w][hh] == -INFINITY ? 0.f : expf(sm_m[w][hh] - M);
            L += sm_l[w][hh] * f;
            O += sm_o[w][hh][dd] * f;
        }
        out[(size_t) tk * ld_out + (size_t) (kvh * G + hh) * D + dd] = O / (L * 1024.f);
    }
}

// the indexer queries of a micro-batch as fp16 hi + lo (n_cols values a token)
__global__ void k_q_split(const float* __restrict__ q, int ld_q, __half* __restrict__ qh, __half* __restrict__ ql, int n_cols, const int* nbp) {
    const int tk = blockIdx.x;
    if (tk >= *nbp) return;
    for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
        const float v = q[(size_t) tk * ld_q + i];
        const __half hi = __float2half_rn(v);
        qh[(size_t) tk * n_cols + i] = hi;
        ql[(size_t) tk * n_cols + i] = __float2half_rn(v - __half2float(hi));
    }
}

// The indexer's block scores of a micro-batch on the tensor cores (4 heads of 128): per head S^T (16 blocks x 8 tokens)
// = K (16 x 128) Q^T with q in fp16 hi + lo, each k-step's products from zero then added in fp32 (float accuracy);
// score = sum over heads of relu(.) * w, written for a token's complete blocks only (as k_idx_score).  Grid (block
// groups of 64, token groups of 64), 4 warps: warp w holds blocks 64 x + 16 w .. + 15 as A fragments.
__global__ void __launch_bounds__(128) k_idx_score_tc(const __half* __restrict__ qh, const __half* __restrict__ ql, const __half* __restrict__ pooled,
                                                      const Step* __restrict__ st, float w, float* __restrict__ score, size_t ld_s, int nblk, const int* nbp) {
    constexpr int NH = 4, D = 128, QW = NH * D;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int bw = blockIdx.x * 64 + warp * 16;
    const int t0 = blockIdx.y * 64, t1 = min(*nbp, t0 + 64);
    if (t0 >= t1 || bw >= nblk) return;
    unsigned a[8][4];
    {
        const int ra = min(bw + g, nblk - 1), rb = min(bw + g + 8, nblk - 1);
        const unsigned* ka = reinterpret_cast<const unsigned*>(pooled + (size_t) ra * D);
        const unsigned* kb = reinterpret_cast<const unsigned*>(pooled + (size_t) rb * D);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            a[s][0] = __ldg(ka + 8 * s + t); a[s][1] = __ldg(kb + 8 * s + t);
            a[s][2] = __ldg(ka + 8 * s + t + 4); a[s][3] = __ldg(kb + 8 * s + t + 4);
        }
    }
    for (int tt = t0; tt < t1; tt += 8) {
        const unsigned* bh = reinterpret_cast<const unsigned*>(qh + (size_t) (tt + g) * QW);
        const unsigned* bl = reinterpret_cast<const unsigned*>(ql + (size_t) (tt + g) * QW);
        float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int hh = 0; hh < NH; ++hh) {
            float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int o = hh * (D / 2) + 8 * s + t;
                float u[4] = {0.f, 0.f, 0.f, 0.f};
                tc::mma(u, a[s], __ldg(bl + o), __ldg(bl + o + 4));
                tc::mma(u, a[s], __ldg(bh + o), __ldg(bh + o + 4));
                c[0] += u[0]; c[1] += u[1]; c[2] += u[2]; c[3] += u[3];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) sc[i] += fmaxf(c[i], 0.f) * w;
        }
        // c0, c1: block g, tokens 2t, 2t + 1; c2, c3: block g + 8
#pragma unroll
        for (int e2 = 0; e2 < 2; ++e2) {
            const int tk = tt + 2 * t + e2;
            if (tk >= t1) continue;
            const Step& sp = st[tk];
            if (sp.dense) continue;
            const int np = sp.n_pool;
            if (bw + g < np) score[(size_t) tk * ld_s + bw + g] = sc[e2];
            if (bw + g + 8 < np) score[(size_t) tk * ld_s + bw + g + 8] = sc[2 + e2];
        }
    }
}

// pseudo-random fp16 values in [-0.5, 0.5) (the speed probe's matrices)
__global__ void k_fill_rand(__half* p, size_t n, unsigned seed) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        unsigned v = (unsigned) i * 2654435761u ^ seed * 0x9e3779b9u;
        v ^= v >> 15; v *= 0x2c1b3c6du; v ^= v >> 12; v *= 0x297a2d39u; v ^= v >> 15;
        p[i] = __float2half((float) (v & 0xffff) / 65536.f - 0.5f);
    }
}

// AE_LP_ATTN_TEST (timing only, wrong results): every token's picks made the same contiguous keys
__global__ void k_lp_slots_test(int* slots, int ld, int n_keys, const int* nbp) {
    const int tk = blockIdx.x;
    if (tk >= *nbp) return;
    for (int i = threadIdx.x; i < n_keys; i += blockDim.x) slots[(size_t) tk * ld + i] = i;
}

// a checksum of n 64-bit words (AE_LP_CHECK: the decode's experts before the prompt and after they are put back)
// the decode's experts back from the pinned copy in RAM, read straight by the card (one launch for thousands of rows:
// as copies they fill the driver's queue and the host waits)
// a[i] and b[i] swapped (the Loop's streams and its anchor, at the end of the first pass)
__global__ void k_lp_swap(float* a, float* b, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float t = a[i];
        a[i] = b[i];
        b[i] = t;
    }
}

struct GRow { const uint8_t* src; uint8_t* dst; size_t n; };
__global__ void __launch_bounds__(256) k_gather_rows(const GRow* __restrict__ rows, int nrows) {
    for (int r = blockIdx.x; r < nrows; r += gridDim.x) {
        const GRow g = rows[r];
        if ((((uintptr_t) g.src | (uintptr_t) g.dst | g.n) & 15) == 0) {
            const uint4* sp = reinterpret_cast<const uint4*>(g.src);
            uint4* dp = reinterpret_cast<uint4*>(g.dst);
            const size_t n = g.n / 16;
            size_t i = threadIdx.x;
            for (; i + 3 * 256 < n; i += 4 * 256) {
                const uint4 a = sp[i], b = sp[i + 256], c = sp[i + 512], d = sp[i + 768];
                dp[i] = a; dp[i + 256] = b; dp[i + 512] = c; dp[i + 768] = d;
            }
            for (; i < n; i += 256) dp[i] = sp[i];
        } else {
            for (size_t i = threadIdx.x; i < g.n; i += 256) g.dst[i] = g.src[i];
        }
    }
}

__global__ void k_lp_sum(const unsigned long long* __restrict__ p, size_t n, unsigned long long* out) {
    unsigned long long acc = 0;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        unsigned long long v = p[i] ^ (i * 0x9E3779B97F4A7C15ull);
        v ^= v >> 31; v *= 0xBF58476D1CE4E5B9ull; v ^= v >> 29;
        acc += v;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(out, acc);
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
    uint8_t* host = nullptr;      // the pinned copy: the dense matrices, then the experts its card's decode does not hold
    size_t bytes = 0, exp_off = 0, exp_stride = 0;
    // expert -> its record: the other cards' and the CPU's (by owner, then expert) first, then the card's own, which the
    // copy does not hold (the layer uses them where the decode keeps them).  Records [0, n_s) come with every run of the
    // layer (the slot); [n_s, n_non) are put once a prompt in VRAM borrowed from the decode's experts of other layers
    std::vector<int> rec;
    int n_non = 0, n_s = 0, phase = 0;   // phase: the layer's place in its card's order of last runs
    std::vector<std::pair<uint8_t*, int>> bruns;   // the borrowed records from n_s on: (where, how many in a row)
    cudaEvent_t filled = nullptr, done = nullptr;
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
    // the Loop's extra pass of a core layer (a Loop of two passes): its own DeltaNet state and conv history, or KV
    float *xstate = nullptr, *xring = nullptr;
    __half *xK = nullptr, *xV = nullptr;
    LoraSlice lo[LT_N];           // LoRA adapters: the whole of each changed weight's, on the layer's card
    int pass_slot[2] = {};   // with more than two weight slots, each pass uses a known slot (single chunk only)
    const uint8_t** pw[2][3] = {};   // [slot or pass][gate, up, down]
    const __half** pd[2][3] = {};
};

struct LpDev {
    int dev = 0;
    cudaStream_t s = nullptr, cs = nullptr, fs = nullptr;   // compute, the slots' stream, the borrowed experts in and out
    cudaStream_t xs = nullptr, xi = nullptr;                // a chunk's state out to the next card; in from the card before
    float *res_b[2] = {}, *pblk_b[2] = {}, *pinj_b[2] = {};  // the state of the card's item i in set i % 2
    float* x_b[2] = {};                                     // with the Loop: the anchor, then m_prev, of the item in set i % 2
    cudaEvent_t in_ready[2] = {}, out_done[2] = {}, xs_free[2] = {};   // set in; computed; sent out
    cudaEvent_t back_ev = nullptr;   // the decode's experts back (the decode's stream waits on it)
    int items_done = 0, last_set = 0;
    int c0 = 0;                                             // the first position of the chunk being run
    Step* st_all = nullptr;                                 // every position's step and every chunk's counts, uploaded once a prompt
    int* cnt_all = nullptr;
    std::vector<cudaEvent_t> tr;                            // AE_LP_TRACE: events on the compute stream, in tr_kind order
    std::vector<char> tr_kind;                              // 'a' item start, 'b' input in, 'c'/'d' before/after a layer's experts, 'e' item end
    std::vector<int> tr_layer;                              // the layer of a 'c' / 'd' event
    bool jit_fill = false;                                  // its layers' borrowed experts go in just before their first run
    static constexpr int max_slots = 6;
    int depth = 2;
    struct SlotPart { uint8_t* dst; int first, count; };
    std::vector<SlotPart> extra[max_slots];
    uint8_t* slot[max_slots] = {};
    size_t slot_bytes = 0;
    // VRAM the prompt may use: stretches of the decode's experts allocation that hold layers other cards run (put back
    // after), or the card's own spare memory
    // put_back: a stretch of the decode's experts (put back after the prompt); kv: the decode's KV of a layer, empty
    // while the prompt runs (the hand-over then takes everything off the cards before it writes the KV)
    struct Span { uint8_t* p = nullptr; size_t n = 0, used = 0; bool put_back = true, kv = false; };
    std::vector<Span> spans;
    struct Area { uint8_t* p; size_t n; int phase; };      // what the prompt put in the borrowed spans, and when it is done with it
    std::vector<Area> areas;
    struct URun { uint8_t* dst; size_t dpitch; const uint8_t* src; size_t spitch, width; int count; };
    std::vector<URun> uruns;                                // the borrowable decode experts: count units, where the copy keeps them
    std::vector<std::vector<URun>> rplan;                   // the units to put back after each phase (the last: after the prompt)
    GRow* grows = nullptr;                                  // the last phase's units row by row, on the card (k_gather_rows)
    int n_grows = 0, cap_grows = 0;
    std::vector<void*> b_dst;                               // and as one batch of copies (cudaMemcpyBatchAsync)
    std::vector<const void*> b_src;
    std::vector<size_t> b_n;
    uint8_t* priv = nullptr;
    unsigned long long* sum = nullptr;
    cudaEvent_t loaded[max_slots] = {}, freed[max_slots] = {};
    std::vector<int> layers;       // every layer this card runs
    std::vector<int> runs;         // this prompt's layer runs in order (over all chunks): the weight stream's order
    int issued = 0, next_run = 0;
    Step* st = nullptr;
    int* cnt = nullptr;
    float *res = nullptr, *pblk = nullptr, *pinj = nullptr, *emb = nullptr, *ple = nullptr, *x = nullptr;
    float *xn = nullptr, *lo = nullptr, *lo2 = nullptr, *inj = nullptr, *inj2 = nullptr, *gate = nullptr, *mixed = nullptr, *blk = nullptr;
    float *rlog = nullptr, *wts = nullptr, *shg_y = nullptr, *shu_y = nullptr, *ysh = nullptr;
    __half *xh = nullptr, *xh2 = nullptr;
    int *place = nullptr, *ids = nullptr, *lids = nullptr, *cpu_need = nullptr, *ecnt = nullptr, *eoff = nullptr, *etst = nullptr, *list = nullptr;
    uint8_t* region = nullptr;
    size_t region_bytes = 0;
    unsigned* prof = nullptr;
    int dbg_last = -1;   // AE_DBG: the last token's row in the last chunk
};

// host-side flags a thread sets once it has queued something another thread's queue must wait for
struct LpFlags {
    std::mutex m;
    std::condition_variable cv;
    std::vector<char> v;
    void reset(size_t n) { std::lock_guard<std::mutex> g(m); v.assign(n, 0); }
    void set(size_t i) { { std::lock_guard<std::mutex> g(m); v[i] = 1; } cv.notify_all(); }
    void wait(size_t i) { std::unique_lock<std::mutex> g(m); cv.wait(g, [&] { return v[i] != 0; }); }
};

struct Lp {
    Engine& e;
    const Hp& h;
    std::vector<LpLayer> L;
    std::vector<LpDev> D;
    std::vector<cudaGraphExec_t> heads;   // per decode card: the output head alone
    // the pipeline: contiguous groups of layers, each run by one card; a chunk of the prompt goes through them in order
    // (with the Loop: the steps of its schedule, layer and pass; x_in: the group takes the chunk's second streams too)
    struct Group { int card = 0; std::vector<int> layers, pass; bool ple = false, x_in = false; };
    std::vector<Group> G;
    std::vector<Group> GL;                 // the Loop's schedule (two passes) over the same cards; empty: no Loop here
    bool lm = false;                       // the prompt being run is in the Loop's mode
    std::vector<cudaEvent_t> sentL, consL; // the Loop's group boundaries' events
    int R = 2;                             // the inputs ring (chunks prepared ahead)
    std::vector<cudaEvent_t> emb_done, ple_done;
    std::vector<float*> stg;               // per group boundary and chunk parity: a chunk's streams, pending block, inject
    std::vector<cudaEvent_t> sent, consumed;
    int max_chunks = 1;
    int ncards = 1, N = 4096, S = 4096, A = 256;
    int N_cfg = 4096, S_cfg = 4096;   // the configured chunk and batch; a prompt of one chunk sizes its buffers to itself
    int min_tokens = std::getenv("AE_LP_MIN") ? std::atoi(std::getenv("AE_LP_MIN")) : 1536;   // shorter prompts: the batched path
    size_t slot_bytes = 0, total = 0;
    bool ready = false;
    // host staging
    Step* steps_h = nullptr;
    float *emb_h = nullptr, *ple_h = nullptr, *row_h = nullptr;   // emb_h, ple_h: R chunks each
    int* cnt_h = nullptr;
    uint8_t* stage = nullptr;
    size_t stage_bytes = 0;
    uint8_t* kvh = nullptr;      // the hand-over's whole KV in RAM, when the prompt borrowed the decode's KV
    size_t kvh_bytes = 0;
    uint8_t* gdn_h = nullptr;    // a prompt that continues the sequence: the DeltaNet layers' state and rings in RAM
    size_t gdn_h_bytes = 0;
    std::vector<size_t> pre_at;  // where each layer's part of that state is (in kvh for attention layers, else gdn_h)
    bool offset_on = !(std::getenv("AE_LP_OFFSET") && std::atoi(std::getenv("AE_LP_OFFSET")) == 0);
    bool kv_borrowed = false;
    double ms_chunks = 0, ms_handover = 0, ms_putback = 0, ms_carve = 0, ms_first = 0;
    bool union_stats = std::getenv("AE_LP_UNION") != nullptr;
    bool attn_test = std::getenv("AE_LP_ATTN_TEST") != nullptr;
    bool trace_on = std::getenv("AE_LP_TRACE") != nullptr;
    bool back_sync = std::getenv("AE_LP_BACK_SYNC") != nullptr;
    // the last put-back: 0 one copy a unit, 1 one batch of copies (AE_LP_BACK=copies, batch, gather: k_gather_rows)
    int back_mode = std::getenv("AE_LP_BACK") ? (std::string(std::getenv("AE_LP_BACK")) == "copies" ? 0 : std::string(std::getenv("AE_LP_BACK")) == "gather" ? 2 : 1) : 1;
    int sm_count = 28;
    bool idx_tc = !(std::getenv("AE_LP_IDX") && std::string(std::getenv("AE_LP_IDX")) == "old");   // the tensor-core indexer scores
    bool attn_check = std::getenv("AE_LP_ATTN_CHECK") != nullptr;   // with AE_DBG: both attention kernels against a double-precision one
    // AE_LP_ATTN=old: the CUDA-core attention; old_recip: the same times 1/L (one rounding apart: a noise probe)
    bool attn_tc_on = !(std::getenv("AE_LP_ATTN") && std::string(std::getenv("AE_LP_ATTN")).rfind("old", 0) == 0);
    int attn_recip = std::getenv("AE_LP_ATTN") && std::string(std::getenv("AE_LP_ATTN")) == "old_recip";
    std::vector<double> speed;
    LpFlags f_ready, f_emb, f_ple, f_sent, f_cons;
    int rec_rw = std::getenv("AE_LP_RW") ? std::atoi(std::getenv("AE_LP_RW")) : 0;   // the recurrence's state rows a warp

    static constexpr int SD = 4;   // staging buffers a group boundary: chunks k and k + SD share one
    static constexpr int SDL = 2;  // the same with the Loop (more boundaries, each carrying a second set of streams)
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
            if (Y.rec[x] >= Y.n_non) continue;
            uint8_t* rec = Y.host + Y.exp_off + (size_t) Y.rec[x] * Y.exp_stride;
            lp_put_q8(rec + Y.eg_q, rec + Y.eg_d, *g, (int64_t) x * h.ff, h.ff);
            lp_put_q8(rec + Y.eu_q, rec + Y.eu_d, *u, (int64_t) x * h.ff, h.ff);
            lp_put_q8(rec + Y.ed_q, rec + Y.ed_d, *d, (int64_t) x * h.E, h.E);
        }
    }

    // the layout of every layer and which card runs it; false if a tensor has a type the copy does not take
    // the prompt length the groups are planned for (made once, with the RAM copy's order): AE_LP_PLAN_TOKENS
    double plan_tokens = std::getenv("AE_LP_PLAN_TOKENS") ? std::atof(std::getenv("AE_LP_PLAN_TOKENS")) : 32768.0;
    bool plan(int cards) {
        ncards = cards;
        L.resize(h.n_layer);
        total = 0;
        for (int l = 0; l < h.n_layer; ++l)
            if (!layout(l, L[l])) { std::fprintf(stderr, "layer-split prefill: layer %d has a tensor it does not take; off\n", l); return false; }
        // groups of contiguous layers balanced by cost (AE_LP_COST_ATTN: an attention layer against a DeltaNet one), V
        // groups a card (AE_LP_V) taken in turn by the cards; AE_LP_SPLIT=13,27 gives the cuts instead
        const int V = std::max(1, std::getenv("AE_LP_V") ? std::atoi(std::getenv("AE_LP_V")) : 3);
        // an attention layer against a DeltaNet one, measured (3060, chunks of 4096): 1.53 at a 16K prompt, 1.65 at 45K;
        // the indexer's part grows with the context
        const double ca = std::getenv("AE_LP_COST_ATTN") ? std::atof(std::getenv("AE_LP_COST_ATTN")) : 1.47 + 4.0e-6 * plan_tokens;
        speed = card_speeds(cards);
        std::vector<int> cut;
        if (const char* s = std::getenv("AE_LP_SPLIT")) {
            for (const char* p = s; *p;) { cut.push_back(std::atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; }
        } else {
            // group gi goes to card gi % cards: its share of the work is that card's share of the speed, over V
            const int ng = cards * V;
            double tot = 0, sp = 0;
            for (int l = 0; l < h.n_layer; ++l) tot += h.attn[l] ? ca : 1.0;
            for (int c = 0; c < cards; ++c) sp += speed[c];
            std::vector<double> upto(ng);
            for (int gi = 0; gi < ng; ++gi) upto[gi] = (gi ? upto[gi - 1] : 0.0) + tot * speed[gi % cards] / (sp * V);
            double cum = 0;
            for (int l = 0; l < h.n_layer && (int) cut.size() < ng - 1; ++l) {
                const double c1 = cum + (h.attn[l] ? ca : 1.0), want = upto[cut.size()];
                // cut before layer l if that lands nearer the share than after it
                if (c1 >= want) { if (want - cum < c1 - want && l > (cut.empty() ? 0 : cut.back())) cut.push_back(l); else cut.push_back(l + 1); }
                cum = c1;
            }
            // then the cuts moved a layer at a time while that lowers the busiest card's time (each card runs all its
            // groups for every chunk: its time is the sum of its groups' costs over its speed)
            // the PLE layer's extra work; the first layer's group also takes the chunk's input in
            auto cost = [&](int l) { return (h.attn[l] ? ca : 1.0) + (l == h.ple_layer ? 0.4 : 0.0) + (l == 0 ? 0.3 : 0.0); };
            // the busiest card first (it sets the pace: every card runs all its groups for each chunk), then the slowest
            // group (the pipeline's fill and drain)
            auto score = [&](const std::vector<int>& cu) {
                std::vector<double> t(cards, 0.0), gt(cu.size() + 1, 0.0);
                for (int l = 0, gi = 0; l < h.n_layer; ++l) {
                    while (gi < (int) cu.size() && l >= cu[gi]) ++gi;
                    t[gi % cards] += cost(l) / speed[gi % cards];
                    gt[gi] += cost(l) / speed[gi % cards];
                }
                double mg = 0, mx = 0;
                for (double v : gt) mg = std::max(mg, v);
                for (double v : t) mx = std::max(mx, v);
                return std::make_pair(mx, mg);
            };
            for (bool better = true; better;) {
                better = false;
                for (size_t i = 0; i < cut.size(); ++i)
                    for (int dl : {-1, 1}) {
                        std::vector<int> c2 = cut;
                        c2[i] += dl;
                        if (c2[i] <= (i ? c2[i - 1] : 0) || c2[i] >= (i + 1 < c2.size() ? c2[i + 1] : h.n_layer)) continue;
                        if (score(c2) < score(cut)) { cut = c2; better = true; }
                    }
            }
        }
        G.clear();
        for (int l = 0, gi = 0; l < h.n_layer; ++l) {
            while (gi < (int) cut.size() && l >= cut[gi]) ++gi;
            if ((int) G.size() <= gi) G.resize(gi + 1);
            G[gi].layers.push_back(l);
            G[gi].pass.push_back(0);
        }
        G.erase(std::remove_if(G.begin(), G.end(), [](const Group& g) { return g.layers.empty(); }), G.end());
        for (size_t gi = 0; gi < G.size(); ++gi) {
            G[gi].card = (int) (gi % cards);
            for (int l : G[gi].layers) { L[l].card = G[gi].card; if (l == h.ple_layer) G[gi].ple = true; }
        }
        for (int l = 0; l < h.n_layer; ++l) {
            LpLayer& Y = L[l];
            Y.rec.assign(h.n_expert, 0);
            int r = 0;
            for (int o = 0; o <= 3; ++o)
                if (o != Y.card)
                    for (int x = 0; x < h.n_expert; ++x) if (e.owner[l][x] == o) Y.rec[x] = r++;
            Y.n_non = r;
            for (int x = 0; x < h.n_expert; ++x) if (e.owner[l][x] == Y.card) Y.rec[x] = r++;
            Y.bytes = Y.exp_off + (size_t) Y.n_non * Y.exp_stride;
            total += Y.bytes;
        }
        std::string desc;
        for (auto& g : G) desc += " " + std::to_string(g.layers.front()) + "-" + std::to_string(g.layers.back()) + ":card" + std::to_string(g.card);
        std::fprintf(stderr, "layer-split prefill: groups%s\n", desc.c_str());
        // the Loop's schedule (layers 0 .. ce - 1, the core cs .. ce - 1 again, the coda) cut where the card changes; the
        // chunk's second streams (the anchor from step (cs, 0), m_prev from the end of the first pass) go along from
        // after step (cs, 0) to the last mixer, before step (ce - 1, 1)
        GL.clear();
        if (e.loop && e.loop->T == 2 && !e.loop->is_core(h.ple_layer)) {
            const auto sc = e.loop->schedule();
            int a = -1, b = -1;
            for (size_t i = 0; i < sc.size(); ++i) {
                if (sc[i] == std::make_pair(e.loop->cs, 0)) a = (int) i;
                if (sc[i] == std::make_pair(e.loop->ce - 1, 1)) b = (int) i;
            }
            for (size_t i = 0; i < sc.size(); ++i) {
                const int l = sc[i].first;
                if (GL.empty() || GL.back().card != L[l].card) {
                    GL.push_back(Group{});
                    GL.back().card = L[l].card;
                    GL.back().x_in = (int) i > a && (int) i <= b;
                }
                GL.back().layers.push_back(l);
                GL.back().pass.push_back(sc[i].second);
                if (l == h.ple_layer) GL.back().ple = true;
            }
            std::string dl;
            for (auto& g : GL) {
                dl += " ";
                for (size_t i = 0; i < g.layers.size(); ++i)
                    if (!i || g.pass[i] != g.pass[i - 1] || g.layers[i] != g.layers[i - 1] + 1) dl += (i ? "," : "") + std::to_string(g.layers[i]) + (g.pass[i] ? "'" : "");
                    else if (i + 1 == g.layers.size() || g.pass[i + 1] != g.pass[i] || g.layers[i + 1] != g.layers[i] + 1) dl += "-" + std::to_string(g.layers[i]) + (g.pass[i] ? "'" : "");
                dl += ":card" + std::to_string(g.card);
            }
            std::fprintf(stderr, "layer-split prefill: the Loop's groups%s (' the second pass)\n", dl.c_str());
        }
        return true;
    }

    // each card's speed on the prefill's GEMMs (AE_LP_SPEED=1,1,0.8 instead): a card held to a lower power limit is
    // slower under a long load (the limit holds after a few hundred ms); 0.4 s of fp16 GEMMs on every card at once,
    // then 0.4 s timed
    std::vector<double> card_speeds(int cards) {
        std::vector<double> sp(cards, 1.0);
        if (const char* s = std::getenv("AE_LP_SPEED")) {
            for (int c = 0; c < cards && *s; ++c) { sp[c] = std::atof(s); while (*s && *s != ',') ++s; if (*s) ++s; }
            return sp;
        }
        if (cards == 1) return sp;
        const int R = 4096, K = 2048, NT = 2048;
        std::vector<float> ms(cards, 0.f);
        std::vector<std::thread> th;
        for (int c = 0; c < cards; ++c)
            th.emplace_back([&, c]() {
                CK(cudaSetDevice(c));
                __half *w = nullptr, *x = nullptr;
                float* y = nullptr;
                if (cudaMalloc(&w, (size_t) R * K * 2) != cudaSuccess || cudaMalloc(&x, (size_t) NT * K * 2) != cudaSuccess ||
                    cudaMalloc(&y, (size_t) NT * R * 4) != cudaSuccess) { cudaGetLastError(); ms[c] = -1; return; }
                // random values: on zeros the tensor cores draw far less power and a power limit hardly shows
                k_fill_rand<<<1024, 256, 0, 0>>>(w, (size_t) R * K, 1u + c);
                k_fill_rand<<<1024, 256, 0, 0>>>(x, (size_t) NT * K, 101u + c);
                CK(cudaDeviceSynchronize());
                cudaStream_t st;
                CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
                tc::Args a;
                a.w = reinterpret_cast<const uint8_t*>(w); a.R = R; a.K = K; a.X = x; a.x_ld = K; a.Y = y; a.y_ld = R; a.n_static = NT;
                for (int i = 0; i < 300; ++i) gemm_h(W_F16, a, (unsigned) ((NT + 127) / 128), st, 128);   // warm up to the power limit
                cudaEvent_t e0, e1;
                CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
                CK(cudaEventRecord(e0, st));
                for (int i = 0; i < 300; ++i) gemm_h(W_F16, a, (unsigned) ((NT + 127) / 128), st, 128);
                CK(cudaEventRecord(e1, st));
                CK(cudaEventSynchronize(e1));
                CK(cudaEventElapsedTime(&ms[c], e0, e1));
                cudaEventDestroy(e0); cudaEventDestroy(e1); cudaStreamDestroy(st);
                cudaFree(w); cudaFree(x); cudaFree(y);
            });
        for (auto& t : th) t.join();
        float best = 1e30f;
        for (float m : ms) if (m > 0) best = std::min(best, m);
        std::string desc;
        for (int c = 0; c < cards; ++c) {
            // the probe is all tensor-core GEMM; a layer's time is about 60% such work (measured: a 100 W card at 0.72 on
            // the probe ran the layers at 0.83), the rest is memory-bound and runs at full speed under a power limit
            sp[c] = ms[c] > 0 ? 1.0 - 0.6 * (1.0 - best / ms[c]) : 1.0;
            char b[32]; std::snprintf(b, sizeof b, "%s%.2f", c ? ", " : "", sp[c]); desc += b;
        }
        std::fprintf(stderr, "layer-split prefill: the cards' speeds %s\n", desc.c_str());
        return sp;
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
                    pin_core(node ? 20 + (i % 10) : 1 + (i % 7));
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
                           lp_al((size_t) A * h.n_head * (ATT_HD + 2) * 4) + 2 * lp_al((size_t) A * h.n_ih * h.idx_dim * 2);
        const size_t moe = 2 * lp_al(s * K * h.ff * 4) + lp_al(s * K * h.ff * 2) + lp_al(s * K * h.E * 4);
        const size_t ple = (h.ple_layer >= 0) ? lp_al(s * (h.HD + h.E) * 4) + 2 * lp_al(s * h.HD * 4) : 0;
        return std::max({gdn, att, moe, ple});
    }

    // the prompt's big buffers, from take (VRAM borrowed for the prompt); their total
    size_t buffers(LpDev& d, const std::function<uint8_t*(size_t)>& take) {
        const size_t n = (size_t) N, s = (size_t) S, E = h.E, HD = h.HD, K = h.k;
        int ldl = 1, ldi = 1;
        for (auto& Y : L) { ldl = std::max<int>(ldl, (int) std::max(Y.hca_down.rows, Y.hcf_down.rows)); ldi = std::max<int>(ldi, (int) std::max(Y.hca_inj.rows, Y.hcf_inj.rows)); }
        size_t tot = 0;
        auto F = [&](float*& p, size_t cnt) { p = reinterpret_cast<float*>(take(cnt * 4)); tot += lp_al(cnt * 4); };
        auto H = [&](__half*& p, size_t cnt) { p = reinterpret_cast<__half*>(take(cnt * 2)); tot += lp_al(cnt * 2); };
        for (int b = 0; b < 2; ++b) { F(d.res_b[b], n * HD); F(d.pblk_b[b], n * E); F(d.pinj_b[b], n * h.HC); }
        for (int b = 0; b < 2; ++b) { if (lm) F(d.x_b[b], n * HD); else d.x_b[b] = nullptr; }
        F(d.emb, n * E); F(d.ple, h.ple_layer >= 0 ? n * E : 1);
        F(d.xn, s * HD); F(d.gate, s * HD);
        F(d.lo, s * ldl); F(d.lo2, s * ldl); F(d.inj, s * ldi); F(d.inj2, s * ldi);
        F(d.mixed, s * E); F(d.blk, s * E);
        H(d.xh, s * HD); H(d.xh2, s * std::max<size_t>({(size_t) h.LR, (size_t) h.ff_sh, 512}));
        F(d.rlog, s * (h.n_expert + 1)); F(d.wts, s * K);
        F(d.shg_y, s * h.ff_sh); F(d.shu_y, s * h.ff_sh); F(d.ysh, s * E);
        d.region_bytes = region_need();
        d.region = take(d.region_bytes);
        tot += lp_al(d.region_bytes);
        return tot;
    }
    size_t kv_bytes(int P) const { return (size_t) (P + 255) / 256 * 256 * h.n_kv * h.hd * 2; }

    // what stays on the card between prompts: the streams, the layers' state and constants, the small buffers, the
    // expert tables (filled for each prompt)
    void alloc_dev(LpDev& d) {
        CK(cudaSetDevice(d.dev));
        CK(cudaStreamCreateWithFlags(&d.s, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&d.cs, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&d.fs, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&d.xs, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&d.xi, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&d.back_ev, cudaEventDisableTiming));
        for (int i = 0; i < 2; ++i) {
            CK(cudaEventCreateWithFlags(&d.in_ready[i], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&d.out_done[i], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&d.xs_free[i], cudaEventDisableTiming));
        }
        for (int i = 0; i < LpDev::max_slots; ++i) {
            CK(cudaEventCreateWithFlags(&d.loaded[i], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&d.freed[i], cudaEventDisableTiming));
        }
        const size_t s = (size_t) S, K = h.k;
        d.st_all = dalloc<Step>((size_t) e.ctx_max);
        d.cnt_all = dalloc<int>((size_t) CNT_N * ((e.ctx_max + N - 1) / N));
        d.st = d.st_all; d.cnt = d.cnt_all;
        std::vector<int> place(h.n_expert);
        for (int x = 0; x < h.n_expert; ++x) place[x] = x;   // every expert on this card, slot = expert
        d.place = dalloc<int>(h.n_expert);
        CK(cudaMemcpy(d.place, place.data(), place.size() * 4, cudaMemcpyHostToDevice));
        d.ids = dalloc<int>(s * K); d.lids = dalloc<int>(s * K); d.cpu_need = dalloc<int>(s);
        d.ecnt = dalloc<int>(h.n_expert); d.eoff = dalloc<int>(h.n_expert); d.etst = dalloc<int>(h.n_expert + 1); d.list = dalloc<int>(s * K);
        d.prof = dalloc<unsigned>((size_t) h.n_layer * h.n_expert);
        d.sum = dalloc<unsigned long long>(1);
        for (size_t i = 0; i < d.layers.size(); ++i) {
            const int l = d.layers[i];
            LpLayer& Y = L[l];
            Y.phase = (int) i;
            CK(cudaEventCreateWithFlags(&Y.filled, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&Y.done, cudaEventDisableTiming));
            if (!h.attn[l]) {
                Y.ch = (2 * h.nk + h.nv) * h.sd;
                const Tensor& cw = e.m.get(bname(l, "ssm_conv1d.weight"));
                Y.cw = dvec(host_f32(cw));
                Y.dt = dvec(host_f32(e.m.get(bname(l, "ssm_dt.bias"))));
                Y.A = dvec(host_f32(e.m.get(bname(l, "ssm_a"))));
                Y.state = dalloc<float>((size_t) h.nv * h.sd * h.sd);
                Y.ring = dalloc<float>((size_t) (h.conv_k - 1) * Y.ch);
                if (!GL.empty() && e.loop->is_core(l)) {
                    Y.xstate = dalloc<float>((size_t) h.nv * h.sd * h.sd);
                    Y.xring = dalloc<float>((size_t) (h.conv_k - 1) * Y.ch);
                }
            }
            for (int sl = 0; sl < 2; ++sl)
                for (int mtx = 0; mtx < 3; ++mtx) {
                    CK(cudaMalloc(&Y.pw[sl][mtx], h.n_expert * sizeof(void*)));
                    CK(cudaMalloc(&Y.pd[sl][mtx], h.n_expert * sizeof(void*)));
                }
        }
    }

    // the spans of the decode's experts allocation this card may borrow (the layers other cards run), and where the
    // copy keeps those experts' bytes
    void spans_init(LpDev& d) {
        Card& k = e.cards[d.dev];
        d.spans.clear(); d.uruns.clear();
        if (!k.arena || std::getenv("AE_LP_NO_BORROW")) return;
        const size_t uq = (size_t) h.ff * h.E, ud = (size_t) h.ff * (h.E / 32) * 2;
        std::vector<std::pair<uint8_t*, uint8_t*>> own;
        for (int l : d.layers)
            for (DevMat* M : {&k.L[l].eg, &k.L[l].eu, &k.L[l].ed})
                if (M->w && M->arena) {
                    own.push_back({M->w, M->w + M->w_stride * M->mats});
                    own.push_back({reinterpret_cast<uint8_t*>(M->d), reinterpret_cast<uint8_t*>(M->d + M->d_stride * M->mats)});
                }
        std::sort(own.begin(), own.end());
        uint8_t* p = k.arena;
        uint8_t* const end = k.arena + k.arena_bytes;
        for (auto& [a, b] : own) {
            if (a > p && (size_t) (a - p) >= ((size_t) 1 << 20)) d.spans.push_back({p, (size_t) (a - p), 0, true});
            p = std::max(p, b);
        }
        if (end > p && (size_t) (end - p) >= ((size_t) 1 << 20)) d.spans.push_back({p, (size_t) (end - p), 0, true});
        for (int l = 0; l < h.n_layer; ++l) {
            if (L[l].card == d.dev) continue;
            LpLayer& Y = L[l];
            const std::vector<int>& mine = e.at_slot[d.dev][l];   // the card's experts of the layer, slot by slot
            if (mine.empty()) continue;
            const DevMat* M[3] = {&k.L[l].eg, &k.L[l].eu, &k.L[l].ed};
            const size_t qo[3] = {Y.eg_q, Y.eu_q, Y.ed_q}, dof[3] = {Y.eg_d, Y.eu_d, Y.ed_d};
            for (int i = 0; i < 3; ++i) {
                if (!M[i]->arena) continue;
                if (M[i]->w_stride != uq || M[i]->d_stride * 2 != ud || M[i]->mats != (int64_t) mine.size()) {
                    std::fprintf(stderr, "layer-split prefill: card %d layer %d: the decode's experts are not laid out as expected; nothing borrowed\n", d.dev, l);
                    d.spans.clear(); d.uruns.clear();
                    return;
                }
                for (int a = 0; a < (int) mine.size();) {
                    int b = a + 1;
                    while (b < (int) mine.size() && Y.rec[mine[b]] == Y.rec[mine[b - 1]] + 1) ++b;
                    const uint8_t* rec = Y.host + Y.exp_off + (size_t) Y.rec[mine[a]] * Y.exp_stride;
                    d.uruns.push_back({M[i]->w + (size_t) a * uq, uq, rec + qo[i], Y.exp_stride, uq, b - a});
                    d.uruns.push_back({reinterpret_cast<uint8_t*>(M[i]->d) + (size_t) a * ud, ud, rec + dof[i], Y.exp_stride, ud, b - a});
                    a = b;
                }
            }
        }
    }

    // a prompt's VRAM: the buffers, the attention layers' KV, the two slots and the borrowed experts; with three or more
    // chunks (AE_LP_BORROW=0/1: never, always) as many of the experts as fit stay for the whole prompt, the rest come with
    // every run; then each layer's expert tables and the plan for putting the decode's experts back
    bool carve(int P, int nchunks, bool picture, bool paired) {
        const char* bv = std::getenv("AE_LP_BORROW");
        const bool borrow = bv ? std::atoi(bv) != 0 : nchunks >= 3;
        constexpr int FIN = 1 << 30;
        kv_borrowed = false;
        const size_t kvb = (size_t) 128 << 20;   // small_kv: what is smaller goes in the decode's KV first
        for (auto& d : D) {
            CK(cudaSetDevice(d.dev));
            // the decode's KV of every attention layer last: used when the rest is full (AE_LP_KV_BORROW=0: never)
            d.spans.erase(std::remove_if(d.spans.begin(), d.spans.end(), [](const LpDev::Span& sp) { return sp.kv; }), d.spans.end());
            if (!(std::getenv("AE_LP_KV_BORROW") && std::atoi(std::getenv("AE_LP_KV_BORROW")) == 0))
                d.spans.push_back({e.cards[d.dev].kv_arena, e.cards[d.dev].kv_arena_bytes, 0, false, true});
            bool ok = true, small_kv = false;
            int phase = FIN;
            // first fit, the decode's KV last; small_kv: what fits in a layer's KV goes there first, the rest of the
            // spans are left to the big buffers and the slots
            std::function<uint8_t*(size_t)> take = [&](size_t nb) -> uint8_t* {
                nb = lp_al(nb);
                for (int pass = small_kv && nb <= kvb ? 0 : 1; pass < 2; ++pass)
                for (auto& sp : d.spans)
                    if ((pass == 1 || sp.kv) && sp.n - sp.used >= nb) {
                        uint8_t* r = sp.p + sp.used;
                        sp.used += nb;
                        if (sp.put_back) {
                            if (!d.areas.empty() && d.areas.back().p + d.areas.back().n == r && d.areas.back().phase == phase) d.areas.back().n += nb;
                            else d.areas.push_back({r, nb, phase});
                        }
                        return r;
                    }
                ok = false;
                return nullptr;
            };
            int maxn = 0;
            for (int l : d.layers) maxn = std::max(maxn, L[l].n_non);
            auto fit = [&](int ns0, bool commit) -> bool {
                const auto spans0 = d.spans;
                const auto areas0 = d.areas;
                size_t sb = 0;
                for (int l : d.layers) sb = std::max(sb, L[l].exp_off + (size_t) std::min(ns0, L[l].n_non) * L[l].exp_stride);
                ok = true;
                phase = FIN;
                uint8_t* s0p = take(sb);
                uint8_t* s1p = take(sb);
                std::vector<std::vector<std::pair<uint8_t*, int>>> runs(d.layers.size());
                for (size_t i = 0; i < d.layers.size() && ok; ++i) {
                    LpLayer& Y = L[d.layers[i]];
                    phase = Y.phase;
                    for (int r = std::min(ns0, Y.n_non); r < Y.n_non && ok; ++r) {
                        uint8_t* q = take(Y.exp_stride);
                        if (!q) break;
                        auto& rr = runs[i];
                        if (!rr.empty() && rr.back().first + (size_t) rr.back().second * Y.exp_stride == q) ++rr.back().second;
                        else rr.push_back({q, 1});
                    }
                }
                phase = FIN;
                if (!ok || !commit) { const bool r = ok; d.spans = spans0; d.areas = areas0; ok = true; return r; }
                d.slot[0] = s0p; d.slot[1] = s1p; d.slot_bytes = sb;
                for (size_t i = 0; i < d.layers.size(); ++i) { LpLayer& Y = L[d.layers[i]]; Y.n_s = std::min(ns0, Y.n_non); Y.bruns = runs[i]; }
                return true;
            };
            bool placed = false;
            for (int mode = 0; mode < 2 && !placed; ++mode) {
                for (auto& sp : d.spans) sp.used = 0;
                d.areas.clear();
                ok = true; phase = FIN; small_kv = mode == 1;
                buffers(d, take);
                for (int l : d.layers)
                    if (h.attn[l]) {
                        LpLayer& Y = L[l];
                        Y.K = reinterpret_cast<__half*>(take(kv_bytes(P)));
                        Y.V = reinterpret_cast<__half*>(take(kv_bytes(P)));
                        Y.kv_cap = kv_bytes(P) / ((size_t) h.n_kv * h.hd * 2);
                        if (lm && e.loop->is_core(l)) {
                            Y.xK = reinterpret_cast<__half*>(take(kv_bytes(P)));
                            Y.xV = reinterpret_cast<__half*>(take(kv_bytes(P)));
                        }
                    }
                placed = ok && fit(maxn, false);
            }
            if (!placed) {
                size_t fr = 0;
                for (auto& sp : d.spans) fr += sp.n;
                std::fprintf(stderr, "layer-split prefill: card %d: no room for %d tokens (%.2f GiB to borrow in %zu pieces); the batched path\n", d.dev, P,
                             gib((double) fr), d.spans.size());
                return false;
            }
            int ns0 = maxn;
            if (borrow) {
                int lo = 0, hi = maxn;   // the fewest streamed records that fit
                while (lo < hi) { const int mid = (lo + hi) / 2; if (fit(mid, false)) hi = mid; else lo = mid + 1; }
                ns0 = lo;
            }
            fit(ns0, true);
            d.depth = 2;
            if (picture && !borrow && D.size() > 1) {
                const char* limit = std::getenv("AE_VIS_PREFETCH");
                const int depth = limit ? std::min(LpDev::max_slots, std::atoi(limit)) : LpDev::max_slots;
                int need = 2;
                size_t dense = 0, stride = L[d.layers.front()].exp_stride;
                for (int l : d.layers) {
                    dense = std::max(dense, L[l].exp_off);
                    if (stride != L[l].exp_stride) stride = 0;
                }
                for (const auto& g : (lm ? GL : G))
                    if (g.card == d.dev) need = std::max(need, (int) g.layers.size());
                if (paired && need > depth) return false;
                // With two chunks keep the entire group for both visits. The first two slots
                // were placed above. Fit the rest around the card's resident experts, splitting
                // only on record boundaries. A failed reservation falls back to a single chunk.
                while (d.depth < std::min(need, depth)) {
                    const int sl = d.depth;
                    d.extra[sl].clear();
                    if (paired) {
                        if (!stride) return false;
                        d.slot[sl] = take(dense);
                        if (!ok) return false;
                        auto& runs = d.extra[sl];
                        for (int r = 0; r < maxn; ++r) {
                            uint8_t* q = take(stride);
                            if (!ok) return false;
                            if (!runs.empty() && runs.back().dst + stride * runs.back().count == q) ++runs.back().count;
                            else runs.push_back({q, r, 1});
                        }
                    } else {
                        d.slot[sl] = take(d.slot_bytes);
                        if (!ok) break;
                    }
                    ++d.depth;
                }
                int run = 0;
                for (const auto& g : (lm ? GL : G)) if (g.card == d.dev)
                    for (size_t i = 0; i < g.layers.size(); ++i)
                        L[g.layers[i]].pass_slot[g.pass[i]] = run++ % d.depth;
                if (std::getenv("AE_LP_VERBOSE"))
                    std::fprintf(stderr, "picture prefill: card %d: %d weight slots of %.0f MiB, %d chunks\n", d.dev, d.depth, d.slot_bytes / 1048576.0, nchunks);
            }
            for (auto& sp : d.spans) kv_borrowed |= sp.kv && sp.used;
            if (std::getenv("AE_LP_VERBOSE")) {
                size_t sb = 0, bb = 0, used = 0;
                for (int l : d.layers) { sb += L[l].exp_off + (size_t) L[l].n_s * L[l].exp_stride; bb += (size_t) (L[l].n_non - L[l].n_s) * L[l].exp_stride; }
                for (auto& sp : d.spans) used += sp.used;
                std::fprintf(stderr, "layer-split prefill: card %d: %s, every chunk streams %.2f GiB (%d records a layer at most), %.2f GiB of experts stay; %.2f GiB used\n",
                             d.dev, borrow ? "borrowing" : "streaming", gib((double) sb), ns0, gib((double) bb), gib((double) used));
            }
            // the expert tables: the card's own experts where the decode keeps them, the rest in the slot or borrowed
            for (int l : d.layers) {
                LpLayer& Y = L[l];
                LayerC& LC = e.cards[d.dev].L[l];
                std::vector<int> idx(h.n_expert, -1);
                for (int x = 0; x < h.n_expert; ++x) if (e.owner[l][x] == d.dev) idx[x] = e.slot_of[l][x];
                std::vector<uint8_t*> bp(Y.n_non, nullptr);
                int r = Y.n_s;
                for (auto& [q, cnt] : Y.bruns) for (int j = 0; j < cnt; ++j) bp[r++] = q + (size_t) j * Y.exp_stride;
                const DevMat* M[3] = {&LC.eg, &LC.eu, &LC.ed};
                const size_t qo[3] = {Y.eg_q, Y.eu_q, Y.ed_q}, dof[3] = {Y.eg_d, Y.eu_d, Y.ed_d};
                for (int sl = 0; sl < 2; ++sl)
                    for (int mtx = 0; mtx < 3; ++mtx) {
                        std::vector<const uint8_t*> pw(h.n_expert);
                        std::vector<const __half*> pd(h.n_expert);
                        for (int x = 0; x < h.n_expert; ++x) {
                            if (idx[x] >= 0) {
                                pw[x] = M[mtx]->w + (size_t) idx[x] * M[mtx]->w_stride;
                                pd[x] = M[mtx]->d + (size_t) idx[x] * M[mtx]->d_stride;
                            } else {
                                const int rr = Y.rec[x];
                                const int slot = d.depth > 2 ? Y.pass_slot[sl] : sl;
                                const uint8_t* b = rr >= Y.n_s ? bp[rr] : d.extra[slot].empty() ? d.slot[slot] + Y.exp_off + (size_t) rr * Y.exp_stride : nullptr;
                                if (!d.extra[slot].empty()) {
                                    for (const auto& part : d.extra[slot])
                                        if (rr >= part.first && rr < part.first + part.count)
                                            b = part.dst + (size_t) (rr - part.first) * Y.exp_stride;
                                }
                                pw[x] = b + qo[mtx];
                                pd[x] = reinterpret_cast<const __half*>(b + dof[mtx]);
                            }
                        }
                        CK(cudaMemcpy(Y.pw[sl][mtx], pw.data(), h.n_expert * sizeof(void*), cudaMemcpyHostToDevice));
                        CK(cudaMemcpy(Y.pd[sl][mtx], pd.data(), h.n_expert * sizeof(void*), cudaMemcpyHostToDevice));
                    }
            }
            // the decode's units that were written over, by the phase after which they can go back (the latest of the
            // areas they touch)
            std::sort(d.areas.begin(), d.areas.end(), [](const LpDev::Area& a, const LpDev::Area& b) { return a.p < b.p; });
            d.rplan.assign(d.layers.size() + 1, {});
            auto plan_of = [&](int ph) -> std::vector<LpDev::URun>& { return d.rplan[ph == FIN ? d.layers.size() : (size_t) ph]; };
            for (const auto& u : d.uruns) {
                int cur = -1, start = 0;
                auto flush = [&](int upto) {
                    if (cur >= 0 && upto > start) plan_of(cur).push_back({u.dst + (size_t) start * u.dpitch, u.dpitch, u.src + (size_t) start * u.spitch, u.spitch, u.width, upto - start});
                };
                for (int j = 0; j < u.count; ++j) {
                    uint8_t* a = u.dst + (size_t) j * u.dpitch;
                    uint8_t* b = a + u.width;
                    auto it = std::upper_bound(d.areas.begin(), d.areas.end(), a, [](uint8_t* v, const LpDev::Area& ar) { return v < ar.p + ar.n; });
                    int ph = -1;
                    for (; it != d.areas.end() && it->p < b; ++it) ph = std::max(ph, it->phase);
                    if (ph != cur) { flush(j); cur = ph; start = j; }
                }
                flush(u.count);
            }
            // the last phase row by row, for k_gather_rows
            std::vector<GRow> rows;
            for (const auto& u : d.rplan[d.layers.size()])
                for (int j = 0; j < u.count; ++j) rows.push_back({u.src + (size_t) j * u.spitch, u.dst + (size_t) j * u.dpitch, u.width});
            if ((int) rows.size() > d.cap_grows) {
                if (d.grows) CK(cudaFree(d.grows));
                d.cap_grows = (int) rows.size() + 1024;
                CK(cudaMalloc(&d.grows, (size_t) d.cap_grows * sizeof(GRow)));
            }
            d.n_grows = (int) rows.size();
            if (!rows.empty() && back_mode == 2) CK(cudaMemcpy(d.grows, rows.data(), rows.size() * sizeof(GRow), cudaMemcpyHostToDevice));
            d.b_dst.clear(); d.b_src.clear(); d.b_n.clear();
            for (const auto& r : rows) { d.b_dst.push_back(r.dst); d.b_src.push_back(r.src); d.b_n.push_back(r.n); }
        }
        return true;
    }
    void put_back(LpDev& d, size_t phase_i) {
        for (const auto& u : d.rplan[phase_i]) {
            if (u.count == 1) CK(cudaMemcpyAsync(u.dst, u.src, u.width, cudaMemcpyHostToDevice, d.fs));
            else CK(cudaMemcpy2DAsync(u.dst, u.dpitch, u.src, u.spitch, u.width, (size_t) u.count, cudaMemcpyHostToDevice, d.fs));
        }
    }
    unsigned long long checksum(int c) {
        Card& k = e.cards[c];
        LpDev* d = nullptr;
        for (auto& dd : D) if (dd.dev == c) d = &dd;
        if (!k.arena || !d) return 0;
        CK(cudaSetDevice(c));
        CK(cudaMemset(d->sum, 0, 8));
        k_lp_sum<<<112, 256>>>(reinterpret_cast<const unsigned long long*>(k.arena), k.arena_bytes / 8, d->sum);
        unsigned long long v = 0;
        CK(cudaMemcpy(&v, d->sum, 8, cudaMemcpyDeviceToHost));
        return v;
    }

    bool init(int cards) {
        if (!plan(cards)) return false;
        {   // the pinned copy (and the hand-over's KV room) must leave the machine room: MemAvailable at least those and 24 GiB
            size_t avail = 0, kvroom = 0;
            for (int l = 0; l < h.n_layer; ++l) kvroom += h.attn[l] ? (size_t) (GL.empty() || !e.loop->is_core(l) ? 2 : 4) * e.ctx_max * h.n_kv * h.hd * 2 : 0;
            if (FILE* f = std::fopen("/proc/meminfo", "r")) {
                char line[256];
                while (std::fgets(line, sizeof line, f)) if (std::sscanf(line, "MemAvailable: %zu kB", &avail) == 1) { avail <<= 10; break; }
                std::fclose(f);
            }
            if (avail && avail < total + kvroom + ((size_t) 24 << 30)) {
                std::fprintf(stderr, "layer-split prefill: off (%.1f GiB of RAM available, the copy needs %.1f GiB and 24 GiB stay free)\n", gib((double) avail),
                             gib((double) (total + kvroom)));
                return false;
            }
        }
        if (const char* v = std::getenv("AE_LP_CHUNK")) N = std::max(256, std::atoi(v));
        if (const char* v = std::getenv("AE_LP_SUB")) S = std::max(1, std::atoi(v));
        S = std::min(S, N);
        N_cfg = N;
        S_cfg = S;
        CK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));
        D.resize(cards);
        for (int c = 0; c < cards; ++c) D[c].dev = c;
        for (int l = 0; l < h.n_layer; ++l) D[L[l].card].layers.push_back(l);
        if (e.lora)
            for (int l = 0; l < h.n_layer; ++l)
                for (int t = 0; t < LT_N; ++t) L[l].lo[t] = e.lora_slice(l, t, 0, L[l].card, true);
        build();
        // the engine's rebalance leaves each layer's experts on the card that runs it here, and asks for the borrowable
        // spans again after it moved others
        e.lp_card.assign(h.n_layer, -1);
        for (int l = 0; l < h.n_layer; ++l) e.lp_card[l] = L[l].card;
        e.on_placement = [this]() { for (auto& d : D) spans_init(d); };
        for (auto& d : D) {
            alloc_dev(d);
            spans_init(d);
            // the least a prompt of N tokens needs: the buffers, the KV, two slots with every record it does not hold (with
            // the Loop: its second streams and its second pass's KV)
            lm = !GL.empty();
            size_t need = buffers(d, [](size_t) -> uint8_t* { return nullptr; });
            lm = false;
            size_t slot = 0;
            for (int l : d.layers) {
                slot = std::max(slot, L[l].bytes);
                if (h.attn[l]) need += (size_t) (!GL.empty() && e.loop->is_core(l) ? 4 : 2) * kv_bytes(std::min(e.ctx_max, std::max(N, 32768)));
            }
            need += 2 * lp_al(slot);
            size_t have = 0;
            for (auto& sp : d.spans) have += sp.n;
            if (have < need + ((size_t) 64 << 20)) {   // the card's own spare memory makes up the rest
                size_t fr = 0, tot = 0;
                CK(cudaSetDevice(d.dev));
                CK(cudaMemGetInfo(&fr, &tot));
                const size_t keep = (size_t) 384 << 20, want = need + ((size_t) 64 << 20) - have;
                if (fr < keep + want) {
                    std::fprintf(stderr, "layer-split prefill: card %d: %.2f GiB to borrow and %.2f GiB free, needs %.2f GiB; off\n", d.dev, gib((double) have),
                                 gib((double) fr), gib((double) need));
                    return false;
                }
                CK(cudaMalloc(&d.priv, want));
                d.spans.push_back({d.priv, want, 0, false});
            }
            if (std::getenv("AE_LP_VERBOSE")) {
                size_t b = 0;
                for (auto& sp : d.spans) if (sp.put_back) b += sp.n;
                std::fprintf(stderr, "layer-split prefill: card %d: layers %d-%d, %.2f GiB of the decode's experts to borrow in %zu spans%s\n", d.dev,
                             d.layers.front(), d.layers.back(), gib((double) b), d.spans.size(), d.priv ? ", and spare memory" : "");
            }
        }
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
        // a group boundary's staging: the chunk's streams, pending block and inject (and with the Loop where the group
        // after takes them, its second streams); the two modes share the buffers, each has its events
        const size_t sw = (size_t) N * (h.HD + h.E + h.HC), swx = sw + (size_t) N * h.HD;
        const size_t nb0 = (G.size() - 1) * SD, nb1 = GL.empty() ? 0 : (GL.size() - 1) * SDL;
        for (size_t b = 0; b < std::max(nb0, nb1); ++b) {
            const bool x = b < nb1 && GL[b / SDL + 1].x_in;
            float* p = nullptr;
            CK(cudaHostAlloc(&p, (x ? swx : sw) * 4, cudaHostAllocPortable));
            stg.push_back(p);
        }
        auto events = [&](const std::vector<Group>& GG, int sd, std::vector<cudaEvent_t>& snt, std::vector<cudaEvent_t>& cns) {
            for (size_t gi = 0; gi + 1 < GG.size(); ++gi)
                for (int par = 0; par < sd; ++par) {
                    cudaEvent_t ev;
                    CK(cudaSetDevice(GG[gi].card)); CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)); snt.push_back(ev);
                    CK(cudaSetDevice(GG[gi + 1].card)); CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)); cns.push_back(ev);
                }
        };
        events(G, SD, sent, consumed);
        events(GL, SDL, sentL, consL);
        CK(cudaHostAlloc(&row_h, (size_t) (h.HD + h.E + h.HC) * 4, cudaHostAllocPortable));
        stage_bytes = std::max<size_t>((size_t) ((e.ctx_max + h.kpool - 1) / h.kpool / e.C + 2) * h.kpool * h.n_kv * h.hd * 2,
                                       std::max<size_t>((size_t) h.nv * h.sd * h.sd * 4, (size_t) (h.ple_k > 1 ? (h.ple_k - 1) * h.ngram : 1) * h.HD * 4));
        stage_bytes = std::max(stage_bytes, (size_t) e.max_blocks * h.idx_dim * 2);
        CK(cudaHostAlloc(&stage, stage_bytes, cudaHostAllocPortable));
        // the hand-over's room for the whole KV (used when a prompt borrows the decode's KV), at load rather than in a prompt
        if (!(std::getenv("AE_LP_KV_BORROW") && std::atoi(std::getenv("AE_LP_KV_BORROW")) == 0)) {
            int na = 0;
            for (int l = 0; l < h.n_layer; ++l) na += h.attn[l] ? (!GL.empty() && e.loop->is_core(l) ? 2 : 1) : 0;
            const int kc = std::min(e.ctx_max, std::max(e.kv_ctx, 65536));   // a longer prompt makes it larger then
            kvh_bytes = (size_t) na * 2 * ((size_t) (kc + h.kpool - 1) / h.kpool * h.kpool) * h.n_kv * h.hd * 2 + ((size_t) 64 << 20);
            CK(cudaHostAlloc(&kvh, kvh_bytes, cudaHostAllocPortable));
        }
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

    // ---- the Loop (lm): around a step, for tokens [s0, s0 + n) of the chunk --------------------------------------
    // the pending block into the streams, then zeroed (the step's own combine then adds nothing)
    void loop_combine(LpDev& d, int s0, int n, const int* nb) {
        k_hc_combine<<<dim3((h.HD + 255) / 256, n), 256, 0, d.s>>>(d.res + (size_t) s0 * h.HD, d.pinj + (size_t) s0 * h.HC, 1.f / (float) h.HC,
                                                                   d.pblk + (size_t) s0 * h.E, h.E, h.HC, h.HC, nb);
        CK(cudaMemsetAsync(d.pblk + (size_t) s0 * h.E, 0, (size_t) n * h.E * 4, d.s));
    }
    // before step (l, pass): the anchor kept entering the core; before each core layer of the second pass, the mixer
    // from m_prev (d.x); scratch: d.xn (the normed difference), d.gate (the low-rank product)
    void loop_before(LpDev& d, int l, int pass, int s0, int n, const int* nb, const Step* st) {
        const Loop& lp = *e.loop;
        const size_t o = (size_t) s0 * h.HD;
        if (pass == 0 && l == lp.cs) {
            loop_combine(d, s0, n, nb);
            CK(cudaMemcpyAsync(d.x + o, d.res + o, (size_t) n * h.HD * 4, cudaMemcpyDeviceToDevice, d.s));
        }
        if (pass >= 1) {
            loop_combine(d, s0, n, nb);
            if (e.loop_dbg & 2) return;
            const LoopCardW& w = lp.dev[d.dev];
            const int i = l - lp.cs;
            k_loop_norm<<<n, 256, 0, d.s>>>(d.res + o, d.x + o, w.w1[i], d.xn, h.HD, 1e-6f, nb);
            loop_batch(d.s, n, nb, d.xn, w.ma[i], w.mb[i], h.HD, lp.r_mix, d.gate, d.res + o, 1.f, -1.f, st, w.g[i]);
        }
    }
    // after step (ce - 1, 0): m_prev is the streams; the second pass starts from the anchor (the two swap)
    void loop_after(LpDev& d, int l, int pass, int s0, int n, const int* nb) {
        if (!(l == e.loop->ce - 1 && pass == 0)) return;
        loop_combine(d, s0, n, nb);
        const size_t o = (size_t) s0 * h.HD;
        k_lp_swap<<<4 * sm_count, 256, 0, d.s>>>(d.res + o, d.x + o, (size_t) n * h.HD);
    }
    // a block's LoRA of step (l, pass) (kind 0: the token mixer, 1: the MoE): y += 0.25 B(A x) (times cd_omega on the
    // closed tokens of a coda layer); scratch d.gate
    void loop_lora(LpDev& d, int l, int pass, int kind, const float* x, float* y, const Step* st, const int* nb, int n) {
        const Loop& lp = *e.loop;
        const int li = lp.lora(l, pass, kind);
        if (li < 0 || (e.loop_dbg & 1)) return;
        const LoopCardW& w = lp.dev[d.dev];
        const float cdv = lp.is_coda(l) ? lp.cd[l - lp.ce] : -1.f;
        loop_batch(d.s, n, nb, x, w.a[li], w.b[li], h.E, lp.rank, d.gate, y, Loop::kScale, cdv, st, nullptr);
    }

    // tokens [s0, s0 + n) of the chunk through layer l (in the Loop's pass `pass`); j: the batch's index in the chunk
    // (its counts on the card)
    void layer(LpDev& d, int l, int pass, int sl, int s0, int n, int j) {
        LpLayer& Y = L[l];
        LayerC LC = dec(d.dev, l, pass);
        float* y_state = pass ? Y.xstate : Y.state;
        float* y_ring = pass ? Y.xring : Y.ring;
        __half* y_K = pass ? Y.xK : Y.K;
        __half* y_V = pass ? Y.xV : Y.V;
        const uint8_t* base = d.slot[sl];
        const int table = d.depth > 2 ? pass : sl;
        const int E = h.E, HC = h.HC, HD = h.HD, K = h.k, nr = h.n_expert + 1;
        const float inv_hc = 1.f / (float) HC;
        const int* nb = d.cnt + CNT_SUB + j;
        const int* npk = d.cnt + CNT_PICK + j;
        float* res = d.res + (size_t) s0 * HD;
        const Step* st = d.st + s0;
        if (lm) loop_before(d, l, pass, s0, n, nb, st);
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
        const int dbg_last = d.dbg_last;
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
            lora_apply(Y.lo[LT_QKVZ], d.mixed, nullptr, E, loc, lq, n, nb, d.gate, d.s);
            lora_apply(Y.lo[LT_BA], d.mixed, nullptr, E, bab, lba, n, nb, d.gate, d.s);
            if (h.conv_k > 8) { std::fprintf(stderr, "layer-split prefill: conv kernel %d (8 at most)\n", h.conv_k); std::exit(1); }
            k_gdn_conv_lp<16><<<dim3((Y.ch + 255) / 256, (n + 15) / 16), 256, 0, d.s>>>(loc, lq, Y.cw, y_ring, convout, Y.ch, h.conv_k, st, nb);
            k_gdn_ring_lp<<<(Y.ch + 255) / 256, 256, 0, d.s>>>(loc, lq, y_ring, Y.ch, h.conv_k, st, nb);
            k_gdn_prep_b<<<dim3(nk, n), 128, 0, d.s>>>(convout, Y.ch, bab, bab + nv, lba, Y.dt, Y.A, qk, bd, nk, nv, h.eps, nb);
            if (rec_rw == 0) k_gdn_rec_h<32, 16><<<dim3(nv, 4), 64, 0, d.s>>>(qk, convout, Y.ch, bd, y_state, os, nk, nv, nb);
            else if (rec_rw == 1) k_gdn_rec_h<64, 16><<<dim3(nv, 2), 128, 0, d.s>>>(qk, convout, Y.ch, bd, y_state, os, nk, nv, nb);
            else if (rec_rw == 8) k_gdn_rec_lp<8><<<dim3(nv, 2), 256, 0, d.s>>>(qk, convout, Y.ch, bd, y_state, os, nk, nv, nb);
            else if (rec_rw == 4) k_gdn_rec_lp<4><<<dim3(nv, 4), 256, 0, d.s>>>(qk, convout, Y.ch, bd, y_state, os, nk, nv, nb);
            else if (rec_rw == 2) k_gdn_rec_lp<2><<<dim3(nv, 8), 256, 0, d.s>>>(qk, convout, Y.ch, bd, y_state, os, nk, nv, nb);
            else k_gdn_rec_b<<<dim3(nv, 8), 256, 0, d.s>>>(qk, convout, Y.ch, bd, y_state, os, nk, nv, st, nb);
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
            lora_apply(Y.lo[LT_SSM_OUT], go, nullptr, nvd, d.blk, E, n, nb, d.gate, d.s);
            if (lm) loop_lora(d, l, pass, 0, d.mixed, d.blk, st, nb, n);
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
            __half* qsh = bump<__half>(rp, (size_t) A * niq);
            __half* qsl = bump<__half>(rp, (size_t) A * niq);
            float* apart = bump<float>(rp, (size_t) A * lpart);
            float* mine = bump<float>(rp, (size_t) A * lmine);
            mm(d, base, Y.aq, d.xh, E, g + oq, n_g, nb, n);
            mm(d, base, Y.ak, d.xh, E, g + ok, n_g, nb, n);
            mm(d, base, Y.av, d.xh, E, g + ov, n_g, nb, n);
            mm(d, base, Y.aiq, d.xh, E, g + oiq, n_g, nb, n);
            mm(d, base, Y.aik, d.xh, E, g + oik, n_g, nb, n);
            lora_apply(Y.lo[LT_Q], d.mixed, nullptr, E, g + oq, n_g, n, nb, d.gate, d.s);
            lora_apply(Y.lo[LT_K], d.mixed, nullptr, E, g + ok, n_g, n, nb, d.gate, d.s);
            lora_apply(Y.lo[LT_V], d.mixed, nullptr, E, g + ov, n_g, n, nb, d.gate, d.s);
            k_norm_rope<<<dim3(h.n_head, n), 256, 0, d.s>>>(g + oq, 2 * h.hd, qn, h.hd, LC.qn_w, st, 0, h.kpool, h.n_rot, h.theta_scale, h.eps, n_g, nq, nb);
            k_norm_rope<<<dim3(h.n_kv, n), 256, 0, d.s>>>(g + ok, h.hd, kn, h.hd, LC.kn_w, st, 0, h.kpool, h.n_rot, h.theta_scale, h.eps, n_g, nkv, nb);
            k_kv_write<<<dim3(4, n), 256, 0, d.s>>>(kn, g + ov, y_K, y_V, st, 0, 1, h.kpool, nkv, nkv, n_g, nb);
            k_norm_rope<<<dim3(h.n_ih, n), 128, 0, d.s>>>(g + oiq, h.idx_dim, iqn, h.idx_dim, LC.iqn_w, st, 0, h.kpool, h.n_rot, h.theta_scale, h.eps, n_g,
                                                         niq, nb);
            k_idx_pool_lp<<<n / h.kpool + 2, 128, 0, d.s>>>(g + oik, n_g, LC.raw, LC.pooled, LC.ikn_w, st, h.kpool, h.n_rot, h.theta_scale, h.eps, nb);
            k_idx_raw_lp<<<1, 128, 0, d.s>>>(g + oik, n_g, LC.raw, st, h.kpool, nb);
            const float scale = 1.f / sqrtf((float) h.hd);
            const int G = h.n_head / h.n_kv;
            for (int a0 = 0, m = 0; a0 < n; a0 += A, ++m) {
                const int an = std::min(A, n - a0);
                const int* nba = d.cnt + CNT_MICRO + j * 64 + m;
                const Step& last_st = steps_h[d.c0 + s0 + a0 + an - 1];
                if (idx_tc && h.n_ih == 4 && h.idx_dim == 128) {
                    if (!steps_h[d.c0 + s0 + a0].dense || !last_st.dense) {
                        k_q_split<<<an, 128, 0, d.s>>>(iqn + (size_t) a0 * niq, niq, qsh, qsl, niq, nba);
                        const int nblk = last_st.n_pool;
                        k_idx_score_tc<<<dim3((nblk + 63) / 64, (an + 63) / 64), 128, 0, d.s>>>(qsh, qsl, LC.pooled, st + a0, 1.f / sqrtf((float) h.idx_dim), scores,
                                                                                            (size_t) e.max_blocks, nblk, nba);
                        if (attn_check && dbg_here && a0 <= dbg_last - s0 && dbg_last - s0 < a0 + an)
                            check_idx(d, LC, l, iqn + (size_t) a0 * niq, niq, st + a0, scores, an, nba, dbg_last - s0 - a0);
                    }
                } else
                    k_idx_score<<<dim3(56, an), 256, 0, d.s>>>(iqn + (size_t) a0 * niq, h.n_ih, LC.pooled, st + a0, 1.f / sqrtf((float) h.idx_dim), scores, niq,
                                                               (size_t) e.max_blocks, nba);
                k_idx_select<<<an, 1024, 0, d.s>>>(scores, st + a0, 0, 1, h.kpool, h.top_k / h.kpool, slots, nslots, (size_t) e.max_blocks, SC, nba);
                if (attn_test) k_lp_slots_test<<<an, 256, 0, d.s>>>(slots, SC, h.top_k, nba);
                const dim3 grid(Engine::kChunksB, h.n_kv, an);
                if (G == 8 && h.hd == ATT_HD && attn_tc_on) {
                    attn_tc<<<dim3(h.n_kv, an), 128, 0, d.s>>>(y_K, y_V, qn + (size_t) a0 * nq, st + a0, slots, nslots, h.n_kv, scale, att + (size_t) a0 * nq, nq, SC,
                                                             nq, nba);
                    if (attn_check && dbg_here && a0 <= dbg_last - s0 && dbg_last - s0 < a0 + an)
                        check_attn(d, Y, l, qn + (size_t) a0 * nq, st + a0, slots, nslots, att + (size_t) a0 * nq, apart, mine, an, nq, SC, lpart, lmine, scale, nba,
                                   dbg_last - s0 - a0);
                    continue;
                }
                if (G == 8)
                    attn_qsa_partial<8, 4><<<grid, 256, 0, d.s>>>(y_K, y_V, qn + (size_t) a0 * nq, st + a0, 0, slots, nslots, h.n_kv, scale, apart, nq, SC,
                                                                  (size_t) lpart, nba);
                else
                    attn_qsa_partial<12, 6><<<grid, 256, 0, d.s>>>(y_K, y_V, qn + (size_t) a0 * nq, st + a0, 0, slots, nslots, h.n_kv, scale, apart, nq, SC,
                                                                   (size_t) lpart, nba);
                if (union_stats && dbg_here && a0 + an > dbg_last - s0 && a0 <= dbg_last - s0) {   // AE_LP_UNION: how alike neighbours' picks are
                    std::vector<int> sl((size_t) an * SC), ns(an);
                    CK(cudaStreamSynchronize(d.s));
                    CK(cudaMemcpy(sl.data(), slots, sl.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(ns.data(), nslots, (size_t) an * 4, cudaMemcpyDeviceToHost));
                    for (int T : {2, 4, 8, 16, 32}) {
                        double sum_u = 0, sum_1 = 0; int tiles = 0;
                        for (int t0 = 0; t0 + T <= an; t0 += T) {
                            std::vector<int> u;
                            for (int i = 0; i < T; ++i) { for (int q = 0; q < ns[t0 + i]; q += h.kpool) u.push_back(sl[(size_t) (t0 + i) * SC + q] / h.kpool); sum_1 += ns[t0 + i] / (double) h.kpool; }
                            std::sort(u.begin(), u.end()); u.erase(std::unique(u.begin(), u.end()), u.end());
                            sum_u += u.size(); ++tiles;
                        }
                        if (tiles) std::fprintf(stderr, "layer %d tokens %d-%d: tiles of %2d, union %.0f blocks a tile, %.0f a token: %.2fx\n", l, s0 + a0, s0 + a0 + an - 1, T,
                                                sum_u / tiles, sum_1 / tiles / T, sum_u / (sum_1 / T));
                    }
                }
                attn_reduce_partial<<<dim3(h.n_head, an), 256, 0, d.s>>>(apart, Engine::kChunksB, h.n_head, mine, (size_t) lpart, (size_t) lmine, nba);
                k_attn_finish<<<dim3(h.n_head, an), 256, 0, d.s>>>(mine, (size_t) lmine, h.n_head, att + (size_t) a0 * nq, nq, nba, attn_recip);
            }
            k_attn_gate<<<dim3((nq + 255) / 256, n), 256, 0, d.s>>>(att, g + oq, h.hd, gated, nq, n_g, nb);
            to_half(gated, nq, d.xh, nq, nq, nb, n, d.s);
            mm(d, base, Y.ao, d.xh, nq, d.blk, E, nb, n);
            lora_apply(Y.lo[LT_O], gated, nullptr, nq, d.blk, E, n, nb, d.gate, d.s);
            if (lm) loop_lora(d, l, pass, 0, d.mixed, d.blk, st, nb, n);
        }
        // the MoE
        if (dbg_here) CK(cudaMemcpyAsync(dbg_o + HD + 2 * E + HC, d.blk + (size_t) (dbg_last - s0) * E, (size_t) E * 4, cudaMemcpyDeviceToHost, d.s));
        pend = Engine::PendB{inj_a.inj, inj_a.ld, d.blk};
        const Engine::PendB inj_f = hc_mix(d, LC.hcf, base, Y.hcf_down, Y.hcf_inj, Y.hcf_up, res, pend, d.lo2, d.inj2, d.mixed, nb, n);
        gemm(LC.router, d.mixed, E, d.rlog, nr, nb, n, d.s);
        lora_apply(Y.lo[LT_ROUTER], d.mixed, nullptr, E, d.rlog, nr, n, nb, d.gate, d.s);
        k_route<<<n, 256, 0, d.s>>>(d.rlog, h.n_expert, K, d.ids, d.wts, d.place, 0, d.lids, d.cpu_need, nr, nb);
        k_lp_count<<<h.n_expert, 256, 0, d.s>>>(d.ids, nb, K, d.ecnt);
        k_lp_offsets<<<1, 32, 0, d.s>>>(d.ecnt, h.n_expert, 64, d.eoff, d.etst, d.prof + (size_t) l * h.n_expert);
        k_lp_fill<<<h.n_expert, 256, 0, d.s>>>(d.ids, nb, K, d.eoff, d.list);
        to_half(d.mixed, E, d.xh, E, E, nb, n, d.s);
        const int fs = (int) Y.shg.rows;
        mm(d, base, Y.shg, d.xh, E, d.shg_y, fs, nb, n);
        mm(d, base, Y.shu, d.xh, E, d.shu_y, fs, nb, n);
        lora_apply(Y.lo[LT_SHG], d.mixed, nullptr, E, d.shg_y, fs, n, nb, d.gate, d.s);
        lora_apply(Y.lo[LT_SHU], d.mixed, nullptr, E, d.shu_y, fs, n, nb, d.gate, d.s);
        to_half(d.shg_y, fs, d.xh2, fs, fs, nb, n, d.s, d.shu_y);
        mm(d, base, Y.shd, d.xh2, fs, d.ysh, E, nb, n);
        lora_apply(Y.lo[LT_SHD], d.shg_y, d.shu_y, fs, d.ysh, E, n, nb, d.gate, d.s);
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
            a.wz = Y.pw[table][0]; a.dz = Y.pd[table][0]; a.R = h.ff; a.K = E; a.X = d.xh; a.x_ld = E; a.Y = gy; a.y_ld = h.ff; a.xdiv = K;
            gemm_h(W_Q8, a, tiles, d.s, 64);
            a.wz = Y.pw[table][1]; a.dz = Y.pd[table][1]; a.Y = uy;
            gemm_h(W_Q8, a, tiles, d.s, 64);
            to_half(gy, h.ff, hh, h.ff, h.ff, npk, (int) P, d.s, uy);
            a.wz = Y.pw[table][2]; a.dz = Y.pd[table][2]; a.R = E; a.K = h.ff; a.X = hh; a.x_ld = h.ff; a.Y = dy; a.y_ld = E; a.xdiv = 1;
            gemm_h(W_Q8, a, tiles, d.s, 64);
            k_moe_sum<<<dim3((E + 255) / 256, n), 256, 0, d.s>>>(dy, d.lids, d.wts, K, d.ysh, d.rlog + h.n_expert, E, d.pblk + (size_t) s0 * E, nr, nb);
        }
        if (lm) loop_lora(d, l, pass, 1, d.mixed, d.pblk + (size_t) s0 * E, st, nb, n);
        k_lp_keep<<<n, 32, 0, d.s>>>(inj_f.inj, inj_f.ld, d.pinj + (size_t) s0 * HC, HC, nb);
        if (lm) loop_after(d, l, pass, s0, n, nb);
    }

    // ---- the prompt ----------------------------------------------------------------------------------------------
    Step step_of(int p) const {
        Step s{};
        s.pos = p;
        s.n_pool = (p + 1) / h.kpool;
        s.dense = s.n_pool <= h.top_k / h.kpool;
        s.n_local[0] = p + 1;   // one card holds every position
        s.closed = e.closed_at(p);
        e.rope_pos(p, s.rp);
        e.rope_pos((p / h.kpool) * h.kpool, s.bp);
        s.rn = 1 << 30;         // one sequence's rows, however the chunk is cut into batches
        return s;
    }

    // the weights of the card's i-th layer run of the prompt into slot i % 2, once the run two before is done
    // AE_LP_ATTN_CHECK: a micro-batch's attention by both kernels and in double precision on the host, for a few tokens
    void check_attn(LpDev& d, LpLayer& Y, int l, const float* q, const Step* st, const int* slots, const int* nslots, const float* att_tc, float* apart,
                    float* mine, int an, int nq, int SC, int lpart, int lmine, float scale, const int* nba, int last) {
        const int G = h.n_head / h.n_kv, D = h.hd;
        float* att2;
        CK(cudaMalloc(&att2, (size_t) an * nq * 4));
        attn_qsa_partial<8, 4><<<dim3(Engine::kChunksB, h.n_kv, an), 256, 0, d.s>>>(Y.K, Y.V, q, st, 0, slots, nslots, h.n_kv, scale, apart, nq, SC,
                                                                                   (size_t) lpart, nba);
        attn_reduce_partial<<<dim3(h.n_head, an), 256, 0, d.s>>>(apart, Engine::kChunksB, h.n_head, mine, (size_t) lpart, (size_t) lmine, nba);
        k_attn_finish<<<dim3(h.n_head, an), 256, 0, d.s>>>(mine, (size_t) lmine, h.n_head, att2, nq, nba);
        CK(cudaStreamSynchronize(d.s));
        int nb = 0;
        CK(cudaMemcpy(&nb, nba, 4, cudaMemcpyDeviceToHost));
        std::vector<float> hq((size_t) an * nq), ht((size_t) an * nq), ho((size_t) an * nq);
        std::vector<int> hs((size_t) an * SC), hn(an);
        std::vector<Step> hst(an);
        CK(cudaMemcpy(hq.data(), q, hq.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ht.data(), att_tc, ht.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ho.data(), att2, ho.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hs.data(), slots, hs.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hn.data(), nslots, hn.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hst.data(), st, hst.size() * sizeof(Step), cudaMemcpyDeviceToHost));
        CK(cudaFree(att2));
        double et = 0, eo = 0, nr = 0, wt = 0, wo = 0;
        int used = 0;
        for (int tk : {0, 1, nb / 3, nb / 2, nb - 2, last}) {
            if (tk < 0 || tk >= nb) continue;
            const bool dense = hst[tk].dense;
            const int n = dense ? hst[tk].n_local[0] : hn[tk];
            int mx = 0;
            std::vector<int> sl(n);
            for (int i = 0; i < n; ++i) { sl[i] = dense ? i : hs[(size_t) tk * SC + i]; mx = std::max(mx, sl[i]); }
            std::vector<__half> K((size_t) (mx + 1) * h.n_kv * D), V(K.size());
            CK(cudaMemcpy(K.data(), Y.K, K.size() * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(V.data(), Y.V, V.size() * 2, cudaMemcpyDeviceToHost));
            double tt = 0, to = 0, tr = 0;
            for (int hh = 0; hh < h.n_head; ++hh) {
                const int kv = hh / G;
                const float* qq = &hq[(size_t) tk * nq + (size_t) hh * D];
                std::vector<double> sc(n);
                double M = -1e300;
                for (int i = 0; i < n; ++i) {
                    double a = 0;
                    const __half* kr = &K[((size_t) sl[i] * h.n_kv + kv) * D];
                    for (int x = 0; x < D; ++x) a += (double) qq[x] * (double) __half2float(kr[x]);
                    sc[i] = a * scale;
                    M = std::max(M, sc[i]);
                }
                double L = 0;
                for (int i = 0; i < n; ++i) { sc[i] = std::exp(sc[i] - M); L += sc[i]; }
                for (int x = 0; x < D; ++x) {
                    double o = 0;
                    for (int i = 0; i < n; ++i) o += sc[i] * (double) __half2float(V[((size_t) sl[i] * h.n_kv + kv) * D + x]);
                    o /= L;
                    const double a = ht[(size_t) tk * nq + (size_t) hh * D + x], b = ho[(size_t) tk * nq + (size_t) hh * D + x];
                    tt += (a - o) * (a - o); to += (b - o) * (b - o); tr += o * o;
                }
            }
            et += tt; eo += to; nr += tr; ++used;
            wt = std::max(wt, std::sqrt(tt / tr)); wo = std::max(wo, std::sqrt(to / tr));
        }
        std::fprintf(stderr, "attention check, layer %d (%d tokens, %s): relative error vs double: tensor-core %.3e (worst token %.3e), old %.3e (worst %.3e)\n", l, used,
                     hst[last].dense ? "dense" : "picked", std::sqrt(et / nr), wt, std::sqrt(eo / nr), wo);
    }
    // AE_LP_ATTN_CHECK: the indexer scores of a few tokens by both kernels and in double precision on the host
    void check_idx(LpDev& d, LayerC& LC, int l, const float* q, int ld_q, const Step* st, const float* sc_tc, int an, const int* nba, int last) {
        float* sc2;
        CK(cudaMalloc(&sc2, (size_t) an * e.max_blocks * 4));
        k_idx_score<<<dim3(56, an), 256, 0, d.s>>>(q, h.n_ih, LC.pooled, st, 1.f / sqrtf((float) h.idx_dim), sc2, ld_q, (size_t) e.max_blocks, nba);
        CK(cudaStreamSynchronize(d.s));
        int nb = 0;
        CK(cudaMemcpy(&nb, nba, 4, cudaMemcpyDeviceToHost));
        std::vector<Step> hst(an);
        CK(cudaMemcpy(hst.data(), st, hst.size() * sizeof(Step), cudaMemcpyDeviceToHost));
        double et = 0, eo = 0, nr = 0;
        int used = 0, flips_t = 0, flips_o = 0, picks = 0;
        for (int tk : {0, nb / 2, last}) {
            if (tk < 0 || tk >= nb || hst[tk].dense) continue;
            const int n = hst[tk].n_pool, D = h.idx_dim;
            std::vector<float> a(n), b(n), qq((size_t) h.n_ih * D);
            std::vector<__half> K((size_t) n * D);
            CK(cudaMemcpy(a.data(), sc_tc + (size_t) tk * e.max_blocks, (size_t) n * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), sc2 + (size_t) tk * e.max_blocks, (size_t) n * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(qq.data(), q + (size_t) tk * ld_q, qq.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(K.data(), LC.pooled, K.size() * 2, cudaMemcpyDeviceToHost));
            std::vector<double> r(n);
            for (int j = 0; j < n; ++j) {
                double s = 0;
                for (int hh = 0; hh < h.n_ih; ++hh) {
                    double dd = 0;
                    for (int x = 0; x < D; ++x) dd += (double) qq[(size_t) hh * D + x] * (double) __half2float(K[(size_t) j * D + x]);
                    s += std::max(dd, 0.0) / std::sqrt((double) D);
                }
                r[j] = s;
                et += (a[j] - s) * (a[j] - s); eo += (b[j] - s) * (b[j] - s); nr += s * s;
            }
            // the top picks by each (ties: the lower block), against the double ones
            const int top = std::min(n, h.top_k / h.kpool);
            auto pick = [&](auto& v) { std::vector<int> ix(n); for (int j = 0; j < n; ++j) ix[j] = j;
                std::stable_sort(ix.begin(), ix.end(), [&](int x, int y) { return v[x] > v[y]; }); ix.resize(top); std::sort(ix.begin(), ix.end()); return ix; };
            const auto pr = pick(r), pa = pick(a), pb = pick(b);
            std::vector<int> df;
            std::set_symmetric_difference(pr.begin(), pr.end(), pa.begin(), pa.end(), std::back_inserter(df)); flips_t += (int) df.size() / 2; df.clear();
            std::set_symmetric_difference(pr.begin(), pr.end(), pb.begin(), pb.end(), std::back_inserter(df)); flips_o += (int) df.size() / 2;
            picks += top; ++used;
        }
        CK(cudaFree(sc2));
        if (used)
            std::fprintf(stderr, "indexer check, layer %d (%d tokens): relative error vs double: tensor-core %.3e, old %.3e; picks unlike the double ones: tensor-core %d, old %d of %d\n",
                         l, used, std::sqrt(et / nr), std::sqrt(eo / nr), flips_t, flips_o, picks);
    }
    // a big host-to-card copy in pieces: the copy engine takes copies in the order they are queued, so a piece of another
    // stream (a chunk's input, a count) waits behind one piece, not the whole copy
    static void copy_h2d(void* dst, const void* src, size_t n, cudaStream_t st) {
        constexpr size_t PIECE = (size_t) 32 << 20;
        for (size_t o = 0; o < n; o += PIECE)
            CK(cudaMemcpyAsync((uint8_t*) dst + o, (const uint8_t*) src + o, std::min(PIECE, n - o), cudaMemcpyHostToDevice, st));
    }
    void trace(LpDev& d, char kind, int l = -1) {
        if (!trace_on) return;
        cudaEvent_t ev;
        CK(cudaEventCreate(&ev));
        CK(cudaEventRecord(ev, d.s));
        d.tr.push_back(ev); d.tr_kind.push_back(kind); d.tr_layer.push_back(l);
    }
    void fill(LpDev& d, int l, cudaStream_t st) {
        LpLayer& Y = L[l];
        int r = Y.n_s;
        for (auto& [q, cnt] : Y.bruns) {
            copy_h2d(q, Y.host + Y.exp_off + (size_t) r * Y.exp_stride, (size_t) cnt * Y.exp_stride, st);
            r += cnt;
        }
        CK(cudaEventRecord(Y.filled, st));
    }
    void stream(LpDev& d, int i) {
        const int l = d.runs[i], sl = i % d.depth;
        // the copy engine takes copies in the order they are queued, whatever their stream: the card that starts the
        // pipeline gets each layer's borrowed experts just before the layer's first run, not all of them first
        if (d.jit_fill && std::find(d.runs.begin(), d.runs.begin() + i, l) == d.runs.begin() + i) fill(d, l, d.cs);
        CK(cudaStreamWaitEvent(d.cs, d.freed[sl], 0));
        const auto& Y = L[l];
        if (d.extra[sl].empty()) copy_h2d(d.slot[sl], Y.host, Y.exp_off + (size_t) Y.n_s * Y.exp_stride, d.cs);
        else {
            copy_h2d(d.slot[sl], Y.host, Y.exp_off, d.cs);
            for (const auto& part : d.extra[sl]) {
                const int cnt = std::min(Y.n_s - part.first, part.count);
                if (cnt > 0) copy_h2d(part.dst, Y.host + Y.exp_off + (size_t) part.first * Y.exp_stride, (size_t) cnt * Y.exp_stride, d.cs);
            }
        }
        CK(cudaEventRecord(d.loaded[sl], d.cs));
    }

    // the last prompt's put-back done (the copies go on while the first token is handed out; the decode's streams
    // wait for them on the card, this waits on the host: before the next prompt or a rebalance moves experts)
    bool back_pending = false;
    void settle() {
        if (!back_pending) return;
        for (auto& d : D) { CK(cudaSetDevice(d.dev)); CK(cudaStreamSynchronize(d.fs)); }
        back_pending = false;
    }

    // the layer states a prompt fills: every layer's, then with the Loop (lm) each core layer's second pass
    std::vector<std::pair<int, int>> units() const {
        std::vector<std::pair<int, int>> u;
        for (int l = 0; l < h.n_layer; ++l) u.push_back({l, 0});
        if (lm) for (int l = e.loop->cs; l < e.loop->ce; ++l) u.push_back({l, 1});
        return u;
    }
    int uidx(int l, int p) const { return p ? h.n_layer + (l - e.loop->cs) : l; }
    float* u_state(int l, int p) { return p ? L[l].xstate : L[l].state; }
    float* u_ring(int l, int p) { return p ? L[l].xring : L[l].ring; }
    __half* u_K(int l, int p) { return p ? L[l].xK : L[l].K; }
    __half* u_V(int l, int p) { return p ? L[l].xV : L[l].V; }
    // the decode's layer of a state on card c, its states the engine's current sequence's (the steps here have sq, kb and
    // pb 0: the pointers carry the offsets)
    LayerC dec(int c, int l, int p) const { return e.view(p ? e.cards[c].LP[p - 1][l - e.loop->cs] : e.cards[c].L[l]); }

    // the prompt toks at positions B .. B + P (B = e.pos: a prompt that continues the sequence starts from the decode's
    // state of its first B positions, see takeover)
    bool run(const std::vector<int>& toks, bool want_logits) {
        const int B = e.pos;
        lm = e.lmode != 0;
        if (!ready || (lm && GL.empty()) || (B > 0 && !offset_on) || toks.empty() || (int) toks.size() < min_tokens) return false;
        if (B + (int) toks.size() <= e.ctx_max) e.ensure_kv(B + (int) toks.size());
        if (!e.lp_ok) return false;
        e.hold_still();
        e.flush();
        e.placed();
        settle();
        const double t0 = now_ms();
        const int P = (int) toks.size(), E = h.E, HD = h.HD, T = B + P;
        // one chunk: the buffers (and what the prompt borrows from the decode's experts) for its own length
        N = P <= N_cfg ? std::min(N_cfg, (P + 255) / 256 * 256) : N_cfg;
        S = std::min(S_cfg, N);
        if (T > e.ctx_max) { std::fprintf(stderr, "context full (%d)\n", e.ctx_max); std::exit(1); }
        // the groups of this mode, its staging per boundary and their events
        const std::vector<Group>& GG = lm ? GL : G;
        const int sd = lm ? SDL : SD;
        std::vector<cudaEvent_t>& snt = lm ? sentL : sent;
        std::vector<cudaEvent_t>& cns = lm ? consL : consumed;
        int nchunks = (P + N - 1) / N, NG = (int) GG.size();
        const bool check = std::getenv("AE_LP_CHECK") != nullptr;
        std::vector<unsigned long long> sum0(D.size());
        if (check) for (size_t i = 0; i < D.size(); ++i) sum0[i] = checksum(D[i].dev);
        ms_takeover = 0;
        if (B > 0) takeover(B);   // before anything is written into what the prompt borrows
        const double tc0 = now_ms();
        const bool picture = std::any_of(e.spans.begin(), e.spans.end(), [=](const auto& sp) { return sp.p0 >= B && sp.p0 < T; });
        const bool short_image = picture && nchunks == 1 && D.size() > 1 && !std::getenv("AE_LP_BORROW");
        bool paired = short_image && P >= 1536 && max_chunks >= 2 && !std::getenv("AE_VIS_SINGLE");
        if (paired) {
            const int full = N;
            N = ((P + 255) / 256) * 128; // earlier tokens of the next group overlap the previous group's tail
            S = std::min(S_cfg, N);
            if (carve(T, 2, true, true)) nchunks = 2;
            else { paired = false; N = full; S = std::min(S_cfg, N); }
        }
        if (!paired && !carve(T, nchunks, short_image, false)) return false;
        if (kv_borrowed) others_kv(false);   // the other sequences' KV out of what the prompt borrows
        ms_carve = now_ms() - tc0;
        e.history.resize(B);
        e.history.insert(e.history.end(), toks.begin(), toks.end());
        for (int p = 0; p < P; ++p) steps_h[p] = step_of(B + p);
        for (auto& d : D) {
            CK(cudaSetDevice(d.dev));
            for (auto [l, ps] : units()) {
                if (L[l].card != d.dev) continue;
                LpLayer& Y = L[l];
                __half* const yK = u_K(l, ps);
                __half* const yV = u_V(l, ps);
                float* const ys = u_state(l, ps);
                float* const yr = u_ring(l, ps);
                if (B > 0) {   // the first B positions' state, gathered from the cards
                    const uint8_t* src = (h.attn[l] ? kvh : gdn_h) + pre_at[uidx(l, ps)];
                    if (h.attn[l]) {
                        const int C = e.C, kp = h.kpool, nblk = (B + kp - 1) / kp;
                        const size_t rowB = (size_t) h.n_kv * h.hd * 2;
                        for (int c = 0; c < C; ++c) {
                            const int cnt = nblk > c ? (nblk - c + C - 1) / C : 0;
                            for (int kv = 0; kv < 2 && cnt; ++kv) {
                                __half* dst = (kv ? yV : yK) + (size_t) c * kp * (rowB / 2);
                                CK(cudaMemcpy2DAsync(dst, (size_t) C * kp * rowB, src, (size_t) kp * rowB, (size_t) kp * rowB, (size_t) cnt, cudaMemcpyHostToDevice, d.s));
                                src += (size_t) cnt * kp * rowB;
                            }
                        }
                    } else {
                        CK(cudaMemcpyAsync(ys, src, (size_t) h.nv * h.sd * h.sd * 4, cudaMemcpyHostToDevice, d.s));
                        CK(cudaMemcpyAsync(yr, src + (size_t) h.nv * h.sd * h.sd * 4, (size_t) (h.conv_k - 1) * Y.ch * 4, cudaMemcpyHostToDevice, d.s));
                    }
                } else if (ys) {
                    CK(cudaMemsetAsync(ys, 0, (size_t) h.nv * h.sd * h.sd * 4, d.s));
                    CK(cudaMemsetAsync(yr, 0, (size_t) (h.conv_k - 1) * Y.ch * 4, d.s));
                }
            }
            CK(cudaMemsetAsync(d.prof, 0, (size_t) h.n_layer * h.n_expert * 4, d.s));
            for (int i = 0; i < d.depth; ++i) CK(cudaEventRecord(d.freed[i], d.s));
        }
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
        for (auto& d : D) {
            CK(cudaSetDevice(d.dev));
            CK(cudaMemcpyAsync(d.st_all, steps_h, (size_t) P * sizeof(Step), cudaMemcpyHostToDevice, d.s));
            CK(cudaMemcpyAsync(d.cnt_all, cnt_h, (size_t) nchunks * CNT_N * 4, cudaMemcpyHostToDevice, d.s));
            for (auto ev : d.tr) CK(cudaEventDestroy(ev));
            d.tr.clear(); d.tr_kind.clear(); d.tr_layer.clear();
        }
        // the work: (chunk, group) in wavefront order (chunk + group, the later group first), so every card's stream
        // takes its items in an order that never waits on an item queued behind it
        struct Item { int k, g; };
        std::vector<Item> items;
        for (int k = 0; k < nchunks; ++k) for (int g = 0; g < NG; ++g) items.push_back({k, g});
        std::stable_sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.k + a.g != b.k + b.g ? a.k + a.g < b.k + b.g : a.g > b.g; });
        for (auto& d : D) { d.runs.clear(); d.issued = d.next_run = 0; d.items_done = 0; }
        {
            int steps = 0;
            for (auto& it : items) steps += (int) GG[it.g].layers.size();
            e.meter.begin(steps);
        }
        for (auto& it : items) if (!paired || it.k == 0) for (int l : GG[it.g].layers) D[GG[it.g].card].runs.push_back(l);
        // the borrowed experts, each layer's before its first run: on the other cards all at once now (their first input
        // comes after the first card's first item)
        for (auto& d : D) {
            CK(cudaSetDevice(d.dev));
            d.jit_fill = d.dev == GG[0].card;
            if (d.jit_fill) continue;
            std::vector<char> seen(h.n_layer, 0);
            for (int l : d.runs) {
                if (seen[l]) continue;
                seen[l] = 1;
                fill(d, l, d.fs);
            }
        }
        for (auto& d : D) if (!d.runs.empty()) {
            CK(cudaSetDevice(d.dev));
            // Issue one first, so that the input transfer can get onto the copy engine promptly.
            stream(d, d.issued++);
        }
        // one thread queues each card's work (a card's launch queue fills and blocks its thread, not the others'); one
        // makes the chunks' inputs ahead into the ring; host flags order the events the threads record and wait on
        const bool has_ple = h.ple_layer >= 0;
        f_ready.reset(nchunks); f_emb.reset(nchunks); f_ple.reset(nchunks);
        f_sent.reset((size_t) std::max(1, NG - 1) * nchunks); f_cons.reset((size_t) std::max(1, NG - 1) * nchunks);
        std::unique_ptr<Engine::PleAhead> rows;   // the n-gram table's rows from the SSD, ahead of the chunks
        if (has_ple && e.ple_file) rows = std::make_unique<Engine::PleAhead>(e, toks.data(), B, P, N, 3);
        std::thread prod([&]() {
            const int T = 12;
            for (int k = 0; k < nchunks; ++k) {
                const int c0 = k * N, nc = std::min(N, P - c0), r = k % R;
                if (k >= R) {   // the ring slot, once chunk k - R's inputs are on their cards
                    f_emb.wait(k - R);
                    CK(cudaEventSynchronize(emb_done[r]));
                    if (has_ple) { f_ple.wait(k - R); CK(cudaEventSynchronize(ple_done[r])); }
                }
                float* eb = emb_h + (size_t) r * N * E;
                float* pb = ple_h + (size_t) r * N * E;
                std::vector<std::thread> w;
                const uint8_t* raw = rows ? rows->get(k) : nullptr;
                for (int i = 0; i < T; ++i)
                    w.emplace_back([&, i]() {
                        for (int t = i; t < nc; t += T) {
                            e.input_row(toks[c0 + t], B + c0 + t, eb + (size_t) t * E);
                            if (raw) e.ple_dequant(raw + (size_t) t * e.ple_token_bytes(), pb + (size_t) t * E);
                            else if (has_ple) e.ple_rows(toks[c0 + t], B + c0 + t, pb + (size_t) t * E);
                        }
                    });
                for (auto& t : w) t.join();
                f_ready.set(k);
            }
        });
        auto issue = [&](int card) {
            LpDev& d = D[card];
            CK(cudaSetDevice(d.dev));
            for (const Item& it : items) {
                if (GG[it.g].card != card) continue;
                const int k = it.k, g = it.g, c0 = k * N, nc = std::min(N, P - c0), r = k % R, par = k % sd;
                float* eb = emb_h + (size_t) r * N * E;
                float* pb = ple_h + (size_t) r * N * E;
                const int set = d.items_done++ % 2;
                d.res = d.res_b[set]; d.pblk = d.pblk_b[set]; d.pinj = d.pinj_b[set]; d.x = d.x_b[set]; d.last_set = set;
                CK(cudaStreamWaitEvent(d.s, d.xs_free[set], 0));   // the set's last state has gone out
                d.st = d.st_all + c0;
                d.cnt = d.cnt_all + (size_t) k * CNT_N;
                if (d.items_done == 1)
                    while (d.issued < d.depth && d.issued < (int) d.runs.size()) stream(d, d.issued++);
                trace(d, 'a');
                if (g == 0) {
                    f_ready.wait(k);
                    if (k == 0) ms_first = now_ms() - t0;
                    CK(cudaMemcpyAsync(d.emb, eb, (size_t) nc * E * 4, cudaMemcpyHostToDevice, d.s));
                    CK(cudaEventRecord(emb_done[r], d.s));
                    f_emb.set(k);
                    k_embed<<<dim3((HD + 255) / 256, nc), 256, 0, d.s>>>(d.emb, d.res, E, h.HC, d.cnt);
                } else {   // the chunk's state from the group before
                    const int b = (g - 1) * sd + par;
                    const float* src = stg[b];
                    // on the exchange stream, behind the item two before's state going out of this set
                    // on the input stream (the outputs go on xs): it comes in while the card still works on earlier items
                    f_sent.wait((size_t) (g - 1) * nchunks + k);
                    CK(cudaStreamWaitEvent(d.xi, d.out_done[set], 0));   // the set's last item is done with it
                    CK(cudaStreamWaitEvent(d.xi, d.xs_free[set], 0));    // and its state has gone out
                    CK(cudaStreamWaitEvent(d.xi, snt[b], 0));
                    CK(cudaMemcpyAsync(d.res, src, (size_t) nc * HD * 4, cudaMemcpyHostToDevice, d.xi));
                    CK(cudaMemcpyAsync(d.pblk, src + (size_t) N * HD, (size_t) nc * E * 4, cudaMemcpyHostToDevice, d.xi));
                    CK(cudaMemcpyAsync(d.pinj, src + (size_t) N * (HD + E), (size_t) nc * h.HC * 4, cudaMemcpyHostToDevice, d.xi));
                    if (GG[g].x_in) CK(cudaMemcpyAsync(d.x, src + (size_t) N * (HD + E + h.HC), (size_t) nc * HD * 4, cudaMemcpyHostToDevice, d.xi));
                    CK(cudaEventRecord(cns[b], d.xi));
                    CK(cudaEventRecord(d.in_ready[set], d.xi));
                    f_cons.set((size_t) (g - 1) * nchunks + k);
                    CK(cudaStreamWaitEvent(d.s, d.in_ready[set], 0));
                }
                trace(d, 'b');
                if (GG[g].ple) {
                    f_ready.wait(k);
                    CK(cudaMemcpyAsync(d.ple, pb, (size_t) nc * E * 4, cudaMemcpyHostToDevice, d.s));
                    CK(cudaEventRecord(ple_done[r], d.s));
                    f_ple.set(k);
                }
                d.dbg_last = k == nchunks - 1 ? nc - 1 : -1;
                d.c0 = c0;
                for (size_t q = 0; q < GG[g].layers.size(); ++q) {
                    const int l = GG[g].layers[q], pass = GG[g].pass[q];
                    // the layer's last run of the prompt (with the Loop a core layer's is in its second pass)
                    const bool last_run = k == nchunks - 1 && (!lm || pass == 1 || !e.loop->is_core(l));
                    const bool release = !paired || k == nchunks - 1;
                    const int i = release ? d.next_run++ : d.next_run + (int) q, sl = i % d.depth;
                    trace(d, 'c', l);
                    CK(cudaStreamWaitEvent(d.s, d.loaded[sl], 0));
                    if (k == 0) CK(cudaStreamWaitEvent(d.s, L[l].filled, 0));
                    trace(d, 'd', l);
                    for (int j = 0, s0 = 0; s0 < nc; ++j, s0 += S) layer(d, l, pass, sl, s0, std::min(S, nc - s0), j);
                    if (release) {
                        CK(cudaEventRecord(d.freed[sl], d.s));
                        if (d.issued < (int) d.runs.size()) stream(d, d.issued++);
                    }
                    e.meter.mark(card, d.s);
                    if (last_run) {   // the layer's last run: the decode's experts under its borrowed ones go back
                        CK(cudaEventRecord(L[l].done, d.s));
                        CK(cudaStreamWaitEvent(d.fs, L[l].done, 0));
                        put_back(d, (size_t) L[l].phase);
                    }
                    if (e.dbg && last_run) {   // AE_DBG: the last token's state after the layer
                        const int t = nc - 1;
                        float* o = e.dbg + (size_t) l * e.dbg_w();
                        CK(cudaMemcpyAsync(o, d.res + (size_t) t * HD, (size_t) HD * 4, cudaMemcpyDeviceToHost, d.s));
                        CK(cudaMemcpyAsync(o + HD, d.pblk + (size_t) t * E, (size_t) E * 4, cudaMemcpyDeviceToHost, d.s));
                        CK(cudaMemcpyAsync(o + HD + E, d.pinj + (size_t) t * h.HC, (size_t) h.HC * 4, cudaMemcpyDeviceToHost, d.s));
                    }
                }
                CK(cudaEventRecord(d.out_done[set], d.s));
                trace(d, 'e');
                if (g + 1 < NG) {   // to the next group on the exchange stream, once it has taken chunk k - SD from this staging buffer
                    const int b = g * sd + par;
                    float* dst = stg[b];
                    CK(cudaStreamWaitEvent(d.xs, d.out_done[set], 0));
                    if (k >= sd) f_cons.wait((size_t) g * nchunks + k - sd);
                    CK(cudaStreamWaitEvent(d.xs, cns[b], 0));
                    CK(cudaMemcpyAsync(dst, d.res, (size_t) nc * HD * 4, cudaMemcpyDeviceToHost, d.xs));
                    CK(cudaMemcpyAsync(dst + (size_t) N * HD, d.pblk, (size_t) nc * E * 4, cudaMemcpyDeviceToHost, d.xs));
                    CK(cudaMemcpyAsync(dst + (size_t) N * (HD + E), d.pinj, (size_t) nc * h.HC * 4, cudaMemcpyDeviceToHost, d.xs));
                    if (GG[g + 1].x_in) CK(cudaMemcpyAsync(dst + (size_t) N * (HD + E + h.HC), d.x, (size_t) nc * HD * 4, cudaMemcpyDeviceToHost, d.xs));
                    CK(cudaEventRecord(snt[b], d.xs));
                    CK(cudaEventRecord(d.xs_free[set], d.xs));
                    f_sent.set((size_t) g * nchunks + k);
                }
            }
        };
        {
            std::vector<std::thread> th;
            for (size_t c = 0; c < D.size(); ++c) th.emplace_back(issue, (int) c);
            for (auto& t : th) t.join();
            prod.join();
        }
        for (auto& dd : D) { CK(cudaSetDevice(dd.dev)); CK(cudaStreamSynchronize(dd.s)); CK(cudaStreamSynchronize(dd.xs)); CK(cudaStreamSynchronize(dd.xi)); }
        e.meter.end();
        const double t1 = now_ms();
        ms_chunks = t1 - t0;
        if (trace_on) {
            for (auto& d : D) {
                if (d.tr.empty()) continue;
                CK(cudaSetDevice(d.dev));
                double w_in = 0, w_x = 0, busy = 0, first = 0, last = 0;
                float ms;
                std::string tl;
                for (size_t i = 1; i < d.tr.size(); ++i) {
                    CK(cudaEventElapsedTime(&ms, d.tr[0], d.tr[i]));
                    const char kp = d.tr_kind[i - 1], kk = d.tr_kind[i];
                    float dt;
                    CK(cudaEventElapsedTime(&dt, d.tr[i - 1], d.tr[i]));
                    if (kp == 'a' && kk == 'b') w_in += dt;
                    else if (kp == 'c' && kk == 'd') w_x += dt;
                    else busy += dt;
                    if (kk == 'e') last = ms;
                    if (kp == 'a' && kk == 'b' && dt > 20) { char buf[64]; std::snprintf(buf, sizeof buf, " in %.0f@%.0f", dt, ms); tl += buf; }
                    if (kp == 'c' && kk == 'd' && dt > 20) { char buf[64]; std::snprintf(buf, sizeof buf, " x %.0f@%.0f", dt, ms); tl += buf; }
                }
                std::fprintf(stderr, "trace card %d: %.0f ms from its first item to its last; waiting for input %.0f ms, for experts %.0f ms, the rest %.0f ms (first %.0f)\n",
                             d.dev, last, w_in, w_x, busy, first);
                std::fprintf(stderr, "trace card %d waits:%s\n", d.dev, tl.c_str());
                // each layer's time a full chunk: from its experts in to the next layer's wait or the item's end
                std::vector<double> lt(h.n_layer, 0.0);
                std::vector<int> ln(h.n_layer, 0);
                for (size_t i = 0; i + 1 < d.tr.size(); ++i) {
                    if (d.tr_kind[i] != 'd') continue;
                    float dt;
                    CK(cudaEventElapsedTime(&dt, d.tr[i], d.tr[i + 1]));
                    lt[d.tr_layer[i]] += dt; ln[d.tr_layer[i]]++;
                }
                std::string ls;
                for (int l = 0; l < h.n_layer; ++l)
                    if (ln[l] > 1) { char buf[48]; std::snprintf(buf, sizeof buf, " %d:%.1f", l, (lt[l] - 0) / ln[l]); ls += buf; }
                std::fprintf(stderr, "trace card %d ms a chunk by layer:%s\n", d.dev, ls.c_str());
            }
        }
        // the final streams of the prompt's last positions into the h ring (the MTP's catch-up), from the last chunk:
        // on the card that holds them, then copied to the others
        if (e.HR > 0) {
            LpDev& d = D[GG.back().card];
            const int cs = (P - 1) / N * N, p0 = std::max(cs, P - e.HR);
            CK(cudaSetDevice(d.dev));
            Card& kd = e.cards[d.dev];
            k_h_ring<<<dim3(h.HC, P - p0), 256, 0, d.s>>>(d.res, d.pblk, d.pinj, h.HC, h.E, h.HC, nullptr, nullptr, B + cs, p0 - cs, kd.hring + (size_t) e.cur * e.HR * HD, e.HR);
            CK(cudaStreamSynchronize(d.s));
            const size_t ho = (size_t) e.cur * e.HR * HD;
            for (int c = 0; c < e.C; ++c)
                if (c != d.dev) CK(cudaMemcpyPeer(e.cards[c].hring + ho, c, kd.hring + ho, d.dev, (size_t) e.HR * HD * 4));
            e.h_lo = B + p0;
        }
        // the last token's streams and pending block (before the hand-over: they may be in the decode's KV)
        if (want_logits) {
            const int t = (P - 1) % N;
            LpDev& d = D[GG.back().card];
            CK(cudaSetDevice(d.dev));
            CK(cudaMemcpy(row_h, d.res + (size_t) t * HD, (size_t) HD * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(row_h + HD, d.pblk + (size_t) t * E, (size_t) E * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(row_h + HD + E, d.pinj + (size_t) t * h.HC, (size_t) h.HC * 4, cudaMemcpyDeviceToHost));
        }
        handover(T);
        if (kv_borrowed) others_kv(true);
        // the last token through the head on every card, each card's rows
        if (want_logits) {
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
        // the rest of the decode's experts back: queued, the decode's stream on each card waits for them (the first
        // token is out before they are in; AE_LP_BACK_SYNC: wait here)
        const double t2 = now_ms();
        e.pending = [this]() {
            std::string qd;
            for (auto& d : D) {
                const double tq = now_ms();
                CK(cudaSetDevice(d.dev));
                if (back_mode == 2) {
                    if (d.n_grows > 0) k_gather_rows<<<4 * sm_count, 256, 0, d.fs>>>(d.grows, d.n_grows);
                    CK(cudaGetLastError());
                } else if (back_mode == 1 && !d.b_n.empty()) {
                    cudaMemcpyAttributes at{};
                    at.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
                    size_t ai = 0;
                    CK(cudaMemcpyBatchAsync(d.b_dst.data(), d.b_src.data(), d.b_n.data(), d.b_n.size(), &at, &ai, 1, d.fs));
                } else put_back(d, d.layers.size());
                CK(cudaEventRecord(d.back_ev, d.fs));
                CK(cudaStreamWaitEvent(e.cards[d.dev].s, d.back_ev, 0));
                if (std::getenv("AE_LP_VERBOSE")) {
                    size_t nb = 0, nu = 0, rows = 0;
                    for (const auto& u : d.rplan[d.layers.size()]) { nb += u.width * u.count; ++nu; rows += u.count; }
                    char buf[160];
                    std::snprintf(buf, sizeof buf, " card %d: %.2f GiB in %zu copies (%zu rows) queued in %.0f ms;", d.dev, gib((double) nb), nu, rows, now_ms() - tq);
                    qd += buf;
                }
            }
            back_pending = true;
            if (!qd.empty()) std::fprintf(stderr, "layer-split prefill: put-back%s\n", qd.c_str());
        };
        if (check || back_sync) { e.flush(); settle(); }
        ms_putback = now_ms() - t2;
        if (check)
            for (size_t i = 0; i < D.size(); ++i) {
                const unsigned long long s1 = checksum(D[i].dev);
                std::fprintf(stderr, "layer-split prefill: card %d: the decode's experts %s (%016llx)\n", D[i].dev, s1 == sum0[i] ? "intact" : "CHANGED", s1);
            }
        // the routing profile
        std::vector<unsigned> pr((size_t) h.n_layer * h.n_expert);
        e.note_prompt(P);
        for (auto& dd : D) {
            CK(cudaSetDevice(dd.dev));
            CK(cudaMemcpy(pr.data(), dd.prof, pr.size() * 4, cudaMemcpyDeviceToHost));
            for (int l : dd.layers)
                for (int x = 0; x < h.n_expert; ++x) {
                    const unsigned v = pr[(size_t) l * h.n_expert + x];
                    e.note_pick(l, x, v);
                    e.picks += v;
                    e.cpu_picks += e.owner[l][x] == 3 ? v : 0;
                }
        }
        e.pos = T;
        e.note_tokens(P);
        e.note_prompt(0);
        ms_handover = now_ms() - t1;
        if (std::getenv("AE_LP_VERBOSE"))
            std::fprintf(stderr, "layer-split prefill: %d tokens after %d, chunks of %d, batches of %d: layers %.0f ms (take-over %.0f ms, carve %.0f ms, first input %.0f ms), hand-over, head and the experts back %.0f ms (back: %.0f ms at the end)\n",
                         P, B, N, S, ms_chunks, ms_takeover, ms_carve, ms_first, ms_handover, ms_putback);
        return true;
    }

    // the KV of the sequences that are not the current one, out to RAM before a prompt writes over the decode's KV, and
    // back after it: the cells their positions fill (each layer's K and V, the Loop's extra passes' too)
    uint8_t* oth_h = nullptr;
    size_t oth_bytes = 0;
    void others_kv(bool back) {
        if (e.NS < 2) return;
        const int C = e.C, kp = h.kpool;
        const size_t rowB = (size_t) h.n_kv * h.hd * 2;
        struct Piece { int c; uint8_t* p; size_t n; };
        std::vector<Piece> ps;
        size_t need = 0;
        for (int i = 0; i < e.NS; ++i) {
            if (i == e.cur || e.pos_of(i) <= 0) continue;
            const int nblk = (e.pos_of(i) + kp - 1) / kp;
            for (int c = 0; c < C; ++c) {
                const int cnt = nblk > c ? (nblk - c + C - 1) / C : 0;
                if (!cnt) continue;
                e.each_layer(e.cards[c], [&](LayerC& Lc, int l) {
                    if (!h.attn[l]) return;
                    for (__half* q : {Lc.K, Lc.V}) {
                        ps.push_back({c, reinterpret_cast<uint8_t*>(q) + (size_t) e.seqs[i].kb * rowB, (size_t) cnt * kp * rowB});
                        need += ps.back().n;
                    }
                });
            }
        }
        if (need > oth_bytes) {
            if (oth_h) CK(cudaFreeHost(oth_h));
            oth_bytes = need + need / 4 + ((size_t) 64 << 20);
            CK(cudaHostAlloc(&oth_h, oth_bytes, cudaHostAllocPortable));
        }
        size_t o = 0;
        for (const auto& q : ps) {
            CK(cudaSetDevice(q.c));
            if (back) CK(cudaMemcpyAsync(q.p, oth_h + o, q.n, cudaMemcpyHostToDevice, e.cards[q.c].s));
            else CK(cudaMemcpyAsync(oth_h + o, q.p, q.n, cudaMemcpyDeviceToHost, e.cards[q.c].s));
            o += q.n;
        }
        for (int c = 0; c < C; ++c) { CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(e.cards[c].s)); }
    }

    // the reverse of handover, for a prompt that continues the sequence: the decode's state of positions 0 .. B into
    // RAM (KV blocks from every card into kvh, each layer's blocks by card; the DeltaNet heads and conv channels
    // gathered into each layer's full state in gdn_h), to go into the layers' buffers once they are carved. The
    // indexer's keys and the PLE history are the decode's own buffers on the layer's card already.
    double ms_takeover = 0;
    void takeover(int B) {
        const double t0 = now_ms();
        const int C = e.C, kp = h.kpool, D_ = h.sd, nblk = (B + kp - 1) / kp, ratio = h.nv / h.nk;
        const size_t rowB = (size_t) h.n_kv * h.hd * 2, sbytes = (size_t) h.nv * D_ * D_ * 4;
        size_t need_kv = 0, need_g = 0;
        const auto U = units();
        pre_at.assign(h.n_layer + (e.loop ? e.loop->core() : 0), 0);
        for (auto [l, ps] : U) {
            if (h.attn[l]) { pre_at[uidx(l, ps)] = need_kv; need_kv += 2 * (size_t) nblk * kp * rowB; }
            else { pre_at[uidx(l, ps)] = need_g; need_g += sbytes + (size_t) (h.conv_k - 1) * L[l].ch * 4; }
        }
        if (need_kv > kvh_bytes) {
            if (kvh) CK(cudaFreeHost(kvh));
            kvh_bytes = need_kv + ((size_t) 64 << 20);
            CK(cudaHostAlloc(&kvh, kvh_bytes, cudaHostAllocPortable));
        }
        if (need_g > gdn_h_bytes) {
            if (gdn_h) CK(cudaFreeHost(gdn_h));
            gdn_h_bytes = need_g;
            CK(cudaHostAlloc(&gdn_h, gdn_h_bytes, cudaHostAllocPortable));
        }
        std::vector<std::vector<float>> rings;
        for (auto [l, ps] : U) {
            if (h.attn[l]) {
                size_t o = pre_at[uidx(l, ps)];
                for (int c = 0; c < C; ++c) {
                    const int cnt = nblk > c ? (nblk - c + C - 1) / C : 0;
                    CK(cudaSetDevice(c));
                    for (int kv = 0; kv < 2 && cnt; ++kv) {
                        CK(cudaMemcpyAsync(kvh + o, kv ? dec(c, l, ps).V : dec(c, l, ps).K, (size_t) cnt * kp * rowB, cudaMemcpyDeviceToHost, e.cards[c].s));
                        o += (size_t) cnt * kp * rowB;
                    }
                }
            } else {
                float* sf = reinterpret_cast<float*>(gdn_h + pre_at[uidx(l, ps)]);
                for (int c = 0; c < C; ++c) {
                    auto [j0, nkl] = split(h.nk, c, C);
                    const LayerC LCc = dec(c, l, ps);
                    CK(cudaSetDevice(c));
                    for (int r = 0; r < ratio; ++r)
                        CK(cudaMemcpyAsync(sf + (size_t) (r * h.nk + j0) * D_ * D_, LCc.state + (size_t) r * nkl * D_ * D_, (size_t) nkl * D_ * D_ * 4,
                                           cudaMemcpyDeviceToHost, e.cards[c].s));
                    rings.emplace_back((size_t) (h.conv_k - 1) * LCc.ch);
                    CK(cudaMemcpyAsync(rings.back().data(), LCc.ring, rings.back().size() * 4, cudaMemcpyDeviceToHost, e.cards[c].s));
                }
            }
        }
        for (int c = 0; c < C; ++c) { CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(e.cards[c].s)); }
        // the conv rings: each card's channels (as load_gdn lists them) into the layer's full ring
        size_t ri = 0;
        for (auto [l, ps] : U) {
            if (h.attn[l]) continue;
            const int ch = L[l].ch;
            float* full = reinterpret_cast<float*>(gdn_h + pre_at[uidx(l, ps)] + sbytes);
            for (int c = 0; c < C; ++c) {
                auto [j0, nkl] = split(h.nk, c, C);
                const int lch = dec(c, l, ps).ch;
                std::vector<int64_t> chans;
                for (int64_t i = 0; i < nkl * D_; ++i) chans.push_back(j0 * D_ + i);
                for (int64_t i = 0; i < nkl * D_; ++i) chans.push_back((h.nk + j0) * D_ + i);
                for (int r = 0; r < ratio; ++r) for (int64_t i = 0; i < nkl * D_; ++i) chans.push_back((int64_t) (2 * h.nk) * D_ + (j0 + (int64_t) r * h.nk) * D_ + i);
                const std::vector<float>& rl = rings[ri++];
                for (int sl = 0; sl < h.conv_k - 1; ++sl)
                    for (size_t i = 0; i < chans.size(); ++i) full[(size_t) sl * ch + chans[i]] = rl[(size_t) sl * lch + i];
            }
        }
        ms_takeover = now_ms() - t0;
    }

    // the decode's state from the layers' full state: KV by blocks, DeltaNet heads and conv channels by card, the
    // indexer's keys and the PLE history on every card
    void handover(int P) {
        const int C = e.C, kp = h.kpool, D_ = h.sd;
        const size_t rowB = (size_t) h.n_kv * h.hd * 2;
        const int nblk = (P + kp - 1) / kp, npool = P / kp;
        const auto U = units();
        if (kv_borrowed) {   // every layer's KV off the cards first, then into the decode's KV
            size_t need = 0;
            for (auto [l, ps] : U) if (h.attn[l]) need += 2 * (size_t) nblk * kp * rowB;
            if (need > kvh_bytes) {
                if (kvh) CK(cudaFreeHost(kvh));
                kvh_bytes = need + ((size_t) 64 << 20);
                CK(cudaHostAlloc(&kvh, kvh_bytes, cudaHostAllocPortable));
            }
            size_t off = 0;
            std::vector<size_t> at(h.n_layer + (e.loop ? e.loop->core() : 0), 0);
            for (auto [l, ps] : U) {
                if (!h.attn[l]) continue;
                at[uidx(l, ps)] = off;
                LpDev* dv = nullptr;
                for (auto& dd : D) if (dd.dev == L[l].card) dv = &dd;
                CK(cudaSetDevice(L[l].card));
                for (int c = 0; c < C; ++c) {
                    const int cnt = nblk > c ? (nblk - c + C - 1) / C : 0;
                    for (int kv = 0; kv < 2 && cnt; ++kv) {
                        const __half* src = (kv ? u_V(l, ps) : u_K(l, ps)) + (size_t) c * kp * (rowB / 2);
                        CK(cudaMemcpy2DAsync(kvh + off, (size_t) kp * rowB, src, (size_t) C * kp * rowB, (size_t) kp * rowB, (size_t) cnt,
                                             cudaMemcpyDeviceToHost, dv->s));
                        off += (size_t) cnt * kp * rowB;
                    }
                }
            }
            for (auto& dd : D) { CK(cudaSetDevice(dd.dev)); CK(cudaStreamSynchronize(dd.s)); }
            for (auto [l, ps] : U) {
                if (!h.attn[l]) continue;
                size_t o = at[uidx(l, ps)];
                for (int c = 0; c < C; ++c) {
                    const int cnt = nblk > c ? (nblk - c + C - 1) / C : 0;
                    CK(cudaSetDevice(c));
                    for (int kv = 0; kv < 2 && cnt; ++kv) {
                        CK(cudaMemcpyAsync(kv ? dec(c, l, ps).V : dec(c, l, ps).K, kvh + o, (size_t) cnt * kp * rowB, cudaMemcpyHostToDevice, e.cards[c].s));
                        o += (size_t) cnt * kp * rowB;
                    }
                }
            }
            for (int c = 0; c < C; ++c) { CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(e.cards[c].s)); }
        }
        for (auto [l, ps] : U) {
            LpLayer& Y = L[l];
            const int own = Y.card;
            if (h.attn[l]) {
                for (int c = 0; c < C && !kv_borrowed; ++c) {
                    const int cnt = nblk > c ? (nblk - c + C - 1) / C : 0;
                    if (!cnt) continue;
                    for (int kv = 0; kv < 2; ++kv) {
                        const __half* src = (kv ? u_V(l, ps) : u_K(l, ps)) + (size_t) c * kp * (rowB / 2);
                        CK(cudaSetDevice(own));
                        CK(cudaMemcpy2D(stage, (size_t) kp * rowB, src, (size_t) C * kp * rowB, (size_t) kp * rowB, (size_t) cnt, cudaMemcpyDeviceToHost));
                        CK(cudaSetDevice(c));
                        __half* dst = kv ? dec(c, l, ps).V : dec(c, l, ps).K;
                        CK(cudaMemcpy(dst, stage, (size_t) cnt * kp * rowB, cudaMemcpyHostToDevice));
                    }
                }
                CK(cudaSetDevice(own));
                CK(cudaMemcpy(stage, dec(own, l, ps).pooled, (size_t) npool * h.idx_dim * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(stage + (size_t) npool * h.idx_dim * 2, dec(own, l, ps).raw, (size_t) kp * h.idx_dim * 2, cudaMemcpyDeviceToHost));
                for (int c = 0; c < C; ++c) {
                    if (c == own) continue;
                    CK(cudaSetDevice(c));
                    CK(cudaMemcpy(dec(c, l, ps).pooled, stage, (size_t) npool * h.idx_dim * 2, cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(dec(c, l, ps).raw, stage + (size_t) npool * h.idx_dim * 2, (size_t) kp * h.idx_dim * 2, cudaMemcpyHostToDevice));
                }
            } else {
                // the state: card c's value heads r * nk + j0 .. j0 + nkl for each r
                const int ratio = h.nv / h.nk;
                CK(cudaSetDevice(own));
                CK(cudaMemcpy(stage, u_state(l, ps), (size_t) h.nv * D_ * D_ * 4, cudaMemcpyDeviceToHost));
                std::vector<float> ring((size_t) (h.conv_k - 1) * Y.ch);
                CK(cudaMemcpy(ring.data(), u_ring(l, ps), ring.size() * 4, cudaMemcpyDeviceToHost));
                const float* sf = reinterpret_cast<const float*>(stage);
                for (int c = 0; c < C; ++c) {
                    auto [j0, nkl] = split(h.nk, c, C);
                    const LayerC LCc = dec(c, l, ps);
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
            if (l == h.ple_layer && ps == 0) {
                const size_t n = (size_t) (h.ple_k - 1) * h.ngram * h.HD * 4;
                CK(cudaSetDevice(own));
                CK(cudaMemcpy(stage, dec(own, l, 0).pring, n, cudaMemcpyDeviceToHost));
                for (int c = 0; c < C; ++c) {
                    if (c == own) continue;
                    CK(cudaSetDevice(c));
                    CK(cudaMemcpy(dec(c, l, 0).pring, stage, n, cudaMemcpyHostToDevice));
                }
            }
        }
    }
};

// the layer-split prefill, on unless AE_LP=0 (it needs the routed experts in Q8_0, as one allocation a card, and the RAM
// for its copy); prompts shorter than AE_LP_MIN tokens take the batched path
static Lp* lp_make(Engine& e) {
    const char* v = std::getenv("AE_LP");
    if (v && std::atoi(v) == 0) return nullptr;
    for (int c = 0; c < e.C; ++c) if (!e.cards[c].arena) return nullptr;
    const int cards = std::getenv("AE_LP_CARDS") ? std::max(1, std::min(e.C, std::atoi(std::getenv("AE_LP_CARDS")))) : e.C;
    Lp* lp = new Lp(e);
    if (!lp->init(cards)) { delete lp; e.lp_card.clear(); e.on_placement = nullptr; return nullptr; }
    e.settle = [lp]() { lp->settle(); };
    return lp;
}
// (in the Loop's mode only with a Loop of two passes; others are batched)
static bool lp_run(Lp* lp, const std::vector<int>& toks, bool want_logits) { return lp && lp->e.lp_ok && lp->run(toks, want_logits); }

}  // namespace eng
