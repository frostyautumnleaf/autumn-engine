// autumn-engine: the decode kernels (one token), tuned for sm_86 (RTX 3060: 28 SMs, 360 GB/s, 12 GB).
//
// Weights live on the cards in the form the kernels read fastest:
//   BF16  as is (rows x cols, 16-byte vector loads of 8 values)
//   Q8_0  split into int8 quants (rows x cols, 16-byte loads of 16 values) and one fp16 scale per 32
//   Q6_K  the GGUF blocks as they are (210 bytes per 256 values; a warp reads one block per step)
//   F32   as is
// A GEMV gives one warp to one output row; the input vector sits in shared memory.
#pragma once
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace ae {

constexpr int GEMV_WARPS = 8;   // rows per block

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float bf16_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

// ---- one row . x -------------------------------------------------------------------------------------------------

__device__ __forceinline__ float row_bf16(const uint16_t* row, const float* xs, int cols, int lane) {
    float acc = 0.f;
    const uint4* r = reinterpret_cast<const uint4*>(row);
    for (int v = lane; v < cols / 8; v += 32) {
        uint4 w = __ldg(r + v);
        const float* x = xs + v * 8;
        acc += bf16_lo(w.x) * x[0] + bf16_hi(w.x) * x[1] + bf16_lo(w.y) * x[2] + bf16_hi(w.y) * x[3] +
               bf16_lo(w.z) * x[4] + bf16_hi(w.z) * x[5] + bf16_lo(w.w) * x[6] + bf16_hi(w.w) * x[7];
    }
    return acc;
}

__device__ __forceinline__ float row_f32(const float* row, const float* xs, int cols, int lane) {
    float acc = 0.f;
    const float4* r = reinterpret_cast<const float4*>(row);
    for (int v = lane; v < cols / 4; v += 32) {
        float4 w = __ldg(r + v);
        const float* x = xs + v * 4;
        acc += w.x * x[0] + w.y * x[1] + w.z * x[2] + w.w * x[3];
    }
    return acc;
}

__device__ __forceinline__ float row_q8(const int8_t* q, const __half* d, const float* xs, int cols, int lane) {
    float acc = 0.f;
    const int4* r = reinterpret_cast<const int4*>(q);
    for (int v = lane; v < cols / 16; v += 32) {
        int4 w = __ldg(r + v);
        const float* x = xs + v * 16;
        const int8_t* b = reinterpret_cast<const int8_t*>(&w);
        float part = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) part += (float) b[k] * x[k];
        acc += part * __half2float(d[v >> 1]);
    }
    return acc;
}

// Q6_K: 256 values = ql[128] qh[64] scales[16] d(f16).  Lane t reads 8 values: half h = t/16, quarter q = (t/4)%4,
// positions l0..l0+7 with l0 = (t%4)*8; value index h*128 + q*32 + l.
__device__ __forceinline__ float row_q6k(const uint8_t* row, const float* xs, int cols, int lane) {
    const int h = lane >> 4, q = (lane >> 2) & 3, l0 = (lane & 3) * 8;
    const int ql_off = h * 64 + (q & 1) * 32 + l0, ql_shift = (q >> 1) * 4;
    const int qh_off = 128 + h * 32 + l0, qh_shift = q * 2;
    const int sc_off = 192 + h * 8 + (l0 >> 4) + 2 * q;
    const int x_off = h * 128 + q * 32 + l0;
    float acc = 0.f;
    for (int b = 0; b < cols / 256; ++b) {
        const uint8_t* blk = row + (size_t) b * 210;
        // a block starts on an even address only (210 bytes): four 2-byte loads each
        const uint16_t* lp = reinterpret_cast<const uint16_t*>(blk + ql_off);
        const uint16_t* hp = reinterpret_cast<const uint16_t*>(blk + qh_off);
        uint16_t lw[4] = {lp[0], lp[1], lp[2], lp[3]}, hw[4] = {hp[0], hp[1], hp[2], hp[3]};
        const uint8_t* l8 = reinterpret_cast<const uint8_t*>(lw);
        const uint8_t* h8 = reinterpret_cast<const uint8_t*>(hw);
        const float* x = xs + b * 256 + x_off;
        float part = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int v = ((l8[k] >> ql_shift) & 0xF) | (((h8[k] >> qh_shift) & 3) << 4);
            part += (float) (v - 32) * x[k];
        }
        float dd = __half2float(*reinterpret_cast<const __half*>(blk + 208)) * (float) (int8_t) blk[sc_off];
        acc += part * dd;
    }
    return acc;
}

// ---- the GEMV --------------------------------------------------------------------------------------------------
// Batched: blockIdx.y = item; item i uses matrix ids[i] (or i when ids is null) of a stack of `stride` bytes each,
// input x + i*x_stride, output y + i*y_stride.  rows x cols is one matrix of the stack.

enum WType : int { W_F32 = 0, W_BF16 = 1, W_Q8 = 2, W_Q6K = 3 };

template <int T>
__global__ void gemv(const uint8_t* __restrict__ w, const __half* __restrict__ d, size_t w_stride, size_t d_stride,
                     const int* __restrict__ ids, const float* __restrict__ x, int x_stride, float* __restrict__ y,
                     int y_stride, int rows, int cols, int row_bytes) {
    extern __shared__ float xs[];
    const int item = blockIdx.y;
    const int m = ids ? ids[item] : item;
    const float* xi = x + (size_t) item * x_stride;
    for (int k = threadIdx.x; k < cols; k += blockDim.x) xs[k] = xi[k];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * GEMV_WARPS + warp;
    if (r >= rows) return;
    const uint8_t* wm = w + (size_t) m * w_stride;
    float acc;
    if constexpr (T == W_BF16) acc = row_bf16(reinterpret_cast<const uint16_t*>(wm + (size_t) r * row_bytes), xs, cols, lane);
    else if constexpr (T == W_F32) acc = row_f32(reinterpret_cast<const float*>(wm + (size_t) r * row_bytes), xs, cols, lane);
    else if constexpr (T == W_Q8) acc = row_q8(reinterpret_cast<const int8_t*>(wm + (size_t) r * cols), d + (size_t) m * d_stride + (size_t) r * (cols / 32), xs, cols, lane);
    else acc = row_q6k(wm + (size_t) r * row_bytes, xs, cols, lane);
    acc = warp_sum(acc);
    if (lane == 0) y[(size_t) item * y_stride + r] = acc;
}

// ---- small pieces of a layer -------------------------------------------------------------------------------------

__global__ void silu_mul(const float* g, const float* u, float* h, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float a = g[i]; h[i] = a / (1.f + __expf(-a)) * u[i]; }
}

// softmax over `n` router logits, the top `k`, weights renormalised to sum 1 (one block)
__global__ void route_topk(const float* logits, int n, int k, int* ids, float* weights) {
    extern __shared__ float s[];
    float* p = s;                       // n
    __shared__ float best_v[32];
    __shared__ int best_i[32];
    __shared__ float total;
    float mx = -1e30f;
    for (int e = threadIdx.x; e < n; e += blockDim.x) mx = fmaxf(mx, logits[e]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) best_v[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x == 0) { float m = best_v[0]; for (int w = 1; w < (int) (blockDim.x + 31) / 32; ++w) m = fmaxf(m, best_v[w]); best_v[0] = m; }
    __syncthreads();
    mx = best_v[0];
    __syncthreads();
    for (int e = threadIdx.x; e < n; e += blockDim.x) p[e] = __expf(logits[e] - mx);
    __syncthreads();
    if (threadIdx.x == 0) total = 0.f;
    __syncthreads();
    for (int j = 0; j < k; ++j) {
        float bv = -1.f; int bi = -1;
        for (int e = threadIdx.x; e < n; e += blockDim.x) if (p[e] > bv) { bv = p[e]; bi = e; }
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o); int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((threadIdx.x & 31) == 0) { best_v[threadIdx.x >> 5] = bv; best_i[threadIdx.x >> 5] = bi; }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int w = 1; w < (int) (blockDim.x + 31) / 32; ++w)
                if (best_v[w] > best_v[0]) { best_v[0] = best_v[w]; best_i[0] = best_i[w]; }
            ids[j] = best_i[0]; weights[j] = best_v[0]; total += best_v[0]; p[best_i[0]] = -2.f;
        }
        __syncthreads();
    }
    if (threadIdx.x < k) weights[threadIdx.x] /= total;
}

// out[c] = sum_j weights[j] * ys[j*n + c]
__global__ void moe_combine(const float* ys, const float* weights, int k, int n, float* out) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    float acc = 0.f;
    for (int j = 0; j < k; ++j) acc += weights[j] * ys[(size_t) j * n + c];
    out[c] = acc;
}

// ---- attention over the fp16 KV cache (one token, GQA) --------------------------------------------------------
// K, V: [ctx][n_kv][HD] fp16.  q: [n_q][HD] f32.  grid (chunks, n_kv); 8 warps; each warp takes one key at a time,
// each lane 8 of the HD=256 values.  Partial results (max, sum, acc[HD]) per (chunk, q head) go to `part`.
constexpr int ATT_HD = 256;
constexpr int ATT_MAXG = 12;

template <int G>
__global__ void attn_decode_partial(const __half* __restrict__ K, const __half* __restrict__ V, const float* __restrict__ q,
                                    int n_ctx, int n_kv, int chunk, float scale, float* __restrict__ part) {
    const int c = blockIdx.x, kvh = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ float qs[G][ATT_HD];
    __shared__ float wm[8][G], wl[8][G];
    __shared__ float wacc[8][ATT_HD];
    for (int i = threadIdx.x; i < G * ATT_HD; i += blockDim.x) qs[i / ATT_HD][i % ATT_HD] = q[(size_t) (kvh * G + i / ATT_HD) * ATT_HD + i % ATT_HD];
    __syncthreads();
    float m[G], l[G], acc[G][8];
#pragma unroll
    for (int g = 0; g < G; ++g) { m[g] = -1e30f; l[g] = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[g][j] = 0.f; }
    const int start = c * chunk, end = min(n_ctx, start + chunk);
    for (int t = start + warp; t < end; t += 8) {
        const uint4 kv = *reinterpret_cast<const uint4*>(K + ((size_t) t * n_kv + kvh) * ATT_HD + lane * 8);
        const __half2* k2 = reinterpret_cast<const __half2*>(&kv);
        float kf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) { float2 f = __half22float2(k2[j]); kf[2 * j] = f.x; kf[2 * j + 1] = f.y; }
        const uint4 vv = *reinterpret_cast<const uint4*>(V + ((size_t) t * n_kv + kvh) * ATT_HD + lane * 8);
        const __half2* v2 = reinterpret_cast<const __half2*>(&vv);
        float vf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) { float2 f = __half22float2(v2[j]); vf[2 * j] = f.x; vf[2 * j + 1] = f.y; }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float s = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += kf[j] * qs[g][lane * 8 + j];
            s = warp_sum(s) * scale;
            float mn = fmaxf(m[g], s);
            float a = __expf(m[g] - mn), p = __expf(s - mn);
            l[g] = l[g] * a + p;
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[g][j] = acc[g][j] * a + p * vf[j];
            m[g] = mn;
        }
    }
    // combine the 8 warps, one q head at a time
    for (int g = 0; g < G; ++g) {
        if (lane == 0) { wm[warp][g] = m[g]; wl[warp][g] = l[g]; }
#pragma unroll
        for (int j = 0; j < 8; ++j) wacc[warp][lane * 8 + j] = acc[g][j];
        __syncthreads();
        float M = -1e30f;
        for (int w = 0; w < 8; ++w) M = fmaxf(M, wm[w][g]);
        float* out = part + ((size_t) (c * n_kv * G) + kvh * G + g) * (ATT_HD + 2);
        for (int i = threadIdx.x; i < ATT_HD; i += blockDim.x) {
            float s = 0.f;
            for (int w = 0; w < 8; ++w) s += wacc[w][i] * __expf(wm[w][g] - M);
            out[2 + i] = s;
        }
        if (threadIdx.x == 0) {
            float L = 0.f;
            for (int w = 0; w < 8; ++w) L += wl[w][g] * __expf(wm[w][g] - M);
            out[0] = M; out[1] = L;
        }
        __syncthreads();
    }
}

// part: [chunks][n_q][HD+2] -> out [n_q][HD]
__global__ void attn_decode_reduce(const float* part, int chunks, int n_q, float* out) {
    const int h = blockIdx.x;
    float M = -1e30f;
    for (int c = 0; c < chunks; ++c) M = fmaxf(M, part[((size_t) c * n_q + h) * (ATT_HD + 2)]);
    float L = 0.f;
    for (int c = 0; c < chunks; ++c) {
        const float* p = part + ((size_t) c * n_q + h) * (ATT_HD + 2);
        L += p[1] * __expf(p[0] - M);
    }
    for (int i = threadIdx.x; i < ATT_HD; i += blockDim.x) {
        float s = 0.f;
        for (int c = 0; c < chunks; ++c) {
            const float* p = part + ((size_t) c * n_q + h) * (ATT_HD + 2);
            s += p[2 + i] * __expf(p[0] - M);
        }
        out[(size_t) h * ATT_HD + i] = s / L;
    }
}


// ---- all-reduce across the cards without P2P -----------------------------------------------------------------------
// Each card writes its vector into its own slot of mapped pinned host memory and raises its flag; then it waits for the
// other cards' flags and sums every slot.  Both are kernels, so a whole token can be one CUDA graph per card: no host
// thread between the cards.  Two slots per card (by epoch parity): a card can be one all-reduce ahead of the others.
struct ArShared {            // in mapped pinned memory
    volatile int flag[8];
    float slot[8][2][8192];   // the largest exchange: partial attention of 24 heads x 258
};

__global__ void ar_publish(const float* local, ArShared* sh, int card, int n, int* epoch) {
    __shared__ int e;
    if (threadIdx.x == 0) e = ++(*epoch);
    __syncthreads();
    float* dst = sh->slot[card][e & 1];
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = local[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) sh->flag[card] = e;
}

__global__ void ar_gather(float* out, ArShared* sh, int cards, int n, const int* epoch) {
    const int e = *epoch;
    if (threadIdx.x < cards) while (sh->flag[threadIdx.x] < e) { }
    __syncthreads();
    __threadfence_system();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float s = 0.f;
        for (int c = 0; c < cards; ++c) s += ((volatile float*) sh->slot[c][e & 1])[i];
        out[i] = s;
    }
}


// ---- attention split over the cards by position -----------------------------------------------------------------
// Each card holds a third of every attention layer's positions.  It reduces its chunks to one unnormalised partial per
// query head (max, sum, acc[HD]), the cards swap those through the mapped host memory, and each card combines them.
__global__ void attn_reduce_partial(const float* part, int chunks, int n_q, float* out) {
    const int h = blockIdx.x;
    float M = -1e30f;
    for (int c = 0; c < chunks; ++c) M = fmaxf(M, part[((size_t) c * n_q + h) * (ATT_HD + 2)]);
    float* o = out + (size_t) h * (ATT_HD + 2);
    if (threadIdx.x == 0) {
        float L = 0.f;
        for (int c = 0; c < chunks; ++c) { const float* p = part + ((size_t) c * n_q + h) * (ATT_HD + 2); L += p[1] * __expf(p[0] - M); }
        o[0] = M; o[1] = L;
    }
    for (int i = threadIdx.x; i < ATT_HD; i += blockDim.x) {
        float s = 0.f;
        for (int c = 0; c < chunks; ++c) { const float* p = part + ((size_t) c * n_q + h) * (ATT_HD + 2); s += p[2 + i] * __expf(p[0] - M); }
        o[2 + i] = s;
    }
}

__global__ void attn_gather_combine(ArShared* sh, int cards, int n_q, const int* epoch, float* out) {
    const int e = *epoch, h = blockIdx.x;
    if (threadIdx.x < cards) while (sh->flag[threadIdx.x] < e) { }
    __syncthreads();
    __threadfence_system();
    float M = -1e30f;
    for (int c = 0; c < cards; ++c) M = fmaxf(M, ((volatile float*) sh->slot[c][e & 1])[(size_t) h * (ATT_HD + 2)]);
    float L = 0.f;
    for (int c = 0; c < cards; ++c) {
        volatile float* p = sh->slot[c][e & 1] + (size_t) h * (ATT_HD + 2);
        L += p[1] * __expf(p[0] - M);
    }
    for (int i = threadIdx.x; i < ATT_HD; i += blockDim.x) {
        float s = 0.f;
        for (int c = 0; c < cards; ++c) {
            volatile float* p = sh->slot[c][e & 1] + (size_t) h * (ATT_HD + 2);
            s += p[2 + i] * __expf(p[0] - M);
        }
        out[(size_t) h * ATT_HD + i] = s / L;
    }
}

}  // namespace ae
