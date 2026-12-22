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

#ifndef GEMV_WARPS_N
#define GEMV_WARPS_N 8
#endif
constexpr int GEMV_WARPS = GEMV_WARPS_N;   // warps (rows, times rows-per-warp) per block

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float bf16_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

// byte k of w as an exact float: the byte goes into the low mantissa bits of 2^23 (0x4B0000bb), then 2^23 + bias is
// taken away.  One byte permute and one add, instead of an extract and an integer-to-float conversion.
__device__ __forceinline__ float byte_f(uint32_t w, int k, float bias) {
    return __int_as_float(__byte_perm(w, 0x4B00u, 0x5440u | k)) - bias;
}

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
        // (the float-bias conversion that pays in Q6_K measured slightly slower here)
        const int8_t* b = reinterpret_cast<const int8_t*>(&w);
        float part = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) part += (float) b[k] * x[k];
        acc += part * __half2float(d[v >> 1]);
    }
    return acc;
}

// Q6_K, re-laid at upload: for a matrix of R rows and nb blocks a row, ql[R][nb][128] | qh[R][nb][64] | sc[R][nb][16]
// one after the other in w, and the fp16 block scales d[R][nb] in the scale array.  Every load is aligned: lane t reads
// 8 low-bit bytes and 8 high-bit bytes in two 8-byte loads.  Lane t takes half h = t/16, quarter q = (t/4)%4 and
// positions l0..l0+7, l0 = (t%4)*8, of each 256-value block: value index h*128 + q*32 + l.
__device__ __forceinline__ float row_q6k(const uint8_t* ql, const uint8_t* qh, const int8_t* sc, const __half* d,
                                         const float* xs, int nb, int lane) {
    const int h = lane >> 4, q = (lane >> 2) & 3, l0 = (lane & 3) * 8;
    const int ql_off = h * 64 + (q & 1) * 32 + l0, ql_shift = (q >> 1) * 4;
    const int qh_off = h * 32 + l0, qh_shift = q * 2;
    const int sc_off = h * 8 + (l0 >> 4) + 2 * q;
    const int x_off = h * 128 + q * 32 + l0;
    float acc = 0.f;
    for (int b = 0; b < nb; ++b) {
        const uint2 lq = __ldg(reinterpret_cast<const uint2*>(ql + (size_t) b * 128 + ql_off));
        const uint2 hq = __ldg(reinterpret_cast<const uint2*>(qh + (size_t) b * 64 + qh_off));
        // four 6-bit values a word: low nibbles | high bit pairs << 4, then each byte as a float less 32
        const uint32_t q0 = ((lq.x >> ql_shift) & 0x0F0F0F0Fu) | (((hq.x >> qh_shift) & 0x03030303u) << 4);
        const uint32_t q1 = ((lq.y >> ql_shift) & 0x0F0F0F0Fu) | (((hq.y >> qh_shift) & 0x03030303u) << 4);
        const float* x = xs + b * 256 + x_off;
        float part = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) part += byte_f(q0, k, 8388640.0f) * x[k];
#pragma unroll
        for (int k = 0; k < 4; ++k) part += byte_f(q1, k, 8388640.0f) * x[4 + k];
        acc += part * __half2float(d[b]) * (float) sc[(size_t) b * 16 + sc_off];
    }
    return acc;
}

// ---- the GEMV --------------------------------------------------------------------------------------------------
// Batched: blockIdx.y = item; item i uses matrix ids[i] (or i when ids is null) of a stack of `stride` bytes each,
// input x + i*x_stride, output y + i*y_stride.  rows x cols is one matrix of the stack.

enum WType : int { W_F32 = 0, W_BF16 = 1, W_Q8 = 2, W_Q6K = 3 };

// row r of matrix m: one warp's dot product (each lane's part; the caller sums the warp)
template <int T>
__device__ __forceinline__ float row_dot(const uint8_t* wm, const __half* dm, int r, int rows, int cols, int row_bytes,
                                         const float* xs, int lane) {
    if constexpr (T == W_BF16) return row_bf16(reinterpret_cast<const uint16_t*>(wm + (size_t) r * row_bytes), xs, cols, lane);
    else if constexpr (T == W_F32) return row_f32(reinterpret_cast<const float*>(wm + (size_t) r * row_bytes), xs, cols, lane);
    else if constexpr (T == W_Q8) return row_q8(reinterpret_cast<const int8_t*>(wm + (size_t) r * cols), dm + (size_t) r * (cols / 32), xs, cols, lane);
    else {
        const int nb = cols / 256;
        const size_t rb = (size_t) rows * nb;
        return row_q6k(wm + (size_t) r * nb * 128, wm + rb * 128 + (size_t) r * nb * 64,
                       reinterpret_cast<const int8_t*>(wm + rb * 192 + (size_t) r * nb * 16), dm + (size_t) r * nb, xs, nb, lane);
    }
}

// row r, columns [c0, c0 + len) only (c0 and len multiples of 256): for the split-over-columns GEMV
template <int T>
__device__ __forceinline__ float row_dot_part(const uint8_t* wm, const __half* dm, int r, int rows, int cols, int row_bytes,
                                              const float* xs, int lane, int c0, int len) {
    if constexpr (T == W_BF16) return row_bf16(reinterpret_cast<const uint16_t*>(wm + (size_t) r * row_bytes) + c0, xs, len, lane);
    else if constexpr (T == W_F32) return row_f32(reinterpret_cast<const float*>(wm + (size_t) r * row_bytes) + c0, xs, len, lane);
    else if constexpr (T == W_Q8) return row_q8(reinterpret_cast<const int8_t*>(wm + (size_t) r * cols) + c0, dm + (size_t) r * (cols / 32) + c0 / 32, xs, len, lane);
    else {
        const int nb = cols / 256, b0 = c0 / 256;
        const size_t rb = (size_t) rows * nb;
        return row_q6k(wm + ((size_t) r * nb + b0) * 128, wm + rb * 128 + ((size_t) r * nb + b0) * 64,
                       reinterpret_cast<const int8_t*>(wm + rb * 192 + ((size_t) r * nb + b0) * 16), dm + (size_t) r * nb + b0, xs, len / 256, lane);
    }
}

// Split over columns, for matrices with few rows and a wide input: block (bx, split) takes rows of block bx over the
// columns of its split; the last block to finish adds the splits' partial sums in split order (the same bits every run)
// and resets the counter for the next launch on this stream.
template <int T>
__global__ void gemv_splitk(const uint8_t* __restrict__ w, const __half* __restrict__ d, const float* __restrict__ x,
                            float* __restrict__ y, int rows, int cols, int row_bytes, int clen, float* __restrict__ partial,
                            unsigned* counter) {
    extern __shared__ float xs[];
    __shared__ bool last;
    const int split = blockIdx.y, c0 = split * clen, len = min(clen, cols - c0);
    for (int k = threadIdx.x; k < len / 4; k += blockDim.x) reinterpret_cast<float4*>(xs)[k] = reinterpret_cast<const float4*>(x + c0)[k];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * GEMV_WARPS + warp;
    if (r < rows) {
        float acc = warp_sum(row_dot_part<T>(w, d, r, rows, cols, row_bytes, xs, lane, c0, len));
        if (lane == 0) partial[(size_t) split * rows + r] = acc;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(counter, 1u) == gridDim.x * gridDim.y - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int i = threadIdx.x; i < rows; i += blockDim.x) {
        float acc = 0.f;
        for (int sp = 0; sp < (int) gridDim.y; ++sp) acc += __ldcg(partial + (size_t) sp * rows + i);
        y[i] = acc;
    }
    if (threadIdx.x == 0) *counter = 0;
}

// x2 != null: the input is silu(x) * x2 (an expert's gate and up outputs), formed while loading it
template <int T>
__global__ void gemv(const uint8_t* __restrict__ w, const __half* __restrict__ d, size_t w_stride, size_t d_stride,
                     const int* __restrict__ ids, const float* __restrict__ x, int x_stride, float* __restrict__ y,
                     int y_stride, int rows, int cols, int row_bytes, int rpw, const float* __restrict__ x2 = nullptr,
                     const uint8_t* __restrict__ wb = nullptr, const __half* __restrict__ db = nullptr, float* __restrict__ yb = nullptr,
                     float xsilu = 0.f) {
    extern __shared__ float xs[];
    // wb: a second matrix of the same shape and type on the same input, launched together (blocks of the upper half
    // of grid.y take it)
    int item = blockIdx.y;
    if (wb) {
        const int half = gridDim.y / 2;
        if (item >= half) { item -= half; w = wb; d = db; y = yb; }
    }
    const int m = ids ? ids[item] : item;
    if (m < 0) return;   // an item this card does not hold (an expert placed elsewhere)
    const float4* xi = reinterpret_cast<const float4*>(x + (size_t) item * x_stride);
    if (x2) {
        const float4* ui = reinterpret_cast<const float4*>(x2 + (size_t) item * x_stride);
        for (int k = threadIdx.x; k < cols / 4; k += blockDim.x) {
            float4 g = xi[k], u = ui[k];
            reinterpret_cast<float4*>(xs)[k] = make_float4(g.x / (1.f + expf(-g.x)) * u.x, g.y / (1.f + expf(-g.y)) * u.y,
                                                           g.z / (1.f + expf(-g.z)) * u.z, g.w / (1.f + expf(-g.w)) * u.w);
        }
    } else if (xsilu != 0.f) {
        // the input is silu(x * xsilu) (a hyper-connection's low-rank code, scaled by 1/HC)
        for (int k = threadIdx.x; k < cols / 4; k += blockDim.x) {
            float4 g = xi[k];
            g.x *= xsilu; g.y *= xsilu; g.z *= xsilu; g.w *= xsilu;
            reinterpret_cast<float4*>(xs)[k] = make_float4(g.x / (1.f + expf(-g.x)), g.y / (1.f + expf(-g.y)), g.z / (1.f + expf(-g.z)),
                                                           g.w / (1.f + expf(-g.w)));
        }
    } else {
        for (int k = threadIdx.x; k < cols / 4; k += blockDim.x) reinterpret_cast<float4*>(xs)[k] = xi[k];
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint8_t* wm = w + (size_t) m * w_stride;
    const __half* dm = d ? d + (size_t) m * d_stride : nullptr;
    // rpw rows a warp: the input vector is loaded once for GEMV_WARPS * rpw rows
    const int r0 = (blockIdx.x * GEMV_WARPS + warp) * rpw;
    for (int r = r0; r < min(rows, r0 + rpw); ++r) {
        float acc = warp_sum(row_dot<T>(wm, dm, r, rows, cols, row_bytes, xs, lane));
        if (lane == 0) y[(size_t) item * y_stride + r] = acc;
    }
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

// The same result, leaner: the warps are split into two groups, each group takes half of the query heads (HG each), so a
// lane keeps HG x 8 accumulators instead of G x 8.  A key's HG scores are reduced with a reduce-scatter (each lane ends
// with the full score of one head) instead of one full reduction per head, and each lane takes two exponentials a key
// instead of 2 x G; the owners pass the softmax factors on.
template <int G, int HG>
__global__ void __launch_bounds__(256) attn_decode_partial2(const __half* __restrict__ K, const __half* __restrict__ V,
                                                            const float* __restrict__ q, int n_ctx, int n_kv, int chunk,
                                                            float scale, float* __restrict__ part) {
    constexpr int NG = G / HG, WPG = 8 / NG, HP = HG <= 4 ? 4 : HG <= 8 ? 8 : 16, B = HP == 4 ? 2 : HP == 8 ? 3 : 4;
    static_assert(G % HG == 0 && 8 % (G / HG) == 0, "the head groups must split the 8 warps evenly");
    const int c = blockIdx.x, kvh = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int hg = warp % NG, wi = warp / NG;
    __shared__ __align__(16) float qs[G][ATT_HD];
    __shared__ float wm[8][HG], wl[8][HG];
    __shared__ float wacc[8][ATT_HD];
    for (int i = threadIdx.x; i < G * ATT_HD; i += blockDim.x) qs[i / ATT_HD][i % ATT_HD] = q[(size_t) (kvh * G + i / ATT_HD) * ATT_HD + i % ATT_HD];
    __syncthreads();
    // the head (of this warp's HG) whose full score this lane ends with, and the lane that owns head j
    // after the reduce-scatter, lane bit 4-k decides bit B-1-k of the head a lane holds
    auto owner = [](int j) { int l = 0;
#pragma unroll
        for (int k = 0; k < B; ++k) l |= ((j >> (B - 1 - k)) & 1) << (4 - k);
        return l; };
    float m_own = -1e30f, l_own = 0.f;
    float acc[HG][8];
#pragma unroll
    for (int j = 0; j < HG; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[j][i] = 0.f;
    const int start = c * chunk, end = min(n_ctx, start + chunk);
    // the next key's K and V are loaded while this one is worked on (two keys' loads in flight a warp)
    uint4 kn = make_uint4(0, 0, 0, 0), vn = kn;
    if (start + wi < end) {
        kn = __ldg(reinterpret_cast<const uint4*>(K + ((size_t) (start + wi) * n_kv + kvh) * ATT_HD + lane * 8));
        vn = __ldg(reinterpret_cast<const uint4*>(V + ((size_t) (start + wi) * n_kv + kvh) * ATT_HD + lane * 8));
    }
    for (int t = start + wi; t < end; t += WPG) {
        const uint4 kv = kn, vv = vn;
        if (t + WPG < end) {
            kn = __ldg(reinterpret_cast<const uint4*>(K + ((size_t) (t + WPG) * n_kv + kvh) * ATT_HD + lane * 8));
            vn = __ldg(reinterpret_cast<const uint4*>(V + ((size_t) (t + WPG) * n_kv + kvh) * ATT_HD + lane * 8));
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
        // reduce-scatter over lane bits 4, 3 (and 2 for HP = 8), then a full sum over the bits left
#pragma unroll
        for (int n = HP, off = 16; n > 1; n >>= 1, off >>= 1) {
            const bool up = lane & off;
#pragma unroll
            for (int i = 0; i < n / 2; ++i) {
                float send = up ? sc[i] : sc[i + n / 2], keep = up ? sc[i + n / 2] : sc[i];
                sc[i] = keep + __shfl_xor_sync(0xffffffffu, send, off);
            }
        }
#pragma unroll
        for (int off = 16 / HP; off > 0; off >>= 1) sc[0] += __shfl_xor_sync(0xffffffffu, sc[0], off);
        const float s = sc[0] * scale;
        const float mn = fmaxf(m_own, s);
        const float a = __expf(m_own - mn), p = __expf(s - mn);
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
            for (int w = g2; w < 8; w += NG) sum += wacc[w][i] * __expf(wm[w][j] - M);
            part[((size_t) (c * n_kv * G) + kvh * G + g2 * HG + j) * (ATT_HD + 2) + 2 + i] = sum;
        }
        if (threadIdx.x < NG) {
            const int g2 = threadIdx.x;
            float M = -1e30f, L = 0.f;
            for (int w = g2; w < 8; w += NG) M = fmaxf(M, wm[w][j]);
            for (int w = g2; w < 8; w += NG) L += wl[w][j] * __expf(wm[w][j] - M);
            float* o = part + ((size_t) (c * n_kv * G) + kvh * G + g2 * HG + j) * (ATT_HD + 2);
            o[0] = M; o[1] = L;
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
    float slot[8][2][16384];  // the largest exchange: an attention layer's projections (Qwen3.8: 13,952 floats)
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


// The two halves in one kernel: write this card's vector, raise the flag, wait for the others, sum.  float4 stores and
// cache-bypassing float4 loads; this card's own part comes from its own memory (it is the same values the others read,
// and the sum runs in card order on every card, so every card gets the same bits).
// parts != null: this card's contribution is sum_j weights[j] * parts[j*n ..] (its experts' outputs), formed here; it is
// kept in `local` (which must then be writable scratch) so the card adds the very bits it published.
// extra != null: one more member (the CPU, in slot `cards`) joins when *extra is nonzero
__global__ void ar_fused(const float* local, ArShared* sh, int card, int cards, int n, int* epoch, float* out, unsigned backoff_ns = 0,
                         const float* parts = nullptr, const float* weights = nullptr, int kparts = 0, const int* extra = nullptr) {
    __shared__ int e;
    if (extra && *extra) ++cards;
    if (threadIdx.x == 0) e = *epoch + 1;
    __syncthreads();
    float4* dst = reinterpret_cast<float4*>(sh->slot[card][e & 1]);
    const float4* src = reinterpret_cast<const float4*>(local);
    const int n4 = n / 4;
    if (parts) {
        float4* own = const_cast<float4*>(src);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int j = 0; j < kparts; ++j) {
                const float4 v = reinterpret_cast<const float4*>(parts + (size_t) j * n)[i];
                const float wj = weights[j];
                acc.x += wj * v.x; acc.y += wj * v.y; acc.z += wj * v.z; acc.w += wj * v.w;
            }
            own[i] = acc;
            dst[i] = acc;
        }
    } else {
        for (int i = threadIdx.x; i < n4; i += blockDim.x) dst[i] = src[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) { sh->flag[card] = e; *epoch = e; }
    // back off between polls: each poll is a read across PCIe into host memory
    if (threadIdx.x < cards && threadIdx.x != card) while (sh->flag[threadIdx.x] < e) { if (backoff_ns) __nanosleep(backoff_ns); }
    __syncthreads();
    __threadfence_system();
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int c = 0; c < cards; ++c) {
            float4 v = c == card ? src[i] : __ldcv(reinterpret_cast<const float4*>(sh->slot[c][e & 1]) + i);
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
        reinterpret_cast<float4*>(out)[i] = acc;
    }
}

// The low-latency form (as NCCL's LL protocol): every 8-byte word of a slot is {value, epoch}, so a reader polls the
// data itself: no system fence and no flag round trip.  An aligned 8-byte store is seen whole or not at all.  Two slots a
// member by epoch parity, as above.  Member `cards` (when *extra) is the CPU, which writes its slot the same way.
struct ArLL {                 // in mapped pinned memory
    uint2 slot[8][2][16384];
};

__global__ void ar_ll(const float* local, ArLL* sh, int card, int cards, int n, int* epoch, float* out, const int* extra = nullptr) {
    if (extra && *extra) ++cards;
    const unsigned e = (unsigned) *epoch + 1u;
    __syncthreads();   // every thread has read the epoch before it moves on
    uint4* dst = reinterpret_cast<uint4*>(sh->slot[card][e & 1]);
    const float2* src = reinterpret_cast<const float2*>(local);
    const int n2 = n / 2;
    for (int i = threadIdx.x; i < n2; i += blockDim.x) {
        const float2 v = src[i];
        dst[i] = make_uint4(__float_as_uint(v.x), e, __float_as_uint(v.y), e);
    }
    if (threadIdx.x == 0) *epoch = (int) e;
    for (int i = threadIdx.x; i < n2; i += blockDim.x) {
        float2 acc = make_float2(0.f, 0.f);
        for (int c = 0; c < cards; ++c) {
            float2 v;
            if (c == card) v = src[i];
            else {
                const uint4* p = reinterpret_cast<const uint4*>(sh->slot[c][e & 1]) + i;
                uint4 w = __ldcv(p);
                while (w.y != e || w.w != e) w = __ldcv(p);
                v = make_float2(__uint_as_float(w.x), __uint_as_float(w.z));
            }
            acc.x += v.x; acc.y += v.y;
        }
        reinterpret_cast<float2*>(out)[i] = acc;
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

// every card's partial of head h fetched at once (independent cache-bypassing loads across PCIe) into shared memory,
// then combined there
__global__ void attn_gather_combine(ArShared* sh, int cards, int n_q, const int* epoch, float* out) {
    const int e = *epoch, h = blockIdx.x;
    __shared__ float buf[4][ATT_HD + 2];
    if (threadIdx.x < cards) while (sh->flag[threadIdx.x] < e) { }
    __syncthreads();
    __threadfence_system();
    for (int idx = threadIdx.x; idx < cards * (ATT_HD + 2); idx += blockDim.x) {
        const int c = idx / (ATT_HD + 2), i = idx % (ATT_HD + 2);
        buf[c][i] = __ldcv(sh->slot[c][e & 1] + (size_t) h * (ATT_HD + 2) + i);
    }
    __syncthreads();
    float M = -1e30f;
    for (int c = 0; c < cards; ++c) M = fmaxf(M, buf[c][0]);
    float L = 0.f;
    for (int c = 0; c < cards; ++c) L += buf[c][1] * __expf(buf[c][0] - M);
    for (int i = threadIdx.x; i < ATT_HD; i += blockDim.x) {
        float s = 0.f;
        for (int c = 0; c < cards; ++c) s += buf[c][2 + i] * __expf(buf[c][0] - M);
        out[(size_t) h * ATT_HD + i] = s / L;
    }
}

}  // namespace ae
