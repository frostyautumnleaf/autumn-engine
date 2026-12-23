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

enum WType : int { W_F32 = 0, W_BF16 = 1, W_Q8 = 2, W_Q6K = 3, W_F16 = 4 };   // W_F16: the prefill's fp16 copies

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

// ---- the one-token GEMV over a verify batch, the tokens side by side ----------------------------------------------
// Each block is a block of gemv / gemv_splitk for one token (the same kernel body, so the same bits); a small matrix
// read by several tokens at once comes from L2 after the first.  gemv_pt: item = blockIdx.y (< *nbp * per), matrix
// ids[item] of the stack (or 0), input row item / xdiv (x2: row item), output row item; wb: as gemv.
template <int T>
__global__ void gemv_pt(const uint8_t* __restrict__ w, const __half* __restrict__ d, size_t w_stride, size_t d_stride,
                        const int* __restrict__ ids, const float* __restrict__ x, int x_stride, int xdiv, float* __restrict__ y, int y_stride,
                        int rows, int cols, int row_bytes, int rpw, const float* __restrict__ x2, float xsilu, const int* nbp, int per,
                        const uint8_t* __restrict__ wb = nullptr, const __half* __restrict__ db = nullptr, float* __restrict__ yb = nullptr) {
    extern __shared__ float xs[];
    int item = blockIdx.y;
    if (wb) {
        const int half = gridDim.y / 2;
        if (item >= half) { item -= half; w = wb; d = db; y = yb; }
    }
    if (item >= *nbp * per) return;
    const int m = ids ? ids[item] : 0;
    if (m < 0) return;
    const float4* xi = reinterpret_cast<const float4*>(x + (size_t) (item / xdiv) * x_stride);
    if (x2) {
        const float4* ui = reinterpret_cast<const float4*>(x2 + (size_t) item * x_stride);
        for (int k = threadIdx.x; k < cols / 4; k += blockDim.x) {
            float4 g = xi[k], u = ui[k];
            reinterpret_cast<float4*>(xs)[k] = make_float4(g.x / (1.f + expf(-g.x)) * u.x, g.y / (1.f + expf(-g.y)) * u.y,
                                                           g.z / (1.f + expf(-g.z)) * u.z, g.w / (1.f + expf(-g.w)) * u.w);
        }
    } else if (xsilu != 0.f) {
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
    const int r0 = (blockIdx.x * GEMV_WARPS + warp) * rpw;
    for (int r = r0; r < min(rows, r0 + rpw); ++r) {
        float acc = warp_sum(row_dot<T>(wm, dm, r, rows, cols, row_bytes, xs, lane));
        if (lane == 0) y[(size_t) item * y_stride + r] = acc;
    }
}

// gemv_splitk for token blockIdx.z (< *nbp): its own partials and counter
template <int T>
__global__ void gemv_splitk_pt(const uint8_t* __restrict__ w, const __half* __restrict__ d, const float* __restrict__ x, int x_ld,
                               float* __restrict__ y, int y_ld, int rows, int cols, int row_bytes, int clen, float* __restrict__ partial,
                               unsigned* counter, const int* nbp) {
    extern __shared__ float xs[];
    __shared__ bool last;
    const int z = blockIdx.z;
    if (z >= *nbp) return;
    x += (size_t) z * x_ld; y += (size_t) z * y_ld;
    partial += (size_t) z * gridDim.y * rows; counter += z;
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

// ---- the GEMM: a batch of tokens (the prefill) -------------------------------------------------------------------
// Y[t][r] = sum_k W[r][k] X[t][k] for the first *nbp tokens.  Tiles of 64 rows x 64 tokens, 32 columns a step; 256
// threads, each 4 rows x 4 tokens.  The weights are decoded into shared memory as floats and the activations stay
// floats: no activation rounding, as in the GEMV.  grid.z: a split of the columns (kspan > 0: each split writes its own
// partial sums at y + z * y_zstride, added up in order by gemm_reduce), or the matrix of a stack (list != null: grouped
// experts: matrix z takes the lcnt[z] items list[loff[z] ..]; item p reads input row p / xdiv and writes output row p).
constexpr int GM_BM = 64, GM_BN = 64, GM_BK = 32;

// 8 weights of row r from column k (k a multiple of 8), as floats; zeros past the last row
template <int T>
__device__ __forceinline__ void gm_load_w(const uint8_t* __restrict__ wm, const __half* __restrict__ dm, int r, int rows, int cols,
                                          int row_bytes, int k, float* v) {
    if (r >= rows) {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = 0.f;
        return;
    }
    if constexpr (T == W_F32) {
        const float4* p = reinterpret_cast<const float4*>(wm + (size_t) r * row_bytes) + k / 4;
        const float4 a = __ldg(p), b = __ldg(p + 1);
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else if constexpr (T == W_BF16) {
        const uint4 w = __ldg(reinterpret_cast<const uint4*>(wm + (size_t) r * row_bytes) + k / 8);
        v[0] = bf16_lo(w.x); v[1] = bf16_hi(w.x); v[2] = bf16_lo(w.y); v[3] = bf16_hi(w.y);
        v[4] = bf16_lo(w.z); v[5] = bf16_hi(w.z); v[6] = bf16_lo(w.w); v[7] = bf16_hi(w.w);
    } else if constexpr (T == W_Q8) {
        const uint2 w = __ldg(reinterpret_cast<const uint2*>(wm + (size_t) r * cols + k));
        const float d = __half2float(dm[(size_t) r * (cols / 32) + k / 32]);
        const uint32_t w0 = w.x ^ 0x80808080u, w1 = w.y ^ 0x80808080u;
#pragma unroll
        for (int i = 0; i < 4; ++i) { v[i] = byte_f(w0, i, 8388736.0f) * d; v[4 + i] = byte_f(w1, i, 8388736.0f) * d; }
    } else {
        // Q6_K as re-laid at upload (see row_q6k): value index h*128 + q*32 + l of block b
        const int nb = cols / 256;
        const size_t rb = (size_t) rows * nb;
        const int b = k >> 8, within = k & 255, hh = within >> 7, q = (within >> 5) & 3, l0 = within & 31;
        const size_t bi = (size_t) r * nb + b;
        const uint2 lq = __ldg(reinterpret_cast<const uint2*>(wm + bi * 128 + hh * 64 + (q & 1) * 32 + l0));
        const uint2 hq = __ldg(reinterpret_cast<const uint2*>(wm + rb * 128 + bi * 64 + hh * 32 + l0));
        const float sc = (float) reinterpret_cast<const int8_t*>(wm + rb * 192)[bi * 16 + hh * 8 + (l0 >> 4) + 2 * q];
        const float d = __half2float(dm[bi]) * sc;
        const int ls = (q >> 1) * 4, hs = q * 2;
        const uint32_t q0 = ((lq.x >> ls) & 0x0F0F0F0Fu) | (((hq.x >> hs) & 0x03030303u) << 4);
        const uint32_t q1 = ((lq.y >> ls) & 0x0F0F0F0Fu) | (((hq.y >> hs) & 0x03030303u) << 4);
#pragma unroll
        for (int i = 0; i < 4; ++i) { v[i] = byte_f(q0, i, 8388640.0f) * d; v[4 + i] = byte_f(q1, i, 8388640.0f) * d; }
    }
}

template <int T>
__global__ void __launch_bounds__(256) gemm_t(const uint8_t* __restrict__ w, const __half* __restrict__ d, size_t w_stride, size_t d_stride,
                                              int rows, int cols, int row_bytes, const float* __restrict__ x, int x_ld,
                                              const float* __restrict__ x2, float xsilu, float* __restrict__ y, int y_ld, size_t y_zstride,
                                              const int* __restrict__ nbp, int kspan) {
    __shared__ __align__(16) float Ws[GM_BK][GM_BM + 4];
    __shared__ __align__(16) float Xs[GM_BK][GM_BN + 4];
    __shared__ int xr[GM_BN], yr[GM_BN];
    const int z = blockIdx.z, tid = threadIdx.x;
    const uint8_t* wm = w;
    const __half* dm = d;
    const int n = *nbp;
    int k0 = 0, k1 = cols;
    if (kspan > 0) { k0 = z * kspan; k1 = min(cols, k0 + kspan); y += (size_t) z * y_zstride; }
    const int t0 = blockIdx.y * GM_BN;
    if (t0 >= n) return;
    const int r0 = blockIdx.x * GM_BM;
    if (tid < GM_BN) {
        const int t = t0 + tid;
        xr[tid] = t < n ? t : -1;
        yr[tid] = t < n ? t : -1;
    }
    __syncthreads();
    const int tx = tid & 15, ty = tid >> 4;
    const int lr = tid >> 2, lk = (tid & 3) * 8;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
    for (int k = k0; k < k1; k += GM_BK) {
        float v[8];
        gm_load_w<T>(wm, dm, r0 + lr, rows, cols, row_bytes, k + lk, v);
#pragma unroll
        for (int i = 0; i < 8; ++i) Ws[lk + i][lr] = v[i];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int idx = tid + 256 * j, tt = idx >> 3, kq = (idx & 7) * 4;
            const int row = xr[tt];
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            if (row >= 0) {
                a = *reinterpret_cast<const float4*>(x + (size_t) row * x_ld + k + kq);
                if (x2) {
                    const float4 u = *reinterpret_cast<const float4*>(x2 + (size_t) row * x_ld + k + kq);
                    a = make_float4(a.x / (1.f + expf(-a.x)) * u.x, a.y / (1.f + expf(-a.y)) * u.y, a.z / (1.f + expf(-a.z)) * u.z,
                                    a.w / (1.f + expf(-a.w)) * u.w);
                } else if (xsilu != 0.f) {
                    a.x *= xsilu; a.y *= xsilu; a.z *= xsilu; a.w *= xsilu;
                    a = make_float4(a.x / (1.f + expf(-a.x)), a.y / (1.f + expf(-a.y)), a.z / (1.f + expf(-a.z)), a.w / (1.f + expf(-a.w)));
                }
            }
            Xs[kq][tt] = a.x; Xs[kq + 1][tt] = a.y; Xs[kq + 2][tt] = a.z; Xs[kq + 3][tt] = a.w;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < GM_BK; ++kk) {
            const float4 a = *reinterpret_cast<const float4*>(&Ws[kk][tx * 4]);
            const float4 b = *reinterpret_cast<const float4*>(&Xs[kk][ty * 4]);
            const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += av[i] * bv[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int yrow = yr[ty * 4 + j];
        if (yrow < 0) continue;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = r0 + tx * 4 + i;
            if (r < rows) y[(size_t) yrow * y_ld + r] = acc[i][j];
        }
    }
}

// ---- grouped experts of a batch: each expert's few tokens ----------------------------------------------------------
// With a batch of 128, an expert sees about 4 tokens: a 64-token tile would mostly compute padding.  Instead each warp
// takes GG_R rows and walks the columns 128 at a time, lane l taking columns 4l .. 4l+3 (consecutive lanes read
// consecutive shared memory: no bank conflicts); the inputs of up to GG_NT tokens are staged in shared memory and each
// is read once for all GG_R rows.  Grid (row blocks, experts); dynamic smem GG_NT * cols floats; cols % 128 == 0.

// the 4 weights of row r at columns c .. c+3 (c a multiple of 4), raw, and their scale
template <int T>
__device__ __forceinline__ void g_load4(const uint8_t* __restrict__ wm, const __half* __restrict__ dm, int r, int rows, int cols, int row_bytes,
                                        int c, float* w, float* sc) {
    if constexpr (T == W_Q8) {
        // int8 to float exactly without the (slow) conversion instruction: flip the sign bit, place the byte in a
        // float's mantissa, take off the bias
        const uint32_t q = __ldg(reinterpret_cast<const uint32_t*>(wm + (size_t) r * cols + c)) ^ 0x80808080u;
        w[0] = byte_f(q, 0, 8388736.0f); w[1] = byte_f(q, 1, 8388736.0f); w[2] = byte_f(q, 2, 8388736.0f); w[3] = byte_f(q, 3, 8388736.0f);
        *sc = __half2float(dm[(size_t) r * (cols / 32) + (c >> 5)]);
    } else if constexpr (T == W_BF16) {
        const uint2 q = __ldg(reinterpret_cast<const uint2*>(wm + (size_t) r * row_bytes + (size_t) c * 2));
        w[0] = bf16_lo(q.x); w[1] = bf16_hi(q.x); w[2] = bf16_lo(q.y); w[3] = bf16_hi(q.y);
        *sc = 1.f;
    } else if constexpr (T == W_F32) {
        const float4 q = __ldg(reinterpret_cast<const float4*>(wm + (size_t) r * row_bytes + (size_t) c * 4));
        w[0] = q.x; w[1] = q.y; w[2] = q.z; w[3] = q.w;
        *sc = 1.f;
    } else {
        const int nb = cols / 256, b = c >> 8, within = c & 255, hh = within >> 7, q = (within >> 5) & 3, l = within & 31;
        const size_t rb = (size_t) rows * nb, bi = (size_t) r * nb + b;
        const uint32_t lq = __ldg(reinterpret_cast<const uint32_t*>(wm + bi * 128 + hh * 64 + (q & 1) * 32 + l));
        const uint32_t hq = __ldg(reinterpret_cast<const uint32_t*>(wm + rb * 128 + bi * 64 + hh * 32 + l));
        const uint32_t q4 = ((lq >> ((q >> 1) * 4)) & 0x0F0F0F0Fu) | (((hq >> (q * 2)) & 0x03030303u) << 4);
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = byte_f(q4, k, 8388640.0f);
        *sc = __half2float(dm[bi]) * (float) reinterpret_cast<const int8_t*>(wm + rb * 192)[bi * 16 + hh * 8 + (l >> 4) + 2 * q];
    }
}

// NT tokens a pass, R = 32 / NT rows a warp (8 warps a block): a lane holds R x NT partial sums, and a butterfly
// leaves lane L with the warp's sum for row L / NT, token L % NT.  The inputs are staged GG_XS floats at a time
// (NT tokens x a chunk of columns).
constexpr int GG_XS = 8192;

// one butterfly step over 2*OFF sums (OFF a constant, so the sums stay in registers)
template <int OFF>
__device__ __forceinline__ void gg_bfly(float* acc, int lane) {
    const bool up = lane & OFF;
#pragma unroll
    for (int i = 0; i < OFF; ++i) {
        const float send = up ? acc[i] : acc[i + OFF];
        const float keep = up ? acc[i + OFF] : acc[i];
        acc[i] = keep + __shfl_xor_sync(0xffffffffu, send, OFF);
    }
}

template <int T, int NT>
__global__ void __launch_bounds__(256) gemm_g(const uint8_t* __restrict__ w, const __half* __restrict__ d, size_t w_stride, size_t d_stride,
                                              int rows, int cols, int row_bytes, const float* __restrict__ x, int x_ld,
                                              const float* __restrict__ x2, float* __restrict__ y, int y_ld, const int* __restrict__ list,
                                              const int* __restrict__ loff, const int* __restrict__ lcnt, int xdiv) {
    constexpr int R = 32 / NT, KC = GG_XS / NT;
    __shared__ __align__(16) float xs[GG_XS];
    const int z = blockIdx.y, n = lcnt[z];
    if (n == 0) return;
    const uint8_t* wm = w + (size_t) z * w_stride;
    const __half* dm = d ? d + (size_t) z * d_stride : nullptr;
    const int* items = list + loff[z];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * 8 + warp) * R;
    for (int p0 = 0; p0 < n; p0 += NT) {
        const int nt = min(NT, n - p0);
        float acc[R * NT];
#pragma unroll
        for (int i = 0; i < R * NT; ++i) acc[i] = 0.f;
        for (int k0 = 0; k0 < cols; k0 += KC) {
            const int kc = min(KC, cols - k0), c4 = kc / 4;
            __syncthreads();
            for (int i = threadIdx.x; i < NT * c4; i += blockDim.x) {
                const int tk = i / c4, c = i - tk * c4;
                float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
                if (tk < nt) {
                    const size_t row = (size_t) (items[p0 + tk] / xdiv) * x_ld + k0;
                    a = reinterpret_cast<const float4*>(x + row)[c];
                    if (x2) {
                        const float4 u = reinterpret_cast<const float4*>(x2 + row)[c];
                        a = make_float4(a.x / (1.f + expf(-a.x)) * u.x, a.y / (1.f + expf(-a.y)) * u.y, a.z / (1.f + expf(-a.z)) * u.z,
                                        a.w / (1.f + expf(-a.w)) * u.w);
                    }
                }
                reinterpret_cast<float4*>(xs + (size_t) tk * KC)[c] = a;
            }
            __syncthreads();
            if (r0 < rows) {
#pragma unroll 4
                for (int c = lane * 4; c < kc; c += 128) {
                    float4 xv[NT];
#pragma unroll
                    for (int tk = 0; tk < NT; ++tk) xv[tk] = *reinterpret_cast<const float4*>(xs + (size_t) tk * KC + c);
#pragma unroll
                    for (int rr = 0; rr < R; ++rr) {
                        const int r = min(r0 + rr, rows - 1);
                        float wv[4], sc;
                        g_load4<T>(wm, dm, r, rows, cols, row_bytes, k0 + c, wv, &sc);
#pragma unroll
                        for (int tk = 0; tk < NT; ++tk)
                            acc[rr * NT + tk] += (wv[0] * xv[tk].x + wv[1] * xv[tk].y + wv[2] * xv[tk].z + wv[3] * xv[tk].w) * sc;
                    }
                }
            }
        }
        // butterfly: at each step a lane keeps the half of its sums its lane bit selects and adds its partner's
        gg_bfly<16>(acc, lane); gg_bfly<8>(acc, lane); gg_bfly<4>(acc, lane); gg_bfly<2>(acc, lane); gg_bfly<1>(acc, lane);
        const int rr = lane / NT, tk = lane % NT, r = r0 + rr;
        if (r < rows && tk < nt) y[(size_t) items[p0 + tk] * y_ld + r] = acc[0];
    }
}

// ---- the multi-token GEMV (speculative decoding's verify step) ---------------------------------------------------
// Up to MT tokens a launch, each weight read once; every token's dot product is formed in exactly the order of the
// one-token GEMV above (the same lane split, the same partial sums of 16 / 8 / 4 values, the same warp sum), so a token
// verified in a batch gets the bits it would get alone.  xs: the tokens' inputs, rows of ldx floats.
constexpr int MT_MAX = 8;

// The tokens' inputs sit in shared memory swizzled so a warp's 16-byte loads are free of bank conflicts: float4 f of a
// row goes to mt_swz<T>(f), each token's row mt_stride<T>(cols) floats.  Q8_0: lane v reads float4s 4v .. 4v+3;
// BF16 and Q6_K: 2v, 2v+1 (Q6_K: lane i of a 256-value block reads values 8i .. 8i+7); F32: v.
template <int T>
__host__ __device__ __forceinline__ int mt_swz(int f) {
    if constexpr (T == W_Q8) return ((f >> 7) << 7) | ((f & 3) << 5) | ((f >> 2) & 31);
    else if constexpr (T == W_F32) return f;
    else return ((f >> 6) << 6) | ((f & 1) << 5) | ((f >> 1) & 31);
}
template <int T>
__host__ __device__ __forceinline__ int mt_stride(int cols) {
    if constexpr (T == W_Q8) return (cols + 511) / 512 * 512;
    else if constexpr (T == W_F32) return (cols + 3) / 4 * 4;
    else return (cols + 255) / 256 * 256;
}

// R rows at once (rows r .. r+R-1, those below rlim), every token: acc[i][t] as rowX gives row r+i, token t; rows: the
// matrix's (the Q6_K layout)
template <int T, int R>
__device__ __forceinline__ void rowmt(const uint8_t* wm, const __half* dm, int r, int rlim, int rows, int cols, int row_bytes, const float4* xs,
                                      int S4, int nb, int lane, float (*acc)[MT_MAX], int c0 = 0, int len = -1) {
    if (len < 0) len = cols;
    const int nr = min(R, rlim - r);
    if constexpr (T == W_Q8) {
        const int nv = len / 16;
        for (int v = lane; v < nv; v += 32) {
            int4 w[R];
            float dv[R];
#pragma unroll
            for (int i = 0; i < R; ++i)
                if (i < nr) {
                    w[i] = __ldg(reinterpret_cast<const int4*>(wm + (size_t) (r + i) * cols + c0) + v);
                    dv[i] = __half2float(dm[(size_t) (r + i) * (cols / 32) + c0 / 32 + (v >> 1)]);
                }
            const float4* xb = xs + (v >> 5) * 128 + (v & 31);
#pragma unroll
            for (int t = 0; t < MT_MAX; ++t) {
                if (t >= nb) break;
                const float4 x0 = xb[(size_t) t * S4], x1 = xb[(size_t) t * S4 + 32], x2 = xb[(size_t) t * S4 + 64], x3 = xb[(size_t) t * S4 + 96];
                const float x[16] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w, x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
#pragma unroll
                for (int i = 0; i < R; ++i) {
                    if (i >= nr) break;
                    const int8_t* b = reinterpret_cast<const int8_t*>(&w[i]);
                    float part = 0.f;
#pragma unroll
                    for (int k = 0; k < 16; ++k) part += (float) b[k] * x[k];
                    acc[i][t] += part * dv[i];
                }
            }
        }
    } else if constexpr (T == W_BF16) {
        const int nv = len / 8;
        for (int v = lane; v < nv; v += 32) {
            uint4 w[R];
#pragma unroll
            for (int i = 0; i < R; ++i)
                if (i < nr) w[i] = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(wm + (size_t) (r + i) * row_bytes) + c0) + v);
            const float4* xb = xs + (v >> 5) * 64 + (v & 31);
#pragma unroll
            for (int t = 0; t < MT_MAX; ++t) {
                if (t >= nb) break;
                const float4 xa = xb[(size_t) t * S4], xc = xb[(size_t) t * S4 + 32];
#pragma unroll
                for (int i = 0; i < R; ++i) {
                    if (i >= nr) break;
                    acc[i][t] += bf16_lo(w[i].x) * xa.x + bf16_hi(w[i].x) * xa.y + bf16_lo(w[i].y) * xa.z + bf16_hi(w[i].y) * xa.w +
                                 bf16_lo(w[i].z) * xc.x + bf16_hi(w[i].z) * xc.y + bf16_lo(w[i].w) * xc.z + bf16_hi(w[i].w) * xc.w;
                }
            }
        }
    } else if constexpr (T == W_F32) {
        const int nv = len / 4;
        for (int v = lane; v < nv; v += 32) {
            float4 w[R];
#pragma unroll
            for (int i = 0; i < R; ++i)
                if (i < nr) w[i] = __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(wm + (size_t) (r + i) * row_bytes) + c0) + v);
#pragma unroll
            for (int t = 0; t < MT_MAX; ++t) {
                if (t >= nb) break;
                const float4 x = xs[(size_t) t * S4 + v];
#pragma unroll
                for (int i = 0; i < R; ++i) {
                    if (i >= nr) break;
                    acc[i][t] += w[i].x * x.x + w[i].y * x.y + w[i].z * x.z + w[i].w * x.w;
                }
            }
        }
    } else {
        const int nbk = cols / 256, b0 = c0 / 256, nbl = len / 256;
        const size_t rb = (size_t) rows * nbk;
        const int h = lane >> 4, q = (lane >> 2) & 3, l0 = (lane & 3) * 8;
        const int ql_off = h * 64 + (q & 1) * 32 + l0, ql_shift = (q >> 1) * 4;
        const int qh_off = h * 32 + l0, qh_shift = q * 2;
        const int sc_off = h * 8 + (l0 >> 4) + 2 * q;
        for (int b = 0; b < nbl; ++b) {
            uint32_t q0[R], q1[R];
            float ds[R], ss[R];
#pragma unroll
            for (int i = 0; i < R; ++i)
                if (i < nr) {
                    const size_t rbk = (size_t) (r + i) * nbk + b0 + b;
                    const uint2 lq = __ldg(reinterpret_cast<const uint2*>(wm + rbk * 128 + ql_off));
                    const uint2 hq = __ldg(reinterpret_cast<const uint2*>(wm + rb * 128 + rbk * 64 + qh_off));
                    q0[i] = ((lq.x >> ql_shift) & 0x0F0F0F0Fu) | (((hq.x >> qh_shift) & 0x03030303u) << 4);
                    q1[i] = ((lq.y >> ql_shift) & 0x0F0F0F0Fu) | (((hq.y >> qh_shift) & 0x03030303u) << 4);
                    ds[i] = __half2float(dm[rbk]);
                    ss[i] = (float) reinterpret_cast<const int8_t*>(wm + rb * 192)[rbk * 16 + sc_off];
                }
            const float4* xb = xs + b * 64 + lane;
#pragma unroll
            for (int t = 0; t < MT_MAX; ++t) {
                if (t >= nb) break;
                const float4 xa = xb[(size_t) t * S4], xc = xb[(size_t) t * S4 + 32];
                const float x[8] = {xa.x, xa.y, xa.z, xa.w, xc.x, xc.y, xc.z, xc.w};
#pragma unroll
                for (int i = 0; i < R; ++i) {
                    if (i >= nr) break;
                    float part = 0.f;
#pragma unroll
                    for (int k = 0; k < 4; ++k) part += byte_f(q0[i], k, 8388640.0f) * x[k];
#pragma unroll
                    for (int k = 0; k < 4; ++k) part += byte_f(q1[i], k, 8388640.0f) * x[4 + k];
                    acc[i][t] += part * ds[i] * ss[i];
                }
            }
        }
    }
}

// the tokens' inputs into shared memory (swizzled, rows of mt_stride<T>(cols)): x (x rows of x_ld), or silu(x) * x2, or
// silu(x * xsilu); row t of the block's input is row rowof(t) of x
template <int T, typename F>
__device__ __forceinline__ void mt_load_x(float4* xs, const float* x, int x_ld, const float* x2, float xsilu, int c0, int cols, int nb, F rowof) {
    const int c4 = cols / 4, S4 = mt_stride<T>(cols) / 4;
    for (int i = threadIdx.x; i < nb * c4; i += blockDim.x) {
        const int t = i / c4, k = i - t * c4;
        const size_t row = (size_t) rowof(t) * x_ld + c0;
        float4 g = reinterpret_cast<const float4*>(x + row)[k];
        if (x2) {
            const float4 u = reinterpret_cast<const float4*>(x2 + row)[k];
            g = make_float4(g.x / (1.f + expf(-g.x)) * u.x, g.y / (1.f + expf(-g.y)) * u.y, g.z / (1.f + expf(-g.z)) * u.z, g.w / (1.f + expf(-g.w)) * u.w);
        } else if (xsilu != 0.f) {
            g.x *= xsilu; g.y *= xsilu; g.z *= xsilu; g.w *= xsilu;
            g = make_float4(g.x / (1.f + expf(-g.x)), g.y / (1.f + expf(-g.y)), g.z / (1.f + expf(-g.z)), g.w / (1.f + expf(-g.w)));
        }
        xs[(size_t) t * S4 + mt_swz<T>(k)] = g;
    }
}

// rows x cols, the first *nbp tokens (rows of x_ld in, y_ld out); every warp takes R rows at a time, rpw rows in all
template <int T, int R>
__global__ void gemv_mt(const uint8_t* __restrict__ w, const __half* __restrict__ d, const float* __restrict__ x, int x_ld,
                        const float* __restrict__ x2, float xsilu, float* __restrict__ y, int y_ld, int rows, int cols, int row_bytes, int rpw,
                        const int* nbp) {
    extern __shared__ float4 xs4[];
    const int nb = *nbp, S4 = mt_stride<T>(cols) / 4;
    mt_load_x<T>(xs4, x, x_ld, x2, xsilu, 0, cols, nb, [](int t) { return t; });
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * GEMV_WARPS + warp) * rpw;
    for (int r = r0; r < min(rows, r0 + rpw); r += R) {
        float acc[R][MT_MAX];
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int t = 0; t < MT_MAX; ++t) acc[i][t] = 0.f;
        rowmt<T, R>(w, d, r, min(rows, r0 + rpw), rows, cols, row_bytes, xs4, S4, nb, lane, acc);
#pragma unroll
        for (int i = 0; i < R; ++i) {
            if (r + i >= min(rows, r0 + rpw)) break;
#pragma unroll
            for (int t = 0; t < MT_MAX; ++t) {
                if (t >= nb) break;
                const float s = warp_sum(acc[i][t]);
                if (lane == 0) y[(size_t) t * y_ld + r + i] = s;
            }
        }
    }
}

// as gemv_splitk<T>: block (bx, split) over the split's columns, every token; the last block adds the splits in order
template <int T, int R>
__global__ void gemv_mt_splitk(const uint8_t* __restrict__ w, const __half* __restrict__ d, const float* __restrict__ x, int x_ld,
                               float* __restrict__ y, int y_ld, int rows, int cols, int row_bytes, int clen, int rpw, float* __restrict__ partial,
                               unsigned* counter, const int* nbp) {
    extern __shared__ float4 xs4[];
    __shared__ bool last;
    const int nb = *nbp;
    const int split = blockIdx.y, c0 = split * clen, len = min(clen, cols - c0), S4 = mt_stride<T>(len) / 4;
    mt_load_x<T>(xs4, x, x_ld, nullptr, 0.f, c0, len, nb, [](int t) { return t; });
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * GEMV_WARPS + warp) * rpw, r1 = min(rows, r0 + rpw);
    for (int r = r0; r < r1; r += R) {
        float acc[R][MT_MAX];
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int t = 0; t < MT_MAX; ++t) acc[i][t] = 0.f;
        rowmt<T, R>(w, d, r, r1, rows, cols, row_bytes, xs4, S4, nb, lane, acc, c0, len);
#pragma unroll
        for (int i = 0; i < R; ++i) {
            if (r + i >= r1) break;
#pragma unroll
            for (int t = 0; t < MT_MAX; ++t) {
                if (t >= nb) break;
                const float s = warp_sum(acc[i][t]);
                if (lane == 0) partial[((size_t) t * gridDim.y + split) * rows + r + i] = s;
            }
        }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(counter, 1u) == gridDim.x * gridDim.y - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int i = threadIdx.x; i < nb * rows; i += blockDim.x) {
        const int t = i / rows, rr = i - t * rows;
        float acc = 0.f;
        for (int sp = 0; sp < (int) gridDim.y; ++sp) acc += __ldcg(partial + ((size_t) t * gridDim.y + sp) * rows + rr);
        y[(size_t) t * y_ld + rr] = acc;
    }
    if (threadIdx.x == 0) *counter = 0;
}

// grouped experts: block y takes active expert act[y] (of *n_act), its items list[off[s] ..] (at most MT_MAX); item p
// reads input row p / xdiv (and x2 row p) and writes output row p; as gemv<T> on that expert's matrix
template <int T, int R>
__global__ void gemv_mt_g(const uint8_t* __restrict__ w, const __half* __restrict__ d, size_t w_stride, size_t d_stride, const float* __restrict__ x,
                          int x_ld, const float* __restrict__ x2, float* __restrict__ y, int y_ld, int rows, int cols, int row_bytes, int rpw,
                          const int* __restrict__ act, const int* n_act, const int* __restrict__ list, const int* __restrict__ loff,
                          const int* __restrict__ lcnt, int xdiv) {
    extern __shared__ float4 xs4[];
    if ((int) blockIdx.y >= *n_act) return;
    const int s = act[blockIdx.y], n = min(lcnt[s], MT_MAX), S4 = mt_stride<T>(cols) / 4;
    const int* items = list + loff[s];
    mt_load_x<T>(xs4, x, x_ld, x2, 0.f, 0, cols, n, [&](int t) { return items[t] / xdiv; });
    __syncthreads();
    const uint8_t* wm = w + (size_t) s * w_stride;
    const __half* dm = d ? d + (size_t) s * d_stride : nullptr;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * GEMV_WARPS + warp) * rpw, r1 = min(rows, r0 + rpw);
    for (int r = r0; r < r1; r += R) {
        float acc[R][MT_MAX];
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int t = 0; t < MT_MAX; ++t) acc[i][t] = 0.f;
        rowmt<T, R>(wm, dm, r, r1, rows, cols, row_bytes, xs4, S4, n, lane, acc);
#pragma unroll
        for (int i = 0; i < R; ++i) {
            if (r + i >= r1) break;
#pragma unroll
            for (int t = 0; t < MT_MAX; ++t) {
                if (t >= n) break;
                const float v = warp_sum(acc[i][t]);
                if (lane == 0) y[(size_t) items[t] * y_ld + r + i] = v;
            }
        }
    }
}

// the verify batch's routed items by local expert (one block of at least nb * k threads): for each expert picked,
// cnt / off / list as k_moe_lists makes them (items in token order), and the experts in act[0 .. *n_act) in order of
// first pick
__global__ void k_moe_lists_v(const int* lids, int k, const int* nbp, int n_loc, int* cnt, int* off, int* list, int* act, int* n_act) {
    __shared__ int sl[MT_MAX * 32], first[MT_MAX * 32], cg[MT_MAX * 32];
    const int n = *nbp * k, i = threadIdx.x;
    if (i < n) sl[i] = lids[i];
    __syncthreads();
    int s = -1;
    if (i < n) {
        s = sl[i];
        int f = s >= 0, c = 0;
        for (int j = 0; j < n; ++j)
            if (sl[j] == s) { if (j < i) f = 0; ++c; }
        first[i] = f;
        cg[i] = c;
    }
    __syncthreads();
    if (i < n && first[i]) {
        int g = 0, o = 0;
        for (int j = 0; j < i; ++j)
            if (first[j]) { ++g; o += cg[j]; }
        act[g] = s;
        cnt[s] = cg[i];
        off[s] = o;
    }
    if (i == 0) {
        int g = 0;
        for (int j = 0; j < n; ++j) g += first[j];
        *n_act = g;
    }
    __syncthreads();
    if (i < n && s >= 0) {
        int r = 0;
        for (int j = 0; j < i; ++j) r += sl[j] == s;
        list[off[s] + r] = i;
    }
}

// the splits of a split-over-columns GEMM, added in split order
__global__ void gemm_reduce(const float* __restrict__ part, int S, size_t zstride, int rows, const int* nbp, float* __restrict__ y, int y_ld) {
    const int n = *nbp * rows;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int t = i / rows, r = i % rows;
        float s = 0.f;
        for (int z = 0; z < S; ++z) s += part[(size_t) z * zstride + (size_t) t * rows + r];
        y[(size_t) t * y_ld + r] = s;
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


// AE_STAMP (diagnostics): each card's arrival at and exit from every exchange, by epoch, in mapped host memory
// (g_stamp[slot * 8 + card * 2 + 0/1], ns of the GPU's global timer; slot e % 4096 for the batch exchanges, 4096 +
// e % 4096 for the one-token ones); null: off
__device__ unsigned long long* g_stamp = nullptr;
__device__ __forceinline__ void stamp(unsigned e, int card, int which, bool one = false) {
    unsigned long long* p = g_stamp;
    if (!p) return;
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    p[(size_t) ((e & 4095u) + (one ? 4096u : 0u)) * 8 + card * 2 + which] = t;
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
    if (threadIdx.x == 0) { e = *epoch + 1; stamp((unsigned) e, card, 0, true); }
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
    if (threadIdx.x == 0) stamp((unsigned) e, card, 1, true);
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

// The all-reduce of a batch (the prefill: up to a few MB a member): the same scheme with many blocks.  ab_publish
// copies this card's part into its slot; the last block to finish raises the card's flag.  ab_gather waits for the
// other members' flags and sums in member order.  ab_next moves the epoch on.  The slots live after the header, each
// `slot_n` floats: member c, parity p at data + (c * 2 + p) * slot_n.  The CPU is member `cards` (when *extra).
struct ArBig {
    volatile int flag[8];
    int pad[24];
    float data[1];
};
__device__ __forceinline__ float* ab_slot(ArBig* sh, size_t slot_n, int c, unsigned e) {
    return sh->data + ((size_t) c * 2 + (e & 1)) * slot_n;
}

__global__ void ab_publish(const float* __restrict__ src, ArBig* sh, size_t slot_n, int card, int width, const int* nbp, const int* epoch,
                           unsigned* counter) {
    const unsigned e = (unsigned) *epoch + 1u;
    const int n = *nbp * width;
    float* dst = ab_slot(sh, slot_n, card, e);
    if ((width & 3) == 0) {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n / 4; i += gridDim.x * blockDim.x)
            reinterpret_cast<float4*>(dst)[i] = reinterpret_cast<const float4*>(src)[i];
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = src[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(counter, 1u) == gridDim.x - 1) {
        __threadfence_system();
        sh->flag[card] = (int) e;
        *counter = 0;
    }
}

__global__ void ab_gather(const float* __restrict__ own, ArBig* sh, size_t slot_n, int card, int cards, int width, const int* nbp,
                          const int* epoch, float* __restrict__ out, const int* extra) {
    if (extra && *extra) ++cards;
    const unsigned e = (unsigned) *epoch + 1u;
    if (threadIdx.x < cards && threadIdx.x != card) while (sh->flag[threadIdx.x] < (int) e) { }
    __syncthreads();
    __threadfence_system();
    const int n = *nbp * width;
    if ((width & 3) == 0) {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n / 4; i += gridDim.x * blockDim.x) {
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int c = 0; c < cards; ++c) {
                const float4 v = c == card ? reinterpret_cast<const float4*>(own)[i] : __ldcv(reinterpret_cast<const float4*>(ab_slot(sh, slot_n, c, e)) + i);
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
            reinterpret_cast<float4*>(out)[i] = acc;
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
            float acc = 0.f;
            for (int c = 0; c < cards; ++c) acc += c == card ? own[i] : __ldcv(ab_slot(sh, slot_n, c, e) + i);
            out[i] = acc;
        }
    }
}

__global__ void ab_next(int* epoch) { *epoch = *epoch + 1; }

// The verify step's all-reduce (a few rows): publish, flag, wait and sum in one kernel of gridDim.x blocks (all resident:
// a few), as ar_fused but over the batch exchange.  The last block to publish raises the card's flag and moves the epoch
// on (every block has read it by then).  Sums in member order, this card's own rows read locally: ab_gather's bits.
__global__ void abv_fused(const float* __restrict__ own, ArBig* sh, size_t slot_n, int card, int cards, int width, const int* nbp, int* epoch,
                          float* __restrict__ out, const int* extra, unsigned* counter) {
    __shared__ unsigned e;
    __shared__ bool last;
    if (extra && *extra) ++cards;
    if (threadIdx.x == 0) { e = (unsigned) *epoch + 1u; if (blockIdx.x == 0) stamp(e, card, 0); }
    __syncthreads();
    const int n4 = *nbp * width / 4;
    float* dst = ab_slot(sh, slot_n, card, e);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x)
        reinterpret_cast<float4*>(dst)[i] = reinterpret_cast<const float4*>(own)[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(counter, 1u) == gridDim.x - 1;
    __syncthreads();
    if (last && threadIdx.x == 0) {
        __threadfence_system();
        sh->flag[card] = (int) e;
        *epoch = (int) e;
        *counter = 0;
    }
    if (threadIdx.x < cards && threadIdx.x != card) while (sh->flag[threadIdx.x] < (int) e) { }
    __syncthreads();
    if (threadIdx.x == 0 && blockIdx.x == 0) stamp(e, card, 1);
    __threadfence_system();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int c = 0; c < cards; ++c) {
            const float4 v = c == card ? reinterpret_cast<const float4*>(own)[i] : __ldcv(reinterpret_cast<const float4*>(ab_slot(sh, slot_n, c, e)) + i);
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
        reinterpret_cast<float4*>(out)[i] = acc;
    }
}

// ---- all-gather of a batch's rows: each card computed some ranges of every token's row (its segments) -----------
// A card publishes only its segments, packed (w[card] floats a token), and copies in the others' segments.  Offsets
// and lengths are multiples of 4, as is the row's ld.
constexpr int AG_MAXSEG = 24;
struct AgSegs {
    int n[4], w[4];
    int off[4][AG_MAXSEG], len[4][AG_MAXSEG], coff[4][AG_MAXSEG];
};

__global__ void ag_publish(const float* __restrict__ src, int ld, ArBig* sh, size_t slot_n, int card, AgSegs sg, const int* nbp, const int* epoch,
                           unsigned* counter) {
    const unsigned e = (unsigned) *epoch + 1u;
    const int nb = *nbp, w = sg.w[card];
    float* dst = ab_slot(sh, slot_n, card, e);
    for (int s = 0; s < sg.n[card]; ++s) {
        const int l4 = sg.len[card][s] / 4, off = sg.off[card][s], co = sg.coff[card][s];
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nb * l4; i += gridDim.x * blockDim.x) {
            const int t = i / l4, j = (i % l4) * 4;
            *reinterpret_cast<float4*>(dst + (size_t) t * w + co + j) = *reinterpret_cast<const float4*>(src + (size_t) t * ld + off + j);
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(counter, 1u) == gridDim.x - 1) {
        __threadfence_system();
        sh->flag[card] = (int) e;
        *counter = 0;
    }
}

__global__ void ag_gather(float* __restrict__ out, int ld, ArBig* sh, size_t slot_n, int card, int cards, AgSegs sg, const int* nbp, const int* epoch) {
    const unsigned e = (unsigned) *epoch + 1u;
    if (threadIdx.x < cards && threadIdx.x != card) while (sh->flag[threadIdx.x] < (int) e) { }
    __syncthreads();
    __threadfence_system();
    const int nb = *nbp;
    for (int c = 0; c < cards; ++c) {
        if (c == card) continue;
        const float* src = ab_slot(sh, slot_n, c, e);
        const int w = sg.w[c];
        for (int s = 0; s < sg.n[c]; ++s) {
            const int l4 = sg.len[c][s] / 4, off = sg.off[c][s], co = sg.coff[c][s];
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nb * l4; i += gridDim.x * blockDim.x) {
                const int t = i / l4, j = (i % l4) * 4;
                *reinterpret_cast<float4*>(out + (size_t) t * ld + off + j) = __ldcv(reinterpret_cast<const float4*>(src + (size_t) t * w + co + j));
            }
        }
    }
}

// the verify step's all-gather in one kernel (as abv_fused: the last block to publish raises the flag)
__global__ void agv_fused(float* __restrict__ buf, int ld, ArBig* sh, size_t slot_n, int card, int cards, AgSegs sg, const int* nbp, int* epoch,
                          unsigned* counter) {
    __shared__ unsigned e;
    __shared__ bool last;
    if (threadIdx.x == 0) { e = (unsigned) *epoch + 1u; if (blockIdx.x == 0) stamp(e, card, 0); }
    __syncthreads();
    const int nb = *nbp;
    {
        const int w = sg.w[card];
        float* dst = ab_slot(sh, slot_n, card, e);
        for (int s = 0; s < sg.n[card]; ++s) {
            const int l4 = sg.len[card][s] / 4, off = sg.off[card][s], co = sg.coff[card][s];
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nb * l4; i += gridDim.x * blockDim.x) {
                const int t = i / l4, j = (i % l4) * 4;
                *reinterpret_cast<float4*>(dst + (size_t) t * w + co + j) = *reinterpret_cast<const float4*>(buf + (size_t) t * ld + off + j);
            }
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(counter, 1u) == gridDim.x - 1;
    __syncthreads();
    if (last && threadIdx.x == 0) {
        __threadfence_system();
        sh->flag[card] = (int) e;
        *epoch = (int) e;
        *counter = 0;
    }
    if (threadIdx.x < cards && threadIdx.x != card) while (sh->flag[threadIdx.x] < (int) e) { }
    __syncthreads();
    if (threadIdx.x == 0 && blockIdx.x == 0) stamp(e, card, 1);
    __threadfence_system();
    for (int c = 0; c < cards; ++c) {
        if (c == card) continue;
        const float* src = ab_slot(sh, slot_n, c, e);
        const int w = sg.w[c];
        for (int s = 0; s < sg.n[c]; ++s) {
            const int l4 = sg.len[c][s] / 4, off = sg.off[c][s], co = sg.coff[c][s];
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nb * l4; i += gridDim.x * blockDim.x) {
                const int t = i / l4, j = (i % l4) * 4;
                *reinterpret_cast<float4*>(buf + (size_t) t * ld + off + j) = __ldcv(reinterpret_cast<const float4*>(src + (size_t) t * w + co + j));
            }
        }
    }
}

// ---- attention split over the cards by position -----------------------------------------------------------------
// Each card holds a third of every attention layer's positions.  It reduces its chunks to one unnormalised partial per
// query head (max, sum, acc[HD]), the cards swap those through the mapped host memory, and each card combines them.
__global__ void attn_reduce_partial(const float* part, int chunks, int n_q, float* out, size_t ld_part = 0, size_t ld_out = 0,
                                    const int* nbp = nullptr) {
    const int h = blockIdx.x, t = blockIdx.y;
    if (nbp && t >= *nbp) return;
    part += t * ld_part;
    out += t * ld_out;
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
__global__ void attn_gather_combine(ArShared* sh, int cards, int n_q, const int* epoch, float* out, int h_off = 0) {
    const int e = *epoch, h = blockIdx.x + h_off;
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
        out[(size_t) blockIdx.x * ATT_HD + i] = s / L;
    }
}

// the same for a batch (grid: this card's heads x tokens), the partials published with ab_publish; the card's own
// partial (own) read locally; out holds the card's heads, gridDim.x per token
__global__ void ab_attn_combine(ArBig* sh, size_t slot_n, int cards, int card, int n_q, int h_off, const float* __restrict__ own, const int* nbp,
                                const int* epoch, float* out) {
    const int h = blockIdx.x + h_off, t = blockIdx.y;
    if (t >= *nbp) return;
    const unsigned e = (unsigned) *epoch + 1u;
    __shared__ float buf[4][ATT_HD + 2];
    if (threadIdx.x < cards && threadIdx.x != card) while (sh->flag[threadIdx.x] < (int) e) { }
    __syncthreads();
    __threadfence_system();
    const size_t base = ((size_t) t * n_q + h) * (ATT_HD + 2);
    for (int idx = threadIdx.x; idx < cards * (ATT_HD + 2); idx += blockDim.x) {
        const int c = idx / (ATT_HD + 2), i = idx % (ATT_HD + 2);
        buf[c][i] = c == card ? own[base + i] : __ldcv(ab_slot(sh, slot_n, c, e) + base + i);
    }
    __syncthreads();
    float M = -1e30f;
    for (int c = 0; c < cards; ++c) M = fmaxf(M, buf[c][0]);
    float L = 0.f;
    for (int c = 0; c < cards; ++c) L += buf[c][1] * __expf(buf[c][0] - M);
    for (int i = threadIdx.x; i < ATT_HD; i += blockDim.x) {
        float s = 0.f;
        for (int c = 0; c < cards; ++c) s += buf[c][2 + i] * __expf(buf[c][0] - M);
        out[((size_t) t * gridDim.x + blockIdx.x) * ATT_HD + i] = s / L;
    }
}

// the verify step's attention exchange in one kernel: every card's partials (nb x n_q heads) published, then this card's
// heads h_off .. h_off + hn of every token combined as ab_attn_combine does (block j takes pairs j, j + gridDim.x, ..)
__global__ void abv_attn(ArBig* sh, size_t slot_n, int cards, int card, int n_q, int h_off, int hn, const float* __restrict__ own, const int* nbp,
                         int* epoch, float* out, unsigned* counter) {
    __shared__ unsigned e;
    __shared__ bool last;
    __shared__ float buf[4][ATT_HD + 2];
    if (threadIdx.x == 0) { e = (unsigned) *epoch + 1u; if (blockIdx.x == 0) stamp(e, card, 0); }
    __syncthreads();
    const int nb = *nbp, n = nb * n_q * (ATT_HD + 2);
    float* dst = ab_slot(sh, slot_n, card, e);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = own[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(counter, 1u) == gridDim.x - 1;
    __syncthreads();
    if (last && threadIdx.x == 0) {
        __threadfence_system();
        sh->flag[card] = (int) e;
        *epoch = (int) e;
        *counter = 0;
    }
    if (threadIdx.x < cards && threadIdx.x != card) while (sh->flag[threadIdx.x] < (int) e) { }
    __syncthreads();
    if (threadIdx.x == 0 && blockIdx.x == 0) stamp(e, card, 1);
    __threadfence_system();
    for (int pr = blockIdx.x; pr < nb * hn; pr += gridDim.x) {
        const int t = pr / hn, hh = pr - t * hn, h = h_off + hh;
        const size_t base = ((size_t) t * n_q + h) * (ATT_HD + 2);
        for (int idx = threadIdx.x; idx < cards * (ATT_HD + 2); idx += blockDim.x) {
            const int c = idx / (ATT_HD + 2), i = idx % (ATT_HD + 2);
            buf[c][i] = c == card ? own[base + i] : __ldcv(ab_slot(sh, slot_n, c, e) + base + i);
        }
        __syncthreads();
        float M = -1e30f;
        for (int c = 0; c < cards; ++c) M = fmaxf(M, buf[c][0]);
        float L = 0.f;
        for (int c = 0; c < cards; ++c) L += buf[c][1] * __expf(buf[c][0] - M);
        for (int i = threadIdx.x; i < ATT_HD; i += blockDim.x) {
            float s = 0.f;
            for (int c = 0; c < cards; ++c) s += buf[c][2 + i] * __expf(buf[c][0] - M);
            out[((size_t) t * hn + hh) * ATT_HD + i] = s / L;
        }
        __syncthreads();
    }
}

}  // namespace ae
