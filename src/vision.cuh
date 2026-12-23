// autumn-engine: the picture reader of the Qwen3.5 / 3.6 / 4 models (an mmproj GGUF, projector qwen3vl_merger).
//
// A ViT of 27 blocks (width 1152, 16 heads of 72, FFN 4304 with GELU) over the picture's 16x16 patches, a learned
// position embedding (a 48x48 grid resized to the patch grid) and 2-D rope, then a merger that makes each 2x2 block of
// patches one token of the language model's width (2048). One card does all of it:
//   - the picture is resized on the card (bicubic in Pillow's fixed-point form, as llama.cpp's mtmd does), normalized
//     and cut into patches in the merger's order (the 4 patches of a 2x2 block next to each other)
//   - every matrix product on the tensor cores (fp16 inputs, float sums), the attention flash-style in one kernel
//     (the scores and the softmax in float), the rope inside the QKV product (its pairs made neighbours by permuting
//     the rows of q and k once at load, so the rotation runs on the float sums before they are rounded)
//   - the blocks' weights (824 MB as fp16) wait in pinned RAM and are streamed to the card one block ahead
#pragma once
#include "gguf.h"
#include "image.cuh"
#include "tc.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace ae {
namespace vis {

using tc::cp16;
using tc::cp_commit;
using tc::cp_wait;
using tc::ldsm4;
using tc::mma;
using tc::sw64;

// ---- the matrix products: C[m][n] = sum_k A[m][k] B[n][k] (+ bias[n]), A the activations (fp16 rows of K), B the
// weights (fp16 rows of K), M rows of patches, N output features; K a multiple of 32 ---------------------------------
constexpr int GBM = 128, GBN = 128, GBK = 32, GST = 3;
enum { EP_F16 = 0, EP_GELU = 1, EP_RES = 2, EP_F32 = 3, EP_QKV = 4 };

__device__ __forceinline__ float gelu_tanh(float x) {   // ggml_gelu
    return 0.5f * x * (1.0f + tanhf(0.79788456080286535587989211986876f * x * (1.0f + 0.044715f * x * x)));
}

struct GemmArgs {
    const __half* A;
    int lda;
    const __half* B;
    int ldb;
    int M, N, K;
    const float* bias;
    void* C;
    int ldc;
    // EP_QKV: the rope of q and k (columns < rope_cols, pairs in neighbouring columns), cos/sin by (position, pair)
    const float2* cs;
    int rope_cols, npx;
};

// the patch at row m of the merger's order: (y, x) on the patch grid of npx columns
__device__ __forceinline__ void patch_yx(int m, int npx, int& y, int& x) {
    const int b = m >> 2, dy = (m >> 1) & 1, dx = m & 1, half = npx >> 1;
    y = 2 * (b / half) + dy;
    x = 2 * (b % half) + dx;
}

// fp16 products summed in fp16 (twice the tensor rate of an fp32 sum on these cards): c = a b + c, or a b when zero
__device__ __forceinline__ void mma_h(unsigned* c, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_h0(unsigned* c, const unsigned* a, unsigned b0, unsigned b1) {
    const unsigned z = 0;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%8};\n"
                 : "=r"(c[0]), "=r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(z));
}
// add an fp16 accumulator (rows g and g + 8, two columns each) into the float one
__device__ __forceinline__ void flush_h(float* c, const unsigned* h) {
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h[0]));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&h[1]));
    c[0] += a.x; c[1] += a.y; c[2] += b.x; c[3] += b.y;
}

// 8 warps: 2 along M (64 rows each) x 4 along N (32 columns each). H16: the products of each k-tile of 32 summed in
// fp16, then added to the fp32 sums
template <int EPI, bool H16>
__global__ void __launch_bounds__(256, 2) k_gemm(GemmArgs a) {
    constexpr int SA = GBM * 64, SB = GBN * 64;
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* sA = smem;
    uint8_t* sB = smem + GST * SA;
    // blocks in groups of 8 rows of tiles, column by column within a group: the blocks on the cards at once share
    // their A and B tiles in L2
    int bm, bn;
    {
        const int nbn = gridDim.x, nbm = gridDim.y, bid = blockIdx.y * nbn + blockIdx.x, GM = 8;
        const int first = bid / (GM * nbn) * GM, gs = min(nbm - first, GM), r = bid % (GM * nbn);
        bm = first + r % gs;
        bn = r / gs;
    }
    const int m0 = bm * GBM, n0 = bn * GBN;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp >> 2, wn = warp & 3, g = lane >> 2, t = lane & 3;
    const int nk = a.K / GBK;

    const __half* ap[2];
    const __half* bp[2];
    bool av[2], bv[2];
    int ad[2];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int id = tid + q * 256, row = id >> 2, c = id & 3;
        const int am = m0 + row, bn = n0 + row;
        av[q] = am < a.M;
        bv[q] = bn < a.N;
        ap[q] = a.A + (size_t) (av[q] ? am : 0) * a.lda + c * 8;
        bp[q] = a.B + (size_t) (bv[q] ? bn : 0) * a.ldb + c * 8;
        ad[q] = sw64(row, c);
    }
    auto load = [&](int slot, int kb) {
        const int k0 = kb * GBK;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            cp16(sA + slot * SA + ad[q], ap[q] + k0, av[q]);
            cp16(sB + slot * SB + ad[q], bp[q] + k0, bv[q]);
        }
    };

    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

#pragma unroll
    for (int s = 0; s < GST - 1; ++s) { if (s < nk) load(s, s); cp_commit(); }
    for (int kb = 0; kb < nk; ++kb) {
        cp_wait<GST - 2>();
        __syncthreads();
        { const int nx = kb + GST - 1; if (nx < nk) load(nx % GST, nx); cp_commit(); }
        const uint8_t* As = sA + (kb % GST) * SA;
        const uint8_t* Bs = sB + (kb % GST) * SB;
        unsigned hacc[4][4][2];
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            unsigned bf[4][2];
#pragma unroll
            for (int jp = 0; jp < 2; ++jp) {
                unsigned r[4];
                ldsm4(r, Bs + sw64(wn * 32 + jp * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1)));
                bf[2 * jp][0] = r[0]; bf[2 * jp][1] = r[1]; bf[2 * jp + 1][0] = r[2]; bf[2 * jp + 1][1] = r[3];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                unsigned af[4];
                ldsm4(af, As + sw64(wm * 64 + i * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if constexpr (H16) {
                        if (kk == 0) mma_h0(hacc[i][j], af, bf[j][0], bf[j][1]);
                        else mma_h(hacc[i][j], af, bf[j][0], bf[j][1]);
                    } else mma(acc[i][j], af, bf[j][0], bf[j][1]);
                }
            }
        }
        if constexpr (H16) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) flush_h(acc[i][j], hacc[i][j]);
        }
    }
    cp_wait<0>();

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int n = n0 + wn * 32 + j * 8 + 2 * t;
        if (n >= a.N) continue;
        const float b0 = a.bias ? a.bias[n] : 0.f, b1 = a.bias ? a.bias[n + 1] : 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int m = m0 + wm * 64 + i * 16 + g + hh * 8;
                if (m >= a.M) continue;
                float v0 = acc[i][j][2 * hh] + b0, v1 = acc[i][j][2 * hh + 1] + b1;
                if constexpr (EPI == EP_GELU) { v0 = gelu_tanh(v0); v1 = gelu_tanh(v1); }
                if constexpr (EPI == EP_QKV) {
                    if (n < a.rope_cols) {   // pair i of the head (columns 2i, 2i+1 = dims i, i+36): y for i < 18, x after
                        const int i = (n % 72) >> 1;
                        int y, x;
                        patch_yx(m, a.npx, y, x);
                        const float2 cs = a.cs[(i < 18 ? y : x) * 18 + (i < 18 ? i : i - 18)];
                        const float r0 = v0 * cs.x - v1 * cs.y, r1 = v0 * cs.y + v1 * cs.x;
                        v0 = r0;
                        v1 = r1;
                    }
                }
                if constexpr (EPI == EP_RES) {
                    float2* c = reinterpret_cast<float2*>((float*) a.C + (size_t) m * a.ldc + n);
                    float2 o = *c;
                    o.x += v0;
                    o.y += v1;
                    *c = o;
                } else if constexpr (EPI == EP_F32) {
                    *reinterpret_cast<float2*>((float*) a.C + (size_t) m * a.ldc + n) = make_float2(v0, v1);
                } else {
                    *reinterpret_cast<__half2*>((__half*) a.C + (size_t) m * a.ldc + n) = __floats2half2_rn(v0, v1);
                }
            }
    }
}

// ---- attention: every patch attends to every patch, per head (72 dims); flash-style, 64 queries a block (16 a warp),
// keys in tiles of 64 through shared memory (double-buffered); scores, softmax and sums in float ------------------
constexpr int AD = 72, AT = 64;

__device__ __forceinline__ void ldsm2(unsigned* r, const void* p) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(s));
}
__device__ __forceinline__ void ldsm4t(unsigned* r, const void* p) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void ldsm2t(unsigned* r, const void* p) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(s));
}
__device__ __forceinline__ void mma8(float* c, const unsigned* a, unsigned b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b));
}
__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}

// grid (ceil(n / 64), heads), 128 threads. q, k, v: rows of `ld` halves, head h at h*72, k after E, v after 2E.
// sl2 = log2(e) / sqrt(72). out: rows of ldo halves, head h at h*72. PV16: each key tile's P V summed in fp16, then
// added to the fp32 sums (the scores stay fp32)
__device__ __forceinline__ void mma8_h0(unsigned* c, const unsigned* a, unsigned b) {
    const unsigned z = 0;
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%5};\n"
                 : "=r"(c[0]), "=r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(b), "r"(z));
}
template <bool PV16, bool QK16>
__global__ void __launch_bounds__(128) k_attn(const __half* __restrict__ qkv, int ld, int E, int n, float sl2, __half* __restrict__ out, int ldo) {
    __shared__ __align__(16) __half sQ[AT][AD];
    __shared__ __align__(16) __half sK[2][AT][AD];
    __shared__ __align__(16) __half sV[2][AT][AD];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int q0 = blockIdx.x * AT, h = blockIdx.y;
    const __half* Q = qkv + h * AD;
    const __half* K = qkv + E + h * AD;
    const __half* V = qkv + 2 * E + h * AD;

    for (int id = tid; id < AT * 9; id += 128) {
        const int r = id / 9, c = id % 9, q = q0 + r;
        cp16(&sQ[r][c * 8], Q + (size_t) (q < n ? q : 0) * ld + c * 8, q < n);
    }
    auto load_kv = [&](int buf, int k0) {
        for (int id = tid; id < AT * 9; id += 128) {
            const int r = id / 9, c = id % 9, k = k0 + r;
            const size_t off = (size_t) (k < n ? k : 0) * ld + c * 8;
            cp16(&sK[buf][r][c * 8], K + off, k < n);
            cp16(&sV[buf][r][c * 8], V + off, k < n);
        }
    };
    load_kv(0, 0);
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    unsigned qa[4][4], qa8[2];
#pragma unroll
    for (int s = 0; s < 4; ++s) ldsm4(qa[s], &sQ[warp * 16 + (lane & 15)][(s * 2 + (lane >> 4)) * 8]);
    ldsm2(qa8, &sQ[warp * 16 + (lane & 15)][64]);

    float o[9][4];
#pragma unroll
    for (int d = 0; d < 9; ++d)
#pragma unroll
        for (int e = 0; e < 4; ++e) o[d][e] = 0.f;
    float mx[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};

    const int nt = (n + AT - 1) / AT;
    for (int kt = 0; kt < nt; ++kt) {
        const int buf = kt & 1;
        if (kt + 1 < nt) { load_kv(buf ^ 1, (kt + 1) * AT); cp_commit(); }
        // S = Q K^T for 64 keys: 8 tiles of 8 keys
        float sc[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) sc[j][e] = 0.f;
#pragma unroll
        for (int jp = 0; jp < 4; ++jp) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                unsigned r[4];
                ldsm4(r, &sK[buf][jp * 16 + (lane & 7) + ((lane >> 4) << 3)][(s * 2 + ((lane >> 3) & 1)) * 8]);
                if constexpr (QK16) {   // each 16 dims' sum in fp16, added to the fp32 score
                    unsigned h0[2], h1[2];
                    mma_h0(h0, qa[s], r[0], r[1]);
                    mma_h0(h1, qa[s], r[2], r[3]);
                    flush_h(sc[2 * jp], h0);
                    flush_h(sc[2 * jp + 1], h1);
                } else {
                    mma(sc[2 * jp], qa[s], r[0], r[1]);
                    mma(sc[2 * jp + 1], qa[s], r[2], r[3]);
                }
            }
        }
#pragma unroll
        for (int jq = 0; jq < 2; ++jq) {   // dims 64-71: four tiles of keys a load
            unsigned r[4];
            ldsm4(r, &sK[buf][jq * 32 + lane][64]);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                if constexpr (QK16) {
                    unsigned hq[2];
                    mma8_h0(hq, qa8, r[u]);
                    flush_h(sc[jq * 4 + u], hq);
                } else mma8(sc[jq * 4 + u], qa8, r[u]);
            }
        }
        if ((kt + 1) * AT > n) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    if (kt * AT + j * 8 + 2 * t + (e & 1) >= n) sc[j][e] = -INFINITY;
        }
        // online softmax, rows g (hh 0) and g + 8 (hh 1)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            float tm = -INFINITY;
#pragma unroll
            for (int j = 0; j < 8; ++j) tm = fmaxf(tm, fmaxf(sc[j][2 * hh], sc[j][2 * hh + 1]));
            tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 1));
            tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 2));
            const float mn = fmaxf(mx[hh], tm * sl2);
            const float al = exp2f(mx[hh] - mn);
            mx[hh] = mn;
            float rs = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float p0 = exp2f(fmaf(sc[j][2 * hh], sl2, -mn)), p1 = exp2f(fmaf(sc[j][2 * hh + 1], sl2, -mn));
                sc[j][2 * hh] = p0;
                sc[j][2 * hh + 1] = p1;
                rs += p0 + p1;
            }
            l[hh] = l[hh] * al + rs;
#pragma unroll
            for (int d = 0; d < 9; ++d) { o[d][2 * hh] *= al; o[d][2 * hh + 1] *= al; }
        }
        // O += P V
        unsigned oh[9][2];
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            unsigned pa[4];
            pa[0] = pack_h2(sc[2 * kk][0], sc[2 * kk][1]);
            pa[1] = pack_h2(sc[2 * kk][2], sc[2 * kk][3]);
            pa[2] = pack_h2(sc[2 * kk + 1][0], sc[2 * kk + 1][1]);
            pa[3] = pack_h2(sc[2 * kk + 1][2], sc[2 * kk + 1][3]);
            const int key = kk * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
#pragma unroll
            for (int dp = 0; dp < 4; ++dp) {
                unsigned r[4];
                ldsm4t(r, &sV[buf][key][(dp * 2 + (lane >> 4)) * 8]);
                if constexpr (PV16) {
                    if (kk == 0) { mma_h0(oh[2 * dp], pa, r[0], r[1]); mma_h0(oh[2 * dp + 1], pa, r[2], r[3]); }
                    else { mma_h(oh[2 * dp], pa, r[0], r[1]); mma_h(oh[2 * dp + 1], pa, r[2], r[3]); }
                } else {
                    mma(o[2 * dp], pa, r[0], r[1]);
                    mma(o[2 * dp + 1], pa, r[2], r[3]);
                }
            }
            unsigned r2[2];
            ldsm2t(r2, &sV[buf][key][64]);
            if constexpr (PV16) {
                if (kk == 0) mma_h0(oh[8], pa, r2[0], r2[1]);
                else mma_h(oh[8], pa, r2[0], r2[1]);
            } else mma(o[8], pa, r2[0], r2[1]);
        }
        if constexpr (PV16) {
#pragma unroll
            for (int d = 0; d < 9; ++d) flush_h(o[d], oh[d]);
        }
        if (kt + 1 < nt) cp_wait<0>();
        __syncthreads();
    }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        float s = l[hh];
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        const float inv = 1.f / s;
        const int q = q0 + warp * 16 + g + hh * 8;
        if (q >= n) continue;
        __half* orow = out + (size_t) q * ldo + h * AD;
#pragma unroll
        for (int d = 0; d < 9; ++d)
            *reinterpret_cast<__half2*>(orow + d * 8 + 2 * t) = __floats2half2_rn(o[d][2 * hh] * inv, o[d][2 * hh + 1] * inv);
    }
}

// ---- small kernels ---------------------------------------------------------------------------------------------
// LayerNorm of fp32 rows of 1152 (one warp a row) to fp16: (x - mean) / sqrt(var + eps) * w + b, as ggml_norm
__global__ void k_ln(const float* __restrict__ x, int ldx, const float* __restrict__ w, const float* __restrict__ b, __half* __restrict__ y, int ldy,
                     int rows, float eps) {
    constexpr int E = 1152, PER = E / 32;
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    const float* xr = x + (size_t) row * ldx;
    float v[PER];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < PER / 4; ++i) {
        const float4 q = *reinterpret_cast<const float4*>(xr + (i * 32 + lane) * 4);
        v[4 * i] = q.x; v[4 * i + 1] = q.y; v[4 * i + 2] = q.z; v[4 * i + 3] = q.w;
        s += q.x + q.y + q.z + q.w;
    }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mean = s / E;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < PER; ++i) { v[i] -= mean; ss += v[i] * v[i]; }
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float r = 1.f / sqrtf(ss / E + eps);
    __half* yr = y + (size_t) row * ldy;
#pragma unroll
    for (int i = 0; i < PER / 4; ++i) {
        const int c = (i * 32 + lane) * 4;
        const float4 wq = *reinterpret_cast<const float4*>(w + c), bq = *reinterpret_cast<const float4*>(b + c);
        __half2 h0 = __floats2half2_rn(v[4 * i] * r * wq.x + bq.x, v[4 * i + 1] * r * wq.y + bq.y);
        __half2 h1 = __floats2half2_rn(v[4 * i + 2] * r * wq.z + bq.z, v[4 * i + 3] * r * wq.w + bq.w);
        *reinterpret_cast<__half2*>(yr + c) = h0;
        *reinterpret_cast<__half2*>(yr + c + 2) = h1;
    }
}

// the picture's resize, one pass (Pillow's fixed point, 22 fraction bits): along x (horizontal) or y, uint8 RGB in and
// out; bounds[2*o] = first input, bounds[2*o+1] = count; weights ksize a output pixel
__global__ void k_resample(const uint8_t* __restrict__ src, int src_pitch, uint8_t* __restrict__ dst, int dst_pitch, int out_w, int out_h,
                           const int* __restrict__ bounds, const int* __restrict__ wts, int ksize, int horizontal) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (x >= out_w * 3) return;
    const int px = x / 3, c = x % 3;
    const int o = horizontal ? px : y;
    const int lo = bounds[2 * o], cnt = bounds[2 * o + 1];
    const int* k = wts + (size_t) o * ksize;
    int acc = 1 << 21;
    if (horizontal) {
        const uint8_t* p = src + (size_t) y * src_pitch + (size_t) lo * 3 + c;
        for (int i = 0; i < cnt; ++i) acc += (int) p[i * 3] * k[i];
    } else {
        const uint8_t* p = src + (size_t) lo * src_pitch + x;
        for (int i = 0; i < cnt; ++i) acc += (int) p[(size_t) i * src_pitch] * k[i];
    }
    acc >>= 22;
    dst[(size_t) y * dst_pitch + x] = (uint8_t) (acc < 0 ? 0 : acc > 255 ? 255 : acc);
}

// the resized picture (uint8 RGB, w x h) to patches in the merger's order: row m = patch (y, x), its 768 values in the
// patch weight's order (channel, row, column), each (v / 255 - mean) / std
__global__ void k_patchify(const uint8_t* __restrict__ img, int pitch, int npx, float* __restrict__ out, float m0, float m1, float m2, float s0,
                           float s1, float s2) {
    const int m = blockIdx.x;
    int py, px;
    patch_yx(m, npx, py, px);
    for (int i = threadIdx.x; i < 768; i += blockDim.x) {
        const int c = i >> 8, ky = (i >> 4) & 15, kx = i & 15;
        const float v = img[(size_t) (py * 16 + ky) * pitch + (size_t) (px * 16 + kx) * 3 + c] / 255.0f;
        const float mean = c == 0 ? m0 : c == 1 ? m1 : m2, sd = c == 0 ? s0 : c == 1 ? s1 : s2;
        out[(size_t) m * 768 + i] = (v - mean) / sd;
    }
}

// the 48x48 position embedding resized to the patch grid (bilinear, corners aligned: ggml_interpolate), in the merger's
// order: pos[m][e]
__global__ void k_pos_resize(const float* __restrict__ pe, int side, int E, int npx, int npy, float* __restrict__ pos) {
    const int m = blockIdx.x;
    int py, px;
    patch_yx(m, npx, py, px);
    const float sf0 = npx > 1 && side > 1 ? (float) (npx - 1) / (side - 1) : (float) npx / side;
    const float sf1 = npy > 1 && side > 1 ? (float) (npy - 1) / (side - 1) : (float) npy / side;
    const float fy = (float) py / sf1, fx = (float) px / sf0;
    int y0 = (int) floorf(fy), x0 = (int) floorf(fx);
    int y1 = y0 + 1, x1 = x0 + 1;
    y0 = max(0, min(y0, side - 1)); y1 = max(0, min(y1, side - 1));
    x0 = max(0, min(x0, side - 1)); x1 = max(0, min(x1, side - 1));
    const float dy = fmaxf(0.f, fminf(fy - (float) y0, 1.f)), dx = fmaxf(0.f, fminf(fx - (float) x0, 1.f));
    const float* a = pe + (size_t) (y0 * side + x0) * E;
    const float* b = pe + (size_t) (y0 * side + x1) * E;
    const float* c = pe + (size_t) (y1 * side + x0) * E;
    const float* d = pe + (size_t) (y1 * side + x1) * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x)
        pos[(size_t) m * E + e] = a[e] * (1 - dx) * (1 - dy) + b[e] * dx * (1 - dy) + c[e] * (1 - dx) * dy + d[e] * dx * dy;
}

// the patch embedding in float: x[m][o] = sum_k p[m][k] W[o][k] + bias[o] + pos[m][o] (K = 768); 64 x 64 tiles
__global__ void __launch_bounds__(256) k_patch_embed(const float* __restrict__ p, const float* __restrict__ W, const float* __restrict__ bias,
                                                     const float* __restrict__ pos, float* __restrict__ x, int M, int N) {
    constexpr int T = 64, BK = 16, K = 768;
    __shared__ float sP[BK][T + 4], sW[BK][T + 4];
    const int m0 = blockIdx.y * T, n0 = blockIdx.x * T, tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int id = threadIdx.x; id < T * BK; id += 256) {
            const int r = id / BK, c = id % BK;
            sP[c][r] = m0 + r < M ? p[(size_t) (m0 + r) * K + k0 + c] : 0.f;
            sW[c][r] = n0 + r < N ? W[(size_t) (n0 + r) * K + k0 + c] : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a4[4], b4[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { a4[i] = sP[k][ty * 4 + i]; b4[i] = sW[k][tx * 4 + i]; }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a4[i], b4[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + ty * 4 + i;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int o = n0 + tx * 4 + j;
            if (o < N) x[(size_t) m * N + o] = (acc[i][j] + bias[o]) + pos[(size_t) m * N + o];
        }
    }
}

// cos and sin of the vision rope: cs[p * 18 + i] for position p and pair i of a section (theta = p * base^(-2i/36),
// multiplied up in float as ggml does)
__global__ void k_rope_table(float2* cs, int n_pos, float theta_scale) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n_pos * 18) return;
    const int p = id / 18, i = id % 18;
    float theta = (float) p;
    for (int k = 0; k < i; ++k) theta *= theta_scale;
    cs[id] = make_float2(cosf(theta), sinf(theta));
}

// ---- the tower ---------------------------------------------------------------------------------------------------
struct Tower {
    // shape (from the mmproj)
    int L = 0, E = 0, H = 0, F = 0, FP = 0, PS = 16, P = 2048, side = 48;
    float eps = 1e-6f, mean[3] = {0.5f, 0.5f, 0.5f}, sd[3] = {0.5f, 0.5f, 0.5f};
    int min_tokens = 1024, max_tokens = 4096;
    // the products' sums: fp16 within each k-tile of the matrix products (h16), each key tile of the attention's P V
    // (pv16) and each 16 dims of its scores (qk16), added to fp32 sums: twice the tensor rate (these cards then run at
    // their power limit, so the tower gains about a fifth); against a float32 reference the tokens' relative error
    // goes from 1.3e-3 to 1.9e-3 (AE_VIS_ACC=32: fp32 throughout; 16: all three; gemm, pv: one of them)
    bool h16 = true, pv16 = true, qk16 = true;
    int card = 0;
    bool loaded = false;

    // one block's weights, the same layout in pinned RAM and in a card slot
    size_t o_qkv = 0, o_out = 0, o_up = 0, o_down = 0, o_vec = 0, rec = 0;
    size_t v_qkv_b = 0, v_out_b = 0, v_up_b = 0, v_down_b = 0, v_ln1_w = 0, v_ln1_b = 0, v_ln2_w = 0, v_ln2_b = 0, n_vec = 0;
    uint8_t* host = nullptr;   // L records
    uint8_t* slot[2] = {nullptr, nullptr};

    float *patch_w = nullptr, *patch_b = nullptr, *pos48 = nullptr, *post_w = nullptr, *post_b = nullptr, *mm0_b = nullptr, *mm2_b = nullptr;
    __half *mm0_w = nullptr, *mm2_w = nullptr;
    // activations for up to max_tokens * 4 patches
    int max_patches = 0;
    float* x = nullptr;
    __half *hbuf = nullptr, *qkv = nullptr, *mid = nullptr;
    float* emb = nullptr;   // the output: tokens x P floats
    float2* rope_cs = nullptr;
    int rope_n = 0;
    int* rs_tab = nullptr;   // resize bounds and weights
    size_t rs_cap = 0;
    size_t bytes_dev = 0;
    cudaStream_t s = nullptr, sc = nullptr;
    cudaEvent_t ev_in[2], ev_free[2], ev_a, ev_b, ev_c;

    std::vector<uint8_t>* debug_px = nullptr;   // when set: the resized picture is copied here
    // timings of the last picture (ms)
    double t_prep = 0, t_tower = 0;

    void dev_alloc(void** p, size_t bytes) {
        if (cudaMalloc(p, bytes) != cudaSuccess) throw std::runtime_error("picture reader: out of memory on card " + std::to_string(card));
        bytes_dev += bytes;
    }

    // the size a w x h picture is resized to (qwen3vl smart_resize: multiples of 32, at least min_tokens and at most
    // max_tokens merged tokens, in double precision, Python's round)
    void target(int w, int h, int& tw, int& th) const {
        const int f = PS * 2;
        const double mn = (double) min_tokens * f * f, mxp = (double) max_tokens * f * f;
        int h_bar = (int) std::nearbyint((double) h / f) * f, w_bar = (int) std::nearbyint((double) w / f) * f;
        if ((double) h_bar * w_bar > mxp) {
            const double beta = std::sqrt((double) h * w / mxp);
            h_bar = (int) std::floor(h / beta / f) * f;
            w_bar = (int) std::floor(w / beta / f) * f;
        } else if ((double) h_bar * w_bar < mn) {
            const double beta = std::sqrt(mn / ((double) h * w));
            h_bar = (int) std::ceil(h * beta / f) * f;
            w_bar = (int) std::ceil(w * beta / f) * f;
        }
        tw = std::max(f, w_bar);
        th = std::max(f, h_bar);
    }

    // load the mmproj; the card's buffers sized for pictures up to max_tok tokens
    void load(const std::string& path, int card_, int min_tok, int max_tok) {
        card = card_;
        min_tokens = min_tok;
        max_tokens = max_tok;
        if (const char* v = std::getenv("AE_VIS_ACC")) {
            const std::string a = v;
            h16 = a == "16" || a == "gemm";
            pv16 = a == "16" || a == "pv";
            qk16 = a == "16";
        }
        const auto t0 = std::chrono::steady_clock::now();
        Model m(path);
        if (m.s("clip.projector_type") != "qwen3vl_merger") throw std::runtime_error("picture reader: projector " + m.s("clip.projector_type") + " is not qwen3vl_merger");
        L = (int) m.i("clip.vision.block_count");
        E = (int) m.i("clip.vision.embedding_length");
        H = (int) m.i("clip.vision.attention.head_count");
        F = (int) m.i("clip.vision.feed_forward_length");
        PS = (int) m.i("clip.vision.patch_size");
        P = (int) m.i("clip.vision.projection_dim");
        eps = (float) m.f("clip.vision.attention.layer_norm_epsilon", 1e-6);
        if (m.has("clip.vision.image_mean")) for (int c = 0; c < 3; ++c) mean[c] = (float) m.kv.at("clip.vision.image_mean").arr[c].f;
        if (m.has("clip.vision.image_std")) for (int c = 0; c < 3; ++c) sd[c] = (float) m.kv.at("clip.vision.image_std").arr[c].f;
        if (E != 1152 || E / H != AD || PS != 16 || m.i("clip.vision.spatial_merge_size", 2) != 2)
            throw std::runtime_error("picture reader: only the 1152-wide tower with heads of 72 and 16x16 patches is built in");
        if (m.has("clip.vision.is_deepstack_layers"))
            for (const auto& v : m.kv.at("clip.vision.is_deepstack_layers").arr)
                if (v.i) throw std::runtime_error("picture reader: deepstack layers are not supported");
        FP = (F + 31) / 32 * 32;
        const Tensor& pe = m.get("v.position_embd.weight");
        side = (int) std::lround(std::sqrt((double) pe.ne[1]));

        // a block's record: fp16 matrices (q and k rows permuted so each rope pair is two neighbouring outputs), then
        // its float vectors
        o_qkv = 0;
        o_out = o_qkv + (size_t) 3 * E * E * 2;
        o_up = o_out + (size_t) E * E * 2;
        o_down = o_up + (size_t) F * E * 2;
        o_vec = o_down + (size_t) E * FP * 2;
        v_qkv_b = 0; v_out_b = v_qkv_b + 3 * E; v_up_b = v_out_b + E; v_down_b = v_up_b + F;
        v_ln1_w = v_down_b + E; v_ln1_b = v_ln1_w + E; v_ln2_w = v_ln1_b + E; v_ln2_b = v_ln2_w + E; n_vec = v_ln2_b + E;
        rec = (o_vec + n_vec * 4 + 255) / 256 * 256;
        int dev0 = 0;
        cudaGetDevice(&dev0);
        cudaSetDevice(card);
        if (cudaHostAlloc((void**) &host, rec * L, cudaHostAllocPortable) != cudaSuccess) throw std::runtime_error("picture reader: no pinned RAM for the weights");

        auto to_f32 = [&](const Tensor& tt, size_t i) -> float {
            if (tt.type == T_F32) return reinterpret_cast<const float*>(tt.data)[i];
            if (tt.type == T_F16) return __half2float(reinterpret_cast<const __half*>(tt.data)[i]);
            if (tt.type == T_BF16) { uint32_t u = (uint32_t) reinterpret_cast<const uint16_t*>(tt.data)[i] << 16; float f; std::memcpy(&f, &u, 4); return f; }
            throw std::runtime_error("picture reader: tensor " + tt.name + " has an unsupported type");
        };
        std::atomic<long> out_of_range{0};
        // a [rows][cols] matrix to fp16 rows of ld (zero beyond cols), row r of the source at row perm(r)
        auto put_mat = [&](const Tensor& tt, __half* dst, int rows, int cols, int ld, const std::function<int(int)>& perm) {
            if (tt.ne[0] != cols || tt.rows() != rows) throw std::runtime_error("picture reader: " + tt.name + " has an unexpected shape");
            long bad = 0;
            for (int r = 0; r < rows; ++r) {
                __half* d = dst + (size_t) perm(r) * ld;
                for (int c = 0; c < cols; ++c) {
                    const float v = to_f32(tt, (size_t) r * cols + c);
                    if (std::fabs(v) > 65504.f) ++bad;
                    d[c] = __float2half_rn(v);
                }
                for (int c = cols; c < ld; ++c) d[c] = __float2half_rn(0.f);
            }
            out_of_range += bad;
        };
        auto put_vec = [&](const Tensor& tt, float* dst, int n, const std::function<int(int)>& perm) {
            if (tt.ne[0] * tt.rows() != n) throw std::runtime_error("picture reader: " + tt.name + " has an unexpected size");
            for (int i = 0; i < n; ++i) dst[perm(i)] = to_f32(tt, i);
        };
        const int Ec = E;
        auto qk_perm = [Ec](int r) {   // q and k rows: within each head, dim d < 36 -> 2d, d >= 36 -> 2(d-36)+1; v unchanged
            if (r >= 2 * Ec) return r;
            const int hd = r % AD, base = r - hd;
            return base + (hd < AD / 2 ? 2 * hd : 2 * (hd - AD / 2) + 1);
        };
        auto same = [](int r) { return r; };
        std::vector<std::thread> th;
        const int NT = 16;
        for (int w = 0; w < NT; ++w)
            th.emplace_back([&, w]() {
                for (int l = w; l < L; l += NT) {
                    uint8_t* R = host + rec * l;
                    const std::string p = "v.blk." + std::to_string(l) + ".";
                    put_mat(m.get(p + "attn_qkv.weight"), (__half*) (R + o_qkv), 3 * E, E, E, qk_perm);
                    put_mat(m.get(p + "attn_out.weight"), (__half*) (R + o_out), E, E, E, same);
                    put_mat(m.get(p + "ffn_up.weight"), (__half*) (R + o_up), F, E, E, same);
                    put_mat(m.get(p + "ffn_down.weight"), (__half*) (R + o_down), E, F, FP, same);
                    float* vec = (float*) (R + o_vec);
                    put_vec(m.get(p + "attn_qkv.bias"), vec + v_qkv_b, 3 * E, qk_perm);
                    put_vec(m.get(p + "attn_out.bias"), vec + v_out_b, E, same);
                    put_vec(m.get(p + "ffn_up.bias"), vec + v_up_b, F, same);
                    put_vec(m.get(p + "ffn_down.bias"), vec + v_down_b, E, same);
                    put_vec(m.get(p + "ln1.weight"), vec + v_ln1_w, E, same);
                    put_vec(m.get(p + "ln1.bias"), vec + v_ln1_b, E, same);
                    put_vec(m.get(p + "ln2.weight"), vec + v_ln2_w, E, same);
                    put_vec(m.get(p + "ln2.bias"), vec + v_ln2_b, E, same);
                }
            });
        for (auto& t : th) t.join();

        // the rest stays on the card
        std::vector<float> f32;
        auto up_f32 = [&](const Tensor& tt, float** dst, size_t n) {
            f32.resize(n);
            for (size_t i = 0; i < n; ++i) f32[i] = to_f32(tt, i);
            dev_alloc((void**) dst, n * 4);
            CK(cudaMemcpy(*dst, f32.data(), n * 4, cudaMemcpyHostToDevice));
        };
        // the still picture's patch weights: the two temporal halves of the 3-D patch kernel added (the same frame twice)
        {
            const Tensor& w0 = m.get("v.patch_embd.weight");
            const Tensor* w1 = m.find("v.patch_embd.weight.1");
            const size_t n = (size_t) E * 3 * PS * PS;
            f32.resize(n);
            for (size_t i = 0; i < n; ++i) f32[i] = to_f32(w0, i) + (w1 ? to_f32(*w1, i) : 0.f);
            dev_alloc((void**) &patch_w, n * 4);
            CK(cudaMemcpy(patch_w, f32.data(), n * 4, cudaMemcpyHostToDevice));
        }
        up_f32(m.get("v.patch_embd.bias"), &patch_b, E);
        up_f32(pe, &pos48, (size_t) E * side * side);
        up_f32(m.get("v.post_ln.weight"), &post_w, E);
        up_f32(m.get("v.post_ln.bias"), &post_b, E);
        up_f32(m.get("mm.0.bias"), &mm0_b, 4 * E);
        up_f32(m.get("mm.2.bias"), &mm2_b, P);
        {
            std::vector<__half> hb((size_t) 4 * E * 4 * E);
            auto up_h = [&](const Tensor& tt, __half** dst, int rows, int cols) {
                hb.resize((size_t) rows * cols);
                put_mat(tt, hb.data(), rows, cols, cols, same);
                dev_alloc((void**) dst, hb.size() * 2);
                CK(cudaMemcpy(*dst, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice));
            };
            up_h(m.get("mm.0.weight"), &mm0_w, 4 * E, 4 * E);
            up_h(m.get("mm.2.weight"), &mm2_w, P, 4 * E);
        }
        if (out_of_range) std::fprintf(stderr, "picture reader: %ld weights are outside fp16's range\n", (long) out_of_range);

        max_patches = max_tokens * 4;
        const size_t MP = (size_t) max_patches + GBM;
        dev_alloc((void**) &slot[0], rec);
        dev_alloc((void**) &slot[1], rec);
        dev_alloc((void**) &x, MP * E * 4);
        dev_alloc((void**) &hbuf, MP * E * 2);
        dev_alloc((void**) &qkv, MP * 3 * E * 2);
        dev_alloc((void**) &mid, MP * FP * 2);
        CK(cudaMemset(mid, 0, MP * FP * 2));
        dev_alloc((void**) &emb, (size_t) max_tokens * P * 4);
        rope_n = 2048;
        dev_alloc((void**) &rope_cs, (size_t) rope_n * 18 * sizeof(float2));
        k_rope_table<<<(rope_n * 18 + 255) / 256, 256>>>(rope_cs, rope_n, powf(10000.f, -2.0f / (AD / 2)));
        CK(cudaGetLastError());
        CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&sc, cudaStreamNonBlocking));
        for (int i = 0; i < 2; ++i) {
            CK(cudaEventCreateWithFlags(&ev_in[i], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&ev_free[i], cudaEventDisableTiming));
        }
        CK(cudaEventCreate(&ev_a));
        CK(cudaEventCreate(&ev_b));
        CK(cudaEventCreate(&ev_c));
        CK(cudaDeviceSynchronize());
        cudaSetDevice(dev0);
        loaded = true;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "picture reader: %d blocks, width %d, card %d: %.0f MiB on the card, %.0f MiB of pinned RAM, %d to %d tokens a picture, loaded in %.1f s\n",
                     L, E, card, bytes_dev / 1048576.0, rec * L / 1048576.0, min_tokens, max_tokens, ms / 1000);
    }

    template <int EPI>
    void gemm(const __half* A, int lda, const __half* B, int ldb, int M, int N, int K, const float* bias, void* C, int ldc, int npx = 0) {
        GemmArgs a{A, lda, B, ldb, M, N, K, bias, C, ldc, rope_cs, 2 * E, npx};
        dim3 grid((N + GBN - 1) / GBN, (M + GBM - 1) / GBM);
        if (h16) k_gemm<EPI, true><<<grid, 256, GST * (GBM + GBN) * 64, s>>>(a);
        else k_gemm<EPI, false><<<grid, 256, GST * (GBM + GBN) * 64, s>>>(a);
    }

    // the resize's weights for one dimension (llama.cpp's precompute_weights: bicubic a = -0.5, 22 fraction bits)
    static int resize_weights(int in, int out, std::vector<int>& bounds, std::vector<int>& w) {
        const double support_f = 2.0;
        double scale = (double) in / out, fs = scale < 1.0 ? 1.0 : scale;
        const double support = support_f * fs;
        const int ksize = (int) std::ceil(support) * 2 + 1;
        std::vector<double> pre((size_t) out * ksize);
        bounds.resize((size_t) out * 2);
        auto filt = [](double x) {
            const double a = -0.5;
            if (x < 0.0) x = -x;
            if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
            if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
            return 0.0;
        };
        for (int xx = 0; xx < out; ++xx) {
            const double center = (xx + 0.5) * scale, ss = 1.0 / fs;
            double ww = 0.0;
            int xmin = (int) (center - support + 0.5);
            if (xmin < 0) xmin = 0;
            int xmax = (int) (center + support + 0.5);
            if (xmax > in) xmax = in;
            xmax -= xmin;
            int x = 0;
            for (; x < xmax; ++x) {
                const double v = filt((x + xmin - center + 0.5) * ss);
                pre[(size_t) xx * ksize + x] = v;
                ww += v;
            }
            for (x = 0; x < xmax; ++x) if (ww != 0.0) pre[(size_t) xx * ksize + x] /= ww;
            for (; x < ksize; ++x) pre[(size_t) xx * ksize + x] = 0;
            bounds[xx * 2] = xmin;
            bounds[xx * 2 + 1] = xmax;
        }
        w.resize(pre.size());
        const double fxp = std::ldexp(1.0, 22);
        for (size_t i = 0; i < pre.size(); ++i) w[i] = (int) (pre[i] * fxp + (pre[i] < 0 ? -0.5 : 0.5));
        return ksize;
    }

    // a picture already on the card (uint8 RGB rows of `pitch` bytes) to its tokens: emb[0 .. nx*ny) x P floats on
    // the card (row = ty * nx + tx). The source may sit in `mid` (the decoders put it there).
    void encode(const uint8_t* src, int w, int h, int pitch, int& nx, int& ny) {
        cudaSetDevice(card);
        int tw, th;
        target(w, h, tw, th);
        const int npx = tw / PS, npy = th / PS, M = npx * npy;
        if (M > max_patches) throw std::runtime_error("picture reader: " + std::to_string(M / 4) + " tokens is above the buffers' size");
        nx = npx / 2;
        ny = npy / 2;
        if (std::max(npx, npy) > rope_n) throw std::runtime_error("picture reader: the picture is too large");
        const auto t0 = std::chrono::steady_clock::now();
        CK(cudaEventRecord(ev_a, s));

        // resize: horizontal into x's memory (as bytes), vertical into hbuf's memory, both only when the size changes
        std::vector<int> bh, wh, bv, wv;
        const bool need_h = tw != w, need_v = th != h;
        int kh = 0, kv = 0;
        if (need_h) kh = resize_weights(w, tw, bh, wh);
        if (need_v) kv = resize_weights(h, th, bv, wv);
        const size_t tab = bh.size() + wh.size() + bv.size() + wv.size();
        if (tab > rs_cap) {
            if (rs_tab) cudaFree(rs_tab);
            rs_cap = tab + 4096;
            dev_alloc((void**) &rs_tab, rs_cap * 4);
        }
        std::vector<int> all;
        all.reserve(tab);
        all.insert(all.end(), bh.begin(), bh.end());
        all.insert(all.end(), wh.begin(), wh.end());
        all.insert(all.end(), bv.begin(), bv.end());
        all.insert(all.end(), wv.begin(), wv.end());
        if (!all.empty()) CK(cudaMemcpyAsync(rs_tab, all.data(), all.size() * 4, cudaMemcpyHostToDevice, s));
        const int* d_bh = rs_tab;
        const int* d_wh = d_bh + bh.size();
        const int* d_bv = d_wh + wh.size();
        const int* d_wv = d_bv + bv.size();
        const uint8_t* cur = src;
        int cur_pitch = pitch;
        uint8_t* tmp_h = (uint8_t*) x;
        uint8_t* tmp_v = (uint8_t*) hbuf;
        if (need_h) {
            if ((size_t) tw * 3 * h > (size_t) (max_patches + GBM) * E * 4) throw std::runtime_error("picture reader: the picture is too large");
            k_resample<<<dim3((tw * 3 + 255) / 256, h), 256, 0, s>>>(cur, cur_pitch, tmp_h, tw * 3, tw, h, d_bh, d_wh, kh, 1);
            cur = tmp_h;
            cur_pitch = tw * 3;
        }
        if (need_v) {
            k_resample<<<dim3((tw * 3 + 255) / 256, th), 256, 0, s>>>(cur, cur_pitch, tmp_v, tw * 3, tw, th, d_bv, d_wv, kv, 0);
            cur = tmp_v;
            cur_pitch = tw * 3;
        }
        if (debug_px) {
            debug_px->resize((size_t) tw * th * 3);
            CK(cudaMemcpy2DAsync(debug_px->data(), (size_t) tw * 3, cur, cur_pitch, (size_t) tw * 3, th, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
        }
        // patches (fp32, M x 768) into qkv's memory, the resized position embedding into mid's
        float* patches = (float*) qkv;
        float* pos = (float*) mid;
        k_patchify<<<M, 256, 0, s>>>(cur, cur_pitch, npx, patches, mean[0], mean[1], mean[2], sd[0], sd[1], sd[2]);
        k_pos_resize<<<M, 256, 0, s>>>(pos48, side, E, npx, npy, pos);
        k_patch_embed<<<dim3((E + 63) / 64, (M + 63) / 64), 256, 0, s>>>(patches, patch_w, patch_b, pos, x, M, E);
        if (FP > F) CK(cudaMemset2DAsync(mid + F, (size_t) FP * 2, 0, (size_t) (FP - F) * 2, M, s));   // the FFN's padding columns: 0
        CK(cudaEventRecord(ev_b, s));

        // the blocks, weights streamed one ahead
        auto fetch = [&](int l) {
            const int sl = l & 1;
            if (l >= 2) CK(cudaStreamWaitEvent(sc, ev_free[sl], 0));
            CK(cudaMemcpyAsync(slot[sl], host + rec * l, rec, cudaMemcpyHostToDevice, sc));
            CK(cudaEventRecord(ev_in[sl], sc));
        };
        fetch(0);
        if (L > 1) fetch(1);
        const float sl2 = 1.4426950408889634f / std::sqrt((float) AD);
        for (int l = 0; l < L; ++l) {
            const int sl = l & 1;
            CK(cudaStreamWaitEvent(s, ev_in[sl], 0));
            const uint8_t* R = slot[sl];
            const float* vec = (const float*) (R + o_vec);
            k_ln<<<(M + 7) / 8, 256, 0, s>>>(x, E, vec + v_ln1_w, vec + v_ln1_b, hbuf, E, M, eps);
            gemm<EP_QKV>(hbuf, E, (const __half*) (R + o_qkv), E, M, 3 * E, E, vec + v_qkv_b, qkv, 3 * E, npx);
            const dim3 ag((M + AT - 1) / AT, H);
            if (pv16 && qk16) k_attn<true, true><<<ag, 128, 0, s>>>(qkv, 3 * E, E, M, sl2, hbuf, E);
            else if (pv16) k_attn<true, false><<<ag, 128, 0, s>>>(qkv, 3 * E, E, M, sl2, hbuf, E);
            else k_attn<false, false><<<ag, 128, 0, s>>>(qkv, 3 * E, E, M, sl2, hbuf, E);
            gemm<EP_RES>(hbuf, E, (const __half*) (R + o_out), E, M, E, E, vec + v_out_b, x, E);
            k_ln<<<(M + 7) / 8, 256, 0, s>>>(x, E, vec + v_ln2_w, vec + v_ln2_b, hbuf, E, M, eps);
            gemm<EP_GELU>(hbuf, E, (const __half*) (R + o_up), E, M, F, E, vec + v_up_b, mid, FP);
            gemm<EP_RES>(mid, FP, (const __half*) (R + o_down), FP, M, E, FP, vec + v_down_b, x, E);
            CK(cudaEventRecord(ev_free[sl], s));
            if (l + 2 < L) fetch(l + 2);
        }
        // the merger: post-norm, 4 neighbouring patches as one row of 4E, then mm.0, GELU, mm.2
        k_ln<<<(M + 7) / 8, 256, 0, s>>>(x, E, post_w, post_b, hbuf, E, M, eps);
        const int T = M / 4;
        gemm<EP_GELU>(hbuf, 4 * E, mm0_w, 4 * E, T, 4 * E, 4 * E, mm0_b, mid, 4 * E);
        gemm<EP_F32>(mid, 4 * E, mm2_w, 4 * E, T, P, 4 * E, mm2_b, emb, P);
        CK(cudaGetLastError());
        CK(cudaEventRecord(ev_c, s));
        CK(cudaEventSynchronize(ev_c));
        float a_ms = 0, b_ms = 0;
        CK(cudaEventElapsedTime(&a_ms, ev_a, ev_b));
        CK(cudaEventElapsedTime(&b_ms, ev_b, ev_c));
        t_prep = a_ms;
        t_tower = b_ms;
        (void) t0;
    }

    // a picture file's bytes (PNG or JPEG) to its tokens (see encode); false with `err` when it cannot be read
    img::Jpeg jpeg;
    double t_decode = 0;
    int last_w = 0, last_h = 0;
    std::vector<uint8_t> rgb_h;
    bool encode_file(const uint8_t* data, size_t n, int& nx, int& ny, std::string& err) {
        int dev0 = 0;
        cudaGetDevice(&dev0);
        cudaSetDevice(card);
        const auto t0 = std::chrono::steady_clock::now();
        const size_t cap = (size_t) (max_patches + GBM) * FP * 2;
        int w = 0, h = 0;
        const img::Fmt f = img::sniff(data, n);
        bool ok = false;
        if (f == img::F_PNG) {
            ok = img::png_decode(data, n, rgb_h, w, h, err);
            if (ok && (size_t) w * h * 3 > cap) { ok = false; err = "the picture is too large (" + std::to_string(w) + "x" + std::to_string(h) + ")"; }
            if (ok) CK(cudaMemcpyAsync(mid, rgb_h.data(), (size_t) w * h * 3, cudaMemcpyHostToDevice, s));
        } else if (f == img::F_JPEG) {
            if (!jpeg.init()) err = "nvJPEG could not start";
            else if (!jpeg.info(data, n, w, h)) err = "the JPEG could not be read";
            else if ((size_t) w * h * 3 > cap) err = "the picture is too large (" + std::to_string(w) + "x" + std::to_string(h) + ")";
            else ok = jpeg.decode(data, n, (uint8_t*) mid, w, s, err);
        } else {
            err = "the picture is neither PNG nor JPEG";
        }
        t_decode = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (ok) {
            last_w = w;
            last_h = h;
            encode((const uint8_t*) mid, w, h, w * 3, nx, ny);
        }
        cudaSetDevice(dev0);
        return ok;
    }
};

}  // namespace vis
}  // namespace ae
