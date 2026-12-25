// autumn-engine: the picture reader of the Qwen3.5 / 3.6 / 4 models (an mmproj GGUF, projector qwen3vl_merger).
//
// A ViT over the picture's 16x16 patches (27 blocks, width 1152, 16 heads of 72 and an FFN of 4304 with GELU; the small
// dense models': 24 blocks, width 1024, heads of 64, FFN 4096), a learned position embedding (a 48x48 grid resized to
// the patch grid) and 2-D rope, then a merger that makes each 2x2 block of patches one token of the language model's
// width.  Video: the patch embedding has two halves in time, a pair of frames feeds one to each and comes out as one
// group of tokens, as many as one picture's (a still picture feeds both halves).  The cards share each picture by rows
// (see Part):
//   - the picture is resized on the card (bicubic in Pillow's fixed-point form, as llama.cpp's mtmd does), normalized
//     and cut into patches in the merger's order (the 4 patches of a 2x2 block next to each other)
//   - every matrix product on the tensor cores (fp16 inputs, float sums), the attention flash-style in one kernel
//     (the scores and the softmax in float), the rope inside the QKV product (its pairs made neighbours by permuting
//     the rows of q and k once at load, so the rotation runs on the float sums before they are rounded)
//   - the blocks' weights (824 MB as fp16) wait in pinned RAM and are streamed to the card one block ahead, or stay on
//     the card (resident)
#pragma once
#include "gguf.h"
#include "image.cuh"
#include "meter.cuh"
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
    int m_off;   // EP_QKV: row 0's patch in the picture (a card's part of the rows)
    int ad;      // EP_QKV: a head's width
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
                    if (n < a.rope_cols) {   // pair i of the head (columns 2i, 2i+1 = dims i, i + ad / 2): y for the first half, x after
                        const int i = (n % a.ad) >> 1, q = a.ad >> 2;
                        int y, x;
                        patch_yx(m + a.m_off, a.npx, y, x);
                        const float2 cs = a.cs[(i < q ? y : x) * q + (i < q ? i : i - q)];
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

// ---- attention: every patch attends to every patch, per head (72 or 64 dims); flash-style, 64 queries a block (16 a
// warp), keys in tiles of 64 through shared memory (double-buffered); scores, softmax and sums in float -------------
constexpr int AT = 64;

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

// grid (ceil(nq / 64), heads), 128 threads. Q: rows of ldq halves; K, V: rows of ldkv halves; head h at h*AD in each.
// sl2 = log2(e) / sqrt(AD). out: rows of ldo halves, head h at h*AD. PV16: each key tile's P V summed in fp16, QK16:
// each 16 dims of the scores, then added to the fp32 sums. MODE 0: all the keys; 1: the first keys, the running
// state (sums, maxima, totals) left in st; 3: more keys after the state in st, the state back; 2: the last keys after
// the state in st, then the output.
__device__ __forceinline__ void mma8_h0(unsigned* c, const unsigned* a, unsigned b) {
    const unsigned z = 0;
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%5};\n"
                 : "=r"(c[0]), "=r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(b), "r"(z));
}
template <bool PV16, bool QK16, int MODE, int AD>
__global__ void __launch_bounds__(128) k_attn(const __half* __restrict__ Qp, int ldq, const __half* __restrict__ Kp, const __half* __restrict__ Vp, int ldkv,
                                              int nq, int n, float sl2, __half* __restrict__ out, int ldo, float* __restrict__ st) {
    constexpr int NG = AD / 8, SX = NG * 4;   // tiles of 8 dims; where the state's maxima begin
    // a row's 16-byte pieces are shifted around where a row is 128 bytes, so that 8 rows are read without conflicts
    const auto pc = [](int r, int c) { return (AD == 64 ? c ^ (r & 7) : c) * 8; };
    __shared__ __align__(16) __half sQ[AT][AD];
    __shared__ __align__(16) __half sK[2][AT][AD];
    __shared__ __align__(16) __half sV[2][AT][AD];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int q0 = blockIdx.x * AT, h = blockIdx.y;
    const __half* Q = Qp + h * AD;
    const __half* K = Kp + h * AD;
    const __half* V = Vp + h * AD;
    float* stb = st + (size_t) (blockIdx.y * gridDim.x + blockIdx.x) * 40 * 128 + tid;   // this thread's state: 40 floats, 128 apart

    for (int id = tid; id < AT * NG; id += 128) {
        const int r = id / NG, c = id % NG, q = q0 + r;
        cp16(&sQ[r][pc(r, c)], Q + (size_t) (q < nq ? q : 0) * ldq + c * 8, q < nq);
    }
    auto load_kv = [&](int buf, int k0) {
        for (int id = tid; id < AT * NG; id += 128) {
            const int r = id / NG, c = id % NG, k = k0 + r;
            const size_t off = (size_t) (k < n ? k : 0) * ldkv + c * 8;
            cp16(&sK[buf][r][pc(r, c)], K + off, k < n);
            cp16(&sV[buf][r][pc(r, c)], V + off, k < n);
        }
    };
    load_kv(0, 0);
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    unsigned qa[4][4], qa8[2];
#pragma unroll
    for (int s = 0; s < 4; ++s) ldsm4(qa[s], &sQ[warp * 16 + (lane & 15)][pc(lane & 7, s * 2 + (lane >> 4))]);
    if constexpr (AD > 64) ldsm2(qa8, &sQ[warp * 16 + (lane & 15)][64]);

    float o[NG][4];
    float mx[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    if constexpr (MODE == 2 || MODE == 3) {
#pragma unroll
        for (int d = 0; d < NG; ++d)
#pragma unroll
            for (int e = 0; e < 4; ++e) o[d][e] = stb[(d * 4 + e) * 128];
        mx[0] = stb[SX * 128]; mx[1] = stb[(SX + 1) * 128]; l[0] = stb[(SX + 2) * 128]; l[1] = stb[(SX + 3) * 128];
    } else {
#pragma unroll
        for (int d = 0; d < NG; ++d)
#pragma unroll
            for (int e = 0; e < 4; ++e) o[d][e] = 0.f;
    }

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
                ldsm4(r, &sK[buf][jp * 16 + (lane & 7) + ((lane >> 4) << 3)][pc(lane & 7, s * 2 + ((lane >> 3) & 1))]);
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
        if constexpr (AD > 64)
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
            for (int d = 0; d < NG; ++d) { o[d][2 * hh] *= al; o[d][2 * hh + 1] *= al; }
        }
        // O += P V
        unsigned oh[NG][2];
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
                ldsm4t(r, &sV[buf][key][pc(lane & 7, dp * 2 + (lane >> 4))]);
                if constexpr (PV16) {
                    if (kk == 0) { mma_h0(oh[2 * dp], pa, r[0], r[1]); mma_h0(oh[2 * dp + 1], pa, r[2], r[3]); }
                    else { mma_h(oh[2 * dp], pa, r[0], r[1]); mma_h(oh[2 * dp + 1], pa, r[2], r[3]); }
                } else {
                    mma(o[2 * dp], pa, r[0], r[1]);
                    mma(o[2 * dp + 1], pa, r[2], r[3]);
                }
            }
            if constexpr (AD > 64) {
                unsigned r2[2];
                ldsm2t(r2, &sV[buf][key][64]);
                if constexpr (PV16) {
                    if (kk == 0) mma_h0(oh[8], pa, r2[0], r2[1]);
                    else mma_h(oh[8], pa, r2[0], r2[1]);
                } else mma(o[8], pa, r2[0], r2[1]);
            }
        }
        if constexpr (PV16) {
#pragma unroll
            for (int d = 0; d < NG; ++d) flush_h(o[d], oh[d]);
        }
        if (kt + 1 < nt) cp_wait<0>();
        __syncthreads();
    }
    if constexpr (MODE == 1 || MODE == 3) {
#pragma unroll
        for (int d = 0; d < NG; ++d)
#pragma unroll
            for (int e = 0; e < 4; ++e) stb[(d * 4 + e) * 128] = o[d][e];
        stb[SX * 128] = mx[0]; stb[(SX + 1) * 128] = mx[1]; stb[(SX + 2) * 128] = l[0]; stb[(SX + 3) * 128] = l[1];
    } else {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            float s = l[hh];
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            const float inv = 1.f / s;
            const int q = q0 + warp * 16 + g + hh * 8;
            if (q >= nq) continue;
            __half* orow = out + (size_t) q * ldo + h * AD;
#pragma unroll
            for (int d = 0; d < NG; ++d)
                *reinterpret_cast<__half2*>(orow + d * 8 + 2 * t) = __floats2half2_rn(o[d][2 * hh] * inv, o[d][2 * hh + 1] * inv);
        }
    }
}

// ---- small kernels ---------------------------------------------------------------------------------------------
// LayerNorm of fp32 rows of E (one warp a row) to fp16: (x - mean) / sqrt(var + eps) * w + b, as ggml_norm
template <int E>
static __global__ void k_ln(const float* __restrict__ x, int ldx, const float* __restrict__ w, const float* __restrict__ b, __half* __restrict__ y, int ldy,
                     int rows, float eps) {
    constexpr int PER = E / 32;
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
static __global__ void k_resample(const uint8_t* __restrict__ src, int src_pitch, uint8_t* __restrict__ dst, int dst_pitch, int out_w, int out_h,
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
static __global__ void k_patchify(const uint8_t* __restrict__ img, int pitch, int npx, float* __restrict__ out, float m0, float m1, float m2, float s0,
                           float s1, float s2, int m_off) {
    const int m = blockIdx.x;
    int py, px;
    patch_yx(m + m_off, npx, py, px);
    for (int i = threadIdx.x; i < 768; i += blockDim.x) {
        const int c = i >> 8, ky = (i >> 4) & 15, kx = i & 15;
        const float v = img[(size_t) (py * 16 + ky) * pitch + (size_t) (px * 16 + kx) * 3 + c] / 255.0f;
        const float mean = c == 0 ? m0 : c == 1 ? m1 : m2, sd = c == 0 ? s0 : c == 1 ? s1 : s2;
        out[(size_t) m * 768 + i] = (v - mean) / sd;
    }
}

// the 48x48 position embedding resized to the patch grid (bilinear, corners aligned: ggml_interpolate), in the merger's
// order: pos[m][e]
static __global__ void k_pos_resize(const float* __restrict__ pe, int side, int E, int npx, int npy, float* __restrict__ pos, int m_off) {
    const int m = blockIdx.x;
    int py, px;
    patch_yx(m + m_off, npx, py, px);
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

// the patch embedding in float: x[m][o] += sum_k p[m][k] W[o][k] (+ bias[o]) (K = 768); 64 x 64 tiles
static __global__ void __launch_bounds__(256) k_patch_embed(const float* __restrict__ p, const float* __restrict__ W, const float* __restrict__ bias,
                                                     float* __restrict__ x, int M, int N) {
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
            if (o < N) x[(size_t) m * N + o] = (bias ? acc[i][j] + bias[o] : acc[i][j]) + x[(size_t) m * N + o];
        }
    }
}

// cos and sin of the vision rope: cs[p * np + i] for position p and pair i of a section's np (theta = p * base^(-i/np),
// multiplied up in float as ggml does)
static __global__ void k_rope_table(float2* cs, int n_pos, int np, float theta_scale) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n_pos * np) return;
    const int p = id / np, i = id % np;
    float theta = (float) p;
    for (int k = 0; k < i; ++k) theta *= theta_scale;
    cs[id] = make_float2(cosf(theta), sinf(theta));
}

// ---- the tower ---------------------------------------------------------------------------------------------------
// One part a card: the patches (rows) of a picture are cut between the cards by their speed; each card runs every
// block on its rows, and in each block the cards trade their keys and values through pinned RAM (the cards have no
// peer access): a card's attention first runs over its own keys while the others' arrive, then over theirs.
struct Part {
    int dev = 0;
    double share = 1.0;           // of the rows
    int cap = 0;                  // rows the buffers hold
    int r0 = 0, n = 0;            // this picture's rows: r0 .. r0 + n
    static constexpr int MAXP = 8, MAXC = 4;   // pieces a card's keys go out in; cards
    cudaStream_t s = nullptr, so = nullptr, si = nullptr;   // compute; out to RAM; in from RAM (the others' keys, then the weights)
    cudaEvent_t ev_in[3], ev_free[3], ev_qkv, ev_sent[2][MAXP], ev_recv[2][MAXP * MAXC], ev_rdone[2], ev_used, ev_rgb, ev_a, ev_b, ev_c;
    uint8_t* slot[3] = {nullptr, nullptr, nullptr};
    uint8_t* fixed = nullptr;     // every block's weights, when they stay on the card
    uint8_t* arena = nullptr;
    size_t arena_bytes = 0;
    float* x = nullptr;           // the residual stream, n x E
    __half *hbuf = nullptr, *qkv = nullptr, *mid = nullptr;
    __half* kvo = nullptr;        // the other parts' keys and values, rows of 2E
    float* ast = nullptr;         // the attention's running state between its two passes
    float* emb = nullptr;         // this part's tokens, n / 4 x P
    float *patch_w = nullptr, *patch_t[2] = {nullptr, nullptr}, *patch_b = nullptr, *pos48 = nullptr, *post_w = nullptr, *post_b = nullptr, *mm0_b = nullptr, *mm2_b = nullptr;
    __half *mm0_w = nullptr, *mm2_w = nullptr;
    float2* rope_cs = nullptr;
    int* rs_tab = nullptr;
    size_t rs_cap = 0;
    size_t bytes_dev = 0;
};

// a picture's file read: its pixels (RGB rows without gaps), or the file when the card is to decode it
struct Raw {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb, file;
    std::string err;              // why it could not be read
    double ms = 0;
};

struct Tower {
    // shape (from the mmproj)
    int L = 0, E = 0, H = 0, AD = 0, F = 0, FP = 0, PS = 16, P = 2048, side = 48;
    float eps = 1e-6f, mean[3] = {0.5f, 0.5f, 0.5f}, sd[3] = {0.5f, 0.5f, 0.5f};
    int min_tokens = 1024, max_tokens = 4096;
    // the products' sums: fp32 by default. AE_VIS_ACC=16: fp16 within each k-tile of the matrix products (h16), each
    // key tile of the attention's P V (pv16) and each 16 dims of its scores (qk16), added to fp32 sums (gemm, pv: one
    // of them): twice the tensor rate, but these cards then run at their power limit, so a 1920x1080 picture gains
    // only 43 ms (259 -> 216 ms on three cards), and the tokens' mean relative error against a float32 reference goes
    // from 1.2e-3 to 2.0e-3 (from 2.2e-3 to 3.5e-3 on a small picture scaled up)
    bool h16 = false, pv16 = false, qk16 = false;
    bool sums16 = false;          // that by default (set before load)
    int card = 0;                 // the first part's card (it decodes and resizes the picture)
    int min_split = 1536;         // fewer patches: the first card alone
    int pieces = 2;               // each card's keys and values go to the others in this many pieces
    bool resident = false;        // the blocks' weights stay on the cards (set before load)
    bool video = false;           // the patch embedding has its two halves: pairs of frames can be read
    bool loaded = false;
    std::vector<Part> parts;
    Meter meter;                  // how far the picture being read is

    // one block's weights, the same layout in pinned RAM and in a card slot
    size_t o_qkv = 0, o_out = 0, o_up = 0, o_down = 0, o_vec = 0, rec = 0;
    size_t v_qkv_b = 0, v_out_b = 0, v_up_b = 0, v_down_b = 0, v_ln1_w = 0, v_ln1_b = 0, v_ln2_w = 0, v_ln2_b = 0, n_vec = 0;
    uint8_t* host = nullptr;      // L records
    __half* kvh[2] = {nullptr, nullptr};   // the trade's pinned rows: every row's keys and values (2E), by block parity
    uint8_t* rgb_pin = nullptr;   // the resized picture on its way to the other cards
    float* out_h = nullptr;       // the tokens of the last picture (pinned): nx * ny rows of P floats
    int max_patches = 0, rope_n = 2048;
    size_t bytes_pinned = 0;

    std::vector<uint8_t>* debug_px = nullptr;   // when set: the resized picture is copied here
    // timings of the last picture (ms)
    double t_prep = 0, t_tower = 0;
    int last_parts = 1;

    void dev_alloc(Part& pt, void** p, size_t bytes) {
        if (cudaMalloc(p, bytes) != cudaSuccess) throw std::runtime_error("picture reader: out of memory on card " + std::to_string(pt.dev));
        pt.bytes_dev += bytes;
    }

    // the size a w x h picture is resized to (qwen3vl smart_resize: multiples of 32, at least min_tokens and at most
    // max_tokens merged tokens, in double precision, Python's round)
    // (pair: a video's frames, which are not made larger: Qwen's video processor asks for 4 tokens at least)
    void target(int w, int h, int& tw, int& th, bool pair = false) const {
        const int f = PS * 2;
        const double mn = (double) (pair ? std::min(4, min_tokens) : min_tokens) * f * f, mxp = (double) max_tokens * f * f;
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

    // the tokens a w x h picture becomes, nx * ny of them
    int tokens(int w, int h, int& nx, int& ny, bool pair = false) const {
        int tw, th;
        target(w, h, tw, th, pair);
        nx = tw / (2 * PS);
        ny = th / (2 * PS);
        return nx * ny;
    }

    // a part's arena: x, hbuf, qkv, mid, kvo, ast, emb for `rows` rows of its own and `others` of the other cards
    // (the first part's also takes the picture while it is decoded and resized: see encode)
    struct Lay { size_t x, hbuf, qkv, mid, kvo, ast, emb, total; };
    Lay layout(int rows, int others) const {
        auto al = [](size_t v) { return (v + 255) / 256 * 256; };
        const size_t R = (size_t) rows + GBM;
        Lay y{};
        size_t o = 0;
        y.x = o; o += al(R * E * 4);
        y.hbuf = o; o += al(R * E * 2);
        y.qkv = o; o += al(R * 3 * E * 2);
        y.mid = o; o += al(R * std::max(FP, 4 * E) * 2);
        y.kvo = o; o += al((size_t) others * 2 * E * 2);
        y.ast = o; o += others ? al((R / AT + 1) * H * 40 * 128 * 4) : 0;
        y.emb = o; o += al((R / 4 + 1) * P * 4);
        y.total = o;
        return y;
    }

    // a part's buffers, one after the other in its arena
    void place(Part& pt, int cap, int others) {
        const Lay y = layout(cap, others);
        pt.cap = cap;
        pt.arena = nullptr;
        dev_alloc(pt, (void**) &pt.arena, y.total);
        pt.arena_bytes = y.total;
        pt.x = (float*) (pt.arena + y.x);
        pt.hbuf = (__half*) (pt.arena + y.hbuf);
        pt.qkv = (__half*) (pt.arena + y.qkv);
        pt.mid = (__half*) (pt.arena + y.mid);
        pt.kvo = (__half*) (pt.arena + y.kvo);
        pt.ast = (float*) (pt.arena + y.ast);
        pt.emb = (float*) (pt.arena + y.emb);
    }
    // One card alone, with `grow`: its buffers begin with room for room0 patches and grow when a larger picture comes (a 4K
    // screen has 32,640), so that the memory is only taken where it is needed.  Not where an engine fills the card with
    // what is free after the reader was loaded
    bool grow = false;            // (set before load)
    int room0 = 4096 * 4, out_rows = 0;
    void make_room(int M) {
        Part& pt = parts[0];
        if (parts.size() > 1 || M <= pt.cap) return;
        CK(cudaSetDevice(pt.dev));
        CK(cudaDeviceSynchronize());
        const int old = pt.cap, cap = std::min(max_patches, (M + 4095) / 4096 * 4096);
        CK(cudaFree(pt.arena));
        pt.bytes_dev -= pt.arena_bytes;
        try { place(pt, cap, 0); }
        catch (const std::runtime_error&) {
            place(pt, old, 0);
            throw std::runtime_error("picture reader: the card's memory has no room for a picture of " + std::to_string(M / 4) + " tokens");
        }
        CK(cudaFreeHost(out_h));
        out_h = nullptr;
        out_rows = cap / 4;
        CK(cudaHostAlloc(&out_h, (size_t) out_rows * P * 4, cudaHostAllocPortable));
    }

    // load the mmproj onto the cards (the first decodes and resizes); buffers for pictures up to max_tok tokens
    void load(const std::string& path, const std::vector<int>& cards, int min_tok, int max_tok) {
        if (cards.empty()) throw std::runtime_error("picture reader: no card");
        card = cards[0];
        min_tokens = min_tok;
        max_tokens = max_tok;
        {
            const char* v = std::getenv("AE_VIS_ACC");
            const std::string a = v ? v : sums16 ? "16" : "32";
            h16 = a == "16" || a == "gemm";
            pv16 = a == "16" || a == "pv";
            qk16 = a == "16";
        }
        if (const char* v = std::getenv("AE_VIS_MIN_SPLIT")) min_split = std::atoi(v);
        if (const char* v = std::getenv("AE_VIS_PIECES")) pieces = std::max(1, std::min(Part::MAXP, std::atoi(v)));
        if (cards.size() > (size_t) Part::MAXC) throw std::runtime_error("picture reader: at most " + std::to_string(Part::MAXC) + " cards");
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
        AD = H > 0 ? E / H : 0;
        if (!((E == 1152 && AD == 72) || (E == 1024 && AD == 64)) || PS != 16 || m.i("clip.vision.spatial_merge_size", 2) != 2)
            throw std::runtime_error("picture reader: only the towers 1152 wide with heads of 72 and 1024 wide with heads of 64, with 16x16 patches, are built in");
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
        auto pin = [&](void** p, size_t bytes) {
            if (cudaHostAlloc(p, bytes, cudaHostAllocPortable) != cudaSuccess) throw std::runtime_error("picture reader: no pinned RAM");
            bytes_pinned += bytes;
        };
        pin((void**) &host, rec * L);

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
        const int Ec = E, AD = this->AD;
        auto qk_perm = [Ec, AD](int r) {   // q and k rows: within each head of 2 h dims, dim d < h -> 2d, d >= h -> 2(d-h)+1; v unchanged
            if (r >= 2 * Ec) return r;
            const int hd = r % AD, base = r - hd;
            return base + (hd < AD / 2 ? 2 * hd : 2 * (hd - AD / 2) + 1);
        };
        auto same = [](int r) { return r; };
        {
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
        }
        // what every card keeps: the patch embedding, the position grid, the merger
        std::vector<float> patch_f((size_t) E * 3 * PS * PS), patch_t[2], patch_bf(E), pos_f((size_t) E * side * side), post_wf(E), post_bf(E), mm0_bf(4 * E), mm2_bf(P);
        {
            const Tensor& w0 = m.get("v.patch_embd.weight");
            const Tensor* w1 = m.find("v.patch_embd.weight.1");   // the two temporal halves of the 3-D kernel added (one frame twice)
            for (size_t i = 0; i < patch_f.size(); ++i) patch_f[i] = to_f32(w0, i) + (w1 ? to_f32(*w1, i) : 0.f);
            video = w1 != nullptr;
            if (video)
                for (int t = 0; t < 2; ++t) {
                    patch_t[t].resize(patch_f.size());
                    for (size_t i = 0; i < patch_f.size(); ++i) patch_t[t][i] = to_f32(t ? *w1 : w0, i);
                }
            auto fill = [&](const Tensor& tt, std::vector<float>& v) { for (size_t i = 0; i < v.size(); ++i) v[i] = to_f32(tt, i); };
            fill(m.get("v.patch_embd.bias"), patch_bf);
            fill(pe, pos_f);
            fill(m.get("v.post_ln.weight"), post_wf);
            fill(m.get("v.post_ln.bias"), post_bf);
            fill(m.get("mm.0.bias"), mm0_bf);
            fill(m.get("mm.2.bias"), mm2_bf);
        }
        std::vector<__half> mm0_h((size_t) 4 * E * 4 * E), mm2_h((size_t) P * 4 * E);
        put_mat(m.get("mm.0.weight"), mm0_h.data(), 4 * E, 4 * E, 4 * E, same);
        put_mat(m.get("mm.2.weight"), mm2_h.data(), P, 4 * E, 4 * E, same);
        if (out_of_range) std::fprintf(stderr, "picture reader: %ld weights are outside fp16's range\n", (long) out_of_range);

        max_patches = max_tokens * 4;
        parts.assign(cards.size(), Part{});
        for (size_t i = 0; i < cards.size(); ++i) parts[i].dev = cards[i];
        // the rows by the cards' speed: a few matrix products on each
        set_shares();
        for (size_t i = 0; i < parts.size(); ++i) {
            Part& pt = parts[i];
            CK(cudaSetDevice(pt.dev));
            pt.cap = parts.size() == 1 ? (grow ? std::min(max_patches, room0) : max_patches) : std::min(max_patches, (int) std::ceil(max_patches * pt.share) + 4 * AT);
            if (i == 0) pt.cap = std::max(pt.cap, std::min(max_patches, min_split + 4 * AT));   // small pictures: the first card alone
            auto up = [&](float** d, const std::vector<float>& v) { dev_alloc(pt, (void**) d, v.size() * 4); CK(cudaMemcpy(*d, v.data(), v.size() * 4, cudaMemcpyHostToDevice)); };
            auto uph = [&](__half** d, const std::vector<__half>& v) { dev_alloc(pt, (void**) d, v.size() * 2); CK(cudaMemcpy(*d, v.data(), v.size() * 2, cudaMemcpyHostToDevice)); };
            up(&pt.patch_w, patch_f); up(&pt.patch_b, patch_bf);
            for (int t = 0; t < 2 && video; ++t) up(&pt.patch_t[t], patch_t[t]);
            up(&pt.pos48, pos_f); up(&pt.post_w, post_wf); up(&pt.post_b, post_bf);
            up(&pt.mm0_b, mm0_bf); up(&pt.mm2_b, mm2_bf);
            uph(&pt.mm0_w, mm0_h); uph(&pt.mm2_w, mm2_h);
            if (resident) {
                dev_alloc(pt, (void**) &pt.fixed, rec * L);
                CK(cudaMemcpy(pt.fixed, host, rec * L, cudaMemcpyHostToDevice));
            } else for (int k = 0; k < 3; ++k) dev_alloc(pt, (void**) &pt.slot[k], rec);
            // the others' rows: at most a picture's rows less this card's least share of them
            const int others = parts.size() == 1 ? 0 : max_patches - (int) std::floor(max_patches * pt.share) + 2 * AT;
            place(pt, pt.cap, std::min(others, max_patches));
            dev_alloc(pt, (void**) &pt.rope_cs, (size_t) rope_n * (AD / 4) * sizeof(float2));
            k_rope_table<<<(rope_n * (AD / 4) + 255) / 256, 256>>>(pt.rope_cs, rope_n, AD / 4, powf(10000.f, -2.0f / (AD / 2)));
            CK(cudaGetLastError());
            CK(cudaStreamCreateWithFlags(&pt.s, cudaStreamNonBlocking));
            CK(cudaStreamCreateWithFlags(&pt.so, cudaStreamNonBlocking));
            CK(cudaStreamCreateWithFlags(&pt.si, cudaStreamNonBlocking));
            for (int k = 0; k < 3; ++k) {
                CK(cudaEventCreateWithFlags(&pt.ev_in[k], cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&pt.ev_free[k], cudaEventDisableTiming));
            }
            for (int k = 0; k < 2; ++k) {
                for (auto& ev : pt.ev_sent[k]) CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
                for (auto& ev : pt.ev_recv[k]) CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&pt.ev_rdone[k], cudaEventDisableTiming));
            }
            CK(cudaEventCreateWithFlags(&pt.ev_qkv, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&pt.ev_used, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&pt.ev_rgb, cudaEventDisableTiming));
            CK(cudaEventCreate(&pt.ev_a));
            CK(cudaEventCreate(&pt.ev_b));
            CK(cudaEventCreate(&pt.ev_c));
            CK(cudaDeviceSynchronize());
        }
        cudaSetDevice(card);
        if (parts.size() > 1) {
            pin((void**) &kvh[0], (size_t) max_patches * 2 * E * 2);
            pin((void**) &kvh[1], (size_t) max_patches * 2 * E * 2);
            pin((void**) &rgb_pin, (size_t) max_patches * PS * PS * 3 * 2);
        }
        out_rows = parts.size() == 1 ? parts[0].cap / 4 : max_tokens;
        pin((void**) &out_h, (size_t) out_rows * P * 4);
        if (resident) {
            CK(cudaFreeHost(host));
            host = nullptr;
            bytes_pinned -= rec * L;
        }
        cudaSetDevice(dev0);
        loaded = true;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::string where;
        for (auto& pt : parts) {
            char b[96];
            std::snprintf(b, sizeof b, "%scard %d (%.0f%% of the rows, %.0f MiB)", where.empty() ? "" : ", ", pt.dev, 100 * pt.share, pt.bytes_dev / 1048576.0);
            where += b;
        }
        std::fprintf(stderr, "picture reader: %d blocks, width %d, on %s; %.0f MiB of pinned RAM, %d to %d tokens a picture, loaded in %.1f s\n",
                     L, E, where.c_str(), bytes_pinned / 1048576.0, min_tokens, max_tokens, ms / 1000);
    }

    // each card's share of the rows: AE_VIS_SPLIT=a,b,c, else by the speed of a matrix product the size of a
    // block's QKV for a 1920x1080 picture, run long enough for the power limit to show
    void set_shares() {
        std::vector<double> sp(parts.size(), 1.0);
        if (const char* v = std::getenv("AE_VIS_SPLIT")) {
            std::string a = v;
            size_t i = 0, p0 = 0;
            while (i < parts.size() && p0 <= a.size()) {
                const size_t c = a.find(',', p0);
                sp[i++] = std::max(0.05, std::atof(a.substr(p0, c == std::string::npos ? std::string::npos : c - p0).c_str()));
                if (c == std::string::npos) break;
                p0 = c + 1;
            }
        } else if (parts.size() > 1) {
            const int M = 4096, N = 3 * E, K = E;
            for (size_t i = 0; i < parts.size(); ++i) {
                CK(cudaSetDevice(parts[i].dev));
                __half *a = nullptr, *b = nullptr, *c = nullptr;
                CK(cudaMalloc(&a, (size_t) M * K * 2));
                CK(cudaMalloc(&b, (size_t) N * K * 2));
                CK(cudaMalloc(&c, (size_t) M * N * 2));
                CK(cudaMemset(a, 0, (size_t) M * K * 2));
                CK(cudaMemset(b, 0, (size_t) N * K * 2));
                cudaStream_t st;
                CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
                cudaEvent_t e0, e1;
                CK(cudaEventCreate(&e0));
                CK(cudaEventCreate(&e1));
                GemmArgs ga{a, K, b, K, M, N, K, nullptr, c, N, nullptr, 0, 0, 0, AD};
                const dim3 grid((N + GBN - 1) / GBN, (M + GBM - 1) / GBM);
                for (int r = 0; r < 60; ++r) {   // warm up and reach the clocks the card holds
                    if (r == 40) CK(cudaEventRecord(e0, st));
                    k_gemm<EP_F16, true><<<grid, 256, GST * (GBM + GBN) * 64, st>>>(ga);
                }
                CK(cudaEventRecord(e1, st));
                CK(cudaEventSynchronize(e1));
                float ms = 1;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                sp[i] = 1.0 / std::max(1e-3f, ms);
                CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1)); CK(cudaStreamDestroy(st));
                CK(cudaFree(a)); CK(cudaFree(b)); CK(cudaFree(c));
            }
        }
        double tot = 0;
        for (double v : sp) tot += v;
        for (size_t i = 0; i < parts.size(); ++i) parts[i].share = sp[i] / tot;
    }

    template <int EPI>
    void gemm(Part& pt, const __half* A, int lda, const __half* B, int ldb, int M, int N, int K, const float* bias, void* C, int ldc, int npx = 0) {
        GemmArgs a{A, lda, B, ldb, M, N, K, bias, C, ldc, pt.rope_cs, 2 * E, npx, pt.r0, AD};
        dim3 grid((N + GBN - 1) / GBN, (M + GBM - 1) / GBM);
        if (h16) k_gemm<EPI, true><<<grid, 256, GST * (GBM + GBN) * 64, pt.s>>>(a);
        else k_gemm<EPI, false><<<grid, 256, GST * (GBM + GBN) * 64, pt.s>>>(a);
    }
    template <int MODE, int D>
    void attn_(Part& pt, const __half* K, const __half* V, int ldkv, int nk, float sl2) {
        const dim3 ag((pt.n + AT - 1) / AT, H);
        if (pv16 && qk16) k_attn<true, true, MODE, D><<<ag, 128, 0, pt.s>>>(pt.qkv, 3 * E, K, V, ldkv, pt.n, nk, sl2, pt.hbuf, E, pt.ast);
        else if (pv16) k_attn<true, false, MODE, D><<<ag, 128, 0, pt.s>>>(pt.qkv, 3 * E, K, V, ldkv, pt.n, nk, sl2, pt.hbuf, E, pt.ast);
        else k_attn<false, false, MODE, D><<<ag, 128, 0, pt.s>>>(pt.qkv, 3 * E, K, V, ldkv, pt.n, nk, sl2, pt.hbuf, E, pt.ast);
    }
    template <int MODE>
    void attn(Part& pt, const __half* K, const __half* V, int ldkv, int nk, float sl2) {
        if (AD == 72) attn_<MODE, 72>(pt, K, V, ldkv, nk, sl2);
        else attn_<MODE, 64>(pt, K, V, ldkv, nk, sl2);
    }
    void ln(Part& pt, const float* w, const float* b) {
        const int g = (pt.n + 7) / 8;
        if (E == 1152) k_ln<1152><<<g, 256, 0, pt.s>>>(pt.x, E, w, b, pt.hbuf, E, pt.n, eps);
        else k_ln<1024><<<g, 256, 0, pt.s>>>(pt.x, E, w, b, pt.hbuf, E, pt.n, eps);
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

    // where the first card keeps a picture while it is decoded and resized: from the start of its qkv to the end of its
    // arena (free until the blocks start), the decoded picture at the end
    size_t pic_room() const { const Part& p = parts[0]; return p.arena_bytes - (size_t) ((uint8_t*) p.qkv - p.arena); }
    uint8_t* pic_src(size_t bytes) const { const Part& p = parts[0]; return p.arena + p.arena_bytes - (bytes + 255) / 256 * 256; }

    // the resize's tables from one size to another, on the first card
    struct Resize { int w = 0, h = 0, kh = 0, kv = 0; const int *bh = nullptr, *wh = nullptr, *bv = nullptr, *wv = nullptr; };
    Resize resize_tables(Part& p0, int w, int h, int tw, int th) {
        std::vector<int> bh, wh, bv, wv;
        Resize z;
        z.w = w;
        z.h = h;
        if (tw != w) z.kh = resize_weights(w, tw, bh, wh);
        if (th != h) z.kv = resize_weights(h, th, bv, wv);
        const size_t tab = bh.size() + wh.size() + bv.size() + wv.size();
        if (tab > p0.rs_cap) {
            if (p0.rs_tab) cudaFree(p0.rs_tab);
            p0.rs_cap = tab + 4096;
            dev_alloc(p0, (void**) &p0.rs_tab, p0.rs_cap * 4);
        }
        std::vector<int> all;
        all.reserve(tab);
        for (const auto* v : {&bh, &wh, &bv, &wv}) all.insert(all.end(), v->begin(), v->end());
        if (!all.empty()) CK(cudaMemcpyAsync(p0.rs_tab, all.data(), all.size() * 4, cudaMemcpyHostToDevice, p0.s));
        z.bh = p0.rs_tab;
        z.wh = z.bh + bh.size();
        z.bv = z.wh + wh.size();
        z.wv = z.bv + bv.size();
        return z;
    }

    // a decoded picture to its tokens: out_h[0 .. nx*ny) x P floats (row = ty * nx + tx).  With `next`, the two are a
    // pair of a video's frames, one group of tokens (the second is brought to the first one's size)
    bool encode(const Raw& first, const Raw* next, int& nx, int& ny, std::string& err) {
        const Raw* const frame[2] = {&first, next};
        const int nf = next ? 2 : 1;
        for (int f = 0; f < nf; ++f) if (!frame[f]->err.empty() || frame[f]->w <= 0) { err = frame[f]->err.empty() ? "no picture" : frame[f]->err; return false; }
        if (next && !video) { err = "this model's picture reader takes no pairs of frames"; return false; }
        int tw, th;
        target(first.w, first.h, tw, th, next != nullptr);
        const int npx = tw / PS, npy = th / PS, M = npx * npy;
        if (M > max_patches) throw std::runtime_error("picture reader: " + std::to_string(M / 4) + " tokens is above the buffers' size");
        nx = npx / 2;
        ny = npy / 2;
        if (std::max(npx, npy) > rope_n) throw std::runtime_error("picture reader: the picture is too large");
        // the memory: the patches, and in front of the blocks the decoded picture with the resize's first pass
        size_t need = 0;
        for (int f = 0; f < nf; ++f)
            need = std::max(need, (size_t) frame[f]->w * frame[f]->h * 3 + 512 + (frame[f]->w != tw ? (size_t) tw * 3 * frame[f]->h : 0));
        make_room(std::max(M, (int) std::min<size_t>(max_patches, need / (6 * E + 2 * FP) + 1)));
        if (need > pic_room()) { err = "the picture is too large (" + std::to_string(first.w) + "x" + std::to_string(first.h) + ")"; return false; }
        // the rows of each card: by share, in whole tiles of the attention's 64 queries
        const int np = M < min_split || parts.size() == 1 ? 1 : (int) parts.size();
        last_parts = np;
        {
            double acc = 0;
            int r = 0;
            for (int i = 0; i < (int) parts.size(); ++i) {
                Part& pt = parts[i];
                if (i >= np) { pt.r0 = M; pt.n = 0; continue; }
                acc += np == 1 ? 1.0 : pt.share;
                int e = i == np - 1 ? M : std::min(M, (int) std::lround(M * acc / AT) * AT);
                e = std::max(e, r);
                pt.r0 = r;
                pt.n = e - r;
                if (pt.n > pt.cap) throw std::runtime_error("picture reader: a card's part is above its buffers");
                r = e;
            }
        }
        Part& p0 = parts[0];
        const size_t rgb = (size_t) tw * th * 3;
        if (rgb > (size_t) ((uint8_t*) p0.qkv - (uint8_t*) p0.hbuf)) throw std::runtime_error("picture reader: the picture is too large");
        for (int i = 0; i < np; ++i) {   // x starts as the position embedding
            Part& pt = parts[i];
            CK(cudaSetDevice(pt.dev));
            CK(cudaEventRecord(pt.ev_a, pt.s));
            k_pos_resize<<<pt.n, 256, 0, pt.s>>>(pt.pos48, side, E, npx, npy, pt.x, pt.r0);
        }
        Resize z;
        for (int f = 0; f < nf; ++f) {
            // the picture on the first card, resized to hbuf's memory: horizontal into the start of its qkv (as bytes),
            // then vertical, both only when the size changes
            const Raw& im = *frame[f];
            CK(cudaSetDevice(p0.dev));
            uint8_t* src = pic_src((size_t) im.w * im.h * 3);
            if (!im.rgb.empty()) CK(cudaMemcpyAsync(src, im.rgb.data(), (size_t) im.w * im.h * 3, cudaMemcpyHostToDevice, p0.s));
            else if (!jpeg.decode(im.file.data(), im.file.size(), src, im.w, p0.s, err)) return false;
            if (im.w != z.w || im.h != z.h) z = resize_tables(p0, im.w, im.h, tw, th);
            const uint8_t* cur = src;
            uint8_t* out = (uint8_t*) p0.hbuf;
            int pitch = im.w * 3;
            if (tw != im.w) {
                uint8_t* tmp = th != im.h ? (uint8_t*) p0.qkv : out;
                k_resample<<<dim3((tw * 3 + 255) / 256, im.h), 256, 0, p0.s>>>(cur, pitch, tmp, tw * 3, tw, im.h, z.bh, z.wh, z.kh, 1);
                cur = tmp;
                pitch = tw * 3;
            }
            if (th != im.h) k_resample<<<dim3((tw * 3 + 255) / 256, th), 256, 0, p0.s>>>(cur, pitch, out, tw * 3, tw, th, z.bv, z.wv, z.kv, 0);
            else if (cur != out) CK(cudaMemcpyAsync(out, cur, rgb, cudaMemcpyDeviceToDevice, p0.s));
            if (debug_px) {
                debug_px->resize(rgb * (f + 1));
                CK(cudaMemcpyAsync(debug_px->data() + rgb * f, out, rgb, cudaMemcpyDeviceToHost, p0.s));
                CK(cudaStreamSynchronize(p0.s));
            }
            // the resized picture to the other cards (into the start of their qkv)
            if (np > 1) {
                uint8_t* pin = rgb_pin + rgb * f;
                CK(cudaMemcpyAsync(pin, out, rgb, cudaMemcpyDeviceToHost, p0.s));
                CK(cudaEventRecord(p0.ev_rgb, p0.s));
                for (int i = 1; i < np; ++i) {
                    Part& pt = parts[i];
                    CK(cudaSetDevice(pt.dev));
                    CK(cudaStreamWaitEvent(pt.s, p0.ev_rgb, 0));
                    CK(cudaMemcpyAsync(pt.qkv, pin, rgb, cudaMemcpyHostToDevice, pt.s));
                }
            }
            // each card: its rows' patches (fp32, into mid), their embedding on top of the positions in x
            for (int i = 0; i < np; ++i) {
                Part& pt = parts[i];
                CK(cudaSetDevice(pt.dev));
                float* patches = (float*) pt.mid;
                k_patchify<<<pt.n, 256, 0, pt.s>>>(i == 0 ? out : (const uint8_t*) pt.qkv, tw * 3, npx, patches, mean[0], mean[1], mean[2], sd[0], sd[1], sd[2], pt.r0);
                k_patch_embed<<<dim3((E + 63) / 64, (pt.n + 63) / 64), 256, 0, pt.s>>>(patches, next ? pt.patch_t[f] : pt.patch_w, f == 0 ? pt.patch_b : nullptr, pt.x, pt.n, E);
            }
        }
        for (int i = 0; i < np; ++i) {
            Part& pt = parts[i];
            CK(cudaSetDevice(pt.dev));
            if (FP > F) CK(cudaMemset2DAsync(pt.mid + F, (size_t) FP * 2, 0, (size_t) (FP - F) * 2, pt.n, pt.s));   // the FFN's padding columns: 0
            CK(cudaEventRecord(pt.ev_b, pt.s));
        }

        meter.begin(L * np);
        // the blocks, weights streamed two ahead on every card (three slots), each block's weights after the block
        // before's keys and values on the same stream (they share the copy engine; the keys come first)
        // (weights that stay on the card are just there)
        auto weights = [&](const Part& pt, int l) -> const uint8_t* { return resident ? pt.fixed + rec * l : pt.slot[l % 3]; };
        auto fetch = [&](Part& pt, int l) {
            if (resident) return;
            const int sl = l % 3;
            if (l >= 3) CK(cudaStreamWaitEvent(pt.si, pt.ev_free[sl], 0));
            CK(cudaMemcpyAsync(pt.slot[sl], host + rec * l, rec, cudaMemcpyHostToDevice, pt.si));
            CK(cudaEventRecord(pt.ev_in[sl], pt.si));
        };
        for (int i = 0; i < np; ++i) {
            CK(cudaSetDevice(parts[i].dev));
            for (int l = 0; l < std::min(L, 2); ++l) fetch(parts[i], l);
        }
        // the pieces: piece p of a card's rows, a .. a + n of them
        const int NPC = np > 1 ? std::max(1, std::min(pieces, Part::MAXP)) : 1;
        auto piece = [&](const Part& pt, int p, int& a, int& n) {
            a = (int) ((long long) pt.n * p / NPC);
            n = (int) ((long long) pt.n * (p + 1) / NPC) - a;
        };
        const float sl2 = 1.4426950408889634f / std::sqrt((float) AD);
        for (int l = 0; l < L; ++l) {
            const int ws = l % 3, par = l & 1;
            for (int i = 0; i < np; ++i) {   // LN, QKV with the rope
                Part& pt = parts[i];
                CK(cudaSetDevice(pt.dev));
                if (!resident) CK(cudaStreamWaitEvent(pt.s, pt.ev_in[ws], 0));
                const uint8_t* R = weights(pt, l);
                const float* vec = (const float*) (R + o_vec);
                ln(pt, vec + v_ln1_w, vec + v_ln1_b);
                gemm<EP_QKV>(pt, pt.hbuf, E, (const __half*) (R + o_qkv), E, pt.n, 3 * E, E, vec + v_qkv_b, pt.qkv, 3 * E, npx);
                if (np > 1) CK(cudaEventRecord(pt.ev_qkv, pt.s));
            }
            if (np > 1) {
                for (int i = 0; i < np; ++i) {   // its keys and values out to RAM by pieces (once every card has taken block l - 2's)
                    Part& pt = parts[i];
                    CK(cudaSetDevice(pt.dev));
                    CK(cudaStreamWaitEvent(pt.so, pt.ev_qkv, 0));
                    if (l >= 2) for (int q = 0; q < np; ++q) CK(cudaStreamWaitEvent(pt.so, parts[q].ev_rdone[par], 0));
                    for (int p = 0; p < NPC; ++p) {
                        int a, n;
                        piece(pt, p, a, n);
                        CK(cudaMemcpy2DAsync(kvh[par] + (size_t) (pt.r0 + a) * 2 * E, (size_t) 2 * E * 2, pt.qkv + (size_t) a * 3 * E + E, (size_t) 3 * E * 2,
                                             (size_t) 2 * E * 2, n, cudaMemcpyDeviceToHost, pt.so));
                        CK(cudaEventRecord(pt.ev_sent[par][p], pt.so));
                    }
                }
                for (int i = 0; i < np; ++i) {   // the attention over its own keys
                    Part& pt = parts[i];
                    CK(cudaSetDevice(pt.dev));
                    attn<1>(pt, pt.qkv + E, pt.qkv + 2 * E, 3 * E, pt.n, sl2);
                }
                for (int i = 0; i < np; ++i) {   // the others' pieces in as they come (piece by piece, every card's first first), then the weights
                    Part& pt = parts[i];
                    CK(cudaSetDevice(pt.dev));
                    if (l >= 1) CK(cudaStreamWaitEvent(pt.si, pt.ev_used, 0));
                    int j = 0;
                    for (int p = 0; p < NPC; ++p) {
                        size_t base = 0;
                        for (int q = 0; q < np; ++q) {
                            if (q == i) continue;
                            int a, n;
                            piece(parts[q], p, a, n);
                            CK(cudaStreamWaitEvent(pt.si, parts[q].ev_sent[par][p], 0));
                            CK(cudaMemcpyAsync(pt.kvo + (base + a) * 2 * E, kvh[par] + (size_t) (parts[q].r0 + a) * 2 * E, (size_t) n * 2 * E * 2,
                                               cudaMemcpyHostToDevice, pt.si));
                            CK(cudaEventRecord(pt.ev_recv[par][j++], pt.si));
                            base += parts[q].n;
                        }
                    }
                    CK(cudaEventRecord(pt.ev_rdone[par], pt.si));
                    if (l + 2 < L) fetch(pt, l + 2);
                }
            } else if (l + 2 < L) {
                CK(cudaSetDevice(parts[0].dev));
                fetch(parts[0], l + 2);
            }
            for (int i = 0; i < np; ++i) {   // the attention's rest, piece by piece, then the block's other half
                Part& pt = parts[i];
                CK(cudaSetDevice(pt.dev));
                const uint8_t* R = weights(pt, l);
                const float* vec = (const float*) (R + o_vec);
                if (np > 1) {
                    int j = 0;
                    const int last = NPC * (np - 1) - 1;
                    for (int p = 0; p < NPC; ++p) {
                        size_t base = 0;
                        for (int q = 0; q < np; ++q) {
                            if (q == i) continue;
                            int a, n;
                            piece(parts[q], p, a, n);
                            CK(cudaStreamWaitEvent(pt.s, pt.ev_recv[par][j], 0));
                            const __half* K = pt.kvo + (base + a) * 2 * E;
                            if (j == last) attn<2>(pt, K, K + E, 2 * E, n, sl2);
                            else attn<3>(pt, K, K + E, 2 * E, n, sl2);
                            ++j;
                            base += parts[q].n;
                        }
                    }
                    CK(cudaEventRecord(pt.ev_used, pt.s));
                } else attn<0>(pt, pt.qkv + E, pt.qkv + 2 * E, 3 * E, pt.n, sl2);
                gemm<EP_RES>(pt, pt.hbuf, E, (const __half*) (R + o_out), E, pt.n, E, E, vec + v_out_b, pt.x, E);
                ln(pt, vec + v_ln2_w, vec + v_ln2_b);
                gemm<EP_GELU>(pt, pt.hbuf, E, (const __half*) (R + o_up), E, pt.n, F, E, vec + v_up_b, pt.mid, FP);
                gemm<EP_RES>(pt, pt.mid, FP, (const __half*) (R + o_down), FP, pt.n, E, FP, vec + v_down_b, pt.x, E);
                if (!resident) CK(cudaEventRecord(pt.ev_free[ws], pt.s));
                meter.mark(i, pt.s);
            }
        }
        // the merger on each card's rows: post-norm, 4 neighbouring patches as one row of 4E, then mm.0, GELU, mm.2;
        // the tokens to RAM
        for (int i = 0; i < np; ++i) {
            Part& pt = parts[i];
            CK(cudaSetDevice(pt.dev));
            ln(pt, pt.post_w, pt.post_b);
            const int T = pt.n / 4;
            gemm<EP_GELU>(pt, pt.hbuf, 4 * E, pt.mm0_w, 4 * E, T, 4 * E, 4 * E, pt.mm0_b, pt.mid, 4 * E);
            gemm<EP_F32>(pt, pt.mid, 4 * E, pt.mm2_w, 4 * E, T, P, 4 * E, pt.mm2_b, pt.emb, P);
            CK(cudaGetLastError());
            CK(cudaMemcpyAsync(out_h + (size_t) (pt.r0 / 4) * P, pt.emb, (size_t) T * P * 4, cudaMemcpyDeviceToHost, pt.s));
            CK(cudaEventRecord(pt.ev_c, pt.s));
        }
        for (int i = 0; i < np; ++i) { CK(cudaSetDevice(parts[i].dev)); CK(cudaEventSynchronize(parts[i].ev_c)); }
        meter.end();
        float a_ms = 0, b_ms = 0;
        CK(cudaSetDevice(p0.dev));
        CK(cudaEventElapsedTime(&a_ms, p0.ev_a, p0.ev_b));
        t_prep = a_ms;
        t_tower = 0;
        for (int i = 0; i < np; ++i) {   // to the last card's end (each card's own clock, from its own start)
            CK(cudaSetDevice(parts[i].dev));
            CK(cudaEventElapsedTime(&b_ms, parts[i].ev_b, parts[i].ev_c));
            t_tower = std::max(t_tower, (double) b_ms);
        }
        return true;
    }

    // a picture file's bytes (PNG or JPEG) read to pixels, on any thread (a JPEG stays as it is when the card decodes it)
    img::Jpeg jpeg;
    bool jpeg_gpu = std::getenv("AE_JPEG") && std::string(std::getenv("AE_JPEG")) == "gpu";
    Raw read(const uint8_t* data, size_t n) const {
        Raw r;
        const auto t0 = std::chrono::steady_clock::now();
        const img::Fmt f = img::sniff(data, n);
        bool ok = false;
        if (f == img::F_PNG) ok = img::png_decode(data, n, r.rgb, r.w, r.h, r.err);
        else if (f == img::F_JPEG && !jpeg_gpu) ok = img::jpeg_decode_cpu(data, n, r.rgb, r.w, r.h, r.err);
        else if (f == img::F_JPEG) { r.file.assign(data, data + n); ok = true; }
        else r.err = "the picture is neither PNG nor JPEG";
        if (!ok && r.err.empty()) r.err = "the picture could not be read";
        r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return r;
    }
    double t_decode = 0;
    int last_w = 0, last_h = 0;
    // pictures that were read (see read) to their tokens in out_h (see encode); false with `err` when it cannot be done
    bool see(Raw& a, Raw* b, int& nx, int& ny, std::string& err) {
        int dev0 = 0;
        cudaGetDevice(&dev0);
        cudaSetDevice(card);
        bool ok = true;
        for (Raw* r : {&a, b})
            if (ok && r && !r->file.empty()) {
                if (!jpeg.init()) { err = "nvJPEG could not start"; ok = false; }
                else if (!jpeg.info(r->file.data(), r->file.size(), r->w, r->h)) { err = "the JPEG could not be read"; ok = false; }
            }
        if (ok) ok = encode(a, b, nx, ny, err);
        t_decode = a.ms + (b ? b->ms : 0);
        last_w = a.w;
        last_h = a.h;
        cudaSetDevice(dev0);
        return ok;
    }
    bool encode_file(const uint8_t* data, size_t n, int& nx, int& ny, std::string& err) {
        Raw r = read(data, n);
        return see(r, nullptr, nx, ny, err);
    }
};

}  // namespace vis
}  // namespace ae
