// autumn-engine: the layers of the dense Qwen3.5 models (GGUF architecture qwen35), as kernels.
//
// What a layer does (llama.cpp src/models/qwen35.cpp is the reference):
//   x += mixer(rms(x) * w1);  x += down(silu(gate y) * (up y)) with y = rms(x) * w2
//   mixer, three layers of four: gated DeltaNet.  qkv = conv over the last 4 tokens, then silu; q and k of length 1 a head;
//     the state S of a head decays, learns v and is read with q; the reading is RMS-normed, times silu(z)
//   mixer, every fourth layer: attention (GQA, RMS-normed q and k, M-RoPE), times sigmoid(gate)
//
// One set of kernels for any number of tokens: the weights are fp16 rows (exact for the BF16 files' values in fp16's
// range), a matrix product takes fp16 inputs on the tensor cores and sums in fp32, so a token gives the same numbers
// whether it is read in a prompt or generated.  Up to 32 tokens the weights go straight from memory into the products
// (k_mul_few: limited by the memory only); more go through the picture reader's tiled product (vis::k_gemm).
#pragma once
#include "tc.cuh"
#include "vision.cuh"

#include <cuda_fp16.h>

namespace q35 {

using tc::cp16;
using tc::cp_commit;
using tc::cp_wait;
using tc::ldsm4;
using tc::mma;
using ae::vis::ldsm4t;
using ae::vis::pack_h2;

__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

// a sum over the block's threads (whole warps); every thread gets the same bits
static __device__ float sum_block(float v) {
    __shared__ float sh[32];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int nw = (int) (blockDim.x >> 5);
    if (nw == 1) return v;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < nw; ++i) r += sh[i];
    return r;
}

// ---- norms, the gated unit, the rope's angles ----------------------------------------------------------------------

// a block a row: y = x / sqrt(mean x^2 + eps) * w, as fp16
static __global__ void k_rms16(const float* __restrict__ x, const float* __restrict__ w, __half* __restrict__ y, int E, float eps) {
    const float4* xr = reinterpret_cast<const float4*>(x + (size_t) blockIdx.x * E);
    const float4* wr = reinterpret_cast<const float4*>(w);
    float ss = 0.f;
    for (int i = threadIdx.x; i < E / 4; i += blockDim.x) { const float4 v = xr[i]; ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w; }
    const float r = 1.f / sqrtf(sum_block(ss) / (float) E + eps);
    __half2* yr = reinterpret_cast<__half2*>(y + (size_t) blockIdx.x * E);
    for (int i = threadIdx.x; i < E / 4; i += blockDim.x) {
        const float4 v = xr[i], g = wr[i];
        yr[2 * i] = __floats2half2_rn(v.x * r * g.x, v.y * r * g.y);
        yr[2 * i + 1] = __floats2half2_rn(v.z * r * g.z, v.w * r * g.w);
    }
}

// h = silu(gate) * up; gu holds both, F values each a row
static __global__ void k_glu(const __half* __restrict__ gu, __half* __restrict__ h, int F) {
    const int t = blockIdx.y, i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i >= F) return;
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(gu + (size_t) t * 2 * F + i));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(gu + (size_t) t * 2 * F + F + i));
    *reinterpret_cast<__half2*>(h + (size_t) t * F + i) = __floats2half2_rn(silu(a.x) * b.x, silu(a.y) * b.y);
}

// cos and sin of every row's pairs: pair i turns by component i % 3 of the row's position (t, h, w) (M-RoPE, interleaved)
static __global__ void k_rope_cs(const int* __restrict__ pos, const float* __restrict__ inv, float2* __restrict__ cs, int n, int pairs) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n * pairs) return;
    const int t = id / pairs, i = id % pairs;
    float s, c;
    sincosf((float) pos[t * 3 + i % 3] * inv[i], &s, &c);
    cs[id] = make_float2(c, s);
}

// ---- matrix products of a few tokens -------------------------------------------------------------------------------

struct Mul {
    const __half* W;   // R rows of K (a multiple of 256), without gaps
    int R, K;
    const __half* X;   // n rows
    int ldx;
    void* Y;           // Y[token][row]
    int ldy, n;
};
// A block takes 32 rows of the weights: a warp 16 of them and a quarter of the columns.  Each lane reads whole 16-byte
// pieces of its two rows (the columns of a product's step are 64 apart from lane to lane: the order of a sum's terms is
// free).  EPI: vis::EP_F32 (Y = the product), EP_RES (Y += it, fp32), EP_F16.  NT: tiles of 8 tokens.
template <int NT, int EPI>
static __global__ void __launch_bounds__(256) k_mul_few(Mul a) {
    __shared__ float sm[4][32][NT * 8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, rg = warp >> 2, sg = warp & 3;
    const int r0 = blockIdx.x * 32, ra = r0 + rg * 16 + g, rb = ra + 8, nb = a.K / 256;
    const __half* pa = a.W + (size_t) (ra < a.R ? ra : 0) * a.K + 64 * t;
    const __half* pb = a.W + (size_t) (rb < a.R ? rb : 0) * a.K + 64 * t;
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    for (int b = nb * sg / 4; b < nb * (sg + 1) / 4; ++b) {
        uint4 wa[8], wb[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            wa[i] = __ldg(reinterpret_cast<const uint4*>(pa + b * 256) + i);
            wb[i] = __ldg(reinterpret_cast<const uint4*>(pb + b * 256) + i);
        }
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int tok = j * 8 + g;
            const uint4* px = reinterpret_cast<const uint4*>(a.X + (size_t) (tok < a.n ? tok : 0) * a.ldx + b * 256 + 64 * t);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint4 x = __ldg(px + i);
                const unsigned f0[4] = {wa[i].x, wb[i].x, wa[i].y, wb[i].y}, f1[4] = {wa[i].z, wb[i].z, wa[i].w, wb[i].w};
                mma(acc[j], f0, x.x, x.y);
                mma(acc[j], f1, x.z, x.w);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        sm[sg][rg * 16 + g][j * 8 + 2 * t] = acc[j][0];
        sm[sg][rg * 16 + g][j * 8 + 2 * t + 1] = acc[j][1];
        sm[sg][rg * 16 + g + 8][j * 8 + 2 * t] = acc[j][2];
        sm[sg][rg * 16 + g + 8][j * 8 + 2 * t + 1] = acc[j][3];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 32 * a.n; i += 256) {
        const int r = i & 31, tok = i >> 5;
        if (r0 + r >= a.R) continue;
        const float v = (sm[0][r][tok] + sm[1][r][tok]) + (sm[2][r][tok] + sm[3][r][tok]);
        const size_t at = (size_t) tok * a.ldy + r0 + r;
        if constexpr (EPI == ae::vis::EP_RES) reinterpret_cast<float*>(a.Y)[at] += v;
        else if constexpr (EPI == ae::vis::EP_F16) reinterpret_cast<__half*>(a.Y)[at] = __float2half_rn(v);
        else reinterpret_cast<float*>(a.Y)[at] = v;
    }
}

// ---- gated DeltaNet -------------------------------------------------------------------------------------------------
// A layer's inputs come from one product with the merged matrix [qkv | z | beta | alpha]: Y[token][...].  Heads of 128.

struct Gdn {
    const float* Y;                    // n rows of ldy: q (nk heads), k (nk), v (nv), z (nv), beta (nv), alpha (nv)
    int ldy, n, nk, nv;
    const float *cw, *dt, *A, *norm;   // the conv's weights [channel][4], the decay's bias and factor, the output norm
    float* ring;                       // the last 3 tokens' qkv, the oldest first
    float *q, *k, *v, *g, *b, *o;      // [token][head][128]; the decay and beta [token][head]
    float* state;                      // [nv][128 values][128 keys]
    float* save;                       // null, or room for the state after each of the n tokens
    float* rows;                       // null, or room for the ring and the n tokens' qkv after it
    __half* out;                       // [token][nv * 128]
    float eps;
};

// the conv, silu, the norms of q and k, beta and the decay: a block a head and 8 tokens
static __global__ void k_gdn_in(Gdn a) {
    const int h = blockIdx.x, i = threadIdx.x, ch = (2 * a.nk + a.nv) * 128;
    for (int t = blockIdx.y * 8; t < min(a.n, (int) blockIdx.y * 8 + 8); ++t) {
        const auto chan = [&](int c) {
            float acc = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int s = t + j - 3;
                acc += a.cw[(size_t) c * 4 + j] * (s < 0 ? a.ring[(size_t) (s + 3) * ch + c] : a.Y[(size_t) s * a.ldy + c]);
            }
            return silu(acc);
        };
        if (h < a.nk) {
            const float q = chan(h * 128 + i), k = chan((a.nk + h) * 128 + i);
            const float sq = sum_block(q * q), sk = sum_block(k * k);
            const size_t at = ((size_t) t * a.nk + h) * 128 + i;
            a.q[at] = q / sqrtf(sq + a.eps);
            a.k[at] = k / sqrtf(sk + a.eps);
        }
        if (h < a.nv) {
            a.v[((size_t) t * a.nv + h) * 128 + i] = chan((2 * a.nk + h) * 128 + i);
            if (i == 0) {
                const float* y = a.Y + (size_t) t * a.ldy + ch + a.nv * 128;
                const float al = y[a.nv + h] + a.dt[h];
                a.b[(size_t) t * a.nv + h] = sigmoid(y[h]);
                a.g[(size_t) t * a.nv + h] = expf((al > 20.f ? al : log1pf(expf(al))) * a.A[h]);
            }
        }
    }
}

// The recurrence.  Per value head h (key head h % nk) and token: u = S^T k; d = beta (v - g u); S = g S + k d^T;
// out = S^T q / sqrt(128).  Tokens come one after the other, so what counts is how long each takes: every column of S
// evolves on its own, a lane keeps 16 rows of one column in registers, and a head's columns are spread over 4 blocks.
// The inputs are fetched 32 tokens at a time into shared memory.
constexpr int GD_LANES = 8, GD_ROWS = 128 / GD_LANES, GD_COLS = 32, GD_PARTS = 128 / GD_COLS, GD_WIN = 32;
__device__ __forceinline__ float gd_dot(const float* a, const float* b) {
    float x = 0.f, y = 0.f;   // two sums side by side: half the wait for each other's result
#pragma unroll
    for (int r = 0; r < GD_ROWS; r += 2) { x += a[r] * b[r]; y += a[r + 1] * b[r + 1]; }
    x += y;
#pragma unroll
    for (int o = GD_LANES / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}
static __global__ void __launch_bounds__(256) k_gdn_run(Gdn a) {
    __shared__ __align__(16) float sk[GD_WIN][128], sq[GD_WIN][128], sv[GD_WIN][GD_COLS];
    __shared__ float sg[GD_WIN], sb[GD_WIN];
    const int h = blockIdx.x / GD_PARTS, part = blockIdx.x % GD_PARTS, kh = h % a.nk, tid = threadIdx.x, lane = tid & 31;
    const int lic = lane % GD_LANES, col = (tid >> 5) * 4 + lane / GD_LANES;
    const size_t head = (size_t) 128 * 128, all = a.nv * head;
    float* mine = a.state + h * head + (size_t) (part * GD_COLS + col) * 128 + lic;
    const float scale = 1.f / sqrtf(128.f);
    float s[GD_ROWS];
#pragma unroll
    for (int r = 0; r < GD_ROWS; ++r) s[r] = mine[r * GD_LANES];
    for (int t0 = 0; t0 < a.n; t0 += GD_WIN) {
        const int n = min(GD_WIN, a.n - t0);
        __syncthreads();
        for (int i = tid; i < n * 128; i += 256) {
            const size_t at = ((size_t) (t0 + i / 128) * a.nk + kh) * 128 + i % 128;
            sk[i / 128][i % 128] = a.k[at];
            sq[i / 128][i % 128] = a.q[at];
        }
        for (int i = tid; i < n * GD_COLS; i += 256)
            sv[i / GD_COLS][i % GD_COLS] = a.v[((size_t) (t0 + i / GD_COLS) * a.nv + h) * 128 + part * GD_COLS + i % GD_COLS];
        if (tid < n) { sg[tid] = a.g[(size_t) (t0 + tid) * a.nv + h]; sb[tid] = a.b[(size_t) (t0 + tid) * a.nv + h]; }
        __syncthreads();
        for (int i = 0; i < n; ++i) {
            float k[GD_ROWS], q[GD_ROWS];
#pragma unroll
            for (int r = 0; r < GD_ROWS; ++r) { k[r] = sk[i][r * GD_LANES + lic]; q[r] = sq[i][r * GD_LANES + lic]; }
            const float g = sg[i], d = (sv[i][col] - g * gd_dot(s, k)) * sb[i];
#pragma unroll
            for (int r = 0; r < GD_ROWS; ++r) s[r] = g * s[r] + k[r] * d;
            const float o = gd_dot(s, q);
            if (lic == 0) a.o[((size_t) (t0 + i) * a.nv + h) * 128 + part * GD_COLS + col] = o * scale;
            if (a.save) {
                float* to = a.save + (t0 + i) * all + (mine - a.state);
#pragma unroll
                for (int r = 0; r < GD_ROWS; ++r) to[r * GD_LANES] = s[r];
            }
        }
    }
#pragma unroll
    for (int r = 0; r < GD_ROWS; ++r) mine[r * GD_LANES] = s[r];
}

// what was read: RMS-normed a head, times the norm's weight and silu(z); the first blocks also bring the ring on
static __global__ void k_gdn_out(Gdn a) {
    const int h = blockIdx.x, i = threadIdx.x, ch = (2 * a.nk + a.nv) * 128;
    if (blockIdx.y == 0) {
        const auto keep = [&](int c) {
            if (a.rows) {
#pragma unroll
                for (int j = 0; j < 3; ++j) a.rows[(size_t) j * ch + c] = a.ring[(size_t) j * ch + c];
                for (int s = 0; s < a.n; ++s) a.rows[(size_t) (s + 3) * ch + c] = a.Y[(size_t) s * a.ldy + c];
            }
#pragma unroll
            for (int j = 0; j < 3; ++j) {   // (n below 3: an older row moves down, never over one still needed)
                const int s = a.n + j - 3;
                a.ring[(size_t) j * ch + c] = s < 0 ? a.ring[(size_t) (s + 3) * ch + c] : a.Y[(size_t) s * a.ldy + c];
            }
        };
        if (h < a.nk) { keep(h * 128 + i); keep((a.nk + h) * 128 + i); }
        if (h < a.nv) keep((2 * a.nk + h) * 128 + i);
    }
    if (h >= a.nv) return;
    for (int t = blockIdx.y * 8; t < min(a.n, (int) blockIdx.y * 8 + 8); ++t) {
        const float o = a.o[((size_t) t * a.nv + h) * 128 + i];
        const float r = 1.f / sqrtf(sum_block(o * o) / 128.f + a.eps);
        a.out[((size_t) t * a.nv + h) * 128 + i] = __float2half_rn(o * r * a.norm[i] * silu(a.Y[(size_t) t * a.ldy + ch + h * 128 + i]));
    }
}

// ---- attention ------------------------------------------------------------------------------------------------------
// Heads of 256.  Y holds, for each token: [q | gate] of every head (512 values each), k and v of every kv head (256 each).
// The queries of the `ratio` heads that share a kv head are rows of one matrix: row = token * ratio + head within them.

struct Att {
    const float* Y;
    int ldy, n, nh, nkv, ratio, p0;      // p0: the first token's cell
    const float *qw, *kw;                // the norms' weights
    const float2* cs;
    int pairs;
    __half* Q;                           // [kv head][n * ratio][256]
    __half *K, *V;                       // the sequence's cells: [kv head][cell][256], kv heads `far` halves apart
    size_t far;
    __half* out;                         // [token][head * 256]
    float* part;                         // [kv head][row][segment][258]: sums, maximum, total
    int nseg, seg;                       // the keys in nseg segments of seg cells (nseg 0: whole)
    float eps, sl2;                      // sl2: log2(e) / sqrt(256)
};

// q and k normed and turned, v as it is: a block a head's 8 tokens
static __global__ void k_att_in(Att a) {
    __shared__ float y[256];
    const int what = blockIdx.x, half = a.pairs, i0 = threadIdx.x;
    for (int t = blockIdx.y * 8; t < min(a.n, (int) blockIdx.y * 8 + 8); ++t) {
        const float* row = a.Y + (size_t) t * a.ldy;
        if (what >= a.nh + a.nkv) {
            const int h = what - a.nh - a.nkv;
            const float* x = row + a.nh * 512 + a.nkv * 256 + h * 256;
            __half* d = a.V + h * a.far + (size_t) (a.p0 + t) * 256;
            for (int i = i0; i < 256; i += blockDim.x) d[i] = __float2half_rn(x[i]);
            continue;
        }
        const bool is_q = what < a.nh;
        const float* x = is_q ? row + what * 512 : row + a.nh * 512 + (what - a.nh) * 256;
        const float* w = is_q ? a.qw : a.kw;
        __half* d = is_q ? a.Q + ((size_t) (what / a.ratio) * a.n * a.ratio + (size_t) t * a.ratio + what % a.ratio) * 256
                         : a.K + (what - a.nh) * a.far + (size_t) (a.p0 + t) * 256;
        float ss = 0.f;
        for (int i = i0; i < 256; i += blockDim.x) ss += x[i] * x[i];
        const float r = 1.f / sqrtf(sum_block(ss) / 256.f + a.eps);
        for (int i = i0; i < 256; i += blockDim.x) y[i] = x[i] * r * w[i];
        __syncthreads();
        for (int i = i0; i < 256; i += blockDim.x) {
            float v = y[i];
            if (i < 2 * half) {
                const float2 c = a.cs[(size_t) t * half + (i < half ? i : i - half)];
                v = i < half ? y[i] * c.x - y[i + half] * c.y : y[i - half] * c.y + y[i] * c.x;
            }
            d[i] = __float2half_rn(v);
        }
        __syncthreads();
    }
}

// Flash-style on the tensor cores: a block takes up to 128 query rows (16 a warp) of one kv head and passes over the
// keys 32 at a time; scores, softmax and sums in fp32.  One tile of keys and one of values wait in shared memory: the
// next keys come in while the values are used, and the other way round.  PART: the block takes one segment of the keys
// and leaves its sums (k_att_join puts them together): for few queries, which would leave most of the card idle.
constexpr int KT = 32, QT = 128;
constexpr float P_UP = 1024.f;   // the probabilities times this in fp16: small ones keep their bits
template <bool PART>
static __global__ void __launch_bounds__(256, 1) k_att(Att a) {
    extern __shared__ __align__(16) __half mem[];
    const int nth = blockDim.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int tile = PART ? blockIdx.x / a.nseg : blockIdx.x, sgm = PART ? blockIdx.x % a.nseg : 0, kvh = blockIdx.y;
    const int R = (nth >> 5) * 16, q0 = tile * QT, rows = a.n * a.ratio, have_q = min(R, rows - q0);
    __half *sQ = mem, *sK = sQ + R * 256, *sV = sK + KT * 256;
    // a row sees the cells up to its own token's
    const int most = a.p0 + (q0 + have_q - 1) / a.ratio + 1, least = a.p0 + q0 / a.ratio + 1;
    const int k_lo = PART ? sgm * a.seg : 0, k_hi = PART ? min(most, k_lo + a.seg) : most;
    const int row[2] = {q0 + warp * 16 + g, q0 + warp * 16 + g + 8};
    const int lim[2] = {a.p0 + row[0] / a.ratio + 1, a.p0 + row[1] / a.ratio + 1};
    // rows of 512 bytes; a row's 16-byte pieces are shifted around so that 8 rows are read without conflicts
    const auto load = [&](__half* s, const __half* from, int nr, int have) {
        for (int id = tid; id < nr * 32; id += nth) {
            const int r = id >> 5, c = id & 31;
            cp16(s + r * 256 + ((c ^ (r & 7)) << 3), from + (size_t) (r < have ? r : 0) * 256 + c * 8, r < have);
        }
    };
    const auto at = [](const __half* s, int r, int c) { return s + r * 256 + ((c ^ (r & 7)) << 3); };

    float o[32][4], mx[2] = {-1e30f, -1e30f}, l[2] = {0.f, 0.f};
#pragma unroll
    for (int d = 0; d < 32; ++d) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.f;
    const int t0 = k_lo / KT, t1 = (k_hi + KT - 1) / KT;
    const __half *Kh = a.K + kvh * a.far, *Vh = a.V + kvh * a.far;
    if (t0 < t1) {
        load(sQ, a.Q + ((size_t) kvh * rows + q0) * 256, R, have_q);
        load(sK, Kh + (size_t) t0 * KT * 256, KT, k_hi - t0 * KT);
        cp_commit();
    }
    for (int kt = t0; kt < t1; ++kt) {
        load(sV, Vh + (size_t) kt * KT * 256, KT, k_hi - kt * KT);
        cp_commit();
        cp_wait<1>();
        __syncthreads();
        float sc[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            unsigned qa[4];
            ldsm4(qa, at(sQ, warp * 16 + (lane & 15), s * 2 + (lane >> 4)));
#pragma unroll
            for (int jp = 0; jp < 2; ++jp) {
                unsigned r[4];
                ldsm4(r, at(sK, jp * 16 + (lane & 7) + ((lane >> 4) << 3), s * 2 + ((lane >> 3) & 1)));
                mma(sc[2 * jp], qa, r[0], r[1]);
                mma(sc[2 * jp + 1], qa, r[2], r[3]);
            }
        }
        if ((kt + 1) * KT > least || (kt + 1) * KT > k_hi) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int key = kt * KT + j * 8 + 2 * t + (e & 1);
                    if (key >= lim[e >> 1] || key >= k_hi) sc[j][e] = -INFINITY;
                }
        }
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            float tm = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) tm = fmaxf(tm, fmaxf(sc[j][2 * hh], sc[j][2 * hh + 1]));
            tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 1));
            tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 2));
            const float mn = fmaxf(mx[hh], tm * a.sl2), al = exp2f(mx[hh] - mn);
            mx[hh] = mn;
            float rs = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float p0 = exp2f(fmaf(sc[j][2 * hh], a.sl2, -mn)), p1 = exp2f(fmaf(sc[j][2 * hh + 1], a.sl2, -mn));
                sc[j][2 * hh] = p0 * P_UP;
                sc[j][2 * hh + 1] = p1 * P_UP;
                rs += p0 + p1;
            }
            l[hh] = l[hh] * al + rs;
#pragma unroll
            for (int d = 0; d < 32; ++d) { o[d][2 * hh] *= al; o[d][2 * hh + 1] *= al; }
        }
        cp_wait<0>();
        __syncthreads();   // the values are in, and every warp is done with the keys
        if (kt + 1 < t1) { load(sK, Kh + (size_t) (kt + 1) * KT * 256, KT, k_hi - (kt + 1) * KT); cp_commit(); }
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const unsigned pa[4] = {pack_h2(sc[2 * kk][0], sc[2 * kk][1]), pack_h2(sc[2 * kk][2], sc[2 * kk][3]),
                                    pack_h2(sc[2 * kk + 1][0], sc[2 * kk + 1][1]), pack_h2(sc[2 * kk + 1][2], sc[2 * kk + 1][3])};
#pragma unroll
            for (int dp = 0; dp < 16; ++dp) {
                unsigned r[4];
                ldsm4t(r, at(sV, kk * 16 + (lane & 7) + (((lane >> 3) & 1) << 3), dp * 2 + (lane >> 4)));
                mma(o[2 * dp], pa, r[0], r[1]);
                mma(o[2 * dp + 1], pa, r[2], r[3]);
            }
        }
        __syncthreads();
    }
    if (t0 < t1) cp_wait<0>();
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        float s = l[hh];
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        const int r = row[hh];
        if (r >= rows) continue;
        if constexpr (PART) {
            float* to = a.part + (((size_t) kvh * rows + r) * a.nseg + sgm) * 258;
#pragma unroll
            for (int d = 0; d < 32; ++d) { to[d * 8 + 2 * t] = o[d][2 * hh]; to[d * 8 + 2 * t + 1] = o[d][2 * hh + 1]; }
            if (t == 0) { to[256] = mx[hh]; to[257] = s; }
        } else {
            const int tok = r / a.ratio, h = kvh * a.ratio + r % a.ratio;
            const float* gate = a.Y + (size_t) tok * a.ldy + h * 512 + 256;
            __half* to = a.out + ((size_t) tok * a.nh + h) * 256;
            const float inv = 1.f / (s * P_UP);
#pragma unroll
            for (int d = 0; d < 32; ++d) {
                const int e = d * 8 + 2 * t;
                *reinterpret_cast<__half2*>(to + e) = __floats2half2_rn(o[d][2 * hh] * inv * sigmoid(gate[e]), o[d][2 * hh + 1] * inv * sigmoid(gate[e + 1]));
            }
        }
    }
}
constexpr int att_shared(int warps) { return (warps * 16 + 2 * KT) * 512; }

// the segments of a row put together, times the gate: a block a row
static __global__ void k_att_join(Att a) {
    const int r = blockIdx.x, kvh = blockIdx.y, tok = r / a.ratio, h = kvh * a.ratio + r % a.ratio;
    const float* p = a.part + ((size_t) kvh * a.n * a.ratio + r) * a.nseg * 258;
    float M = -INFINITY, L = 0.f;
    for (int s = 0; s < a.nseg; ++s) M = fmaxf(M, p[(size_t) s * 258 + 256]);
    for (int s = 0; s < a.nseg; ++s) L += p[(size_t) s * 258 + 257] * exp2f(p[(size_t) s * 258 + 256] - M);
    const float inv = 1.f / (L * P_UP);
    const float* gate = a.Y + (size_t) tok * a.ldy + h * 512 + 256;
    for (int d = threadIdx.x; d < 256; d += blockDim.x) {
        float v = 0.f;
        for (int s = 0; s < a.nseg; ++s) v += p[(size_t) s * 258 + d] * exp2f(p[(size_t) s * 258 + 256] - M);
        a.out[((size_t) tok * a.nh + h) * 256 + d] = __float2half_rn(v * inv * sigmoid(gate[d]));
    }
}

}  // namespace q35
