// Tensor-core GEMMs for the layer-split prefill (sm_86: mma.sync m16n8k16, fp16 inputs, fp32 accumulation).
//
// Y[o][r] = sum_k W[r][k] X[i][k].  X: fp16 rows.  W: fp16 rows (the BF16 matrices, converted when the copy is made:
// exact for every value in fp16's range) or Q8_0 (int8 rows + one fp16 scale per 32 columns, the cards' layout).  A Q8
// tile's int8 values are made fp16 in registers (exact) and each 32-column block's scale is applied in fp32: the
// accumulators are kept in units of the current block's scale and rescaled by d_prev / d_cur at each block, then
// multiplied by the last scale at the end.  A zero scale is taken as 1, so a block with a zero scale must have zero
// quants (the RAM copy zeroes them: the model files hold such blocks with nonzero quants).
//
// Dense: one matrix, the first n tokens.  Grouped (the experts): G matrices, matrix z takes cnt[z] items from off[z] of
// `list`; an item reads X row list[it] / xdiv and writes Y row list[it]; the blocks' token tiles are numbered by tstart
// (prefix sums of ceil(cnt / BN)), tstart[G] the total.
#pragma once
#include <cuda_fp16.h>
#include <cstdint>

namespace tc {

constexpr int BM = 128, BK = 32, ST = 3;

struct Args {
    const uint8_t* w = nullptr;               // dense: the matrix
    const __half* d = nullptr;
    const uint8_t* const* wz = nullptr;       // grouped: per matrix
    const __half* const* dz = nullptr;
    int R = 0, K = 0;
    const __half* X = nullptr;
    int x_ld = 0;
    float* Y = nullptr;
    int y_ld = 0;
    const int* nbp = nullptr;                 // dense: the token count on the card (or n_static)
    int n_static = 0;
    const int *cnt = nullptr, *off = nullptr, *tstart = nullptr;
    int G = 0;
    const int* list = nullptr;
    int xdiv = 1;
    bool ypack = false;                       // with a list: the results one after the other (item off[z] + i), not where the list says
};

__device__ __forceinline__ void cp16(void* dst, const void* src, bool pred) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(dst);
    const int n = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(src), "r"(n));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void ldsm4(unsigned* r, const void* p) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void mma(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// two int8 (the low 16 bits) as a half2, exactly: (u + 1024) - 1152 with u = q + 128
__device__ __forceinline__ unsigned i8x2_h2(unsigned v) {
    const unsigned h = __byte_perm(v ^ 0x8080u, 0x64u, 0x4140);
    unsigned r;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(h), "r"(0x64806480u));
    return r;
}
// 64-byte smem rows (32 halves) in 16-byte chunks, the chunk index swizzled so ldmatrix reads 8 rows without conflicts
__device__ __forceinline__ int sw64(int row, int chunk) { return row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4); }

template <int WT>
__host__ __device__ constexpr int a_bytes() { return WT == 4 ? BM * 64 : BM * 48; }   // Q8 rows: 32 bytes + 16 of padding
template <int BN>
__host__ __device__ constexpr int b_bytes() { return BN * 64; }
template <int WT, int BN>
__host__ __device__ constexpr int smem_bytes() { return ST * (a_bytes<WT>() + b_bytes<BN>()); }

// WT: 2 = Q8 (W_Q8), 4 = fp16 rows (W_F16), 5 = int8 rows with a scale for every 16 columns (W_Q6H, unpacked Q6_K).  8 warps: 2 along the rows (64 each) x 4 along the tokens (BN / 4 each).
template <int WT, int BN>
__global__ void __launch_bounds__(256, 2) gemm_tc(Args a) {
    constexpr int WN = BN / 4, MT = 4, NT = WN / 8;
    constexpr int AB = a_bytes<WT>(), BB = b_bytes<BN>();
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* sA = smem;
    uint8_t* sB = smem + ST * AB;

    int z = 0, n, t0, base = 0;
    if (a.G == 0) {
        n = a.nbp ? *a.nbp : a.n_static;
        t0 = blockIdx.y * BN;
        if (t0 >= n) return;
    } else {
        const int by = blockIdx.y;
        if (by >= a.tstart[a.G]) return;
        int lo = 0, hi = a.G - 1;
        while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (a.tstart[mid] <= by) lo = mid; else hi = mid - 1; }
        z = lo; n = a.cnt[z]; t0 = (by - a.tstart[z]) * BN; base = a.off[z];
    }
    const uint8_t* W = a.G ? a.wz[z] : a.w;
    const __half* D = a.G ? a.dz[z] : a.d;
    const int R = a.R, K = a.K, nk = K / BK, r0 = blockIdx.x * BM;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wr = warp >> 2, wc = warp & 3;
    const int g = lane >> 2, t = lane & 3;

    // this thread's token rows of X for the B tiles (BN x 4 chunks a stage)
    constexpr int BPT = BN * 4 / 256;
    const __half* xs[BPT];
    bool xv[BPT];
    int bdst[BPT];
#pragma unroll
    for (int q = 0; q < BPT; ++q) {
        const int id = tid + q * 256, j = id >> 2, c = id & 3;
        const int it = t0 + j;
        xv[q] = it < n;
        int row = 0;
        if (xv[q]) row = a.list ? a.list[base + it] / a.xdiv : (a.G ? base + it : it);
        xs[q] = a.X + (size_t) row * a.x_ld + c * 8;
        bdst[q] = sw64(j, c);
    }
    auto load = [&](int slot, int kb) {
        const int k0 = kb * BK;
        uint8_t* A = sA + slot * AB;
        uint8_t* B = sB + slot * BB;
        if constexpr (WT != 4) {
            const int row = tid >> 1, c = tid & 1, rr = r0 + row;
            cp16(A + row * 48 + c * 16, W + (size_t) (rr < R ? rr : 0) * K + k0 + c * 16, rr < R);
        } else {
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int id = tid + q * 256, row = id >> 2, c = id & 3, rr = r0 + row;
                cp16(A + sw64(row, c), W + ((size_t) (rr < R ? rr : 0) * K + k0 + c * 8) * 2, rr < R);
            }
        }
#pragma unroll
        for (int q = 0; q < BPT; ++q) cp16(B + bdst[q], xs[q] + k0, xv[q]);
    };

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;
    // Q8, Q6: this thread's 8 rows (rows g and g+8 of each m16 tile), their current scale and the next block's
    constexpr int SPB = WT == 5 ? 2 : 1;      // scales a 32-column block
    float dcur[MT][2], dnext[MT][2];
    const __half* drow[MT][2];
    if constexpr (WT != 4) {
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                int rr = r0 + wr * 64 + i * 16 + g + hh * 8;
                if (rr >= R) rr = R - 1;
                drow[i][hh] = D + (size_t) rr * (nk * SPB);
                dcur[i][hh] = 1.f;
                dnext[i][hh] = __half2float(drow[i][hh][0]);
            }
    }

#pragma unroll
    for (int s = 0; s < ST - 1; ++s) { if (s < nk) load(s, s); cp_commit(); }

    for (int kb = 0; kb < nk; ++kb) {
        cp_wait<ST - 2>();
        __syncthreads();
        { const int nx = kb + ST - 1; if (nx < nk) load(nx % ST, nx); cp_commit(); }
        const int slot = kb % ST;
        const uint8_t* A = sA + slot * AB;
        const uint8_t* B = sB + slot * BB;
        // the accumulators into units of this block's scale; the next block's scales fetched for later
        auto rescale = [&](int next) {
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    float dn = dnext[i][hh];
                    if (dn == 0.f) dn = 1.f;
                    const float r = __fdividef(dcur[i][hh], dn);
                    dcur[i][hh] = dn;
#pragma unroll
                    for (int j = 0; j < NT; ++j) { acc[i][j][2 * hh] *= r; acc[i][j][2 * hh + 1] *= r; }
                    if (next < nk * SPB) dnext[i][hh] = __half2float(drow[i][hh][next]);
                }
        };
        if constexpr (WT == 2) rescale(kb + 1);
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            if constexpr (WT == 5) rescale(2 * kb + kk + 1);
            unsigned af[MT][4];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                if constexpr (WT != 4) {
                    const uint8_t* p = A + (wr * 64 + i * 16 + g) * 48 + kk * 16 + 2 * t;
                    af[i][0] = i8x2_h2(*reinterpret_cast<const unsigned short*>(p));
                    af[i][1] = i8x2_h2(*reinterpret_cast<const unsigned short*>(p + 8 * 48));
                    af[i][2] = i8x2_h2(*reinterpret_cast<const unsigned short*>(p + 8));
                    af[i][3] = i8x2_h2(*reinterpret_cast<const unsigned short*>(p + 8 * 48 + 8));
                } else {
                    const int row = wr * 64 + i * 16 + (lane & 15), c = kk * 2 + (lane >> 4);
                    ldsm4(af[i], A + sw64(row, c));
                }
            }
            unsigned bf[NT][2];
#pragma unroll
            for (int jp = 0; jp < NT / 2; ++jp) {
                const int tok = wc * WN + jp * 16 + (lane & 7) + ((lane >> 4) << 3), c = kk * 2 + ((lane >> 3) & 1);
                unsigned r[4];
                ldsm4(r, B + sw64(tok, c));
                bf[2 * jp][0] = r[0]; bf[2 * jp][1] = r[1]; bf[2 * jp + 1][0] = r[2]; bf[2 * jp + 1][1] = r[3];
            }
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int j = 0; j < NT; ++j) mma(acc[i][j], af[i], bf[j][0], bf[j][1]);
        }
    }
    cp_wait<0>();

    // out: rows r (g, g+8 of each m16 tile), tokens 2t, 2t+1 of each n8 tile
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int it = t0 + wc * WN + j * 8 + 2 * t + e;
            if (it >= n) continue;
            const int orow = a.list && !a.ypack ? a.list[base + it] : (a.G ? base + it : it);
            float* y = a.Y + (size_t) orow * a.y_ld;
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const int r = r0 + wr * 64 + i * 16 + g + hh * 8;
                    if (r >= R) continue;
                    float v = acc[i][j][2 * hh + e];
                    if constexpr (WT != 4) v *= dcur[i][hh];
                    y[r] = v;
                }
        }
}

// Experts as the model's file has them, into the GEMM's form on the card: n matrices of `rows` rows each, list[z] says
// where matrix z's rows are, where its int8 rows go and where its fp16 scales.  Any grid: the threads share the blocks.
// Q8_0: 34 bytes for 32 columns (a scale, 32 int8): a scale for every 32 columns.  Q6_K: 210 bytes for 256 columns (the low
// 4 bits of two values a byte, the high 2 bits of four, 16 int8 scales, a fp16 one): a scale for every 16, the product of
// the two in fp16.  A block with a zero scale gets zero quants (see above).
struct Unpack { const uint8_t* src; uint8_t* q; __half* d; const __half* ds; };
static __global__ void k_unpack_q8(const Unpack* __restrict__ list, int n, int rows, int cols) {
    const unsigned nb = (unsigned) rows * (cols / 32);   // blocks of 32 a matrix
    // 16 threads a block, two bytes each
    unsigned z = ~0u;
    Unpack u{};
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < (size_t) n * nb * 16; i += (size_t) gridDim.x * blockDim.x) {
        const unsigned at = (unsigned) (i >> 4), k = (unsigned) i & 15, zi = at / nb, b = at - zi * nb;
        if (zi != z) { z = zi; u = list[z]; }
        const uint8_t* s = u.src;
        uint8_t* q = u.q;
        __half* d = u.d;
        const unsigned short sc = *reinterpret_cast<const unsigned short*>(s + (size_t) 34 * b);
        const unsigned short v = *reinterpret_cast<const unsigned short*>(s + (size_t) 34 * b + 2 + 2 * k);
        *reinterpret_cast<unsigned short*>(q + (size_t) 32 * b + 2 * k) = (sc & 0x7fff) ? v : 0;
        if (k == 0) *reinterpret_cast<unsigned short*>(d + b) = sc;
    }
}
// (CARD: Q6_K as the token path keeps it on a card: the matrix's low bits, then its high bits, then its small scales; the
// fp16 ones apart, at ds)
template <bool CARD>
static __global__ void k_unpack_q6(const Unpack* __restrict__ list, int n, int rows, int cols) {
    const unsigned nb = (unsigned) rows * (cols / 256);
    // 32 threads a block of 256: two neighbours of the 32 of a group, in both halves
    unsigned z = ~0u;
    Unpack u{};
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < (size_t) n * nb * 32; i += (size_t) gridDim.x * blockDim.x) {
        const unsigned at = (unsigned) (i >> 5), zi = at / nb, b = at - zi * nb;
        const int half = (int) (i >> 4) & 1, k = (int) i & 15;
        if (zi != z) { z = zi; u = list[z]; }
        const uint8_t* const p = u.src + (size_t) (CARD ? 128 : 210) * b;
        const uint8_t* const ph = CARD ? u.src + (size_t) 128 * nb + (size_t) 64 * b : p + 128;
        const uint8_t* const ps = CARD ? u.src + (size_t) 192 * nb + (size_t) 16 * b : p + 192;
        uint8_t* q = u.q;
        __half* d = u.d;
        const unsigned lo0 = *reinterpret_cast<const unsigned short*>(p + 64 * half + 2 * k), lo1 = *reinterpret_cast<const unsigned short*>(p + 64 * half + 32 + 2 * k);
        const unsigned hi = *reinterpret_cast<const unsigned short*>(ph + 32 * half + 2 * k);
        const float ds = __half2float(CARD ? u.ds[b] : *reinterpret_cast<const __half*>(p + 208));
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const unsigned l = (g & 1) ? lo1 : lo0;
            unsigned v = ((g & 2) ? l >> 4 : l) & 0x0f0fu;
            v |= ((hi >> (2 * g)) & 0x0303u) << 4;
            v = ((v | 0x8080u) - 0x2020u) ^ 0x8080u;   // each byte less 32
            const int sub = 8 * half + 2 * g + (k >> 3);
            const float sc = ds * (float) (int8_t) ps[sub];
            const __half h = __float2half_rn(sc);
            unsigned short hb;
            memcpy(&hb, &h, 2);
            *reinterpret_cast<unsigned short*>(q + (size_t) 256 * b + 128 * half + 32 * g + 2 * k) = (hb & 0x7fff) ? (unsigned short) v : 0;
            if ((k & 7) == 0) d[(size_t) 16 * b + sub] = h;
        }
    }
}

// fp32 rows to fp16 rows for a GEMM's input: plain, silu(x) * x2 (x2 rows like x's), or silu(x * xsilu)
static __global__ void k_to_half(const float* __restrict__ x, int x_ld, const float* __restrict__ x2, float xsilu, __half* __restrict__ out,
                          int o_ld, int K, const int* nbp, int n_static) {
    const int n = nbp ? *nbp : n_static;
    const int tok = blockIdx.y;
    if (tok >= n) return;
    const float* xr = x + (size_t) tok * x_ld;
    const float* x2r = x2 ? x2 + (size_t) tok * x_ld : nullptr;
    __half* o = out + (size_t) tok * o_ld;
    for (int k = (blockIdx.x * blockDim.x + threadIdx.x) * 2; k < K; k += gridDim.x * blockDim.x * 2) {
        float v0 = xr[k], v1 = xr[k + 1];
        if (x2r) { v0 = v0 / (1.f + expf(-v0)) * x2r[k]; v1 = v1 / (1.f + expf(-v1)) * x2r[k + 1]; }
        else if (xsilu != 0.f) { v0 *= xsilu; v1 *= xsilu; v0 = v0 / (1.f + expf(-v0)); v1 = v1 / (1.f + expf(-v1)); }
        *reinterpret_cast<__half2*>(o + k) = __floats2half2_rn(v0, v1);
    }
}

// BF16 to fp16 (on a card, for the benches); *bad counts values that leave fp16's normal range (overflow, or a
// nonzero value below 2^-14)
static __global__ void k_bf16_to_half(const uint16_t* __restrict__ in, __half* __restrict__ out, size_t n, unsigned* bad) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float v = __uint_as_float((unsigned) in[i] << 16);
        const float av = fabsf(v);
        if (bad && (av > 65504.f || (av != 0.f && av < 6.103515625e-05f))) atomicAdd(bad, 1u);
        out[i] = __float2half_rn(v);
    }
}

static __global__ void k_half_to_float(const __half* __restrict__ in, float* __restrict__ out, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) out[i] = __half2float(in[i]);
}

}  // namespace tc
