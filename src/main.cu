// autumn-engine: a Qwen4 (qwen4exp) decode engine core for one PC with three RTX 3060s.
//
//   autumn-engine inspect <model.gguf>             what the model holds, by kind of weight
//   autumn-engine plan    <model.gguf> [ctx]       where every weight and the fp16 KV cache go on the three cards
//   autumn-engine check   <model.gguf>             every kernel against a CPU reference on the model's own weights
//   autumn-engine attn    <model.gguf> [ctx]       attention alone over an fp16 KV cache of ctx positions
//   autumn-engine bench   <model.gguf> [ctx]       one token's weight traffic: one card at a time (what a layer split
//                                                  does) against all three cards at once (tensor + expert parallel,
//                                                  with the in-graph all-reduce), and attention over an fp16 KV cache
#include "base.cuh"
#include "gguf.h"
#include "kernels.cuh"
#include <cuda.h>
#include "tc.cuh"
#include "cpu_dot.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <regex>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <memory>
#include <atomic>
#include <csignal>
#include <functional>
#include <immintrin.h>
#include <dirent.h>
#include <pthread.h>
#include <sched.h>
#include <vector>

using namespace ae;

// pin the calling thread to one CPU core
static void pin_core(int core) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

// a float (or other) buffer that starts on a cache line and owns whole cache lines, so no other data shares them
template <class T>
struct AlignedBuf {
    T* p = nullptr;
    size_t n = 0;
    AlignedBuf() = default;
    explicit AlignedBuf(size_t count) { resize(count); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    ~AlignedBuf() { std::free(p); }
    void resize(size_t count) {
        if (count <= n) return;
        std::free(p);
        const size_t bytes = (count * sizeof(T) + 127) / 64 * 64;   // whole lines, one spare
        p = (T*) std::aligned_alloc(64, bytes);
        std::memset((void*) p, 0, bytes);
        n = count;
    }
    T* data() { return p; }
    const T* data() const { return p; }
    T& operator[](size_t i) { return p[i]; }
    const T& operator[](size_t i) const { return p[i]; }
    size_t size() const { return n; }
};

// "1-7,33" -> {1,2,...,7,33}
static std::vector<int> parse_cores(const char* s) {
    std::vector<int> v;
    while (s && *s) {
        char* e = nullptr;
        const long a = std::strtol(s, &e, 10);
        if (e == s) break;
        long b = a;
        s = e;
        if (*s == '-') { b = std::strtol(s + 1, &e, 10); s = e; }
        for (long c = a; c <= b; ++c) v.push_back((int) c);
        if (*s == ',') ++s;
    }
    return v;
}

// the CPU experts' threads: socket 0's and socket 1's cores (AE_CORES0, AE_CORES1). Socket 0's default leaves out 8-15,
// which another service on the remote PC is confined to, and core 0 (the cards' launches); socket 1's leaves core 16 to the
// CPU member.  Of cores 1-7 it takes the second hardware threads (33-39) first: other programs here are started on 0-7.
static std::vector<int> pool_cores(int socket, int threads) {
    std::vector<int> v = parse_cores(std::getenv(socket == 0 ? "AE_CORES0" : "AE_CORES1"));
    if (!v.empty()) return v;
    const bool twice = std::thread::hardware_concurrency() == 64;
    if (socket == 0) {
        if (twice) for (int i = 0; i < std::min(threads, 7); ++i) v.push_back(33 + i);
        for (int i = 0; i < std::min(threads - (twice ? 7 : 0), 7); ++i) v.push_back(1 + i);
    } else for (int i = 0; i < std::min(threads, 15); ++i) v.push_back(17 + i);
    return v;
}

static double gib(double b) { return b / (1024.0 * 1024.0 * 1024.0); }

// ---- what a weight is ---------------------------------------------------------------------------------------------

enum Kind { K_DENSE, K_EXPERTS, K_EMBED, K_HEAD, K_SMALL };
static const char* kind_name(Kind k) {
    switch (k) { case K_DENSE: return "dense (read every token)"; case K_EXPERTS: return "routed experts";
        case K_EMBED: return "lookup tables (one row a token)"; case K_HEAD: return "output head"; default: return "small (norms, conv, biases)"; }
}
static Kind kind_of(const Tensor& t) {
    if (t.name.find("_exps.") != std::string::npos) return K_EXPERTS;
    if (t.name == "token_embd.weight" || t.name.find("per_layer_token_embd") != std::string::npos ||
        t.name.find("ple_embd") != std::string::npos || t.name.find("ple.") == 0) return K_EMBED;
    if (t.name == "output.weight") return K_HEAD;
    if (t.ne.size() >= 2 && t.ne[0] >= 32 && t.ne[1] >= 2) return K_DENSE;
    return K_SMALL;
}
static int layer_of(const std::string& name) {
    static const std::regex re(R"(^blk\.(\d+)\.)");
    std::smatch m;
    return std::regex_search(name, m, re) ? std::stoi(m[1].str()) : -1;
}
static int wtype_of(uint32_t t) {
    switch (t) { case T_F32: return W_F32; case T_BF16: return W_BF16; case T_Q8_0: return W_Q8; case T_Q6_K: return W_Q6K; default: return -1; }
}

struct Arch {
    int n_layer, n_embd, n_head, n_kv, head_k, head_v, n_expert, n_used, n_ff_exp, hc, ctx_train, idx_k, nextn;
    std::vector<bool> attn_layer;   // full attention (with a KV cache) or recurrent (GDN, a fixed state)
};
static Arch arch_of(const Model& m) {
    const std::string a = m.arch + ".";
    Arch r{};
    r.n_layer = (int) m.i(a + "block_count");
    r.nextn = (int) m.i(a + "nextn_predict_layers", 0);
    r.n_embd = (int) m.i(a + "embedding_length");
    r.n_head = (int) m.i(a + "attention.head_count");
    r.n_kv = (int) m.i(a + "attention.head_count_kv");
    r.head_k = (int) m.i(a + "attention.key_length");
    r.head_v = (int) m.i(a + "attention.value_length");
    r.n_expert = (int) m.i(a + "expert_count");
    r.n_used = (int) m.i(a + "expert_used_count");
    r.n_ff_exp = (int) m.i(a + "expert_feed_forward_length");
    r.hc = (int) m.i(a + "hyper_connection.count", 1);
    r.ctx_train = (int) m.i(a + "context_length");
    r.idx_k = (int) m.i(a + "attention.indexer.key_length", 0);
    auto rec = m.ivec(a + "attention.recurrent_layers");
    int interval = (int) m.i(a + "full_attention_interval", 4);
    for (int l = 0; l < r.n_layer; ++l)
        r.attn_layer.push_back(rec.size() > (size_t) l ? rec[l] == 0 : ((l + 1) % interval == 0));
    return r;
}
static int n_attn_layers(const Arch& a) { int n = 0; for (int l = 0; l < a.n_layer - a.nextn; ++l) n += a.attn_layer[l]; return n; }

// fp16 KV for one attention layer at `ctx` positions: K and V of every KV head, plus the indexer's keys
static double kv_bytes_layer(const Arch& a, double ctx) {
    return ctx * ((double) a.n_kv * (a.head_k + a.head_v) + a.idx_k) * 2.0;
}

// ---- CPU reference --------------------------------------------------------------------------------------------------

static float f16_to_f32(uint16_t h) {
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, f = h & 1023, o;
    if (e == 0) { if (f == 0) o = s << 31; else { e = 127 - 15 + 1; while (!(f & 1024)) { f <<= 1; --e; } f &= 1023; o = (s << 31) | (e << 23) | (f << 13); } }
    else if (e == 31) o = (s << 31) | (0xff << 23) | (f << 13);
    else o = (s << 31) | ((e - 15 + 127) << 23) | (f << 13);
    float r; std::memcpy(&r, &o, 4); return r;
}
static void dequant_bytes(const Tensor& t, const uint8_t* p, float* out) {   // p: a row's bytes, wherever they are
    const int64_t n = t.ne[0];
    switch (t.type) {
        case T_F32: std::memcpy(out, p, n * 4); break;
        case T_F16: for (int64_t k = 0; k < n; ++k) { uint16_t h; std::memcpy(&h, p + 2 * k, 2); out[k] = f16_to_f32(h); } break;
        case T_BF16: for (int64_t k = 0; k < n; ++k) { uint16_t h; std::memcpy(&h, p + 2 * k, 2); uint32_t u = (uint32_t) h << 16; std::memcpy(out + k, &u, 4); } break;
        case T_Q8_0: for (int64_t b = 0; b < n / 32; ++b) { uint16_t h; std::memcpy(&h, p + 34 * b, 2); float d = f16_to_f32(h);
                for (int k = 0; k < 32; ++k) out[32 * b + k] = d * (float) (int8_t) p[34 * b + 2 + k]; } break;
        case T_Q6_K: for (int64_t b = 0; b < n / 256; ++b) {
                const uint8_t* ql = p + 210 * b; const uint8_t* qh = ql + 128; const int8_t* sc = (const int8_t*) (ql + 192);
                uint16_t hd; std::memcpy(&hd, ql + 208, 2); float d = f16_to_f32(hd); float* y = out + 256 * b;
                for (int half = 0; half < 2; ++half) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        int q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l] = d * sc[is] * q1; y[l + 32] = d * sc[is + 2] * q2; y[l + 64] = d * sc[is + 4] * q3; y[l + 96] = d * sc[is + 6] * q4;
                    }
                    y += 128; ql += 64; qh += 32; sc += 8;
                }
            } break;
        default: std::fprintf(stderr, "no CPU reference for %s\n", traits(t.type).name); std::exit(1);
    }
}
static void dequant_row(const Tensor& t, int64_t row, float* out) { dequant_bytes(t, t.data + (size_t) row * t.row_bytes(), out); }

// per card: scratch for the split-over-columns GEMV (partial sums and the finish counter), made before any capture
static float* g_part[8] = {};
static unsigned* g_cnt[8] = {};
static void ensure_scratch(int dev) {
    if (g_part[dev]) return;
    CK(cudaSetDevice(dev));
    CK(cudaMalloc(&g_part[dev], (size_t) 1 << 22));
    CK(cudaMalloc(&g_cnt[dev], 4));
    CK(cudaMemset(g_cnt[dev], 0, 4));
}
static const bool g_no_splitk = std::getenv("AE_NO_SPLITK") != nullptr;

// ---- weights on a card --------------------------------------------------------------------------------------------

struct DevMat {
    int dev = 0, type = -1;
    int64_t rows = 0, cols = 0, mats = 1;   // a stack of `mats` matrices of rows x cols each
    size_t row_bytes = 0, w_stride = 0, d_stride = 0, bytes = 0;
    uint8_t* w = nullptr;
    __half* d = nullptr;
    std::string name;
    bool arena = false;   // w and d are part of the card's experts allocation (not freed on their own)
};

// a card's routed experts in one allocation (load_experts): the layer-split prefill borrows the parts of it that hold
// layers another card runs, and puts them back after
struct Arena { uint8_t* p = nullptr; size_t left = 0; };

#define CU(x)                                                                                                       \
    do {                                                                                                            \
        CUresult r_ = (x);                                                                                          \
        if (r_ != CUDA_SUCCESS) {                                                                                   \
            const char* s_ = nullptr;                                                                               \
            cuGetErrorString(r_, &s_);                                                                              \
            std::fprintf(stderr, "CUDA driver: %s at %s:%d\n", s_ ? s_ : "?", __FILE__, __LINE__);                  \
            std::exit(1);                                                                                           \
        }                                                                                                           \
    } while (0)

// device memory made of chunks mapped into one reserved address range (the driver's virtual memory management): the
// range's end can be given back to the driver while the rest stays where it is (the experts' allocation, which gives
// room to the KV when it grows)
struct VArena {
    CUdeviceptr va = 0;
    size_t reserved = 0, chunk = 0;
    int dev = -1;
    std::vector<CUmemGenericAllocationHandle> h;
    size_t mapped() const { return h.size() * chunk; }
    static bool supported(int d) {
        CUdevice cd;
        if (cuDeviceGet(&cd, d) != CUDA_SUCCESS) return false;
        int v = 0;
        return cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cd) == CUDA_SUCCESS && v;
    }
    // false when the card cannot give that much (nothing is left mapped)
    bool alloc(int d, size_t bytes) {
        dev = d;
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = d;
        size_t gran = 0;
        CU(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        chunk = std::max<size_t>(gran, (size_t) 32 << 20) / gran * gran;
        reserved = (bytes + chunk - 1) / chunk * chunk;
        CU(cuMemAddressReserve(&va, reserved, 0, 0, 0));
        for (size_t o = 0; o < reserved; o += chunk) {
            CUmemGenericAllocationHandle hd;
            if (cuMemCreate(&hd, chunk, &prop, 0) != CUDA_SUCCESS) { shrink(0); CU(cuMemAddressFree(va, reserved)); va = 0; return false; }
            CU(cuMemMap(va + o, chunk, 0, hd, 0));
            h.push_back(hd);
        }
        CUmemAccessDesc acc = {};
        acc.location = prop.location;
        acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CU(cuMemSetAccess(va, reserved, &acc, 1));
        return true;
    }
    // keep the first `bytes` (in whole chunks), give the rest back
    void shrink(size_t bytes) {
        const size_t keep = (bytes + chunk - 1) / chunk;
        while (h.size() > keep) {
            CU(cuMemUnmap(va + (h.size() - 1) * chunk, chunk));
            CU(cuMemRelease(h.back()));
            h.pop_back();
        }
    }
};
static thread_local Arena g_arena;
static size_t arena_al(size_t n) { return (n + 255) / 256 * 256; }
template <class T> static void dev_alloc(T** out, size_t n, bool& in_arena) {
    n = arena_al(n);
    if (g_arena.p && n <= g_arena.left) { *out = reinterpret_cast<T*>(g_arena.p); g_arena.p += n; g_arena.left -= n; in_arena = true; return; }
    CK(cudaMalloc(out, n));
    in_arena = false;
}

// rows [r0, r0+nr) of matrices [m0, m0+nm) of tensor t, on card `dev`
static DevMat upload(const Tensor& t, int dev, int64_t m0, int64_t nm, int64_t r0, int64_t nr) {
    DevMat m;
    ensure_scratch(dev);
    m.dev = dev; m.type = wtype_of(t.type); m.rows = nr; m.cols = t.ne[0]; m.mats = nm;
    const int64_t rows_per_mat = t.ne.size() > 1 ? t.ne[1] : 1;
    const size_t src_row = t.row_bytes();
    CK(cudaSetDevice(dev));
    if (m.type == W_Q8) {
        m.row_bytes = (size_t) m.cols;
        m.w_stride = (size_t) nr * m.cols;
        m.d_stride = (size_t) nr * (m.cols / 32);
        std::vector<int8_t> q(m.w_stride * nm);
        std::vector<uint16_t> d(m.d_stride * nm);
        for (int64_t mi = 0; mi < nm; ++mi)
            for (int64_t r = 0; r < nr; ++r) {
                const uint8_t* p = t.data + ((size_t) (m0 + mi) * rows_per_mat + r0 + r) * src_row;
                for (int64_t b = 0; b < m.cols / 32; ++b) {
                    std::memcpy(&d[mi * m.d_stride + r * (m.cols / 32) + b], p + 34 * b, 2);
                    // a block with a zero scale adds nothing: its quants are zeroed (the prefill's tensor-core GEMM
                    // takes a zero scale as 1; the file holds such blocks with nonzero quants)
                    if ((d[mi * m.d_stride + r * (m.cols / 32) + b] & 0x7fff) == 0) std::memset(&q[mi * m.w_stride + r * m.cols + 32 * b], 0, 32);
                    else std::memcpy(&q[mi * m.w_stride + r * m.cols + 32 * b], p + 34 * b + 2, 32);
                }
            }
        bool a1 = false, a2 = false;
        dev_alloc(&m.w, q.size(), a1);
        dev_alloc(&m.d, d.size() * 2, a2);
        m.arena = a1 && a2;
        if (a1 != a2) { std::fprintf(stderr, "%s: half in the experts allocation\n", t.name.c_str()); std::exit(1); }
        CK(cudaMemcpy(m.w, q.data(), q.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(m.d, d.data(), d.size() * 2, cudaMemcpyHostToDevice));
        m.bytes = q.size() + d.size() * 2;
    } else if (m.type == W_Q6K) {
        // split into ql | qh | scales (in w) and the fp16 block scales (in d), each array aligned
        const int64_t nb = m.cols / 256;
        const size_t rb = (size_t) nr * nb;
        m.row_bytes = src_row;
        m.w_stride = rb * 208;
        m.d_stride = rb;
        std::vector<uint8_t> w(m.w_stride * nm);
        std::vector<uint16_t> d(m.d_stride * nm);
        for (int64_t mi = 0; mi < nm; ++mi) {
            uint8_t* W = w.data() + mi * m.w_stride;
            for (int64_t r = 0; r < nr; ++r) {
                const uint8_t* p = t.data + ((size_t) (m0 + mi) * rows_per_mat + r0 + r) * src_row;
                for (int64_t b = 0; b < nb; ++b) {
                    const uint8_t* blk = p + 210 * b;
                    const size_t i = (size_t) r * nb + b;
                    std::memcpy(W + i * 128, blk, 128);
                    std::memcpy(W + rb * 128 + i * 64, blk + 128, 64);
                    std::memcpy(W + rb * 192 + i * 16, blk + 192, 16);
                    std::memcpy(&d[mi * m.d_stride + i], blk + 208, 2);
                }
            }
        }
        CK(cudaMalloc(&m.w, w.size()));
        CK(cudaMalloc(&m.d, d.size() * 2));
        CK(cudaMemcpy(m.w, w.data(), w.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(m.d, d.data(), d.size() * 2, cudaMemcpyHostToDevice));
        m.bytes = w.size() + d.size() * 2;
    } else {
        m.row_bytes = src_row;
        m.w_stride = (size_t) nr * src_row;
        CK(cudaMalloc(&m.w, m.w_stride * nm));
        for (int64_t mi = 0; mi < nm; ++mi)
            CK(cudaMemcpy(m.w + mi * m.w_stride, t.data + ((size_t) (m0 + mi) * rows_per_mat + r0) * src_row, m.w_stride, cudaMemcpyHostToDevice));
        m.bytes = m.w_stride * nm;
    }
    return m;
}
static void release(DevMat& m) { if (m.w && !m.arena) { cudaSetDevice(m.dev); cudaFree(m.w); if (m.d) cudaFree(m.d); } m.w = nullptr; m.d = nullptr; }

// rows a warp: as many as keep at least ~6 blocks an SM (28 SMs), up to 8.  AE_RPW=n fixes it (for the benches).
static int g_rpw_fixed = std::getenv("AE_RPW") ? std::atoi(std::getenv("AE_RPW")) : 0;
static void gemv(const DevMat& m, const float* x, float* y, int items, const int* ids, int x_stride, int y_stride, cudaStream_t s,
                 const float* x2 = nullptr, float xsilu = 0.f) {
    // few row blocks and a wide input: split the columns so the 28 SMs have work (at least ~112 blocks)
    const int64_t row_blocks = (m.rows + GEMV_WARPS - 1) / GEMV_WARPS;
    // (measured: it pays below 16 row blocks, or from 4096 columns; 2048-2560 columns with 22-27 row blocks were slower)
    if (!g_no_splitk && items == 1 && !ids && !x2 && xsilu == 0.f && m.cols >= 1024 && m.cols % 256 == 0 && row_blocks < 56 &&
        (row_blocks < 16 || m.cols >= 4096) && g_part[m.dev]) {
        int S = (int) std::min<int64_t>(32, (112 + row_blocks - 1) / row_blocks);
        int clen = (int) ((m.cols / S + 255) / 256 * 256);
        S = (int) ((m.cols + clen - 1) / clen);
        if (S > 1 && (size_t) S * m.rows <= ((size_t) 1 << 20)) {
            dim3 grid((unsigned) row_blocks, (unsigned) S);
            const size_t smem = (size_t) clen * 4;
            const int R = (int) m.rows, Cc = (int) m.cols, B = (int) m.row_bytes;
            switch (m.type) {
                case W_F32: gemv_splitk<W_F32><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, x, y, R, Cc, B, clen, g_part[m.dev], g_cnt[m.dev]); break;
                case W_BF16: gemv_splitk<W_BF16><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, x, y, R, Cc, B, clen, g_part[m.dev], g_cnt[m.dev]); break;
                case W_Q8: gemv_splitk<W_Q8><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, x, y, R, Cc, B, clen, g_part[m.dev], g_cnt[m.dev]); break;
                case W_Q6K: gemv_splitk<W_Q6K><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, x, y, R, Cc, B, clen, g_part[m.dev], g_cnt[m.dev]); break;
            }
            return;
        }
    }
    int rpw = 1;
    if (g_rpw_fixed > 0) rpw = g_rpw_fixed;
    else while (rpw < 8 && (m.rows + GEMV_WARPS * rpw * 2 - 1) / (GEMV_WARPS * rpw * 2) * items >= 168) rpw *= 2;
    const int per_block = GEMV_WARPS * rpw;
    dim3 grid((unsigned) ((m.rows + per_block - 1) / per_block), (unsigned) items);
    size_t smem = (size_t) m.cols * 4;
    const int R = (int) m.rows, Cc = (int) m.cols, B = (int) m.row_bytes;
    switch (m.type) {
        case W_F32: gemv<W_F32><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, m.w_stride, m.d_stride, ids, x, x_stride, y, y_stride, R, Cc, B, rpw, x2, nullptr, nullptr, nullptr, xsilu); break;
        case W_BF16: gemv<W_BF16><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, m.w_stride, m.d_stride, ids, x, x_stride, y, y_stride, R, Cc, B, rpw, x2, nullptr, nullptr, nullptr, xsilu); break;
        case W_Q8: gemv<W_Q8><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, m.w_stride, m.d_stride, ids, x, x_stride, y, y_stride, R, Cc, B, rpw, x2, nullptr, nullptr, nullptr, xsilu); break;
        case W_Q6K: gemv<W_Q6K><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, m.w_stride, m.d_stride, ids, x, x_stride, y, y_stride, R, Cc, B, rpw, x2, nullptr, nullptr, nullptr, xsilu); break;
    }
}

// two matrices of the same shape and type that read the same input, as one launch: a = W x, b = V x
static void gemv2(const DevMat& m, const DevMat& v, const float* x, float* ya, float* yb, int items, const int* ids, int y_stride,
                  cudaStream_t s) {
    int rpw = 1;
    if (g_rpw_fixed > 0) rpw = g_rpw_fixed;
    else while (rpw < 8 && (m.rows + GEMV_WARPS * rpw * 2 - 1) / (GEMV_WARPS * rpw * 2) * items * 2 >= 168) rpw *= 2;
    const int per_block = GEMV_WARPS * rpw;
    dim3 grid((unsigned) ((m.rows + per_block - 1) / per_block), (unsigned) (2 * items));
    size_t smem = (size_t) m.cols * 4;
    const int R = (int) m.rows, Cc = (int) m.cols, B = (int) m.row_bytes;
    switch (m.type) {
        case W_F32: gemv<W_F32><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, m.w_stride, m.d_stride, ids, x, 0, ya, y_stride, R, Cc, B, rpw, nullptr, v.w, v.d, yb); break;
        case W_BF16: gemv<W_BF16><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, m.w_stride, m.d_stride, ids, x, 0, ya, y_stride, R, Cc, B, rpw, nullptr, v.w, v.d, yb); break;
        case W_Q8: gemv<W_Q8><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, m.w_stride, m.d_stride, ids, x, 0, ya, y_stride, R, Cc, B, rpw, nullptr, v.w, v.d, yb); break;
        case W_Q6K: gemv<W_Q6K><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, m.w_stride, m.d_stride, ids, x, 0, ya, y_stride, R, Cc, B, rpw, nullptr, v.w, v.d, yb); break;
    }
}
// ---- the multi-token GEMV (the verify step): the first *nbp tokens (at most maxb), each weight read once, every token
// the bits the one-token gemv() gives it (the same choice of the split over columns, the same splits)
static float* g_mt_part[8] = {};
static unsigned* g_mt_cnt[8] = {};
static int g_mt_r = std::getenv("AE_MT_R") ? std::atoi(std::getenv("AE_MT_R")) : 2;   // rows a warp takes at once
template <int T, int R>
static void mt_attr() {
    const int big = 96 << 10;
    CK(cudaFuncSetAttribute(gemv_mt<T, R>, cudaFuncAttributeMaxDynamicSharedMemorySize, big));
    CK(cudaFuncSetAttribute(gemv_mt_splitk<T, R>, cudaFuncAttributeMaxDynamicSharedMemorySize, big));
    CK(cudaFuncSetAttribute(gemv_mt_g<T, R>, cudaFuncAttributeMaxDynamicSharedMemorySize, big));
}
template <int R>
static void mt_attr_all() { mt_attr<W_F32, R>(); mt_attr<W_BF16, R>(); mt_attr<W_Q8, R>(); mt_attr<W_Q6K, R>(); }
static void ensure_mt(int dev) {
    if (g_mt_part[dev]) return;
    CK(cudaSetDevice(dev));
    CK(cudaMalloc(&g_mt_part[dev], (size_t) MT_MAX << 22));
    CK(cudaMalloc(&g_mt_cnt[dev], 4 * MT_MAX));
    CK(cudaMemset(g_mt_cnt[dev], 0, 4 * MT_MAX));
    mt_attr_all<1>(); mt_attr_all<2>(); mt_attr_all<4>();
}
static int mt_stride_of(int type, int cols) {
    switch (type) {
        case W_Q8: return mt_stride<W_Q8>(cols);
        case W_F32: return mt_stride<W_F32>(cols);
        default: return mt_stride<W_BF16>(cols);
    }
}
static void mt_smem_check(const DevMat& m, size_t smem) {
    if (smem > (96u << 10)) { std::fprintf(stderr, "gemv_mt %s: %zu bytes of inputs do not fit\n", m.name.c_str(), smem); std::exit(1); }
}
static void gemv_pt_l(const DevMat& m, const float* x, int x_ld, float* y, int y_ld, const int* nbp, int maxb, cudaStream_t s, const float* x2 = nullptr,
                      float xsilu = 0.f);
template <int R>
static void gemv_mt_r(const DevMat& m, const float* x, int x_ld, float* y, int y_ld, const int* nbp, int maxb, cudaStream_t s, const float* x2, float xsilu) {
    const int64_t row_blocks = (m.rows + GEMV_WARPS - 1) / GEMV_WARPS;
    const int Rw = (int) m.rows, Cc = (int) m.cols, B = (int) m.row_bytes;
    if (!g_no_splitk && !x2 && xsilu == 0.f && m.cols >= 1024 && m.cols % 256 == 0 && row_blocks < 56 && (row_blocks < 16 || m.cols >= 4096) &&
        g_part[m.dev]) {
        int S = (int) std::min<int64_t>(32, (112 + row_blocks - 1) / row_blocks);
        int clen = (int) ((m.cols / S + 255) / 256 * 256);
        S = (int) ((m.cols + clen - 1) / clen);
        if (S > 1 && (size_t) S * m.rows <= ((size_t) 1 << 20)) {
            // the splits as the one-token GEMV makes them; the rows of a block are ours to choose
            const int rpw = R;
            const int per_block = GEMV_WARPS * rpw;
            dim3 grid((unsigned) ((m.rows + per_block - 1) / per_block), (unsigned) S);
            const size_t smem = (size_t) maxb * mt_stride_of(m.type, clen) * 4;
            if (smem > (96u << 10)) { gemv_pt_l(m, x, x_ld, y, y_ld, nbp, maxb, s); return; }
            float* P = g_mt_part[m.dev]; unsigned* N = g_mt_cnt[m.dev];
            switch (m.type) {
                case W_F32: gemv_mt_splitk<W_F32, R><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, x, x_ld, y, y_ld, Rw, Cc, B, clen, rpw, P, N, nbp); break;
                case W_BF16: gemv_mt_splitk<W_BF16, R><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, x, x_ld, y, y_ld, Rw, Cc, B, clen, rpw, P, N, nbp); break;
                case W_Q8: gemv_mt_splitk<W_Q8, R><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, x, x_ld, y, y_ld, Rw, Cc, B, clen, rpw, P, N, nbp); break;
                case W_Q6K: gemv_mt_splitk<W_Q6K, R><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, x, x_ld, y, y_ld, Rw, Cc, B, clen, rpw, P, N, nbp); break;
            }
            return;
        }
    }
    int rpw = R;
    while (rpw < 8 && (m.rows + GEMV_WARPS * rpw * 2 - 1) / (GEMV_WARPS * rpw * 2) >= 168) rpw *= 2;
    const int per_block = GEMV_WARPS * rpw;
    const dim3 grid((unsigned) ((m.rows + per_block - 1) / per_block));
    const size_t smem = (size_t) maxb * mt_stride_of(m.type, Cc) * 4;
    if (smem > (96u << 10)) { gemv_pt_l(m, x, x_ld, y, y_ld, nbp, maxb, s, x2, xsilu); return; }
    switch (m.type) {
        case W_F32: gemv_mt<W_F32, R><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, x, x_ld, x2, xsilu, y, y_ld, Rw, Cc, B, rpw, nbp); break;
        case W_BF16: gemv_mt<W_BF16, R><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, x, x_ld, x2, xsilu, y, y_ld, Rw, Cc, B, rpw, nbp); break;
        case W_Q8: gemv_mt<W_Q8, R><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, x, x_ld, x2, xsilu, y, y_ld, Rw, Cc, B, rpw, nbp); break;
        case W_Q6K: gemv_mt<W_Q6K, R><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, x, x_ld, x2, xsilu, y, y_ld, Rw, Cc, B, rpw, nbp); break;
    }
}
static void gemv_mt_l(const DevMat& m, const float* x, int x_ld, float* y, int y_ld, const int* nbp, int maxb, cudaStream_t s, const float* x2 = nullptr,
                      float xsilu = 0.f) {
    if (g_mt_r >= 4) gemv_mt_r<4>(m, x, x_ld, y, y_ld, nbp, maxb, s, x2, xsilu);
    else if (g_mt_r == 2) gemv_mt_r<2>(m, x, x_ld, y, y_ld, nbp, maxb, s, x2, xsilu);
    else gemv_mt_r<1>(m, x, x_ld, y, y_ld, nbp, maxb, s, x2, xsilu);
}
// grouped experts for the verify step: up to max_act active experts (act / n_act), see gemv_mt_g
template <int R>
static void gemv_mt_grouped_r(const DevMat& m, const float* x, int x_ld, const float* x2, float* y, int y_ld, const int* act, const int* n_act,
                              const int* list, const int* loff, const int* lcnt, int xdiv, int max_act, int maxb, cudaStream_t s) {
    const int Rw = (int) m.rows, Cc = (int) m.cols, B = (int) m.row_bytes;
    const int rpw = R;
    const dim3 grid((unsigned) ((m.rows + GEMV_WARPS * rpw - 1) / (GEMV_WARPS * rpw)), (unsigned) max_act);
    const size_t smem = (size_t) maxb * mt_stride_of(m.type, Cc) * 4;
    mt_smem_check(m, smem);
    switch (m.type) {
        case W_F32: gemv_mt_g<W_F32, R><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, m.w_stride, m.d_stride, x, x_ld, x2, y, y_ld, Rw, Cc, B, rpw, act, n_act, list, loff, lcnt, xdiv); break;
        case W_BF16: gemv_mt_g<W_BF16, R><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, m.w_stride, m.d_stride, x, x_ld, x2, y, y_ld, Rw, Cc, B, rpw, act, n_act, list, loff, lcnt, xdiv); break;
        case W_Q8: gemv_mt_g<W_Q8, R><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, m.w_stride, m.d_stride, x, x_ld, x2, y, y_ld, Rw, Cc, B, rpw, act, n_act, list, loff, lcnt, xdiv); break;
        case W_Q6K: gemv_mt_g<W_Q6K, R><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, m.w_stride, m.d_stride, x, x_ld, x2, y, y_ld, Rw, Cc, B, rpw, act, n_act, list, loff, lcnt, xdiv); break;
    }
}
// the one-token kernels, the tokens side by side (gemv_pt / gemv_splitk_pt): the same split choice as gemv()
static void gemv_pt_l(const DevMat& m, const float* x, int x_ld, float* y, int y_ld, const int* nbp, int maxb, cudaStream_t s, const float* x2,
                      float xsilu) {
    const int64_t row_blocks = (m.rows + GEMV_WARPS - 1) / GEMV_WARPS;
    const int R = (int) m.rows, Cc = (int) m.cols, B = (int) m.row_bytes;
    if (!g_no_splitk && !x2 && xsilu == 0.f && m.cols >= 1024 && m.cols % 256 == 0 && row_blocks < 56 && (row_blocks < 16 || m.cols >= 4096) &&
        g_part[m.dev]) {
        int S = (int) std::min<int64_t>(32, (112 + row_blocks - 1) / row_blocks);
        int clen = (int) ((m.cols / S + 255) / 256 * 256);
        S = (int) ((m.cols + clen - 1) / clen);
        if (S > 1 && (size_t) S * m.rows <= ((size_t) 1 << 20)) {
            dim3 grid((unsigned) row_blocks, (unsigned) S, (unsigned) maxb);
            const size_t smem = (size_t) clen * 4;
            float* P = g_mt_part[m.dev]; unsigned* N = g_mt_cnt[m.dev];
            switch (m.type) {
                case W_F32: gemv_splitk_pt<W_F32><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, x, x_ld, y, y_ld, R, Cc, B, clen, P, N, nbp); break;
                case W_BF16: gemv_splitk_pt<W_BF16><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, x, x_ld, y, y_ld, R, Cc, B, clen, P, N, nbp); break;
                case W_Q8: gemv_splitk_pt<W_Q8><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, x, x_ld, y, y_ld, R, Cc, B, clen, P, N, nbp); break;
                case W_Q6K: gemv_splitk_pt<W_Q6K><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, x, x_ld, y, y_ld, R, Cc, B, clen, P, N, nbp); break;
            }
            return;
        }
    }
    int rpw = 1;
    while (rpw < 8 && (m.rows + GEMV_WARPS * rpw * 2 - 1) / (GEMV_WARPS * rpw * 2) * maxb >= 168) rpw *= 2;
    const int per_block = GEMV_WARPS * rpw;
    dim3 grid((unsigned) ((m.rows + per_block - 1) / per_block), (unsigned) maxb);
    const size_t smem = (size_t) m.cols * 4;
    switch (m.type) {
        case W_F32: gemv_pt<W_F32><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, 0, 0, nullptr, x, x_ld, 1, y, y_ld, R, Cc, B, rpw, x2, xsilu, nbp, 1); break;
        case W_BF16: gemv_pt<W_BF16><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, 0, 0, nullptr, x, x_ld, 1, y, y_ld, R, Cc, B, rpw, x2, xsilu, nbp, 1); break;
        case W_Q8: gemv_pt<W_Q8><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, 0, 0, nullptr, x, x_ld, 1, y, y_ld, R, Cc, B, rpw, x2, xsilu, nbp, 1); break;
        case W_Q6K: gemv_pt<W_Q6K><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, 0, 0, nullptr, x, x_ld, 1, y, y_ld, R, Cc, B, rpw, x2, xsilu, nbp, 1); break;
    }
}
// experts, the token path's way over a verify batch: item p = t * K + j (< *nbp * K) runs matrix ids[p] on input row
// p / xdiv (x2 row p), output row p; with v: the second matrix in the same launch (gate and up)
static void gemv_pt_e(const DevMat& m, const DevMat* v, const float* x, int x_stride, int xdiv, const float* x2, float* ya, float* yb, int y_stride,
                      const int* ids, const int* nbp, int K, int max_items, cudaStream_t s) {
    const int mul = v ? 2 : 1;
    int rpw = 1;
    while (rpw < 8 && (m.rows + GEMV_WARPS * rpw * 2 - 1) / (GEMV_WARPS * rpw * 2) * max_items * mul >= 168 * 4) rpw *= 2;
    const int per_block = GEMV_WARPS * rpw;
    dim3 grid((unsigned) ((m.rows + per_block - 1) / per_block), (unsigned) (mul * max_items));
    const size_t smem = (size_t) m.cols * 4;
    const int R = (int) m.rows, Cc = (int) m.cols, B = (int) m.row_bytes;
    const uint8_t* vw = v ? v->w : nullptr; const __half* vd = v ? v->d : nullptr;
    switch (m.type) {
        case W_F32: gemv_pt<W_F32><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, m.w_stride, m.d_stride, ids, x, x_stride, xdiv, ya, y_stride, R, Cc, B, rpw, x2, 0.f, nbp, K, vw, vd, yb); break;
        case W_BF16: gemv_pt<W_BF16><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, m.w_stride, m.d_stride, ids, x, x_stride, xdiv, ya, y_stride, R, Cc, B, rpw, x2, 0.f, nbp, K, vw, vd, yb); break;
        case W_Q8: gemv_pt<W_Q8><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, m.w_stride, m.d_stride, ids, x, x_stride, xdiv, ya, y_stride, R, Cc, B, rpw, x2, 0.f, nbp, K, vw, vd, yb); break;
        case W_Q6K: gemv_pt<W_Q6K><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, m.w_stride, m.d_stride, ids, x, x_stride, xdiv, ya, y_stride, R, Cc, B, rpw, x2, 0.f, nbp, K, vw, vd, yb); break;
    }
}
static int g_mt_gr = std::getenv("AE_MT_GR") ? std::atoi(std::getenv("AE_MT_GR")) : 1;
static void gemv_mt_grouped(const DevMat& m, const float* x, int x_ld, const float* x2, float* y, int y_ld, const int* act, const int* n_act,
                            const int* list, const int* loff, const int* lcnt, int xdiv, int max_act, int maxb, cudaStream_t s) {
    if (g_mt_gr >= 4) gemv_mt_grouped_r<4>(m, x, x_ld, x2, y, y_ld, act, n_act, list, loff, lcnt, xdiv, max_act, maxb, s);
    else if (g_mt_gr == 2) gemv_mt_grouped_r<2>(m, x, x_ld, x2, y, y_ld, act, n_act, list, loff, lcnt, xdiv, max_act, maxb, s);
    else gemv_mt_grouped_r<1>(m, x, x_ld, x2, y, y_ld, act, n_act, list, loff, lcnt, xdiv, max_act, maxb, s);
}

// The batch GEMM: Y[t][r] = sum_k W[r][k] X[t][k] for the first *nbp tokens (at most maxb).  x rows of x_ld (x2:
// the input is silu(x) * x2, same rows; xsilu: silu(x * xsilu)); y rows of y_ld.  Few row-and-token tiles on a long
// input: the columns are split, each split's sums in per-card scratch, added in order.  Grouped (list != null): matrix z
// of the stack takes lcnt[z] items (at most max_per), see gemm_t.
static float* g_gpart[8] = {};
static size_t g_gpart_n = 0;
static int g_gg_nt = 4;   // grouped experts: tokens a pass (AE_GG_NT: 4, 8 or 16)

template <int T>
static void gemm_g_launch(const DevMat& m, dim3 gg, cudaStream_t s, const float* x, int x_ld, const float* x2, float* y, int y_ld,
                          const int* list, const int* loff, const int* lcnt, int xdiv) {
    const int R = (int) m.rows, Cc = (int) m.cols, B = (int) m.row_bytes;
    if (g_gg_nt == 4) gemm_g<T, 4><<<gg, 256, 0, s>>>(m.w, m.d, m.w_stride, m.d_stride, R, Cc, B, x, x_ld, x2, y, y_ld, list, loff, lcnt, xdiv);
    else if (g_gg_nt == 16) gemm_g<T, 16><<<gg, 256, 0, s>>>(m.w, m.d, m.w_stride, m.d_stride, R, Cc, B, x, x_ld, x2, y, y_ld, list, loff, lcnt, xdiv);
    else gemm_g<T, 8><<<gg, 256, 0, s>>>(m.w, m.d, m.w_stride, m.d_stride, R, Cc, B, x, x_ld, x2, y, y_ld, list, loff, lcnt, xdiv);
}

static void gemm(const DevMat& m, const float* x, int x_ld, float* y, int y_ld, const int* nbp, int maxb, cudaStream_t s,
                 const float* x2 = nullptr, float xsilu = 0.f, const int* list = nullptr, const int* loff = nullptr, const int* lcnt = nullptr,
                 int xdiv = 1, int n_mats = 0) {
    if (m.cols % GM_BK || x_ld % 4 || (m.type == W_Q6K && m.cols % 256)) {
        std::fprintf(stderr, "gemm %s: %lld columns, input rows of %d: not in the GEMM's units\n", m.name.c_str(), (long long) m.cols, x_ld);
        std::exit(1);
    }
    const int R = (int) m.rows, Cc = (int) m.cols, B = (int) m.row_bytes;
    if (list) {
        // grouped experts: the few-token kernel (rows in blocks of 8 warps x 32 / NT)
        if (m.cols % 128) { std::fprintf(stderr, "gemm %s: %lld columns do not suit the grouped kernel\n", m.name.c_str(), (long long) m.cols); std::exit(1); }
        const int rpb = 8 * 32 / g_gg_nt;
        dim3 gg((unsigned) ((m.rows + rpb - 1) / rpb), (unsigned) n_mats);
        switch (m.type) {
            case W_F32: gemm_g_launch<W_F32>(m, gg, s, x, x_ld, x2, y, y_ld, list, loff, lcnt, xdiv); break;
            case W_BF16: gemm_g_launch<W_BF16>(m, gg, s, x, x_ld, x2, y, y_ld, list, loff, lcnt, xdiv); break;
            case W_Q8: gemm_g_launch<W_Q8>(m, gg, s, x, x_ld, x2, y, y_ld, list, loff, lcnt, xdiv); break;
            case W_Q6K: gemm_g_launch<W_Q6K>(m, gg, s, x, x_ld, x2, y, y_ld, list, loff, lcnt, xdiv); break;
        }
        return;
    }
    const int rt = (int) ((m.rows + GM_BM - 1) / GM_BM), tt = (maxb + GM_BN - 1) / GM_BN;
    int S = 1, kspan = 0;
    float* out = y;
    int out_ld = y_ld;
    const size_t zstride = (size_t) maxb * m.rows;
    if (m.cols >= 1024 && rt * tt < 56 && g_gpart[m.dev]) {
        S = std::min(16, (112 + rt * tt - 1) / (rt * tt));
        kspan = (int) ((m.cols / S + GM_BK - 1) / GM_BK * GM_BK);
        S = (int) ((m.cols + kspan - 1) / kspan);
        if (S < 2 || (size_t) S * zstride > g_gpart_n) { S = 1; kspan = 0; }
        else { out = g_gpart[m.dev]; out_ld = R; }
    }
    dim3 grid((unsigned) rt, (unsigned) tt, (unsigned) S);
    switch (m.type) {
        case W_F32: gemm_t<W_F32><<<grid, 256, 0, s>>>(m.w, m.d, m.w_stride, m.d_stride, R, Cc, B, x, x_ld, x2, xsilu, out, out_ld, zstride, nbp, kspan); break;
        case W_BF16: gemm_t<W_BF16><<<grid, 256, 0, s>>>(m.w, m.d, m.w_stride, m.d_stride, R, Cc, B, x, x_ld, x2, xsilu, out, out_ld, zstride, nbp, kspan); break;
        case W_Q8: gemm_t<W_Q8><<<grid, 256, 0, s>>>(m.w, m.d, m.w_stride, m.d_stride, R, Cc, B, x, x_ld, x2, xsilu, out, out_ld, zstride, nbp, kspan); break;
        case W_Q6K: gemm_t<W_Q6K><<<grid, 256, 0, s>>>(m.w, m.d, m.w_stride, m.d_stride, R, Cc, B, x, x_ld, x2, xsilu, out, out_ld, zstride, nbp, kspan); break;
    }
    if (S > 1) gemm_reduce<<<56, 256, 0, s>>>(g_gpart[m.dev], S, zstride, R, nbp, y, y_ld);
}

// ---- the prefill's tensor-core GEMMs (tc.cuh): W_F16 or W_Q8 rows, fp16 input rows, `tiles` token tiles of bn --------
template <int WT, int BN>
static void tc_go(const tc::Args& a, unsigned tiles, cudaStream_t s) {
    const dim3 grid((unsigned) ((a.R + tc::BM - 1) / tc::BM), tiles);
    tc::gemm_tc<WT, BN><<<grid, 256, tc::smem_bytes<WT, BN>(), s>>>(a);
}
static void gemm_h(int wtype, const tc::Args& a, unsigned tiles, cudaStream_t s, int bn = 128) {
    if (a.K % tc::BK || a.x_ld % 8 || tiles == 0) { std::fprintf(stderr, "gemm_h: %d columns, input rows of %d: not in the GEMM's units\n", a.K, a.x_ld); std::exit(1); }
    if (wtype == W_Q8) { if (bn == 64) tc_go<W_Q8, 64>(a, tiles, s); else tc_go<W_Q8, 128>(a, tiles, s); }
    else if (wtype == W_F16) { if (bn == 64) tc_go<W_F16, 64>(a, tiles, s); else tc_go<W_F16, 128>(a, tiles, s); }
    else { std::fprintf(stderr, "gemm_h: weight type %d has no tensor-core GEMM\n", wtype); std::exit(1); }
}
static void to_half(const float* x, int x_ld, __half* out, int o_ld, int K, const int* nbp, int maxb, cudaStream_t s, const float* x2 = nullptr,
                    float xsilu = 0.f) {
    const unsigned bx = (unsigned) std::max(1, std::min(8, K / 512));
    tc::k_to_half<<<dim3(bx, (unsigned) maxb), 256, 0, s>>>(x, x_ld, x2, xsilu, out, o_ld, K, nbp, maxb);
}

static bool pairable(const DevMat& a, const DevMat& b) {
    return a.type == b.type && a.rows == b.rows && a.cols == b.cols && a.mats == b.mats && a.w_stride == b.w_stride && a.d_stride == b.d_stride;
}

static bool gemv_ok(const Tensor& t) {
    int w = wtype_of(t.type);
    if (w < 0 || t.ne.size() < 2) return false;
    int64_t c = t.ne[0];
    if (w == W_Q6K) return c % 256 == 0;
    if (w == W_Q8) return c % 32 == 0 && c % 16 == 0;
    if (w == W_BF16) return c % 8 == 0;
    return c % 4 == 0;
}

static int n_cards() { int n = 0; CK(cudaGetDeviceCount(&n)); return n; }

// ---- inspect / plan -------------------------------------------------------------------------------------------------

static void inspect(const Model& m) {
    Arch a = arch_of(m);
    std::printf("%s: %s, %zu shard(s), %zu tensors\n", m.paths[0].c_str(), m.arch.c_str(), m.paths.size(), m.tensors.size());
    std::printf("layers %d (+%d next-token), width %d, heads %d / KV heads %d (%d+%d), experts %d (top %d, %d wide), "
                "hyper-connection streams %d, attention layers %d, trained context %d\n", a.n_layer - a.nextn, a.nextn, a.n_embd,
                a.n_head, a.n_kv, a.head_k, a.head_v, a.n_expert, a.n_used, a.n_ff_exp, a.hc, n_attn_layers(a), a.ctx_train);
    std::map<Kind, double> by_kind;
    std::map<std::string, double> by_type;
    for (const auto& t : m.tensors) { by_kind[kind_of(t)] += (double) t.nbytes; by_type[traits(t.type).name] += (double) t.nbytes; }
    for (auto& [k, b] : by_kind) std::printf("  %-34s %8.2f GiB\n", kind_name(k), gib(b));
    std::printf("  by type:");
    for (auto& [k, b] : by_type) std::printf(" %s %.2f GiB", k.c_str(), gib(b));
    std::printf("\n");
}

struct Plan {
    double dense = 0, head = 0, experts = 0, expert_one = 0, kv = 0, state = 0;
    double free[8] = {};
    int cards = 0;
    double experts_on_cards = 0;   // share of the routed experts that fit on the cards
};

static Plan make_plan(const Model& m, double ctx, bool print) {
    Arch a = arch_of(m);
    Plan p;
    p.cards = std::min(n_cards(), 3);
    for (int c = 0; c < p.cards; ++c) {
        size_t fr = 0, tot = 0;
        CK(cudaSetDevice(c));
        CK(cudaMemGetInfo(&fr, &tot));
        p.free[c] = (double) fr;
    }
    int experts_layers = 0;
    for (const auto& t : m.tensors) {
        Kind k = kind_of(t);
        if (layer_of(t.name) >= a.n_layer - a.nextn) continue;   // the next-token layer: not used for plain decoding
        if (k == K_DENSE || k == K_SMALL) p.dense += (double) t.nbytes;
        else if (k == K_HEAD) p.head += (double) t.nbytes;
        else if (k == K_EXPERTS) { p.experts += (double) t.nbytes; if (t.name.find("gate_exps") != std::string::npos) ++experts_layers; }
    }
    p.expert_one = experts_layers ? p.experts / experts_layers / a.n_expert : 0;   // the three matrices of one expert
    p.kv = n_attn_layers(a) * kv_bytes_layer(a, ctx);
    // a recurrent layer's state: (heads x 128 x 128) f32 plus the conv window; the scratch of a token
    p.state = (double) (a.n_layer - n_attn_layers(a)) * 48.0 * 128 * 128 * 4 + 256.0 * 1024 * 1024 * p.cards;
    double total_free = 0;
    for (int c = 0; c < p.cards; ++c) total_free += p.free[c] - 400.0 * 1024 * 1024;   // a margin per card
    double room = total_free - p.dense - p.head - p.kv - p.state;
    p.experts_on_cards = std::max(0.0, std::min(1.0, room / p.experts));
    if (print) {
        std::printf("plan for %d card(s), context %.0f, fp16 KV cache:\n", p.cards, ctx);
        for (int c = 0; c < p.cards; ++c) std::printf("  card %d: %.2f GiB free\n", c, gib(p.free[c]));
        std::printf("  dense weights %.2f GiB (split by rows over the cards: %.2f GiB each)\n", gib(p.dense), gib(p.dense / p.cards));
        std::printf("  output head %.2f GiB (split by rows: %.2f GiB each)\n", gib(p.head), gib(p.head / p.cards));
        std::printf("  fp16 KV cache %.2f GiB (%d attention layers x %.2f GiB; whole layers to a card)\n", gib(p.kv), n_attn_layers(a), gib(kv_bytes_layer(a, ctx)));
        std::printf("  recurrent state and scratch %.2f GiB\n", gib(p.state));
        std::printf("  routed experts %.2f GiB (%.1f MiB each): %.0f%% fit on the cards, the rest stay in RAM\n", gib(p.experts),
                    p.expert_one / 1048576.0, 100.0 * p.experts_on_cards);
    }
    return p;
}

// ---- check ------------------------------------------------------------------------------------------------------

static bool check_tensor(const Tensor& t, int dev, int64_t m0, int rows_to_check) {
    const int64_t rows_per_mat = t.ne[1];
    const int64_t nr = std::min<int64_t>(rows_per_mat, 64);
    DevMat dm = upload(t, dev, m0, 1, 0, nr);
    std::vector<float> x(t.ne[0]);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    float *dx, *dy;
    CK(cudaMalloc(&dx, x.size() * 4));
    CK(cudaMalloc(&dy, nr * 4));
    CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    gemv(dm, dx, dy, 1, nullptr, 0, 0, 0);
    CK(cudaDeviceSynchronize());
    std::vector<float> y(nr), row(t.ne[0]);
    CK(cudaMemcpy(y.data(), dy, nr * 4, cudaMemcpyDeviceToHost));
    double worst = 0, scale = 0;
    for (int r = 0; r < std::min<int64_t>(nr, rows_to_check); ++r) {
        dequant_row(t, m0 * rows_per_mat + r, row.data());
        double ref = 0, mag = 0;
        for (int64_t k = 0; k < t.ne[0]; ++k) { ref += (double) row[k] * x[k]; mag += std::fabs((double) row[k] * x[k]); }
        worst = std::max(worst, std::fabs(ref - y[r]));
        scale = std::max(scale, mag);
    }
    cudaFree(dx); cudaFree(dy); release(dm);
    double rel = worst / std::max(scale, 1e-30);
    bool ok = rel < 1e-5;
    std::printf("  %-40s %-5s %5lld x %-6lld matrix %-4lld: worst |gpu - cpu| %.3g (%.2g of the sum of |terms|) %s\n", t.name.c_str(),
                traits(t.type).name, (long long) t.ne[0], (long long) rows_per_mat, (long long) m0, worst, rel, ok ? "ok" : "WRONG");
    return ok;
}

static double attention_check(int dev);
static float dot_q8_row(const uint8_t* p, const float* x, int64_t cols);
static float dot_row(int type, const uint8_t* p, const float* x, int64_t cols);
static double split_attn_check();


// the one-kernel all-reduce, many times in a row inside one graph per card: every card must end with the exact sum
static bool ar_check() {
    const int cards = std::min(n_cards(), 3), n = 2560, rounds = 50;
    ArShared* sh = nullptr;
    CK(cudaHostAlloc(&sh, sizeof(ArShared), cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset((void*) sh, 0, sizeof(ArShared));
    std::vector<cudaStream_t> s(cards);
    std::vector<float*> in(cards), out(cards);
    std::vector<int*> ep(cards);
    std::vector<std::vector<float>> host(cards, std::vector<float>(n));
    std::mt19937 rng(9);
    std::uniform_real_distribution<float> ud(-1.f, 1.f);
    for (int c = 0; c < cards; ++c) {
        for (auto& v : host[c]) v = ud(rng);
        CK(cudaSetDevice(c));
        CK(cudaStreamCreateWithFlags(&s[c], cudaStreamNonBlocking));
        CK(cudaMalloc(&in[c], n * 4)); CK(cudaMalloc(&out[c], n * 4)); CK(cudaMalloc(&ep[c], 4)); CK(cudaMemset(ep[c], 0, 4));
        CK(cudaMemcpy(in[c], host[c].data(), n * 4, cudaMemcpyHostToDevice));
    }
    // round r: out = sum of the cards' inputs; then each card's input becomes out (scaled by 1/cards to stay small)
    for (int r = 0; r < rounds; ++r)
        for (int c = 0; c < cards; ++c) { CK(cudaSetDevice(c)); ar_fused<<<1, 512, 0, s[c]>>>(in[c], sh, c, cards, n, ep[c], out[c]); }
    std::vector<std::vector<float>> got(cards, std::vector<float>(n));
    for (int c = 0; c < cards; ++c) {
        CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(s[c]));
        CK(cudaMemcpy(got[c].data(), out[c], n * 4, cudaMemcpyDeviceToHost));
    }
    bool same = true; double worst = 0;
    for (int i = 0; i < n; ++i) {
        float ref = 0.f;
        for (int c = 0; c < cards; ++c) ref += host[c][i];
        for (int c = 0; c < cards; ++c) { worst = std::max(worst, (double) std::fabs(ref - got[c][i])); same &= got[c][i] == got[0][i]; }
    }
    for (int c = 0; c < cards; ++c) { CK(cudaSetDevice(c)); cudaFree(in[c]); cudaFree(out[c]); cudaFree(ep[c]); cudaStreamDestroy(s[c]); }
    cudaFreeHost(sh);
    bool ok = worst < 1e-6 && same;
    std::printf("  all-reduce across %d cards, %d rounds: worst |got - sum| %.3g, every card the same bits: %s %s\n", cards, rounds, worst,
                same ? "yes" : "no", ok ? "ok" : "WRONG");
    return ok;
}


// a layer's experts through the fused kernels against the CPU: 3 experts, weights 0.5 / 0.3 / 0.2
static bool experts_check(const Model& m) {
    Arch a = arch_of(m);
    int src = 0;
    while (!m.find("blk." + std::to_string(src) + ".ffn_gate_exps.weight")) ++src;
    const std::string b = "blk." + std::to_string(src) + ".";
    const Tensor& tg = m.get(b + "ffn_gate_exps.weight");
    const Tensor& tu = m.get(b + "ffn_up_exps.weight");
    const Tensor& td = m.get(b + "ffn_down_exps.weight");
    const int n = (int) tg.ne[0], ff = (int) tg.ne[1];
    const int ids_h[3] = {3, a.n_expert / 2, a.n_expert - 1};
    const float w_h[3] = {0.5f, 0.3f, 0.2f};
    CK(cudaSetDevice(0));
    DevMat g = upload(tg, 0, 0, a.n_expert, 0, ff), u = upload(tu, 0, 0, a.n_expert, 0, ff), d = upload(td, 0, 0, a.n_expert, 0, n);
    std::vector<float> x(n);
    std::mt19937 rng(23);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng) * 0.1f;
    float *dx, *dh, *dout, *dw; int* did;
    CK(cudaMalloc(&dx, n * 4)); CK(cudaMalloc(&dh, (size_t) std::max(3 * ff, n) * 4)); CK(cudaMalloc(&dout, n * 4)); CK(cudaMalloc(&dw, 12)); CK(cudaMalloc(&did, 12));
    CK(cudaMemcpy(dx, x.data(), n * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw, w_h, 12, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(did, ids_h, 12, cudaMemcpyHostToDevice));
    float *dgy, *duy, *ddy;
    CK(cudaMalloc(&dgy, (size_t) 3 * ff * 4)); CK(cudaMalloc(&duy, (size_t) 3 * ff * 4)); CK(cudaMalloc(&ddy, (size_t) 3 * n * 4));
    gemv2(g, u, dx, dgy, duy, 3, did, ff, 0);   // gate and up as one launch, as in the token
    gemv(d, dgy, ddy, 3, did, ff, n, 0, duy);
    // the weighted sum as the all-reduce forms it, with this card the only member
    ArShared* sh = nullptr;
    CK(cudaHostAlloc(&sh, sizeof(ArShared), cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset((void*) sh, 0, sizeof(ArShared));
    int* ep; CK(cudaMalloc(&ep, 4)); CK(cudaMemset(ep, 0, 4));
    ar_fused<<<1, 512>>>(dh, sh, 0, 1, n, ep, dout, 0u, ddy, dw, 3);
    CK(cudaDeviceSynchronize());
    cudaFree(dgy); cudaFree(duy); cudaFree(ddy); cudaFree(ep); cudaFreeHost(sh);
    std::vector<float> got(n);
    CK(cudaMemcpy(got.data(), dout, n * 4, cudaMemcpyDeviceToHost));
    std::vector<double> ref(n, 0.0);
    std::vector<float> row(std::max(n, ff));
    for (int i = 0; i < 3; ++i) {
        std::vector<double> h(ff);
        for (int r = 0; r < ff; ++r) {
            double gv = 0, uv = 0;
            dequant_row(tg, (int64_t) ids_h[i] * ff + r, row.data());
            for (int k = 0; k < n; ++k) gv += (double) row[k] * x[k];
            dequant_row(tu, (int64_t) ids_h[i] * ff + r, row.data());
            for (int k = 0; k < n; ++k) uv += (double) row[k] * x[k];
            h[r] = gv / (1.0 + std::exp(-gv)) * uv;
        }
        for (int r = 0; r < n; ++r) {
            dequant_row(td, (int64_t) ids_h[i] * n + r, row.data());
            double v = 0;
            for (int k = 0; k < ff; ++k) v += (double) row[k] * h[k];
            ref[r] += w_h[i] * v;
        }
    }
    double worst = 0, mag = 0;
    for (int r = 0; r < n; ++r) { worst = std::max(worst, std::fabs(ref[r] - got[r])); mag = std::max(mag, std::fabs(ref[r])); }
    cudaFree(dx); cudaFree(dh); cudaFree(dout); cudaFree(dw); cudaFree(did);
    release(g); release(u); release(d);
    const bool ok = worst <= 1e-4 * std::max(mag, 1e-3);
    std::printf("  experts with gate+up as one launch, SiLU in the down GEMV and the weighted sum in the all-reduce, 3 experts of %s (%s/%s): worst |gpu - cpu| %.3g (largest output %.3g) %s\n",
                b.c_str(), traits(tg.type).name, traits(td.type).name, worst, mag, ok ? "ok" : "WRONG");
    return ok;
}

static int check(const Model& m) {
    std::printf("GEMV kernels against the CPU (first rows of one tensor of each kind and type):\n");
    std::map<std::string, bool> done;
    bool all = true;
    for (const auto& t : m.tensors) {
        if (!gemv_ok(t)) continue;
        Kind k = kind_of(t);
        if (k != K_DENSE && k != K_EXPERTS && k != K_HEAD) continue;
        std::string key = std::string(traits(t.type).name) + (k == K_EXPERTS ? "/exp" : "/dense");
        if (done[key]) continue;
        done[key] = true;
        all &= check_tensor(t, 0, k == K_EXPERTS ? t.ne[2] - 1 : 0, 16);
    }
    double err = attention_check(0);
    all &= err < 1e-4;
    all &= split_attn_check() < 1e-4;
    all &= ar_check();
    all &= experts_check(m);
    for (int ty : {(int) T_Q8_0, (int) T_Q6_K}) {   // the CPU expert kernels against the plain reference, one expert matrix each
        const Tensor* t = nullptr;
        for (const auto& u : m.tensors) if ((int) u.type == ty && kind_of(u) == K_EXPERTS) { t = &u; break; }
        if (t) {
            std::vector<float> x(t->ne[0]), row(t->ne[0]);
            std::mt19937 rng(21);
            std::normal_distribution<float> nd(0.f, 1.f);
            for (auto& v : x) v = nd(rng);
            double worst = 0, scale = 0;
            for (int64_t r = 0; r < 64; ++r) {
                dequant_row(*t, r, row.data());
                double ref = 0, mag = 0;
                for (int64_t k = 0; k < t->ne[0]; ++k) { ref += (double) row[k] * x[k]; mag += std::fabs((double) row[k] * x[k]); }
                worst = std::max(worst, std::fabs(ref - dot_row(t->type, t->data + r * t->row_bytes(), x.data(), t->ne[0])));
                scale = std::max(scale, mag);
            }
            bool ok = worst / scale < 1e-5;
            std::printf("  CPU AVX2 expert kernel, %s: worst |avx2 - reference| %.3g (%.2g of the sum of |terms|) %s\n", t->name.c_str(), worst,
                        worst / scale, ok ? "ok" : "WRONG");
            all &= ok;
        }
    }
    std::printf("%s\n", all ? "all kernels agree with the CPU" : "SOME KERNELS DISAGREE");
    return all ? 0 : 1;
}

// ---- attention --------------------------------------------------------------------------------------------------


// AE_ATT=1 takes the first kernel (for comparison); the default is the lean one
static int g_att = std::getenv("AE_ATT") ? std::atoi(std::getenv("AE_ATT")) : 2;
static void launch_partial(int G, dim3 grid, cudaStream_t s, const __half* K, const __half* V, const float* q, int ctx, int n_kv, int chunk,
                           float scale, float* part) {
    if (g_att == 1) {
        switch (G) {
            case 8: attn_decode_partial<8><<<grid, 256, 0, s>>>(K, V, q, ctx, n_kv, chunk, scale, part); return;
            case 12: attn_decode_partial<12><<<grid, 256, 0, s>>>(K, V, q, ctx, n_kv, chunk, scale, part); return;
        }
    } else {
        // heads a warp group takes: AE_HG picks (for the benches); the defaults are the fastest measured
        static int hg = std::getenv("AE_HG") ? std::atoi(std::getenv("AE_HG")) : 0;
        const int h = hg ? hg : (G == 8 ? 4 : 6);
        if (G == 8 && h == 8) { attn_decode_partial2<8, 8><<<grid, 256, 0, s>>>(K, V, q, ctx, n_kv, chunk, scale, part); return; }
        if (G == 8 && h == 4) { attn_decode_partial2<8, 4><<<grid, 256, 0, s>>>(K, V, q, ctx, n_kv, chunk, scale, part); return; }
        if (G == 8 && h == 2) { attn_decode_partial2<8, 2><<<grid, 256, 0, s>>>(K, V, q, ctx, n_kv, chunk, scale, part); return; }
        if (G == 12 && h == 12) { attn_decode_partial2<12, 12><<<grid, 256, 0, s>>>(K, V, q, ctx, n_kv, chunk, scale, part); return; }
        if (G == 12 && h == 6) { attn_decode_partial2<12, 6><<<grid, 256, 0, s>>>(K, V, q, ctx, n_kv, chunk, scale, part); return; }
        if (G == 12 && h == 3) { attn_decode_partial2<12, 3><<<grid, 256, 0, s>>>(K, V, q, ctx, n_kv, chunk, scale, part); return; }
    }
    std::fprintf(stderr, "no attention kernel for %d query heads per KV head\n", G);
    std::exit(1);
}

static void attention(const __half* K, const __half* V, const float* q, int ctx, int n_q, int n_kv, float* part, float* out, cudaStream_t s, int* chunks_out) {
    const int G = n_q / n_kv;
    // the same rule as the split attention: chunks grow until the card has at most 256 blocks (AE_ATT_CHUNK fixes it);
    // at 256K on one card that is 2048 positions a chunk (measured best: 1.86 ms a layer against 2.03 at 256, 2.35 at 4096)
    static const int chunk0 = std::getenv("AE_ATT_CHUNK") ? std::atoi(std::getenv("AE_ATT_CHUNK")) : 0;
    int chunk = chunk0 > 0 ? chunk0 : 256;
    if (chunk0 <= 0) while ((int64_t) ((ctx + chunk - 1) / chunk) * n_kv > 256) chunk *= 2;
    while ((ctx + chunk - 1) / chunk > 512) chunk *= 2;     // at most 512 x n_kv blocks
    const int chunks = (ctx + chunk - 1) / chunk;
    dim3 grid(chunks, n_kv);
    const float scale = 1.0f / std::sqrt((float) ATT_HD);
    launch_partial(G, grid, s, K, V, q, ctx, n_kv, chunk, scale, part);
    attn_decode_reduce<<<n_q, 256, 0, s>>>(part, chunks, n_q, out);
    if (chunks_out) *chunks_out = chunks;
}

static double attention_check(int dev) {
    CK(cudaSetDevice(dev));
    const int ctx = 3000, n_q = 16, n_kv = 2;
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<__half> K((size_t) ctx * n_kv * ATT_HD), V(K.size());
    std::vector<float> q((size_t) n_q * ATT_HD);
    for (auto& v : K) v = __float2half(nd(rng));
    for (auto& v : V) v = __float2half(nd(rng));
    for (auto& v : q) v = nd(rng);
    __half *dK, *dV; float *dq, *dpart, *dout;
    CK(cudaMalloc(&dK, K.size() * 2)); CK(cudaMalloc(&dV, V.size() * 2)); CK(cudaMalloc(&dq, q.size() * 4));
    CK(cudaMalloc(&dpart, (size_t) 512 * n_q * (ATT_HD + 2) * 4)); CK(cudaMalloc(&dout, q.size() * 4));
    CK(cudaMemcpy(dK, K.data(), K.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dV, V.data(), V.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    attention(dK, dV, dq, ctx, n_q, n_kv, dpart, dout, 0, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<float> got(q.size());
    CK(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost));
    double worst = 0;
    const double scale = 1.0 / std::sqrt((double) ATT_HD);
    for (int h = 0; h < n_q; ++h) {
        int kvh = h / (n_q / n_kv);
        std::vector<double> s(ctx);
        double mx = -1e300;
        for (int t = 0; t < ctx; ++t) {
            double d = 0;
            for (int i = 0; i < ATT_HD; ++i) d += (double) __half2float(K[((size_t) t * n_kv + kvh) * ATT_HD + i]) * q[(size_t) h * ATT_HD + i];
            s[t] = d * scale; mx = std::max(mx, s[t]);
        }
        double l = 0;
        for (int t = 0; t < ctx; ++t) { s[t] = std::exp(s[t] - mx); l += s[t]; }
        for (int i = 0; i < ATT_HD; ++i) {
            double o = 0;
            for (int t = 0; t < ctx; ++t) o += s[t] * __half2float(V[((size_t) t * n_kv + kvh) * ATT_HD + i]);
            worst = std::max(worst, std::fabs(o / l - got[(size_t) h * ATT_HD + i]));
        }
    }
    cudaFree(dK); cudaFree(dV); cudaFree(dq); cudaFree(dpart); cudaFree(dout);
    std::printf("  attention over an fp16 KV cache (3000 positions, 16 query / 2 KV heads, 256 wide): worst |gpu - cpu| %.3g %s\n",
                worst, worst < 1e-4 ? "ok" : "WRONG");
    return worst;
}

// ---- bench ------------------------------------------------------------------------------------------------------


// each card alone: a 1 GiB BF16 GEMV (2048 wide) and a 1 GiB Q8_0 one, read 20 times
static std::vector<double> card_speeds(bool print) {
    const int cards = std::min(n_cards(), 3);
    std::vector<double> gbs(cards);
    for (int c = 0; c < cards; ++c) {
        CK(cudaSetDevice(c));
        DevMat m; m.dev = c; m.type = W_BF16; m.cols = 2048; m.rows = 262144; m.row_bytes = 4096; m.w_stride = (size_t) m.rows * 4096;
        CK(cudaMalloc(&m.w, m.w_stride)); CK(cudaMemset(m.w, 0, m.w_stride));
        float *x, *y; CK(cudaMalloc(&x, 2048 * 4)); CK(cudaMemset(x, 0, 2048 * 4)); CK(cudaMalloc(&y, m.rows * 4));
        gemv(m, x, y, 1, nullptr, 0, 0, 0);
        CK(cudaDeviceSynchronize());
        double t0 = now_ms();
        for (int i = 0; i < 20; ++i) gemv(m, x, y, 1, nullptr, 0, 0, 0);
        CK(cudaDeviceSynchronize());
        double ms = (now_ms() - t0) / 20;
        gbs[c] = (double) m.w_stride / ms / 1e6;
        DevMat q; q.dev = c; q.type = W_Q8; q.cols = 2048; q.rows = 262144; q.row_bytes = 2048; q.w_stride = (size_t) q.rows * 2048;
        q.d_stride = (size_t) q.rows * 64;
        CK(cudaMalloc(&q.w, q.w_stride)); CK(cudaMemset(q.w, 0, q.w_stride)); CK(cudaMalloc(&q.d, q.d_stride * 2)); CK(cudaMemset(q.d, 0, q.d_stride * 2));
        gemv(q, x, y, 1, nullptr, 0, 0, 0);
        CK(cudaDeviceSynchronize());
        t0 = now_ms();
        for (int i = 0; i < 20; ++i) gemv(q, x, y, 1, nullptr, 0, 0, 0);
        CK(cudaDeviceSynchronize());
        double qms = (now_ms() - t0) / 20;
        if (print) std::printf("card %d alone: BF16 GEMV %.0f GB/s, Q8_0 GEMV %.0f GB/s\n", c, gbs[c], (double) (q.w_stride + q.d_stride * 2) / qms / 1e6);
        release(m); release(q); cudaFree(x); cudaFree(y);
    }
    return gbs;
}

static double allreduce_latency(int cards, int n, int iters, bool fused, bool ll = false) {
    ArShared* sh = nullptr;
    CK(cudaHostAlloc(&sh, sizeof(ArShared), cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset((void*) sh, 0, sizeof(ArShared));
    ArLL* shl = nullptr;
    CK(cudaHostAlloc(&shl, sizeof(ArLL), cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset((void*) shl, 0, sizeof(ArLL));
    std::vector<cudaStream_t> s(cards);
    std::vector<float*> x(cards);
    std::vector<int*> ep(cards);
    std::vector<cudaGraphExec_t> exec(cards);
    for (int c = 0; c < cards; ++c) {
        CK(cudaSetDevice(c));
        CK(cudaStreamCreateWithFlags(&s[c], cudaStreamNonBlocking));
        CK(cudaMalloc(&x[c], n * 4)); CK(cudaMemset(x[c], 0, n * 4));
        CK(cudaMalloc(&ep[c], 4)); CK(cudaMemset(ep[c], 0, 4));
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(s[c], cudaStreamCaptureModeThreadLocal));
        for (int r = 0; r < 100; ++r) {
            if (ll) ar_ll<<<1, 512, 0, s[c]>>>(x[c], shl, c, cards, n, ep[c], x[c]);
            else if (fused) ar_fused<<<1, 512, 0, s[c]>>>(x[c], sh, c, cards, n, ep[c], x[c]);
            else {
                ar_publish<<<1, 256, 0, s[c]>>>(x[c], sh, c, n, ep[c]);
                ar_gather<<<1, 256, 0, s[c]>>>(x[c], sh, cards, n, ep[c]);
            }
        }
        CK(cudaStreamEndCapture(s[c], &g));
        CK(cudaGraphInstantiate(&exec[c], g, 0));
    }
    auto run = [&]() {
        for (int c = 0; c < cards; ++c) { CK(cudaSetDevice(c)); CK(cudaGraphLaunch(exec[c], s[c])); }
        for (int c = 0; c < cards; ++c) { CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(s[c])); }
    };
    run();
    double t0 = now_ms();
    for (int i = 0; i < iters; ++i) run();
    double us = (now_ms() - t0) * 1000.0 / (iters * 100.0);
    for (int c = 0; c < cards; ++c) { CK(cudaSetDevice(c)); cudaFree(x[c]); cudaFree(ep[c]); cudaGraphExecDestroy(exec[c]); cudaStreamDestroy(s[c]); }
    cudaFreeHost(sh);
    cudaFreeHost(shl);
    return us;
}

// attention of every attention layer over `ctx` positions of fp16 KV, the layers' caches spread over the cards
static void attention_bench(const Model& m, double ctx_d) {
    Arch a = arch_of(m);
    const int ctx = (int) ctx_d, layers = n_attn_layers(a), cards = std::min(n_cards(), 3);
    std::printf("attention over a %d-position fp16 KV cache, %d layers (K+V %.2f GiB a layer, %.2f GiB in all, spread over %d cards):\n",
                ctx, layers, gib((double) ctx * a.n_kv * (a.head_k + a.head_v) * 2), gib((double) ctx * a.n_kv * (a.head_k + a.head_v) * 2 * layers), cards);
    std::vector<std::vector<std::pair<__half*, __half*>>> kv(cards);
    std::vector<float*> q(cards), part(cards), out(cards);
    std::vector<cudaStream_t> s(cards);
    const size_t per = (size_t) ctx * a.n_kv * ATT_HD;
    for (int l = 0; l < layers; ++l) {
        int c = l % cards;
        CK(cudaSetDevice(c));
        __half *K, *V;
        CK(cudaMalloc(&K, per * 2)); CK(cudaMalloc(&V, per * 2));
        CK(cudaMemset(K, 0, per * 2)); CK(cudaMemset(V, 0, per * 2));
        kv[c].push_back({K, V});
    }
    for (int c = 0; c < cards; ++c) {
        CK(cudaSetDevice(c));
        CK(cudaStreamCreateWithFlags(&s[c], cudaStreamNonBlocking));
        CK(cudaMalloc(&q[c], (size_t) a.n_head * ATT_HD * 4)); CK(cudaMemset(q[c], 0, (size_t) a.n_head * ATT_HD * 4));
        CK(cudaMalloc(&part[c], (size_t) 512 * a.n_head * (ATT_HD + 2) * 4));
        CK(cudaMalloc(&out[c], (size_t) a.n_head * ATT_HD * 4));
        size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot));
        std::printf("  card %d holds %zu layer(s) of KV; %.2f GiB left on it\n", c, kv[c].size(), gib((double) fr));
    }
    // one layer alone, then every layer of a token one after the other (as a token runs them)
    int chunks = 0;
    CK(cudaSetDevice(0));
    attention(kv[0][0].first, kv[0][0].second, q[0], ctx, a.n_head, a.n_kv, part[0], out[0], s[0], &chunks);
    CK(cudaStreamSynchronize(s[0]));
    const int iters = 20;
    double t0 = now_ms();
    for (int i = 0; i < iters; ++i) attention(kv[0][0].first, kv[0][0].second, q[0], ctx, a.n_head, a.n_kv, part[0], out[0], s[0], nullptr);
    CK(cudaStreamSynchronize(s[0]));
    double one = (now_ms() - t0) / iters;
    double bytes = (double) per * 2 * 2;
    std::printf("  one layer: %.3f ms (%d chunks; %.0f GB/s of KV read)\n", one, chunks, bytes / one / 1e6);
    t0 = now_ms();
    for (int i = 0; i < iters; ++i)
        for (int l = 0; l < layers; ++l) {
            int c = l % cards; CK(cudaSetDevice(c));
            auto& p = kv[c][l / cards];
            attention(p.first, p.second, q[c], ctx, a.n_head, a.n_kv, part[c], out[c], s[c], nullptr);
            CK(cudaStreamSynchronize(s[c]));
        }
    double all = (now_ms() - t0) / iters;
    std::printf("  every attention layer of a token, in order: %.2f ms\n", all);
    for (int c = 0; c < cards; ++c) {
        CK(cudaSetDevice(c));
        for (auto& p : kv[c]) { cudaFree(p.first); cudaFree(p.second); }
        cudaFree(q[c]); cudaFree(part[c]); cudaFree(out[c]); cudaStreamDestroy(s[c]);
    }
}


static unsigned g_backoff = std::getenv("AE_BACKOFF_NS") ? (unsigned) std::atoi(std::getenv("AE_BACKOFF_NS")) : 0u;
struct Pool;
struct SockPool;
static void sock_start(SockPool& p, std::function<void(int)> f);
static void sock_wait(SockPool& p);
static int sock_threads(const SockPool& p);
static void pool_run(Pool& p, std::function<void(int)> f);
static int pool_threads(const Pool& p);

// ---- a whole token's weights, layer by layer ------------------------------------------------------------------------
// What a decode step reads, in order, as one CUDA graph per card: each layer's mixer matrices (attention or GDN, the
// hyper-connection maps), an all-reduce, its FFN matrices (router, shared expert) and its routed experts (top-k, chosen
// at random each layer), an all-reduce; then the output head.  cards = 1: everything whole on one card (the bytes a
// layer split reads, one card at a time).  cards = 3: every matrix split by rows, each card a third of the experts.
// The cards cannot hold every layer's experts at once, so one layer's experts stand in for all of them.
// cpu_per_token > 0: that many of a token's routed experts run on the CPU instead (spread over the layers), from RAM,
// at the same time as the cards; the CPU joins each layer's FFN all-reduce as one more member.
static double token_pass(const Model& m, int cards, int iters, double* bytes_out, int cpu_per_token = 0, Pool* pool = nullptr,
                         SockPool* sp0 = nullptr, SockPool* sp1 = nullptr) {
    Arch a = arch_of(m);
    const int layers = a.n_layer - a.nextn;
    int src = 0;
    while (!m.find("blk." + std::to_string(src) + ".ffn_gate_exps.weight")) ++src;
    const std::string base = "blk." + std::to_string(src) + ".";
    const Tensor& tg = m.get(base + "ffn_gate_exps.weight");
    const Tensor& tu = m.get(base + "ffn_up_exps.weight");
    const Tensor& td = m.get(base + "ffn_down_exps.weight");
    const int E = a.n_expert, k = a.n_used, ff = (int) tg.ne[1], n = (int) tg.ne[0];
    struct C {
        cudaStream_t s; float *x, *y, *gy, *uy, *h, *dy, *out, *w; int* epoch;
        DevMat g, u, d; std::vector<int*> ids; std::vector<int> count;
        std::vector<std::vector<DevMat>> mixer, ffn; std::vector<DevMat> head;
    };
    std::vector<C> cs(cards);
    ArShared* sh = nullptr;
    CK(cudaHostAlloc(&sh, sizeof(ArShared), cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset((void*) sh, 0, sizeof(ArShared));
    double bytes = 0;
    for (int c = 0; c < cards; ++c) {
        C& q = cs[c];
        CK(cudaSetDevice(c));
        CK(cudaStreamCreateWithFlags(&q.s, cudaStreamNonBlocking));
        CK(cudaMalloc(&q.x, 1 << 22)); CK(cudaMemset(q.x, 0, 1 << 22));
        CK(cudaMalloc(&q.y, (size_t) 260000 * 4));
        CK(cudaMalloc(&q.gy, (size_t) k * ff * 4)); CK(cudaMalloc(&q.uy, (size_t) k * ff * 4));
        CK(cudaMalloc(&q.h, (size_t) k * ff * 4)); CK(cudaMalloc(&q.dy, (size_t) k * n * 4));
        CK(cudaMemset(q.dy, 0, (size_t) k * n * 4));
        CK(cudaMalloc(&q.out, n * 4)); CK(cudaMalloc(&q.w, k * 4)); CK(cudaMemset(q.w, 0, k * 4));
        CK(cudaMalloc(&q.epoch, 4)); CK(cudaMemset(q.epoch, 0, 4));
        int e0 = E * c / cards, e1 = E * (c + 1) / cards;
        q.g = upload(tg, c, e0, e1 - e0, 0, tg.ne[1]);
        q.u = upload(tu, c, e0, e1 - e0, 0, tu.ne[1]);
        q.d = upload(td, c, e0, e1 - e0, 0, td.ne[1]);
        q.mixer.resize(layers); q.ffn.resize(layers);
    }
    for (const auto& t : m.tensors) {
        Kind kd = kind_of(t);
        int l = layer_of(t.name);
        if (!(kd == K_DENSE || kd == K_HEAD) || !gemv_ok(t)) continue;
        if (kd == K_DENSE && (l < 0 || l >= layers)) continue;
        const bool ffn = t.name.find("ffn_") != std::string::npos || t.name.find("shexp") != std::string::npos;
        for (int c = 0; c < cards; ++c) {
            int64_t r0 = t.ne[1] * c / cards, r1 = t.ne[1] * (c + 1) / cards;
            if (r1 <= r0) continue;
            DevMat dm = upload(t, c, 0, 1, r0, r1 - r0);
            dm.name = t.name;
            if (kd == K_HEAD) cs[c].head.push_back(dm);
            else (ffn ? cs[c].ffn[l] : cs[c].mixer[l]).push_back(dm);
        }
        bytes += (double) t.nbytes;
    }
    bytes += (double) (tg.nbytes + tu.nbytes + td.nbytes) / E * k * layers;
    std::mt19937 rng(11);
    const bool numa = sp0 && sp1;
    const bool local = sp0 && !sp1;   // one pool, every CPU expert copied whole into its socket's memory
    const bool cpu = cpu_per_token > 0 && (pool || sp0) && cards > 1;
    std::vector<int> cpu_cnt(layers, 0);
    if (cpu) for (int l = 0; l < layers; ++l) cpu_cnt[l] = (int) ((int64_t) cpu_per_token * (l + 1) / layers - (int64_t) cpu_per_token * l / layers);
    for (int l = 0; l < layers; ++l) {
        std::vector<int> all(E);
        for (int e = 0; e < E; ++e) all[e] = e;
        std::shuffle(all.begin(), all.end(), rng);
        for (int c = 0; c < cards; ++c) {
            int e0 = E * c / cards, e1 = E * (c + 1) / cards;
            std::vector<int> mine;
            for (int j = 0; j < k - cpu_cnt[l]; ++j) if (all[j] >= e0 && all[j] < e1) mine.push_back(all[j] - e0);
            cs[c].count.push_back((int) mine.size());
            mine.resize(k, 0);
            CK(cudaSetDevice(c));
            int* d; CK(cudaMalloc(&d, k * 4));
            CK(cudaMemcpy(d, mine.data(), k * 4, cudaMemcpyHostToDevice));
            cs[c].ids.push_back(d);
        }
    }
    std::vector<cudaGraphExec_t> exec(cards);
    for (int c = 0; c < cards; ++c) {
        C& q = cs[c];
        CK(cudaSetDevice(c));
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(q.s, cudaStreamCaptureModeThreadLocal));
        static const bool no_ar = std::getenv("AE_NO_AR") != nullptr, no_gemv = std::getenv("AE_NO_GEMV") != nullptr;
        // pairs that read the same input in the model (attention K and V, the shared expert's gate and up) go as one
        // launch, unless AE_NO_PAIR
        static const bool no_pair = std::getenv("AE_NO_PAIR") != nullptr;
        auto launch_list = [&](std::vector<DevMat>& v) {
            auto suffix = [](const std::string& nm) { size_t p = nm.find('.', 4); return p == std::string::npos ? nm : nm.substr(p + 1); };
            std::vector<bool> done(v.size(), false);
            for (size_t i = 0; i < v.size(); ++i) {
                if (done[i]) continue;
                const std::string si = suffix(v[i].name);
                const char* partner = si == "attn_k.weight" ? "attn_v.weight" : si == "ffn_gate_shexp.weight" ? "ffn_up_shexp.weight" : nullptr;
                size_t j = v.size();
                if (partner && !no_pair)
                    for (size_t t = 0; t < v.size(); ++t) if (!done[t] && t != i && suffix(v[t].name) == partner && pairable(v[i], v[t])) { j = t; break; }
                if (j < v.size()) { gemv2(v[i], v[j], q.x, q.y, q.y + 130000, 1, nullptr, 0, q.s); done[j] = true; }
                else gemv(v[i], q.x, q.y, 1, nullptr, 0, 0, q.s);
                done[i] = true;
            }
        };
        for (int l = 0; l < layers; ++l) {
            if (!no_gemv) launch_list(q.mixer[l]);
            if (cards > 1 && !no_ar) ar_fused<<<1, 512, 0, q.s>>>(q.y, sh, c, cards, a.n_embd, q.epoch, q.x);
            if (!no_gemv) launch_list(q.ffn[l]);
            const int cnt = q.count[l];
            if (std::getenv("AE_UNFUSED")) {
                if (cnt > 0) {
                    gemv(q.g, q.x, q.gy, cnt, q.ids[l], 0, ff, q.s);
                    gemv(q.u, q.x, q.uy, cnt, q.ids[l], 0, ff, q.s);
                    silu_mul<<<(cnt * ff + 255) / 256, 256, 0, q.s>>>(q.gy, q.uy, q.h, cnt * ff);
                    gemv(q.d, q.h, q.dy, cnt, q.ids[l], ff, n, q.s);
                }
                moe_combine<<<(n + 255) / 256, 256, 0, q.s>>>(q.dy, q.w, std::max(cnt, 1), n, q.out);
            } else if (cnt > 0 && !no_gemv) {
                // SiLU folded into the down GEMV's input load; the weighted sum folded into the all-reduce below
                if (no_pair) { gemv(q.g, q.x, q.gy, cnt, q.ids[l], 0, ff, q.s); gemv(q.u, q.x, q.uy, cnt, q.ids[l], 0, ff, q.s); }
                else gemv2(q.g, q.u, q.x, q.gy, q.uy, cnt, q.ids[l], ff, q.s);
                gemv(q.d, q.gy, q.dy, cnt, q.ids[l], ff, n, q.s, q.uy);
            }
            if (cards > 1 && !no_ar) {
                if (std::getenv("AE_UNFUSED")) ar_fused<<<1, 512, 0, q.s>>>(q.out, sh, c, cards + (cpu ? 1 : 0), a.n_embd, q.epoch, q.x, cpu ? g_backoff : 0u);
                else ar_fused<<<1, 512, 0, q.s>>>(q.out, sh, c, cards + (cpu ? 1 : 0), a.n_embd, q.epoch, q.x, cpu ? g_backoff : 0u, q.dy, q.w, cnt);
            }
        }
        if (!no_gemv) for (auto& dm : q.head) gemv(dm, q.x, q.y, 1, nullptr, 0, 0, q.s);
        CK(cudaStreamEndCapture(q.s, &g));
        CK(cudaGraphInstantiate(&exec[c], g, 0));
    }
    auto run = [&]() {
        for (int c = 0; c < cards; ++c) { CK(cudaSetDevice(c)); CK(cudaGraphLaunch(exec[c], cs[c].s)); }
        for (int c = 0; c < cards; ++c) { CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(cs[c].s)); }
    };
    // the CPU member: per layer, wait for the mixer all-reduce, sum it, run this layer's CPU experts (the layer's own
    // Q8_0 weights from RAM), publish the sum as one more slot of the FFN all-reduce
    std::thread cpu_main;
    std::vector<void*> numa_bufs;
    if (cpu) {
        struct LayerW { const Tensor *g, *u, *d; std::vector<int> ids; };
        std::vector<LayerW> lw(layers);
        int fallback = -1;
        for (int l = 0; l < layers && fallback < 0; ++l) {
            const Tensor* g = m.find("blk." + std::to_string(l) + ".ffn_gate_exps.weight");
            if (g && (g->type == T_Q8_0 || g->type == T_Q6_K)) fallback = l;
        }
        for (int l = 0; l < layers; ++l) {
            int src_l = l;
            const Tensor* g = m.find("blk." + std::to_string(l) + ".ffn_gate_exps.weight");
            const Tensor* u = m.find("blk." + std::to_string(l) + ".ffn_up_exps.weight");
            const Tensor* d = m.find("blk." + std::to_string(l) + ".ffn_down_exps.weight");
            auto cpu_ok = [](const Tensor* t) { return t && (t->type == T_Q8_0 || t->type == T_Q6_K); };
            if (!(cpu_ok(g) && cpu_ok(u) && cpu_ok(d) && g->type == u->type)) src_l = fallback;
            const std::string b = "blk." + std::to_string(src_l) + ".";
            lw[l] = {&m.get(b + "ffn_gate_exps.weight"), &m.get(b + "ffn_up_exps.weight"), &m.get(b + "ffn_down_exps.weight"), {}};
            for (int j = 0; j < cpu_cnt[l]; ++j) lw[l].ids.push_back((int) (rng() % E));
        }
        const int tokens = iters + 2;
        // NUMA: half of every CPU expert's rows copied into memory on socket 0, half on socket 1 (first touched by a
        // thread pinned there), so each socket's pool reads only its own memory
        // row sizes are a layer's own: a UD quant mixes types from layer to layer
        const int parts = local ? 1 : 2;   // a socket holds 1/parts of every expert's rows
        std::vector<std::vector<size_t>> off(layers);
        size_t total = 0;
        for (int l = 0; l < layers; ++l) {
            const size_t per_expert = 2 * (size_t) (ff / parts) * lw[l].g->row_bytes() + (size_t) (n / parts) * lw[l].d->row_bytes();
            for (size_t j = 0; j < lw[l].ids.size(); ++j) { off[l].push_back(total); total += (per_expert + 63) / 64 * 64; }
        }
        uint8_t* sock_buf[2] = {nullptr, nullptr};
        if ((numa || local) && total > 0) {
            for (int sk = 0; sk < parts; ++sk) {
                std::thread([&, sk]() {
                    // first touch from the socket that will read it: socket 1 for the second part, or for a local pool moved there
                    static const int pb = std::getenv("AE_PIN_BASE") ? std::atoi(std::getenv("AE_PIN_BASE")) : 0;
                    pin_core(sk || (local && pb >= 14) ? 31 : 1);
                    uint8_t* b = (uint8_t*) std::aligned_alloc(4096, (total + 4095) / 4096 * 4096);
                    std::memset(b, 0, total);
                    for (int l = 0; l < layers; ++l)
                        for (size_t j = 0; j < lw[l].ids.size(); ++j) {
                            const int e = lw[l].ids[j];
                            uint8_t* dst = b + off[l][j];
                            const int64_t g0 = (int64_t) e * ff + (int64_t) sk * (ff / parts);
                            const size_t rg = lw[l].g->row_bytes(), rd = lw[l].d->row_bytes();
                            std::memcpy(dst, lw[l].g->data + g0 * rg, (size_t) (ff / parts) * rg);
                            std::memcpy(dst + (size_t) (ff / parts) * rg, lw[l].u->data + g0 * rg, (size_t) (ff / parts) * rg);
                            const int64_t d0 = (int64_t) e * n + (int64_t) sk * (n / parts);
                            std::memcpy(dst + 2 * (size_t) (ff / parts) * rg, lw[l].d->data + d0 * rd, (size_t) (n / parts) * rd);
                        }
                    sock_buf[sk] = b;
                    numa_bufs.push_back(b);
                }).join();
            }
        }
        cpu_main = std::thread([&, lw, tokens, off, sock_buf, parts]() {
            pin_core((std::getenv("AE_PIN_BASE") ? std::atoi(std::getenv("AE_PIN_BASE")) : 0) + 2);
            std::vector<float> x(n), h((size_t) k * ff), yd((size_t) k * n), y(n);
            const int T = pool ? pool_threads(*pool) : 1;
            int e = 0;
            double t_wait = 0, t_work = 0, t_read = 0, t_exp = 0, t_mark = now_ms();
            const bool verify = std::getenv("AE_CPU_VERIFY") != nullptr;
            long verify_bad = 0, verify_n = 0;
            for (int tok = 0; tok < tokens; ++tok)
                for (int l = 0; l < layers; ++l) {
                    const int em = e + 1;
                    for (int c = 0; c < cards; ++c) while (sh->flag[c] < em) _mm_pause();
                    std::atomic_thread_fence(std::memory_order_acquire);
                    double t_in = now_ms();
                    if (tok >= 2) t_wait += t_in - t_mark;
                    for (int i = 0; i < n; ++i) { float v = 0.f; for (int c = 0; c < cards; ++c) v += sh->slot[c][em & 1][i]; x[i] = v; }
                    const double t_x = now_ms();
                    if (tok >= 2) t_read += t_x - t_in;
                    const LayerW& L = lw[l];
                    const int cnt = (int) L.ids.size();
                    if (cnt > 0 && (numa || local)) {
                        const int hf = ff / parts, hn = n / parts;
                        const size_t rg = L.g->row_bytes(), rd = L.d->row_bytes();
                        auto gu = [&](int sk) {
                            return [&, sk](int t) {
                                const int T2 = sock_threads(sk ? *sp1 : *sp0);
                                const int64_t tot = (int64_t) cnt * hf;
                                for (int64_t i = tot * t / T2; i < tot * (t + 1) / T2; ++i) {
                                    const int64_t j = i / hf, rr = i % hf;
                                    const uint8_t* b = sock_buf[sk] + off[l][j];
                                    float g = dot_row(L.g->type, b + rr * rg, x.data(), n);
                                    float u = dot_row(L.u->type, b + (size_t) hf * rg + rr * rg, x.data(), n);
                                    h[j * ff + sk * hf + rr] = g / (1.f + std::exp(-g)) * u;
                                }
                            };
                        };
                        auto dn = [&](int sk) {
                            return [&, sk](int t) {
                                const int T2 = sock_threads(sk ? *sp1 : *sp0);
                                const int64_t tot = (int64_t) cnt * hn;
                                for (int64_t i = tot * t / T2; i < tot * (t + 1) / T2; ++i) {
                                    const int64_t j = i / hn, rr = i % hn;
                                    const uint8_t* b = sock_buf[sk] + off[l][j] + 2 * (size_t) hf * rg;
                                    yd[j * n + sk * hn + rr] = dot_row(L.d->type, b + rr * rd, h.data() + j * ff, ff);
                                }
                            };
                        };
                        if (local) {
                            sock_start(*sp0, gu(0)); sock_wait(*sp0);
                            sock_start(*sp0, dn(0)); sock_wait(*sp0);
                        } else {
                            sock_start(*sp0, gu(0)); sock_start(*sp1, gu(1)); sock_wait(*sp0); sock_wait(*sp1);
                            sock_start(*sp0, dn(0)); sock_start(*sp1, dn(1)); sock_wait(*sp0); sock_wait(*sp1);
                        }
                    } else if (cnt > 0) {
                        pool_run(*pool, [&](int t) {
                            const int64_t total = (int64_t) cnt * ff;
                            for (int64_t i = total * t / T; i < total * (t + 1) / T; ++i) {
                                const int64_t r = (int64_t) L.ids[i / ff] * ff + i % ff;
                                float g = dot_row(L.g->type, L.g->data + r * L.g->row_bytes(), x.data(), n);
                                float u = dot_row(L.u->type, L.u->data + r * L.u->row_bytes(), x.data(), n);
                                h[i] = g / (1.f + std::exp(-g)) * u;
                            }
                        });
                        pool_run(*pool, [&](int t) {
                            const int64_t total = (int64_t) cnt * n;
                            for (int64_t i = total * t / T; i < total * (t + 1) / T; ++i) {
                                const int64_t j = i / n, r = (int64_t) L.ids[j] * n + i % n;
                                yd[i] = dot_row(L.d->type, L.d->data + r * L.d->row_bytes(), h.data() + j * ff, ff);
                            }
                        });
                    }
                    const double t_e = now_ms();
                    if (tok >= 2) t_exp += t_e - t_x;
                    // AE_CPU_VERIFY=1: the first token's experts from the copies, against the same experts read in place
                    if (verify && tok == 0 && cnt > 0 && (numa || local)) {
                        std::vector<float> hr(ff);
                        for (int j = 0; j < cnt; ++j) {
                            for (int r = 0; r < ff; ++r) {
                                const int64_t row = (int64_t) L.ids[j] * ff + r;
                                float g = dot_row(L.g->type, L.g->data + row * L.g->row_bytes(), x.data(), n);
                                float u = dot_row(L.u->type, L.u->data + row * L.u->row_bytes(), x.data(), n);
                                hr[r] = g / (1.f + std::exp(-g)) * u;
                            }
                            for (int r = 0; r < n; ++r) {
                                const int64_t row = (int64_t) L.ids[j] * n + r;
                                const float ref = dot_row(L.d->type, L.d->data + row * L.d->row_bytes(), hr.data(), ff);
                                if (ref != yd[(size_t) j * n + r]) ++verify_bad;
                                ++verify_n;
                            }
                        }
                    }
                    for (int i = 0; i < n; ++i) { float v = 0.f; for (int j = 0; j < cnt; ++j) v += yd[(size_t) j * n + i]; y[i] = v / k; }
                    float* dst = sh->slot[cards][(em + 1) & 1];
                    std::memcpy(dst, y.data(), (size_t) n * 4);
                    std::atomic_thread_fence(std::memory_order_release);
                    sh->flag[cards] = em + 1;
                    e = em + 1;
                    t_mark = now_ms();
                    if (tok >= 2) t_work += t_mark - t_in;
                }
            if (verify) std::printf("  CPU experts from the copies against in place: %ld of %ld outputs differ\n", verify_bad, verify_n);
            if (std::getenv("AE_CPU_TRACE"))
                std::printf("  CPU member, a token: %.2f ms waiting for the cards' mixer all-reduce, %.2f ms its own (reading the sum %.2f, experts %.2f, "
                            "publishing %.2f)\n", t_wait / (tokens - 2), t_work / (tokens - 2), t_read / (tokens - 2), t_exp / (tokens - 2),
                            (t_work - t_read - t_exp) / (tokens - 2));
        });
    }
    run(); run();
    double t0 = now_ms();
    for (int i = 0; i < iters; ++i) run();
    double ms = (now_ms() - t0) / iters;
    if (cpu_main.joinable()) cpu_main.join();
    for (void* b : numa_bufs) std::free(b);
    for (int c = 0; c < cards; ++c) {
        C& q = cs[c];
        CK(cudaSetDevice(c));
        for (auto& v : q.mixer) for (auto& dm : v) release(dm);
        for (auto& v : q.ffn) for (auto& dm : v) release(dm);
        for (auto& dm : q.head) release(dm);
        release(q.g); release(q.u); release(q.d);
        for (int* d : q.ids) cudaFree(d);
        cudaFree(q.x); cudaFree(q.y); cudaFree(q.gy); cudaFree(q.uy); cudaFree(q.h); cudaFree(q.dy); cudaFree(q.out);
        cudaFree(q.w); cudaFree(q.epoch);
        cudaGraphExecDestroy(exec[c]);
        cudaStreamDestroy(q.s);
    }
    cudaFreeHost(sh);
    if (bytes_out) *bytes_out = bytes;
    return ms;
}

// ---- attention split over the cards by position -------------------------------------------------------------------
struct SplitAttn {
    int cards, ctx, n_q, n_kv, layers;
    std::vector<int> c0, cn;                                  // each card's first position and count
    std::vector<std::vector<std::pair<__half*, __half*>>> kv; // [card][layer]
    std::vector<float*> q, part, mine, out;
    std::vector<int*> epoch;
    std::vector<cudaStream_t> s;
    ArShared* sh = nullptr;
};

static void split_attn_init(SplitAttn& A, int cards, int ctx, int n_q, int n_kv, int layers) {
    A.cards = cards; A.ctx = ctx; A.n_q = n_q; A.n_kv = n_kv; A.layers = layers;
    CK(cudaHostAlloc(&A.sh, sizeof(ArShared), cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset((void*) A.sh, 0, sizeof(ArShared));
    A.kv.resize(cards); A.q.resize(cards); A.part.resize(cards); A.mine.resize(cards); A.out.resize(cards);
    A.epoch.resize(cards); A.s.resize(cards);
    for (int c = 0; c < cards; ++c) {
        int a0 = (int) ((int64_t) ctx * c / cards), a1 = (int) ((int64_t) ctx * (c + 1) / cards);
        A.c0.push_back(a0); A.cn.push_back(a1 - a0);
        CK(cudaSetDevice(c));
        CK(cudaStreamCreateWithFlags(&A.s[c], cudaStreamNonBlocking));
        const size_t per = (size_t) (a1 - a0) * n_kv * ATT_HD;
        for (int l = 0; l < layers; ++l) {
            __half *K, *V;
            CK(cudaMalloc(&K, per * 2)); CK(cudaMalloc(&V, per * 2));
            CK(cudaMemset(K, 0, per * 2)); CK(cudaMemset(V, 0, per * 2));
            A.kv[c].push_back({K, V});
        }
        CK(cudaMalloc(&A.q[c], (size_t) n_q * ATT_HD * 4)); CK(cudaMemset(A.q[c], 0, (size_t) n_q * ATT_HD * 4));
        CK(cudaMalloc(&A.part[c], (size_t) 512 * n_q * (ATT_HD + 2) * 4));
        CK(cudaMalloc(&A.mine[c], (size_t) n_q * (ATT_HD + 2) * 4));
        CK(cudaMalloc(&A.out[c], (size_t) n_q * ATT_HD * 4));
        CK(cudaMalloc(&A.epoch[c], 4)); CK(cudaMemset(A.epoch[c], 0, 4));
    }
}

static void split_attn_free(SplitAttn& A) {
    for (int c = 0; c < A.cards; ++c) {
        CK(cudaSetDevice(c));
        for (auto& p : A.kv[c]) { cudaFree(p.first); cudaFree(p.second); }
        cudaFree(A.q[c]); cudaFree(A.part[c]); cudaFree(A.mine[c]); cudaFree(A.out[c]); cudaFree(A.epoch[c]);
        cudaStreamDestroy(A.s[c]);
    }
    cudaFreeHost(A.sh);
}

// one layer on card c (enqueue only): its positions, its partial, the swap, the combine
static void split_attn_layer(SplitAttn& A, int c, int l) {
    const int G = A.n_q / A.n_kv, n = A.cn[c];
    // chunks grow until a card has at most 256 blocks: at 256K that is 1024 positions a chunk (168 blocks), measured
    // best on both models (Swift 8.46 to 7.71 ms, Qwen3.8 14.66 to 13.00 ms against 256). AE_ATT_CHUNK=n fixes it.
    static const int chunk0 = std::getenv("AE_ATT_CHUNK") ? std::atoi(std::getenv("AE_ATT_CHUNK")) : 0;
    int chunk = chunk0 > 0 ? chunk0 : 256;
    if (chunk0 <= 0) while ((int64_t) ((n + chunk - 1) / chunk) * A.n_kv > 256) chunk *= 2;
    while ((n + chunk - 1) / chunk > 512) chunk *= 2;
    const int chunks = (n + chunk - 1) / chunk;
    dim3 grid(chunks, A.n_kv);
    const float scale = 1.0f / std::sqrt((float) ATT_HD);
    auto& p = A.kv[c][l];
    launch_partial(G, grid, A.s[c], p.first, p.second, A.q[c], n, A.n_kv, chunk, scale, A.part[c]);
    attn_reduce_partial<<<A.n_q, 256, 0, A.s[c]>>>(A.part[c], chunks, A.n_q, A.mine[c]);
    if (A.cards > 1) {
        ar_publish<<<1, 256, 0, A.s[c]>>>(A.mine[c], A.sh, c, A.n_q * (ATT_HD + 2), A.epoch[c]);
        attn_gather_combine<<<A.n_q, 256, 0, A.s[c]>>>(A.sh, A.cards, A.n_q, A.epoch[c], A.out[c]);
    }
}

static double split_attn_check() {
    const int cards = std::min(n_cards(), 3), ctx = 3001, n_q = 24, n_kv = 2;
    SplitAttn A;
    split_attn_init(A, cards, ctx, n_q, n_kv, 1);
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<__half> K((size_t) ctx * n_kv * ATT_HD), V(K.size());
    std::vector<float> q((size_t) n_q * ATT_HD);
    for (auto& v : K) v = __float2half(nd(rng));
    for (auto& v : V) v = __float2half(nd(rng));
    for (auto& v : q) v = nd(rng);
    for (int c = 0; c < cards; ++c) {
        CK(cudaSetDevice(c));
        const size_t off = (size_t) A.c0[c] * n_kv * ATT_HD, cnt = (size_t) A.cn[c] * n_kv * ATT_HD;
        CK(cudaMemcpy(A.kv[c][0].first, K.data() + off, cnt * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(A.kv[c][0].second, V.data() + off, cnt * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(A.q[c], q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    }
    for (int c = 0; c < cards; ++c) { CK(cudaSetDevice(c)); split_attn_layer(A, c, 0); }
    double worst = 0;
    const double scale = 1.0 / std::sqrt((double) ATT_HD);
    std::vector<std::vector<float>> got(cards, std::vector<float>(q.size()));
    for (int c = 0; c < cards; ++c) {
        CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(A.s[c]));
        CK(cudaMemcpy(got[c].data(), A.out[c], q.size() * 4, cudaMemcpyDeviceToHost));
    }
    for (int h = 0; h < n_q; ++h) {
        int kvh = h / (n_q / n_kv);
        std::vector<double> sc(ctx);
        double mx = -1e300;
        for (int t = 0; t < ctx; ++t) {
            double d = 0;
            for (int i = 0; i < ATT_HD; ++i) d += (double) __half2float(K[((size_t) t * n_kv + kvh) * ATT_HD + i]) * q[(size_t) h * ATT_HD + i];
            sc[t] = d * scale; mx = std::max(mx, sc[t]);
        }
        double L = 0;
        for (int t = 0; t < ctx; ++t) { sc[t] = std::exp(sc[t] - mx); L += sc[t]; }
        for (int i = 0; i < ATT_HD; ++i) {
            double o = 0;
            for (int t = 0; t < ctx; ++t) o += sc[t] * __half2float(V[((size_t) t * n_kv + kvh) * ATT_HD + i]);
            for (int c = 0; c < cards; ++c) worst = std::max(worst, std::fabs(o / L - got[c][(size_t) h * ATT_HD + i]));
        }
    }
    split_attn_free(A);
    std::printf("  attention split over %d cards by position (3001 positions, 24 query / 2 KV heads), every card's result: worst |gpu - cpu| %.3g %s\n",
                cards, worst, worst < 1e-4 ? "ok" : "WRONG");
    return worst;
}

static void split_attn_bench(const Model& m, int ctx) {
    Arch a = arch_of(m);
    const int cards = std::min(n_cards(), 3), layers = n_attn_layers(a);
    SplitAttn A;
    split_attn_init(A, cards, ctx, a.n_head, a.n_kv, layers);
    std::printf("attention split over %d cards by position: each card holds %d of the %d positions of all %d layers (%.2f GiB of fp16 K+V a card)\n",
                cards, A.cn[0], ctx, layers, gib((double) A.cn[0] * a.n_kv * ATT_HD * 2 * 2 * layers));
    std::vector<cudaGraphExec_t> exec(cards);
    for (int c = 0; c < cards; ++c) {
        CK(cudaSetDevice(c));
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(A.s[c], cudaStreamCaptureModeThreadLocal));
        for (int l = 0; l < layers; ++l) split_attn_layer(A, c, l);
        CK(cudaStreamEndCapture(A.s[c], &g));
        CK(cudaGraphInstantiate(&exec[c], g, 0));
    }
    auto run = [&]() {
        for (int c = 0; c < cards; ++c) { CK(cudaSetDevice(c)); CK(cudaGraphLaunch(exec[c], A.s[c])); }
        for (int c = 0; c < cards; ++c) { CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(A.s[c])); }
    };
    run();
    const int iters = 10;
    double t0 = now_ms();
    for (int i = 0; i < iters; ++i) run();
    double ms = (now_ms() - t0) / iters;
    std::printf("  every attention layer of a token at %d positions: %.2f ms (%.2f ms a layer)\n", ctx, ms, ms / layers);
    for (int c = 0; c < cards; ++c) { CK(cudaSetDevice(c)); cudaGraphExecDestroy(exec[c]); }
    split_attn_free(A);
}


// ---- routed experts on the CPU (the ones that do not fit on the cards) -----------------------------------------------
// One Q8_0 row . x with AVX2: the int8 quants widened to float, the activations kept in float (no activation
// quantisation), the fp16 block scale converted by F16C.
// One Q8_0 row against N vectors at once: the row's int8 values widened once a block for all N; each result is the
// same sequence of operations as one vector alone (per lane: four FMAs into a block sum from +0, then acc += d * sum,
// blocks in order; the lanes summed as below), so every result has the bits of the one-vector dot.  U blocks a turn
// (independent block sums in flight: the one-vector case is bound by its FMA chain, not by the loads).
template <int N, int U>
static inline void dot_q8_n(const uint8_t* p, const float* const* xs, int64_t cols, float* out) {
    __m256 acc[N];
    for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
    const __m256 z = _mm256_setzero_ps();
    const int64_t nb = cols / 32;
    auto widen = [](const uint8_t* q) { return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q)))); };
    int64_t b = 0;
    for (; b + U <= nb; b += U) {
        __m256 q[U][4], d[U];
        for (int u = 0; u < U; ++u) {
            const uint8_t* blk = p + 34 * (b + u);
            uint16_t h;
            std::memcpy(&h, blk, 2);
            d[u] = _mm256_set1_ps(_cvtsh_ss(h));
            for (int k = 0; k < 4; ++k) q[u][k] = widen(blk + 2 + 8 * k);
        }
        for (int t = 0; t < N; ++t) {
            __m256 sm[U];
            for (int u = 0; u < U; ++u) {
                const float* xb = xs[t] + 32 * (b + u);
                __m256 s0 = _mm256_fmadd_ps(q[u][0], _mm256_loadu_ps(xb), z);
                s0 = _mm256_fmadd_ps(q[u][1], _mm256_loadu_ps(xb + 8), s0);
                s0 = _mm256_fmadd_ps(q[u][2], _mm256_loadu_ps(xb + 16), s0);
                sm[u] = _mm256_fmadd_ps(q[u][3], _mm256_loadu_ps(xb + 24), s0);
            }
            for (int u = 0; u < U; ++u) acc[t] = _mm256_fmadd_ps(d[u], sm[u], acc[t]);
        }
    }
    for (; b < nb; ++b) {
        const uint8_t* blk = p + 34 * b;
        uint16_t h;
        std::memcpy(&h, blk, 2);
        const __m256 d = _mm256_set1_ps(_cvtsh_ss(h));
        __m256 q[4];
        for (int k = 0; k < 4; ++k) q[k] = widen(blk + 2 + 8 * k);
        for (int t = 0; t < N; ++t) {
            const float* xb = xs[t] + 32 * b;
            __m256 s0 = _mm256_fmadd_ps(q[0], _mm256_loadu_ps(xb), z);
            s0 = _mm256_fmadd_ps(q[1], _mm256_loadu_ps(xb + 8), s0);
            s0 = _mm256_fmadd_ps(q[2], _mm256_loadu_ps(xb + 16), s0);
            s0 = _mm256_fmadd_ps(q[3], _mm256_loadu_ps(xb + 24), s0);
            acc[t] = _mm256_fmadd_ps(d, s0, acc[t]);
        }
    }
    for (int t = 0; t < N; ++t) {
        __m128 lo = _mm256_castps256_ps128(acc[t]), hi = _mm256_extractf128_ps(acc[t], 1);
        lo = _mm_add_ps(lo, hi);
        lo = _mm_hadd_ps(lo, lo);
        lo = _mm_hadd_ps(lo, lo);
        out[t] = _mm_cvtss_f32(lo);
    }
}

static float dot_q8_row(const uint8_t* p, const float* x, int64_t cols) {
    float r;
    dot_q8_n<1, 2>(p, &x, cols, &r);
    return r;
}

// the reference form (one block at a time), for dotcheck
static float dot_q8_row_ref(const uint8_t* p, const float* x, int64_t cols) {
    __m256 acc = _mm256_setzero_ps();
    for (int64_t b = 0; b < cols / 32; ++b) {
        const uint8_t* blk = p + 34 * b;
        uint16_t h; std::memcpy(&h, blk, 2);
        const float d = _cvtsh_ss(h);
        const float* xb = x + 32 * b;
        __m256 s = _mm256_setzero_ps();
        for (int k = 0; k < 4; ++k) {
            __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk + 2 + 8 * k));
            __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
            s = _mm256_fmadd_ps(qf, _mm256_loadu_ps(xb + 8 * k), s);
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), s, acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

static float dot_q6k_row(const uint8_t* p, const float* x, int64_t cols);
static int dot16_check();

// one row against n vectors: Q8_0 four at a time, other types one by one
static void dot_rows(int type, const uint8_t* p, const float* const* xs, int n, int64_t cols, float* out) {
    if (type != T_Q8_0) { for (int t = 0; t < n; ++t) out[t] = type == T_Q6_K ? dot_q6k_row(p, xs[t], cols) : dot_q8_row(p, xs[t], cols); return; }
    int t = 0;
    for (; t + 4 <= n; t += 4) dot_q8_n<4, 1>(p, xs + t, cols, out + t);
    switch (n - t) {
        case 3: dot_q8_n<3, 1>(p, xs + t, cols, out + t); break;
        case 2: dot_q8_n<2, 1>(p, xs + t, cols, out + t); break;
        case 1: dot_q8_n<1, 2>(p, xs + t, cols, out + t); break;
        default: break;
    }
}

// dotcheck: the fast forms against the reference, bit for bit, and their speeds
static int dot_check() {
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> ud(-2.f, 2.f);
    std::uniform_int_distribution<int> qd(-127, 127);
    const int cols = 2048, rows = 768, T = 7;
    std::vector<uint8_t> w((size_t) rows * cols / 32 * 34);
    for (size_t b = 0; b < w.size() / 34; ++b) {
        const uint16_t h = _cvtss_sh(ud(rng) * 0.01f, 0);
        std::memcpy(&w[b * 34], &h, 2);
        for (int k = 0; k < 32; ++k) w[b * 34 + 2 + k] = (uint8_t) (int8_t) qd(rng);
    }
    std::vector<std::vector<float>> x(T, std::vector<float>(cols));
    for (auto& v : x) for (auto& f : v) f = ud(rng);
    const float* xs[T];
    for (int t = 0; t < T; ++t) xs[t] = x[t].data();
    long bad = 0;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = w.data() + (size_t) r * cols / 32 * 34;
        float got[T];
        for (int n = 1; n <= T; ++n) {
            dot_rows(T_Q8_0, row, xs, n, cols, got);
            for (int t = 0; t < n; ++t) { const float ref = dot_q8_row_ref(row, xs[t], cols); bad += std::memcmp(&ref, &got[t], 4) != 0; }
        }
        const float one = dot_q8_row(row, xs[0], cols), ref = dot_q8_row_ref(row, xs[0], cols);
        bad += std::memcmp(&one, &ref, 4) != 0;
    }
    auto time = [&](auto f) { const double t0 = now_ms(); for (int it = 0; it < 20; ++it) f(); return (now_ms() - t0) / 20; };
    volatile float sink = 0;
    const double t_ref = time([&] { for (int r = 0; r < rows; ++r) for (int t = 0; t < 4; ++t) sink = sink + dot_q8_row_ref(w.data() + (size_t) r * cols / 32 * 34, xs[t], cols); });
    const double t_one = time([&] { for (int r = 0; r < rows; ++r) for (int t = 0; t < 4; ++t) sink = sink + dot_q8_row(w.data() + (size_t) r * cols / 32 * 34, xs[t], cols); });
    const double t_four = time([&] { float o[4]; for (int r = 0; r < rows; ++r) { dot_rows(T_Q8_0, w.data() + (size_t) r * cols / 32 * 34, xs, 4, cols, o); sink = sink + o[0]; } });
    std::printf("dot_q8: %ld results differ from the reference (of %d); 768x2048 rows x 4 vectors, one core: reference %.2f ms, "
                "unrolled %.2f ms, four at once %.2f ms\n", bad, rows * (T * (T + 1) / 2 + 1), t_ref, t_one, t_four);
    return dot16_check() || bad ? 1 : 0;
}

// One Q6_K row . x with AVX2, in ggml's layout (a 256-value block: 128 bytes of low 4 bits, 64 of high 2 bits, 16 int8
// scales, an fp16 scale). The six-bit values are put together 32 at a time in byte lanes (half a block's low bits
// in two 32-byte loads, its high bits in one), widened to float 8 at a time; activations stay in float.
static float dot_q6k_row(const uint8_t* p, const float* x, int64_t cols) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    const __m256i m0F = _mm256_set1_epi8(0x0F), m03 = _mm256_set1_epi8(0x03), c32 = _mm256_set1_epi8(32);
    // 32 signed six-bit values . xx[0..31]: the first 16 scaled by s0, the next 16 by s1
    auto acc32 = [&](__m256i q, const float* xx, float s0, float s1) {
        const __m128i lo = _mm256_castsi256_si128(q), hi = _mm256_extracti128_si256(q, 1);
        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
        const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
        const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
        const __m256 g0 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xx + 8), _mm256_mul_ps(f0, _mm256_loadu_ps(xx)));
        const __m256 g1 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xx + 24), _mm256_mul_ps(f2, _mm256_loadu_ps(xx + 16)));
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(s0), g0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(s1), g1, acc1);
    };
    for (int64_t b = 0; b < cols / 256; ++b) {
        const uint8_t* ql = p + 210 * b;
        const uint8_t* qh = ql + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(ql + 192);
        uint16_t hd; std::memcpy(&hd, ql + 208, 2);
        const float d = _cvtsh_ss(hd);
        const float* y = x + 256 * b;
        for (int half = 0; half < 2; ++half) {
            const __m256i A = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql));
            const __m256i C = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
            const __m256i H = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
            const __m256i q1 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(A, m0F), _mm256_slli_epi16(_mm256_and_si256(H, m03), 4)), c32);
            const __m256i q2 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(C, m0F),
                                               _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(H, 2), m03), 4)), c32);
            const __m256i q3 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(A, 4), m0F),
                                               _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(H, 4), m03), 4)), c32);
            const __m256i q4 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(C, 4), m0F),
                                               _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(H, 6), m03), 4)), c32);
            acc32(q1, y, d * sc[0], d * sc[1]);
            acc32(q2, y + 32, d * sc[2], d * sc[3]);
            acc32(q3, y + 64, d * sc[4], d * sc[5]);
            acc32(q4, y + 96, d * sc[6], d * sc[7]);
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    }
    const __m256 acc = _mm256_add_ps(acc0, acc1);
    __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}
static float dot_row(int type, const uint8_t* p, const float* x, int64_t cols) {
    return type == T_Q6_K ? dot_q6k_row(p, x, cols) : dot_q8_row(p, x, cols);
}
// the integer products of the engine's CPU experts (cpu_dot.h) against the float ones, and the speeds
static int dot16_check() {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    int bad = 0;
    for (int q6 = 1; q6 >= 0; --q6) {
        const int cols = 2560, rows = 640, N = 7, rb = q6 ? 2100 : 2720, bb = q6 ? 210 : 34, ho = q6 ? 208 : 0;
        std::vector<uint8_t> w((size_t) rows * rb + 8192);
        for (auto& v : w) v = (uint8_t) rng();
        for (size_t i = 0; i < (size_t) rows * rb / bb; ++i) { const uint16_t h = _cvtss_sh(0.001f * (float) (1 + i % 7), 0); std::memcpy(&w[i * bb + ho], &h, 2); }
        std::vector<float> x((size_t) N * cols);
        for (auto& v : x) { v = nd(rng); v *= v * v; }
        Act16 A;
        A.size(N, cols, q6);
        for (int i = 0; i < N; ++i) A.set(i, &x[(size_t) i * cols]);
        double err = 0, all = 0;
        for (int n = 1; n <= N; ++n)
            for (int r = 0; r < rows; ++r) {
                const int id[N] = {3, 1, 0, 6, 5, 2, 4};
                float o[N];
                dot_rows16(q6, &w[(size_t) r * rb], A, id, n, o);
                for (int t = 0; t < n; ++t) {
                    const double a = dot_row(q6 ? T_Q6_K : T_Q8_0, &w[(size_t) r * rb], &x[(size_t) id[t] * cols], cols);
                    err += (a - o[t]) * (a - o[t]); all += a * a;
                }
            }
        volatile float sink = 0;
        auto time = [&](auto f) { const double t0 = now_ms(); for (int it = 0; it < 20; ++it) for (int r = 0; r < rows; ++r) sink = sink + f(&w[(size_t) r * rb]); return (double) rows * rb * 20 / (now_ms() - t0) / 1e6; };
        const double rel = std::sqrt(err / all), f1 = time([&](const uint8_t* p) { return dot_row(q6 ? T_Q6_K : T_Q8_0, p, x.data(), cols); });
        double v[4];
        for (int n = 1; n <= 4; ++n) v[n - 1] = time([&](const uint8_t* p) { const int id[4] = {0, 1, 2, 3}; float o[4]; dot_rows16(q6, p, A, id, n, o); return o[0]; });
        std::printf("%s in integers: %.1e off the float product; one core %.1f GB/s for one input (float: %.1f), %.1f for two, %.1f for four\n",
                    q6 ? "Q6_K" : "Q8_0", rel, v[0], f1, v[1], v[3]);
        bad += rel > 3e-4;
    }
    return bad;
}

// Threads that stay up and spin between jobs, so a layer's experts cost a wake-up of a few microseconds, not a spawn.
struct Pool {
    int n;
    std::vector<std::thread> th;
    std::atomic<int> gen{0}, done{0};
    std::atomic<bool> stop{false};
    std::function<void(int)> job;
    // pinned: the pool's threads take physical cores 2, 3, ... (the remote's 2 x 16 cores are 0-31; 32-63 are their
    // hyper-thread siblings), leaving core 0 to the thread that launches the cards' graphs and core 1 to the CPU member
    explicit Pool(int threads) : n(threads) {
        for (int t = 1; t < n; ++t)
            th.emplace_back([this, t]() {
                // socket 0's cores (0-15) by default: measured faster than alternating the sockets (AE_PIN_BOTH_SOCKETS=1)
                static const int base = std::getenv("AE_PIN_BASE") ? std::atoi(std::getenv("AE_PIN_BASE")) : 0;
                if (std::getenv("AE_PIN_BOTH_SOCKETS")) pin_core(t % 2 ? 16 + (t + 1) / 2 : 2 + t / 2);
                else pin_core(base + 2 + t);
                int seen = 0;
                for (;;) {
                    while (gen.load(std::memory_order_acquire) == seen) {
                        if (stop.load(std::memory_order_relaxed)) return;
                        _mm_pause();
                    }
                    if (stop.load(std::memory_order_acquire)) return;
                    seen = gen.load(std::memory_order_acquire);
                    job(t);
                    done.fetch_add(1, std::memory_order_acq_rel);
                }
            });
    }
    void run(std::function<void(int)> f) {
        job = std::move(f);
        done.store(0, std::memory_order_release);
        gen.fetch_add(1, std::memory_order_acq_rel);
        job(0);
        while (done.load(std::memory_order_acquire) < n - 1) _mm_pause();
    }
    ~Pool() { stop.store(true, std::memory_order_release); gen.fetch_add(1); for (auto& t : th) t.join(); }
};

// A pool whose threads all work (the caller only starts and waits), pinned to the given cores: one for each socket, so
// two can run at once, each on memory local to its socket.
struct SockPool {
    int n;
    std::vector<std::thread> th;
    // each on its own cache line: the workers poll gen, write done once a job, and read job; the member thread polls
    // done (from the other socket for socket 0's pool)
    alignas(64) std::atomic<int> gen{0};
    alignas(64) std::atomic<int> done{0};
    alignas(64) std::atomic<bool> stop{false};
    alignas(64) std::function<void(int)> job;
    char pad_[64];
    explicit SockPool(const std::vector<int>& cores) : n((int) cores.size()) {
        for (int t = 0; t < n; ++t)
            th.emplace_back([this, t, core = cores[t]]() {
                pin_core(core);
                int seen = 0;
                for (;;) {
                    // between requests (not between layers) back off, so an idle engine does not hold its cores at 100%
                    for (long spins = 0; gen.load(std::memory_order_acquire) == seen;) {
                        if (stop.load(std::memory_order_relaxed)) return;
                        if (++spins > 2000000) std::this_thread::sleep_for(std::chrono::microseconds(50));
                        else _mm_pause();
                    }
                    if (stop.load(std::memory_order_acquire)) return;
                    seen = gen.load(std::memory_order_acquire);
                    job(t);
                    done.fetch_add(1, std::memory_order_acq_rel);
                }
            });
    }
    void start(std::function<void(int)> f) {
        job = std::move(f);
        done.store(0, std::memory_order_release);
        gen.fetch_add(1, std::memory_order_acq_rel);
    }
    void wait() { while (done.load(std::memory_order_acquire) < n) _mm_pause(); }
    ~SockPool() { stop.store(true, std::memory_order_release); gen.fetch_add(1); for (auto& t : th) t.join(); }
};

// cpubench: the token path's CPU experts on synthetic Q8_0 experts of Swift's shape (2048 x 512), no cards: per call
// `cnt` random experts, gate/up then down, rows split over one pool (socket 1) or two (each socket its half of every
// expert's rows, from its own memory), the calling thread on core 16 as in the engine
static int cpu_bench(int argc, char** argv) {
    const int E = 2048, ff = 512, nexp = 640;
    const int threads = argc > 2 ? std::atoi(argv[2]) : 10, cnt = argc > 3 ? std::atoi(argv[3]) : 2, calls = 3000;
    pin_core(16);
    const size_t rg = E / 32 * 34, rd = ff / 32 * 34;
    for (int P : {1, 2}) {
        const int hf = ff / P, hn = E / P;
        const size_t per = ((2 * (size_t) hf * rg + (size_t) hn * rd) + 63) / 64 * 64, total = per * nexp;
        uint8_t* buf[2] = {nullptr, nullptr};
        std::vector<std::thread> th;
        for (int p = 0; p < P; ++p)
            th.emplace_back([&, p]() {
                pin_core(P == 1 || p == 1 ? 31 : 1);
                const size_t sz = (total + 4095) / 4096 * 4096;
                uint8_t* b = (uint8_t*) std::aligned_alloc(4096, sz);
                std::mt19937 rng(p);
                for (size_t o = 0; o < sz; o += 34) { const uint16_t h = 0x2000 + (rng() & 0x3ff); std::memcpy(b + o, &h, 2); }
                for (size_t o = 0; o < sz; o += 64) if (o % 34 > 2) b[o] = (uint8_t) rng();
                buf[p] = b;
            });
        for (auto& t : th) t.join();
        const std::vector<int> c0 = pool_cores(0, threads), c1 = pool_cores(1, threads);
        std::unique_ptr<SockPool> pool[2];
        if (P == 1) pool[0] = std::make_unique<SockPool>(c1);
        else { pool[0] = std::make_unique<SockPool>(c0); pool[1] = std::make_unique<SockPool>(c1); }
        // each buffer on cache lines of its own (adjacent heap blocks put x, read by every thread for every row, on a
        // line with the first of hbuf, written by one thread: from two sockets that line goes back and forth all the time)
        AlignedBuf<float> x(E), hbuf((size_t) std::max(cnt, 1) * ff), yd((size_t) std::max(cnt, 1) * E);
        for (int i = 0; i < E; ++i) x[i] = 0.01f;
        std::mt19937 rng(7);
        std::vector<int> ex(cnt);
        double t_gu = 0, t_dn = 0;
        // per thread: the delay from the start to its beginning, and its busy time (gate/up and down together)
        std::vector<double> d0[2], b0[2];
        for (int p = 0; p < P; ++p) { d0[p].assign(pool[p]->n, 0); b0[p].assign(pool[p]->n, 0); }
        double t_start = 0;
        const bool rec = true;
        for (int it = 0; it < calls + 200; ++it) {
            for (int j = 0; j < cnt; ++j) ex[j] = (int) (rng() % nexp);
            auto gu = [&](int p) {
                return [&, p](int t) {
                    const double s0 = now_ms();
                    const int TT = pool[p]->n;
                    const int64_t tot = (int64_t) cnt * hf;
                    for (int64_t i = tot * t / TT; i < tot * (t + 1) / TT; ++i) {
                        const int64_t j = i / hf, rr = i % hf;
                        const uint8_t* b = buf[p] + (size_t) ex[j] * per;
                        const float g = dot_q8_row(b + rr * rg, x.data(), E), u = dot_q8_row(b + (size_t) hf * rg + rr * rg, x.data(), E);
                        hbuf[(size_t) j * ff + (size_t) p * hf + rr] = g / (1.f + std::exp(-g)) * u;
                    }
                    if (rec && it >= 200) { d0[p][t] += s0 - t_start; b0[p][t] += now_ms() - s0; }
                };
            };
            auto dn = [&](int p) {
                return [&, p](int t) {
                    const double s0 = now_ms();
                    const int TT = pool[p]->n;
                    const int64_t tot = (int64_t) cnt * hn;
                    for (int64_t i = tot * t / TT; i < tot * (t + 1) / TT; ++i) {
                        const int64_t j = i / hn, rr = i % hn;
                        const uint8_t* b = buf[p] + (size_t) ex[j] * per + 2 * (size_t) hf * rg;
                        yd[(size_t) j * E + (size_t) p * hn + rr] = dot_q8_row(b + rr * rd, hbuf.data() + (size_t) j * ff, ff);
                    }
                    if (rec && it >= 200) { d0[p][t] += s0 - t_start; b0[p][t] += now_ms() - s0; }
                };
            };
            const double t0 = now_ms();
            t_start = t0;
            for (int p = 0; p < P; ++p) pool[p]->start(gu(p));
            for (int p = 0; p < P; ++p) pool[p]->wait();
            const double t1 = now_ms();
            t_start = t1;
            for (int p = 0; p < P; ++p) pool[p]->start(dn(p));
            for (int p = 0; p < P; ++p) pool[p]->wait();
            const double t2 = now_ms();
            if (it >= 200) { t_gu += t1 - t0; t_dn += t2 - t1; }
        }
        const double mb = cnt * (2.0 * ff * rg + (double) E * rd) / 1e6;
        std::printf("P=%d, %zu+%zu threads, %d experts a call: gate/up %.1f us, down %.1f us, %.1f us a call (%.1f GB/s)\n", P, P == 2 ? c0.size() : 0, c1.size(), cnt,
                    1000 * t_gu / calls, 1000 * t_dn / calls, 1000 * (t_gu + t_dn) / calls, mb / ((t_gu + t_dn) / calls));
        for (int p = 0; p < P; ++p) {
            std::printf("   socket %d threads (core: start delay / busy, us a call):", P == 1 ? 1 : p);
            const std::vector<int>& cs = P == 1 || p == 1 ? c1 : c0;
            for (int t = 0; t < pool[p]->n; ++t) std::printf(" %d:%.0f/%.0f", cs[t], 1000 * d0[p][t] / calls, 1000 * b0[p][t] / calls);
            std::printf("\n");
        }
        pool[0].reset(); pool[1].reset();
        for (int p = 0; p < P; ++p) std::free(buf[p]);
    }
    return 0;
}

static void pool_run(Pool& p, std::function<void(int)> f) { p.run(std::move(f)); }
static void sock_start(SockPool& p, std::function<void(int)> f) { p.start(std::move(f)); }
static void sock_wait(SockPool& p) { p.wait(); }
static int sock_threads(const SockPool& p) { return p.n; }
static int pool_threads(const Pool& p) { return p.n; }

// `count` random experts of random layers (each its own layer's real weights, from the mapped file): gate and up, then
// down, rows split over the pool.  per_layer = false: all of them in one batch (two barriers).  per_layer = true: in
// `rounds` rounds, as a token meets them layer by layer (two barriers a round).  Returns ms; bytes read to bytes_out.
static double cpu_experts(const Model& m, int count, Pool& pool, bool per_layer, int rounds, double* bytes_out) {
    Arch a = arch_of(m);
    std::vector<int> layers;
    for (int l = 0; l < a.n_layer - a.nextn; ++l) {
        const Tensor* g = m.find("blk." + std::to_string(l) + ".ffn_gate_exps.weight");
        const Tensor* d = m.find("blk." + std::to_string(l) + ".ffn_down_exps.weight");
        const Tensor* u = m.find("blk." + std::to_string(l) + ".ffn_up_exps.weight");
        auto ok = [](const Tensor* t) { return t && (t->type == T_Q8_0 || t->type == T_Q6_K); };
        if (ok(g) && ok(d) && ok(u)) layers.push_back(l);
    }
    if (layers.empty()) return -1;
    std::mt19937 rng(17);
    struct Job { const Tensor *g, *u, *d; int e; };
    std::vector<Job> jobs;
    for (int j = 0; j < count; ++j) {
        int l = layers[rng() % layers.size()];
        const std::string b = "blk." + std::to_string(l) + ".";
        jobs.push_back({&m.get(b + "ffn_gate_exps.weight"), &m.get(b + "ffn_up_exps.weight"), &m.get(b + "ffn_down_exps.weight"), (int) (rng() % a.n_expert)});
    }
    const int64_t n = jobs[0].g->ne[0], ff = jobs[0].g->ne[1];
    std::vector<float> x(n, 0.01f), h((size_t) count * ff), y((size_t) count * n);
    double bytes = 0;
    for (auto& j : jobs) bytes += (double) (j.g->nbytes + j.u->nbytes + j.d->nbytes) / a.n_expert;
    const int T = pool.n;
    auto span = [&](int j0, int j1) {
        const int64_t c = j1 - j0;
        pool.run([&, j0, c](int t) {
            const int64_t total = c * ff;
            for (int64_t i = total * t / T; i < total * (t + 1) / T; ++i) {
                const Job& j = jobs[j0 + i / ff];
                const int64_t r = (int64_t) j.e * ff + i % ff;
                float g = dot_row(j.g->type, j.g->data + r * j.g->row_bytes(), x.data(), n);
                float u = dot_row(j.u->type, j.u->data + r * j.u->row_bytes(), x.data(), n);
                h[(size_t) j0 * ff + i] = g / (1.f + std::exp(-g)) * u;
            }
        });
        pool.run([&, j0, c](int t) {
            const int64_t total = c * n;
            for (int64_t i = total * t / T; i < total * (t + 1) / T; ++i) {
                const int64_t jj = j0 + i / n;
                const Job& j = jobs[jj];
                const int64_t r = (int64_t) j.e * n + i % n;
                y[(size_t) j0 * n + i] = dot_row(j.d->type, j.d->data + r * j.d->row_bytes(), h.data() + jj * ff, ff);
            }
        });
    };
    auto run = [&]() {
        if (!per_layer) { span(0, count); return; }
        for (int r = 0; r < rounds; ++r) span(count * r / rounds, count * (r + 1) / rounds);
    };
    run();
    double t0 = now_ms();
    const int iters = 5;
    for (int i = 0; i < iters; ++i) run();
    if (bytes_out) *bytes_out = bytes;
    return (now_ms() - t0) / iters;
}


// One token's weights on the cards with `cnt` routed experts on the CPU at once. The CPU layout is chosen by the share
// (measured on the remote): up to 40% of a token's experts, one pool of 10 threads on socket 1 with every CPU expert
// copied whole into socket 1's memory; above that, one pool on each socket (20 threads), each expert's rows split
// over both sockets' memory. AE_LOCAL=1 / AE_NUMA=1 force one or the other, AE_IN_PLACE=1 reads the mapped file on
// socket 0 (12 threads), AE_CPU_THREADS sets the threads.
static double hybrid_token(const Model& m, int cards, int cnt, std::string* label) {
    Arch a = arch_of(m);
    const int layers = a.n_layer - a.nextn;
    const double share = (double) cnt / (a.n_used * layers);
    const bool in_place = std::getenv("AE_IN_PLACE") != nullptr;
    const bool numa = !in_place && (std::getenv("AE_NUMA") || (!std::getenv("AE_LOCAL") && share > 0.40));
    const bool local = !in_place && !numa;
    const int threads = std::getenv("AE_CPU_THREADS") ? std::atoi(std::getenv("AE_CPU_THREADS")) : in_place ? 12 : numa ? 20 : 10;
    if (!in_place) setenv("AE_PIN_BASE", "14", 0);   // the CPU member on core 16 (socket 1)
    pin_core(0);
    Pool pool(in_place ? threads : 1);
    std::unique_ptr<SockPool> s0, s1;
    if (numa) {
        std::vector<int> c0, c1;
        for (int i = 0; i < threads / 2; ++i) { c0.push_back(3 + i); c1.push_back(17 + i); }
        s0 = std::make_unique<SockPool>(c0);
        s1 = std::make_unique<SockPool>(c1);
    }
    if (local) {
        std::vector<int> cl;
        for (int i = 0; i < threads; ++i) cl.push_back(17 + i);
        s0 = std::make_unique<SockPool>(cl);
    }
    if (label) {
        char buf[160];
        std::snprintf(buf, sizeof buf, "%d threads, %s", threads, numa ? "both sockets, each expert's rows split over their memory"
                      : local ? "socket 1, experts copied into its memory" : "socket 0, the file read in place");
        *label = buf;
    }
    return token_pass(m, cards, 10, nullptr, cnt, &pool, s0.get(), s1.get());
}

static int bench(const Model& m, double ctx) {
    Arch a = arch_of(m);
    const int cards = std::min(n_cards(), 3);
    for (int c = 0; c < cards; ++c) for (int d = 0; d < cards; ++d) if (c != d) {
        int can = 0; cudaDeviceCanAccessPeer(&can, c, d);
        if (can) std::printf("card %d can reach card %d directly (P2P)\n", c, d);
    }
    card_speeds(true);
    std::printf("all-reduce of %d floats over %d cards through mapped host memory, inside a CUDA graph: %.1f us (two kernels), %.1f us (one)\n",
                a.n_embd, cards, allreduce_latency(cards, a.n_embd, 20, false), allreduce_latency(cards, a.n_embd, 20, true));
    double bytes = 0;
    double one = token_pass(m, 1, 10, &bytes);
    std::printf("one token's weights (%.2f GiB: every dense matrix of every layer, %d routed experts a layer, the head), one card: %.2f ms (%.0f GB/s), %.1f tok/s\n",
                gib(bytes), a.n_used, one, bytes / one / 1e6, 1000.0 / one);
    double three = token_pass(m, cards, 10, nullptr);
    std::printf("the same split over %d cards, two all-reduces a layer: %.2f ms (%.0f GB/s), %.1f tok/s: %.2fx\n", cards, three, bytes / three / 1e6,
                1000.0 / three, one / three);
    attention_bench(m, ctx);
    split_attn_bench(m, (int) ctx);
    // the experts that would not be on the cards: as many as the plan leaves in RAM, if each were missed at that rate
    Plan p = make_plan(m, ctx, false);
    const int layers = a.n_layer - a.nextn;
    const int missed = (int) std::lround((1.0 - p.experts_on_cards) * a.n_used * layers);
    for (int threads : {16, 32}) {
        Pool pool(threads);
        double eb = 0;
        double ms = cpu_experts(m, std::max(missed, 1), pool, false, 1, &eb);
        if (ms < 0) { std::printf("CPU experts: this model's experts are neither Q8_0 nor Q6_K; not measured\n"); break; }
        double ms_l = cpu_experts(m, std::max(missed, 1), pool, true, layers, nullptr);
        std::printf("CPU, %d threads: %d routed experts from RAM (%.0f%% of a token's %d, the share the cards cannot hold; %.0f MB): "
                    "%.2f ms in one batch (%.0f GB/s), %.2f ms layer by layer (%d rounds)\n",
                    threads, std::max(missed, 1), 100.0 * (1.0 - p.experts_on_cards), a.n_used * layers, eb / 1e6, ms, eb / ms / 1e6, ms_l, layers);
    }
    if (missed > 0 && cards > 1) {
        // AE_CPU_EXPERTS=a,b,c: the counts to try (default: the plan's share, then the share at 85% and 90% hits)
        std::vector<int> counts = {missed, (int) std::lround(0.15 * a.n_used * layers), (int) std::lround(0.10 * a.n_used * layers)};
        if (const char* e = std::getenv("AE_CPU_EXPERTS")) {
            counts.clear();
            for (const char* q = e; *q;) { counts.push_back(std::atoi(q)); while (*q && *q != ',') ++q; if (*q) ++q; }
        }
        for (int cnt : counts) {
            std::string how;
            double t = hybrid_token(m, cards, cnt, &how);
            std::printf("one token's weights on %d cards with %d of its %d routed experts (%.0f%%) on the CPU (%s) at the same time, the CPU a 4th member "
                        "of each FFN all-reduce: %.2f ms, %.1f tok/s\n", cards, cnt, a.n_used * layers, 100.0 * cnt / (a.n_used * layers), how.c_str(), t, 1000.0 / t);
        }
    }
    return 0;
}


// every dense matrix of two layers (the first recurrent one and the first attention one) at its one-third row slice on
// card 0, and an expert's three matrices: microseconds a launch inside a graph of 100, and GB/s
static void prof(const Model& m) {
    Arch a = arch_of(m);
    int rec = -1, att = -1;
    for (int l = 0; l < a.n_layer - a.nextn; ++l) { if (a.attn_layer[l] && att < 0) att = l; if (!a.attn_layer[l] && rec < 0) rec = l; }
    CK(cudaSetDevice(0));
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    float *x, *y; CK(cudaMalloc(&x, 1 << 22)); CK(cudaMemset(x, 0, 1 << 22)); CK(cudaMalloc(&y, 1 << 22));
    struct Row { std::string name; double us, bytes; };
    std::vector<Row> rows;
    auto time_it = [&](const DevMat& dm, const std::string& name, int items, const int* ids, int x_stride, int y_stride) {
        cudaGraph_t g; cudaGraphExec_t ex;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < 100; ++i) gemv(dm, x, y, items, ids, x_stride, y_stride, st);
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&ex, g, 0));
        CK(cudaGraphLaunch(ex, st)); CK(cudaStreamSynchronize(st));
        double t0 = now_ms();
        for (int r = 0; r < 5; ++r) CK(cudaGraphLaunch(ex, st));
        CK(cudaStreamSynchronize(st));
        double us = (now_ms() - t0) * 1000.0 / 500.0;
        double bytes = (double) dm.w_stride * items + (dm.d ? (double) dm.d_stride * 2 * items : 0.0);
        rows.push_back({name, us, bytes});
        cudaGraphExecDestroy(ex); cudaGraphDestroy(g);
    };
    for (int l : {rec, att}) {
        if (l < 0) continue;
        const std::string pre = "blk." + std::to_string(l) + ".";
        for (const auto& t : m.tensors) {
            if (t.name.rfind(pre, 0) != 0 || kind_of(t) != K_DENSE || !gemv_ok(t)) continue;
            const int64_t nr = std::max<int64_t>(1, t.ne[1] / 3);
            DevMat dm = upload(t, 0, 0, 1, 0, nr);
            time_it(dm, t.name + " " + traits(t.type).name + " " + std::to_string(t.ne[0]) + "x" + std::to_string(nr), 1, nullptr, 0, 0);
            release(dm);
        }
    }
    int src = 0;
    while (!m.find("blk." + std::to_string(src) + ".ffn_gate_exps.weight")) ++src;
    int* ids; CK(cudaMalloc(&ids, 64)); std::vector<int> ih(16); for (int i = 0; i < 16; ++i) ih[i] = i * 7; CK(cudaMemcpy(ids, ih.data(), 64, cudaMemcpyHostToDevice));
    const int per_card = (a.n_used + 2) / 3;
    for (const char* nm : {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"}) {
        const Tensor& t = m.get("blk." + std::to_string(src) + "." + nm + ".weight");
        DevMat dm = upload(t, 0, 0, 16 * 7 > t.ne[2] ? t.ne[2] : 16 * 7, 0, t.ne[1]);
        time_it(dm, t.name + " " + traits(t.type).name + " " + std::to_string(t.ne[0]) + "x" + std::to_string(t.ne[1]) + " x" + std::to_string(per_card) + " experts",
                per_card, ids, std::string(nm) == "ffn_down_exps" ? (int) t.ne[0] : 0, (int) t.ne[1]);
        release(dm);
    }
    double tot_us = 0, tot_b = 0;
    std::sort(rows.begin(), rows.end(), [](const Row& p, const Row& q) { return p.us > q.us; });
    for (auto& r : rows) {
        std::printf("  %7.2f us %6.0f GB/s  %8.3f MB  %s\n", r.us, r.bytes / r.us / 1e3, r.bytes / 1e6, r.name.c_str());
        tot_us += r.us; tot_b += r.bytes;
    }
    std::printf("  total %.1f us for %.1f MB (%.0f GB/s)\n", tot_us, tot_b / 1e6, tot_b / tot_us / 1e3);
    cudaFree(x); cudaFree(y); cudaFree(ids); cudaStreamDestroy(st);
}

#include "vision.cuh"
#include "engine.cuh"
#include "follow.cuh"
#include "lp.cuh"
#include "kit_qwen.cuh"
#include "args.h"

using Server = srv::Server<eng::Kit>;


// ---- text generation ----------------------------------------------------------------------------------------------

// `run`: generate from a prompt (chat-wrapped unless --raw).  Options:
//   -p TEXT | -f FILE   the prompt          --raw            use it as is (no chat template)
//   -n N                tokens to generate  --effort E       off|low|high|xhigh (chat only; default off)
//   --temp T --top-k K --top-p P --seed S   sampling (default greedy)
//   -c N                context size        --top N          print the N most likely tokens at each step
//   --profile FILE      a Strata expert profile (STRP) to place the experts by, when the engine has none of its own
//   --ids "1 2 3"       the prompt as token ids     --force "4 5"   feed these tokens as the continuation (no sampling)
//   --dump FILE         the top 8 tokens and probabilities of each step, as JSON lines
//   --chat-template TEXT | --chat-template-file FILE   a Jinja chat template in place of the model's own
//   --offload-ngram-table   the n-gram table stays on the SSD, its rows read as they are needed, and takes no RAM
// AE_STAMP: the exchanges' timestamps (kernels.cuh stamp) in mapped host memory, and a report of who the exchanges
// waited for
static unsigned long long* g_stamp_h = nullptr;
static void stamp_setup(int C) {
    if (!std::getenv("AE_STAMP")) return;
    CK(cudaHostAlloc(&g_stamp_h, (size_t) 8192 * 8 * 8, cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(g_stamp_h, 0, (size_t) 8192 * 8 * 8);
    for (int c = 0; c < C; ++c) {
        CK(cudaSetDevice(c));
        unsigned long long* d = nullptr;
        CK(cudaHostGetDevicePointer(&d, g_stamp_h, 0));
        CK(cudaMemcpyToSymbol(g_stamp, &d, sizeof d));
    }
}
static void stamp_clear() { if (g_stamp_h) std::memset(g_stamp_h, 0, (size_t) 8192 * 8 * 8); }
static void stamp_report(int C, const char* what) {
    if (!g_stamp_h) return;
    if (const char* f = std::getenv("AE_STAMP_DUMP")) {
        FILE* o = std::fopen(f, "wb");
        if (o) { std::fwrite(g_stamp_h, 8, (size_t) 8192 * 8, o); std::fclose(o); }
    }
    for (int region = 0; region < 2; ++region) {
        // the cards' timers differ by an offset: every card leaves an exchange at about the same moment (once the last
        // has arrived), so each card's offset is the median of its exit minus card 0's
        auto at = [&](int s0, int c, int w) -> long long { return (long long) g_stamp_h[(size_t) (s0 + region * 4096) * 8 + c * 2 + w]; };
        auto full = [&](int s0) { for (int c = 0; c < C; ++c) if (!at(s0, c, 0) || !at(s0, c, 1)) return false; return true; };
        long long off[4] = {};
        for (int c = 1; c < C; ++c) {
            std::vector<long long> d;
            for (int s0 = 0; s0 < 4096; ++s0) if (full(s0)) d.push_back(at(s0, c, 1) - at(s0, 0, 1));
            if (d.empty()) break;
            std::nth_element(d.begin(), d.begin() + d.size() / 2, d.end());
            off[c] = d[d.size() / 2];
        }
        // per card: time between its exit from one exchange and its arrival at the next (its own work), its waits, and
        // how often and by how much it was the last to arrive
        double work[4] = {}, wait[4] = {}, late[4] = {}, sk[4] = {};
        long n_last[4] = {}, n = 0;
        for (int s0 = 0; s0 < 4096; ++s0) {
            const int p0 = (s0 + 4095) % 4096;
            if (!full(s0) || !full(p0)) continue;
            long long a_[4], x_[4], px[4];
            for (int c = 0; c < C; ++c) { a_[c] = at(s0, c, 0) - off[c]; x_[c] = at(s0, c, 1) - off[c]; px[c] = at(p0, c, 1) - off[c]; }
            bool ok = true;
            for (int c = 0; c < C; ++c) ok = ok && a_[c] - px[c] > 0 && a_[c] - px[c] < 5000000;
            if (!ok) continue;
            int last = 0;
            for (int c = 1; c < C; ++c) if (a_[c] > a_[last]) last = c;
            long long second = LLONG_MIN;
            for (int c = 0; c < C; ++c) if (c != last) second = std::max(second, a_[c]);
            for (int c = 0; c < C; ++c) { work[c] += (double) (a_[c] - px[c]); wait[c] += (double) (x_[c] - a_[c]); sk[c] += (double) std::llabs(x_[c] - x_[0]); }
            ++n_last[last];
            late[last] += (double) (a_[last] - second);
            ++n;
        }
        if (!n) continue;
        std::fprintf(stderr, "stamps (%s, %s exchanges): %ld exchanges\n", what, region ? "one-token" : "batch", n);
        for (int c = 0; c < C; ++c)
            std::fprintf(stderr, "  card %d: work %.1f us, wait %.1f us an exchange; last to arrive at %.0f%% of them, by %.1f us on average (exit spread %.1f us)\n", c,
                         work[c] / n / 1e3, wait[c] / n / 1e3, 100.0 * n_last[c] / n, n_last[c] ? late[c] / n_last[c] / 1e3 : 0.0, sk[c] / n / 1e3);
    }
}

// run --compare 500,2000,1000+3000: the prompt's first tokens (its first A, then B more) by the batched path and by the quick
// one, and a few tokens after them: how far the logits are apart, the share of the experts picked that differ, and the speed
// of both.  "-": the same, line by line from the standard input (a large model is loaded once for many questions).  How far
// two right paths are apart: ":500" has the second one go token by token, "~500" has it be the batched path with the inputs
// of the CPU's experts rounded to fp16 (the rounding every tensor-core path has).  500@20000: from token 20000 on.
static void compare_paths(eng::Engine& e, eng::Prompts& quick, const std::vector<int>& all, const std::string& what);

// -log p of token t in a row of logits
static double nats(const float* l, int vocab, int t) {
    double mx = -1e30, sum = 0;
    for (int i = 0; i < vocab; ++i) mx = std::max(mx, (double) l[i]);
    for (int i = 0; i < vocab; ++i) sum += std::exp((double) l[i] - mx);
    return std::log(sum) - ((double) l[t] - mx);
}

// run --score FILE: texts one after the other, how likely each one's end is after its beginning.  FILE: for each text two lines of
// token ids, the beginning and the end.  (A trainer's loss on the same texts and adapter should be the same number.)
static int score_file(eng::Engine& e, eng::Prompts& quick, const std::string& path, std::vector<int> (*parse)(const std::string&)) {
    std::ifstream f(path);
    if (!f) { std::fprintf(stderr, "%s cannot be opened\n", path.c_str()); return 2; }
    std::string a, b;
    double all = 0;
    long n_all = 0;
    for (int i = 0; std::getline(f, a) && std::getline(f, b); ++i) {
        const std::vector<int> p = parse(a), c = parse(b);
        if (p.empty() || c.empty()) continue;
        e.reset();
        const double t0 = now_ms();
        if (!quick.run(p, true)) e.prefill(p, true);
        double sum = 0;
        for (size_t k = 0; k < c.size(); ++k) {
            e.flush();
            sum += nats(e.logits_h, e.h.vocab, c[k]);
            if (k + 1 < c.size()) e.step(c[k], true);
        }
        all += sum; n_all += (long) c.size();
        std::printf("text %d: %zu + %zu tokens, %.4f nats a token (%.1f s)\n", i, p.size(), c.size(), sum / c.size(), (now_ms() - t0) / 1000);
        std::fflush(stdout);
    }
    std::printf("all: %.4f nats a token over %ld tokens\n", all / std::max(1l, n_all), n_all);
    return 0;
}

// run --rows-check: are a token's logits the same bits however many tokens are verified with it?  The prompt, then the --force
// tokens: one at a time, by verify batches of 1 to 4 of which one row stays, and by batches of 4 that stay whole.  (Else a drafted
// answer is not the plain one word for word, and not the same twice.)  Prints the first places that differ.
static int rows_check(eng::Engine& e, const std::vector<int>& ids, const std::vector<int>& f) {
    const size_t V = (size_t) e.h.vocab;
    std::vector<std::vector<float>> base;
    int bad = 0;
    const auto start = [&] { e.reset(); e.prefill(ids, true); e.flush(); };
    const auto cmp = [&](const char* what, int at, const float* row, int& n, double& far, int& first) {
        double d = 0;
        for (size_t i = 0; i < V; ++i) d = std::max(d, (double) std::fabs(row[i] - base[at][i]));
        if (std::memcmp(row, base[at].data(), V * 4)) { ++n; far = std::max(far, d); if (first < 0) first = at; }
        (void) what;
    };
    const int N = (int) f.size() - 4;
    start();
    for (int i = 0; i < N; ++i) { e.verify(f.data() + i, 1); base.emplace_back(e.logits_v_h, e.logits_v_h + V); e.accept(1); }
    for (const int way : {1, 2, 3, 4, 5, 6, 0, 1}) {   // 0: single steps; 1 .. 4: so many rows, one stays; 5: four that stay; 6: two of four stay
        start();
        int n = 0, first = -1;
        double far = 0;
        if (way == 0) for (int i = 0; i < N; ++i) { e.step(f[i], true); e.flush(); cmp("", i, e.logits_h, n, far, first); }
        else {
            const int rows = way <= 4 ? way : 4, keep = way <= 4 ? 1 : way == 5 ? 4 : 2;
            for (int i = 0; i < N; i += keep) {
                e.verify(f.data() + i, rows);
                for (int k = 0; k < keep && i + k < N; ++k) cmp("", i + k, e.logits_v_h + (size_t) k * V, n, far, first);
                e.accept(keep);
            }
        }
        std::printf("%s: %d of %d tokens' logits differ%s", way == 0 ? "single steps" : way <= 4 ? (std::to_string(way) + " rows, 1 kept").c_str() : way == 5 ? "4 rows, 4 kept" : "4 rows, 2 kept", n, N, n ? "" : "\n");
        if (n) std::printf(" (the first at %d), by %.2g at most\n", first, far);
        std::fflush(stdout);
        bad += n > 0;
    }
    return bad;
}

static void compare_paths(eng::Engine& e, eng::Prompts& quick, const std::vector<int>& all, const std::string& what) {
    const size_t V = (size_t) e.h.vocab;
    constexpr int AFTER = 12;
    if (what == "-") {
        for (std::string line; std::getline(std::cin, line);) if (!line.empty()) compare_paths(e, quick, all, line);
        return;
    }
    std::stringstream ss(what);
    std::string one;
    while (std::getline(ss, one, ',')) {
        const char kind = one[0] == ':' || one[0] == '~' ? one[0] : 0;
        const char* num = one.c_str() + (kind != 0);
        const size_t at = one.find('@'), plus = one.find('+');
        const std::vector<int> ids(all.begin() + (at == std::string::npos ? 0 : std::min<size_t>(all.size(), std::atoi(one.c_str() + at + 1))), all.end());
        int a = std::atoi(num), b = plus != std::string::npos ? std::atoi(one.c_str() + plus + 1) : 0;
        a = std::min(a, (int) ids.size()); b = std::min(b, (int) ids.size() - a);
        if (a < 1) continue;
        std::vector<std::vector<int>> part = {{ids.begin(), ids.begin() + a}};
        if (b) part.push_back({ids.begin() + a, ids.begin() + a + b});
        std::vector<float> ref;
        std::vector<int> next;
        std::vector<std::vector<uint32_t>> was, first;
        double ms[2] = {}, worst = 0, sum = 0;
        int same = 0;
        std::string how, each, by_layer;
        double differ = 0, picks = 0;
        for (int w = 0; w < 2; ++w) {
            e.reset();
            was = e.counts;
            for (size_t i = 0; i < part.size(); ++i) {
                const double t = now_ms();
                const bool last = i + 1 == part.size();
                const char* q = w && !kind ? quick.run(part[i], last) : nullptr;
                if (w && kind == ':') { q = "token by token"; for (size_t k = 0; k < part[i].size(); ++k) e.step(part[i][k], last && k + 1 == part[i].size()); }
                e.cpu_round16 = w && kind == '~';
                if (!q) e.prefill(part[i], last);
                if (w) how += std::string(i ? "+" : "") + (q ? q : e.cpu_round16 ? "rounded" : "batched");
                e.cpu_round16 = false;
                ms[w] = now_ms() - t;   // (the last part's)
            }
            e.flush();
            for (size_t l = 0; l < was.size(); ++l) {
                double d = 0, n = 0;
                for (size_t x = 0; x < was[l].size(); ++x) {
                    was[l][x] = e.counts[l][x] - was[l][x];
                    if (w) { d += std::abs((double) was[l][x] - first[l][x]) / 2; n += was[l][x]; }
                }
                differ += d; picks += n;
                if (n > 0) { char s[32]; std::snprintf(s, sizeof s, " %.2f", 100 * d / n); by_layer += s; }
            }
            if (!w) first = was;
            for (int k = 0; k <= AFTER; ++k) {
                e.flush();
                const float* l = e.logits_h;
                const int top = (int) (std::max_element(l, l + V) - l);
                if (!w) { ref.insert(ref.end(), l, l + V); next.push_back(top); }
                else {
                    const float* r = ref.data() + (size_t) k * V;
                    double d = 0, n = 0, m = 0;
                    for (size_t i = 0; i < V; ++i) m += r[i];
                    m /= (double) V;
                    for (size_t i = 0; i < V; ++i) { d += ((double) l[i] - r[i]) * ((double) l[i] - r[i]); n += (r[i] - m) * (r[i] - m); }
                    const double rel = std::sqrt(d / n);
                    worst = std::max(worst, rel); sum += rel; same += top == next[k];
                    char s[32]; std::snprintf(s, sizeof s, " %.0e", rel); each += s;
                }
                if (k < AFTER) e.step(next[k], true);
            }
        }
        const int n = (int) part.back().size();
        std::fprintf(stderr, "compare %s: batched %.0f ms (%.0f tok/s), %s %.0f ms (%.0f tok/s, %.1fx); the logits after it and %d tokens on: %.2e apart (worst %.2e), the same token on top %d of %d times; %.3f%% of the experts picked differ\n",
                     one.c_str(), ms[0], n * 1000.0 / ms[0], how.c_str(), ms[1], n * 1000.0 / ms[1], ms[0] / ms[1], AFTER, sum / (AFTER + 1), worst, same, AFTER + 1, 100 * differ / std::max(1.0, picks));
        if (std::getenv("AE_COMPARE_VERBOSE")) std::fprintf(stderr, "  one by one:%s\n  picks that differ, %% a layer:%s\n", each.c_str(), by_layer.c_str());
    }
}

static int run(const Model& m, int argc, char** argv) {
    std::string compare, score;
    std::string prompt, effort = "off", strata_profile, dump_path;
    eng::Sampler::Seed seed;
    bool check_rows = false;
    int rb_every = 0;   // --rebalance 1: the experts that the answer picks move to the cards
    bool raw = false;
    bool no_batch = std::getenv("AE_NO_BATCH") != nullptr;
    if (const char* v = std::getenv("AE_GG_NT")) g_gg_nt = std::atoi(v);
    int n_gen = 128, ctx = 8192, show_top = 0, spec = 0, draft = 3;
    float draft_min_p = 0.3f;
    int draft_s = 2;
    float draft_min_p_s = 0.1f;
    int ngram = 3;
    std::string mtp_path, loop_path, loop_coda = "universal";
    int loop_passes = 2, kv_initial = 0;
    std::vector<eng::Lora::Spec> lora_specs;
    TemplateArg own_template;
    bool offload_table = false;
    LoadArg load_arg;
    double oracle_err = 0.0;
    std::vector<int> given_ids, forced, oracle;
    eng::Sampler smp;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "-p") prompt = next();
        else if (a == "-f") prompt = read_file(next());
        else if (a == "--raw") raw = true;
        else if (a == "--no-batch") no_batch = true;
        else if (a == "-n") n_gen = std::atoi(next().c_str());
        else if (a == "-c") ctx = std::atoi(next().c_str());
        else if (a == "--effort") effort = next();
        else if (own_template.read(a, next)) {}
        else if (a == "--offload-ngram-table") offload_table = true;
        else if (load_arg.read(a, next)) {}
        else if (a == "--compare") compare = next();
        else if (a == "--score") score = next();
        else if (a == "--temp") smp.temp = (float) std::atof(next().c_str());
        else if (a == "--top-k") smp.top_k = std::atoi(next().c_str());
        else if (a == "--top-p") smp.top_p = (float) std::atof(next().c_str());
        else if (a == "--seed") seed = seed_arg(next());
        else if (a == "--top") show_top = std::atoi(next().c_str());
        else if (a == "--profile") strata_profile = next();
        else if (a == "--ids") given_ids = parse_ids(next());
        else if (a == "--force") forced = parse_ids(next());
        else if (a == "--dump") dump_path = next();
        else if (a == "--rebalance") rb_every = std::atoi(next().c_str());
        else if (a == "--rows-check") check_rows = true;
        else if (a == "--spec") spec = std::max(0, std::min(MT_MAX - 1, std::atoi(next().c_str())));
        else if (a == "--mtp") mtp_path = next();
        else if (a == "--draft") draft = std::max(1, std::min(MT_MAX - 1, std::atoi(next().c_str())));
        else if (a == "--draft-sampling") draft_s = std::max(1, std::min(MT_MAX - 1, std::atoi(next().c_str())));
        else if (a == "--draft-min-p-sampling") draft_min_p_s = (float) std::atof(next().c_str());
        else if (a == "--draft-min-p") draft_min_p = (float) std::atof(next().c_str());
        else if (a == "--ngram") ngram = std::max(0, std::min(MT_MAX - 1, std::atoi(next().c_str())));
        else if (a == "--oracle") oracle = parse_ids(read_file(next()));
        else if (a == "--oracle-err") oracle_err = std::atof(next().c_str());
        else if (a == "--loop-adapter") loop_path = next();
        else if (a == "--loop-passes") loop_passes = std::atoi(next().c_str());
        else if (a == "--loop-coda") loop_coda = next();
        else if (a == "--lora") lora_specs.push_back({next(), 1.f});
        else if (a == "--lora-scaled") { const std::string f = next(); lora_specs.push_back({f, (float) std::atof(next().c_str())}); }
        else if (a == "--kv-initial") kv_initial = std::max(0, std::atoi(next().c_str()));
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if (seed.given) smp.set_seed(seed.v); else smp.set_random();
    Tokenizer tok(m);
    std::string text = prompt;
    // the Qwen4 format (an effort system turn, <think></think> with no padding) or the Qwen3.5/3.8 one, by the model's template
    const bool qwen4_chat = chat::detect(m.s("tokenizer.chat_template")) == chat::Fmt::Qwen4;
    if (!raw && qwen4_chat)
        text = "<|im_start|>system\nReasoning effort is set to " + effort + ".<|im_end|>\n<|im_start|>user\n" + prompt +
               "<|im_end|>\n<|im_start|>assistant\n<think>" + (effort == "off" ? "</think>" : "");
    else if (!raw)
        text = "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n" + (effort == "off" ? "<think>\n\n</think>\n\n" : "<think>\n");
    std::vector<int> ids = given_ids;
    if (ids.empty() && !raw && !own_template.from.empty()) {
        Server S(m, tok);
        if (!own_template.apply(S)) return 2;
        js::Value b = js::Value::object(), u = js::Value::object(), l = js::Value::array();
        u.set("role", "user");
        u.set("content", prompt);
        l.push(u);
        b.set("messages", l);
        b.set("reasoning_effort", effort);
        srv::Job j;
        try { (void) S.build_chat(b, j); }
        catch (const chat::Error& ex) { std::fprintf(stderr, "%s\n", ex.what()); return 2; }
        ids = j.prompt;
    } else if (ids.empty()) ids = tok.encode(text);
    if (!forced.empty()) n_gen = (int) forced.size();
    FILE* dump = dump_path.empty() ? nullptr : std::fopen(dump_path.c_str(), "w");
    if (ids.empty()) { std::fprintf(stderr, "empty prompt\n"); return 2; }
    for (const auto* v : {&ids, &forced, &oracle})
        for (int t : *v) if (t < 0 || t >= tok.n_vocab()) { std::fprintf(stderr, "token %d: this model has tokens 0 to %d\n", t, tok.n_vocab() - 1); return 2; }
    std::fprintf(stderr, "prompt: %zu tokens\n", ids.size());
    eng::Engine e(m, ctx);
    e.kv_init = kv_initial;
    e.table_ssd = offload_table;
    load_arg.check();
    e.load_mode = load_arg.mode;
    e.ram_budget = load_arg.budget;
    if (!strata_profile.empty()) e.strata_profile = strata_profile;
    if (spec > 0) e.MV = spec + 1;
    // the Loop adapter (--loop-adapter FILE --loop-passes 2): this run in its passes (--loop-passes 1: loaded, not run)
    std::unique_ptr<eng::Loop> loop;
    if (!loop_path.empty()) {
        loop = std::make_unique<eng::Loop>();
        std::string err;
        if (!loop->load(loop_path, loop_coda, std::max(2, loop_passes), e.h.n_layer, e.h.E, e.h.HC, std::min(n_cards(), 3), err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 2;
        }
        std::fprintf(stderr, "%s\n", loop->summary.c_str());
        e.loop = loop.get();
        e.lmode = loop_passes >= 2 ? 1 : 0;
        e.think_end = tok.id_of("</think>");
    }
    // LoRA adapters (--lora FILE, --lora-scaled FILE SCALE; GGUF as llama.cpp reads them)
    eng::Lora lora;
    if (!lora_specs.empty()) {
        lora.specs = lora_specs;
        std::string err;
        if (!lora.load(e.h, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
        std::fprintf(stderr, "%s\n", lora.summary.c_str());
        e.lora = &lora;
    }
    // the draft model: the model's own MTP block (--mtp model) or an MTP file's
    std::unique_ptr<Model> mtp_file;
    std::unique_ptr<eng::Mtp> mtp;
    if (!mtp_path.empty()) {
        if (mtp_path != "model") mtp_file = std::make_unique<Model>(mtp_path);
        mtp = std::make_unique<eng::Mtp>(e, mtp_file ? *mtp_file : m);
        e.MV = std::max(e.MV, std::max(draft, ngram) + 1);
        spec = draft;
        e.after_cards = [&]() { mtp->load(); };
    }
    eng::Prompts quick;   // long prompts (AE_LP=0, AE_STREAM=0: off)
    quick.plan(e);
    e.load();
    if (mtp) mtp->capture_all();
    stamp_setup(e.C);
    quick.make(e);
    if (!compare.empty()) { compare_paths(e, quick, ids, compare); return 0; }
    if (!score.empty()) return score_file(e, quick, score, parse_ids);
    if (check_rows) return rows_check(e, ids, forced);
    const int eos = tok.eos, im_end = tok.id_of("<|im_end|>"), eot = tok.id_of("<|endoftext|>");
    // AE_START_POS=n: timing only, the prompt is placed at position n over an empty cache (the attention and the indexer
    // then read n positions' worth of cache: the decode speed deep into a long context, without the prefill)
    if (const char* sp = std::getenv("AE_START_POS")) {
        e.pos = std::min(std::atoi(sp), ctx - (int) ids.size() - n_gen - 1);
        e.history.assign(e.pos, eos);
        std::fprintf(stderr, "timing only: starting at position %d over an empty cache\n", e.pos);
    }
    const double t0 = now_ms();
    const char* how = nullptr;
    if (no_batch) {
        for (size_t i = 0; i + 1 < ids.size(); ++i) e.step(ids[i], false);
        e.step(ids.back(), true);
    } else if (!(how = quick.run(ids, true))) {
        e.prefill(ids, true);
    }
    const double t1 = now_ms();
    if (e.dbg) {   // AE_DBG=FILE: the last prompt token's per-layer state, as raw floats
        for (int c = 0; c < e.C; ++c) { CK(cudaSetDevice(c)); CK(cudaDeviceSynchronize()); }
        if (FILE* f = std::fopen(std::getenv("AE_DBG"), "wb")) { std::fwrite(e.dbg, 4, (size_t) e.h.n_layer * e.dbg_w() + 28800, f); std::fclose(f); }
    }
    stamp_clear();
    std::fprintf(stderr, "prefill: %zu tokens in %.0f ms (%.1f tok/s, %s)\n", ids.size(), t1 - t0, ids.size() * 1000.0 / (t1 - t0),
                 no_batch ? "token by token" : how ? (std::string(how) + ", chunks of " + std::to_string(quick.lp ? quick.lp->N : quick.st->N)).c_str() : ("batches of " + std::to_string(e.MB)).c_str());
    if (e.cpu_b_calls)
        std::fprintf(stderr, "CPU member in the prefill: %lld layer calls, %.1f ms in all, %lld expert-token items\n", e.cpu_b_calls, e.cpu_b_ms,
                     e.cpu_b_experts);
    std::string out;
    int produced = 0;
    double t_first = 0;
    std::vector<int> gen;
    long long rounds = 0, drafted = 0, accepted = 0;
    auto dump_row = [&](const float* row, int step) {
        std::vector<std::pair<float, int>> v;
        for (int i = 0; i < e.h.vocab; ++i) v.push_back({row[i], i});
        std::partial_sort(v.begin(), v.begin() + 8, v.end(), [](auto& a, auto& b) { return a.first > b.first; });
        double mx = v[0].first, sum = 0;
        for (int i = 0; i < e.h.vocab; ++i) sum += std::exp((double) row[i] - mx);
        uint64_t hsh = 1469598103934665603ull;   // FNV-1a of the row's bits: bit-identity between runs
        for (int i = 0; i < e.h.vocab; ++i) { uint32_t u; std::memcpy(&u, row + i, 4); hsh = (hsh ^ u) * 1099511628211ull; }
        std::fprintf(dump, "{\"step\": %d, \"hash\": \"%016llx\", \"top\": [", step, (unsigned long long) hsh);
        for (int j = 0; j < 8; ++j) std::fprintf(dump, "%s[%d, %.6g]", j ? ", " : "", v[j].second, std::exp((double) v[j].first - mx) / sum);
        std::fprintf(dump, "]}\n");
    };
    if (mtp) {
        // speculative decoding with the MTP block's drafts (and the prompt lookup's, --ngram)
        eng::Generator G(e, mtp.get(), smp);
        G.draft = draft; G.min_p = draft_min_p; G.ngram = ngram;
        G.draft_s = draft_s; G.min_p_s = draft_min_p_s;
        G.rb_every = rb_every;
        if (dump) G.on_logits = [&](const float* row, int) { dump_row(row, produced); };
        t_first = 0;
        G.generate(n_gen, [&](int tk) -> bool {
            if (t_first == 0) t_first = now_ms();
            gen.push_back(tk);
            ++produced;
            if (tk == eos || tk == im_end || tk == eot) return false;
            const std::string piece = tok.piece(tk);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            return true;
        });
        rounds = G.st.rounds; drafted = G.st.drafted; accepted = G.st.accepted;
        std::string dh;
        for (int i = 0; i <= std::max(draft, ngram); ++i) dh += " " + std::to_string(G.st.by_drafts[i]);
        std::fprintf(stderr, "MTP: rounds by drafts sent (0..%d):%s\n", std::max(draft, ngram), dh.c_str());
        std::fprintf(stderr, "MTP: caught up on %d prompt positions in %.1f ms\n", G.st.caught, mtp->ms_catchup);
        if (ngram > 0)
            std::fprintf(stderr, "prompt lookup: %lld rounds, %lld of %lld drafts accepted\n", G.st.ngram_rounds, G.st.ngram_accepted, G.st.ngram_drafted);
        if (mtp->runs)
            std::fprintf(stderr, "MTP: %lld runs (%lld rows), %.2f ms a run\n", mtp->runs, mtp->rows_run, mtp->ms_run / mtp->runs);
    }
    if (spec > 0 && !oracle.empty() && !mtp) {
        // speculative decoding with drafts from a given sequence (--oracle: the tokens a plain greedy run produced),
        // each draft replaced by another token with probability --oracle-err: a check of the verify step and the rollback
        std::mt19937_64 rng(7);
        std::uniform_real_distribution<double> U(0, 1);
        auto argmax = [&](const float* lg) { int b = 0; for (int i = 1; i < e.h.vocab; ++i) if (lg[i] > lg[b]) b = i; return b; };
        int t = argmax(e.logits_h);
        auto emit = [&](int tk) -> bool {
            gen.push_back(tk);
            ++produced;
            if (tk == eos || tk == im_end || tk == eot) return false;
            const std::string piece = tok.piece(tk);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            return produced < n_gen;
        };
        t_first = now_ms();
        bool go = emit(t);
        std::vector<int> toks;
        while (go) {
            static const int force_d = std::getenv("AE_SPEC_D") ? std::atoi(std::getenv("AE_SPEC_D")) : -1;   // timing: drafts a round
            const int D = std::min(force_d >= 0 ? force_d : spec, n_gen - produced);
            toks.assign(1, t);
            for (int i = 0; i < D; ++i) {
                const int o = produced + i < (int) oracle.size() ? oracle[produced + i] : 0;
                toks.push_back(U(rng) < oracle_err ? (o + 1 + (int) (U(rng) * 1000)) % e.h.vocab : o);
            }
            e.verify(toks.data(), (int) toks.size());
            int n_acc = 0;
            while (n_acc < D && argmax(e.logits_v_h + (size_t) n_acc * e.h.vocab) == toks[n_acc + 1]) ++n_acc;
            const int bonus = argmax(e.logits_v_h + (size_t) n_acc * e.h.vocab);
            e.accept(n_acc + 1);
            ++rounds; drafted += D; accepted += n_acc;
            for (int i = 0; i < n_acc && go; ++i) go = emit(toks[i + 1]);
            if (go) go = emit(bonus);
            t = bonus;
        }
    }
    double nll = 0;   // --force: how likely the given tokens were
    for (; produced < n_gen && !(spec > 0 && !oracle.empty()) && !mtp; ++produced) {
        if (dump) dump_row(e.logits_h, produced);
        if (show_top > 0) {
            std::vector<std::pair<float, int>> v;
            for (int i = 0; i < e.h.vocab; ++i) v.push_back({e.logits_h[i], i});
            std::partial_sort(v.begin(), v.begin() + show_top, v.end(), [](auto& a, auto& b) { return a.first > b.first; });
            double mx = v[0].first, sum = 0;
            for (int i = 0; i < e.h.vocab; ++i) sum += std::exp((double) e.logits_h[i] - mx);
            std::fprintf(stderr, "[%d]", produced);
            for (int j = 0; j < show_top; ++j) {
                std::string p = v[j].second < tok.n_vocab() ? tok.piece(v[j].second) : "?";
                for (auto& ch : p) if (ch == '\n') ch = ' ';
                std::fprintf(stderr, " %d:'%s':%.4f", v[j].second, p.c_str(), std::exp((double) v[j].first - mx) / sum);
            }
            std::fprintf(stderr, "\n");
        }
        smp.at = produced;
        const int t = forced.empty() ? smp(e.logits_h, e.h.vocab) : forced[produced];
        if (!forced.empty()) nll += nats(e.logits_h, e.h.vocab, t);
        gen.push_back(t);
        if (forced.empty() && (t == eos || t == im_end || t == eot)) break;
        const std::string piece = tok.piece(t);
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
        if (produced == 0) t_first = now_ms();
        if (rb_every > 0) e.follow();
        if (produced + 1 < n_gen) e.step(t, true);
    }
    const double t2 = now_ms();
    if (!forced.empty()) std::fprintf(stderr, "the given tokens: %.4f nats each (-log p, the mean of %d)\n", nll / std::max(1, produced), produced);
    if (e.n_swaps) std::fprintf(stderr, "%lld experts moved to the cards\n", e.n_swaps);
    if (std::getenv("AE_CHECK_PLACES") && eng::check_places(e)) return 1;
    if (dump) std::fclose(dump);
    std::printf("\n");
    std::string idl;
    for (int t : gen) idl += std::to_string(t) + " ";
    std::fprintf(stderr, "tokens: %s\n", idl.c_str());
    if (produced > 1)
        std::fprintf(stderr, "generated %d tokens: %.1f tok/s (after the first)\n", produced, (produced - 1) * 1000.0 / (t2 - t_first));
    stamp_report(e.C, "decode");
    if (rounds)
        std::fprintf(stderr, "speculative: %lld rounds, %lld of %lld drafts accepted (%.1f%%), %.2f tokens a round\n", rounds, accepted, drafted,
                     drafted ? 100.0 * accepted / drafted : 0.0, (double) (accepted + rounds) / rounds);
    std::fprintf(stderr, "routed experts computed on the CPU: %.1f%%\n", e.picks ? 100.0 * e.cpu_picks / e.picks : 0.0);
    if (e.picks) std::fprintf(stderr, "routed experts by owner: %.1f%% / %.1f%% / %.1f%% on the cards, %.1f%% CPU\n", 100.0 * e.own_picks[0] / e.picks, 100.0 * e.own_picks[1] / e.picks, 100.0 * e.own_picks[2] / e.picks, 100.0 * e.own_picks[3] / e.picks);
    {
        std::string vt;
        for (int n = 1; n <= MT_MAX; ++n)
            if (e.n_verify[n]) { char b[64]; std::snprintf(b, sizeof b, " %d:%.2f(%ld)", n, e.t_verify[n] / e.n_verify[n], e.n_verify[n]); vt += b; }
        if (!vt.empty()) std::fprintf(stderr, "verify ms by rows:%s\n", vt.c_str());
    }
    if (e.n_launch) {
        std::fprintf(stderr, "host: graph launches %.3f / %.3f / %.3f ms a step on the cards, waits %.3f ms a step (%ld steps)\n", e.t_launch[0] / e.n_launch,
                     e.t_launch[1] / e.n_launch, e.t_launch[2] / e.n_launch, e.t_sync / e.n_launch, e.n_launch);
    }
    if (e.cpu_calls)
        std::fprintf(stderr, "CPU member: %lld layer calls, %.1f us each, %lld experts (%.1f us an expert)\n", e.cpu_calls,
                     1000.0 * e.cpu_ms / e.cpu_calls, e.cpu_experts_done, e.cpu_experts_done ? 1000.0 * e.cpu_ms / e.cpu_experts_done : 0.0);
    if (e.cpu_calls)
std::fprintf(stderr, "CPU member a call: before %.1f us, gate/up %.1f us, inner values %.1f us, down %.1f us, the sums %.1f us\n", 1000.0 * e.cpu_ph[0] / (e.cpu_calls + e.cpu_b_calls),
                     1000.0 * e.cpu_ph[1] / (e.cpu_calls + e.cpu_b_calls), 1000.0 * e.cpu_ph[2] / (e.cpu_calls + e.cpu_b_calls), 1000.0 * e.cpu_ph[3] / (e.cpu_calls + e.cpu_b_calls),
                     1000.0 * e.cpu_ph[4] / (e.cpu_calls + e.cpu_b_calls));
    return 0;
}

// `serve`: the OpenAI-compatible HTTP server (src/server.cuh).  Options:
//   --host H (127.0.0.1)  --port P (8080)  -c N context (65,536)  --alias NAME  --api-key KEY (or AE_API_KEY)
//   --mtp auto|model|off|FILE (auto: the model's own block when it has one)  --draft D (3)  --draft-min-p P (0.3)
//   --ngram N (3)  --effort E (the default reasoning effort: high)  --temp/--top-p/--top-k/--min-p (sampling defaults;
//   unset: Qwen's 0.6/0.95/20 when thinking, 0.7/0.8/20 otherwise)  --snapshots N (4)  --max-queue N (64)  --profile FILE
//   --rebalance 1|0: experts an answer picks move from the CPU to the cards while it is written (1), or only between
//   requests (0)  --no-rebalance: never (the placement stays as the routing profile made it at the start)
//   --chat-template TEXT | --chat-template-file FILE: a Jinja chat template in place of the model's own
//   --offload-ngram-table: the n-gram table stays on the SSD, its rows read as they are needed, and takes no RAM
static int serve(const Model& m, int argc, char** argv) {
    Tokenizer tok(m);
    Server S(m, tok);
    int ctx = 65536;
    std::string mtp_opt = "auto", strata_profile, mmproj, loop_path, loop_coda = "universal";
    int loop_passes = 2;
    std::vector<eng::Lora::Spec> lora_specs;
    ServerArgs common;
    bool offload_table = false;
    LoadArg load_arg;
    int kv_initial = 65536;   // the KV's positions to start with; it grows with the sequence up to -c (0: all of -c at once)
    std::vector<int> vcards;   // the reader's cards: all by default
    int vmin = 1024, vmax = 4096;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (common.read(S, a, next)) {}
        else if (a == "-c" || a == "--ctx-size") ctx = std::atoi(next().c_str());
        else if (a == "--mtp") mtp_opt = next();
        else if (a == "--no-mtp") mtp_opt = "off";
        else if (a == "--offload-ngram-table") offload_table = true;
        else if (load_arg.read(a, next)) {}
        else if (a == "--profile") strata_profile = next();
        else if (a == "--mmproj") mmproj = next();
        else if (a == "--no-mmproj") mmproj = "off";
        else if (a == "--vision-card" || a == "--vision-cards") vcards = parse_cards(next());
        else if (a == "--image-min-tokens") vmin = std::max(1, std::atoi(next().c_str()));
        else if (a == "--image-max-tokens") vmax = std::max(1, std::atoi(next().c_str()));
        else if (a == "--loop-adapter") loop_path = next();
        else if (a == "--loop-passes") loop_passes = std::atoi(next().c_str());
        else if (a == "--loop-coda") loop_coda = next();
        else if (a == "--lora") lora_specs.push_back({next(), 1.f});
        else if (a == "--lora-scaled") { const std::string f = next(); lora_specs.push_back({f, (float) std::atof(next().c_str())}); }
        else if (a == "--kv-initial") kv_initial = std::max(0, std::atoi(next().c_str()));
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    // the picture reader: --mmproj FILE, else an mmproj*.gguf next to the model (the first by name)
    if (mmproj.empty()) mmproj = beside(m.paths[0], "mmproj");
    if (vmin > vmax) { std::fprintf(stderr, "--image-min-tokens is above --image-max-tokens\n"); return 2; }
    const std::string alias = common.finish(S, m);
    if (!common.own_template.apply(S)) return 2;
    try { if (!S.custom) (void) chat::resolve_effort(S.fmt, S.effort, -1, "high"); }
    catch (const chat::Error& ex) { std::fprintf(stderr, "--effort: %s\n", ex.what()); return 2; }
    Open<Server> open(S);
    if (!open.ok) return 1;
    // the reader first: its buffers come off the card before the engine sizes its caches to what is left
    std::unique_ptr<vis::Tower> tower;
    if (!mmproj.empty() && mmproj != "off") {
        tower = std::make_unique<vis::Tower>();
        if (vcards.empty()) { int nd = 0; CK(cudaGetDeviceCount(&nd)); for (int c = 0; c < std::min(nd, 3); ++c) vcards.push_back(c); }
        tower->load(mmproj, vcards, vmin, vmax);
        S.vision = tower.get();
        S.vision_desc = mmproj.substr(mmproj.find_last_of('/') + 1);
    }
    eng::Engine e(m, ctx);
    e.kv_init = kv_initial;
    e.table_ssd = offload_table;
    load_arg.check();
    e.load_mode = load_arg.mode;
    e.ram_budget = load_arg.budget;
    e.NS = S.parallel;
    if (S.parallel > 1) e.MV = MT_MAX;   // a verify batch carries a row of every chat that answers, and drafts
    if (tower && tower->P != e.h.E) {
        std::fprintf(stderr, "%s: the reader makes %d-wide tokens, the model takes %d\n", mmproj.c_str(), tower->P, e.h.E);
        return 1;
    }
    if (!strata_profile.empty()) e.strata_profile = strata_profile;
    // the Loop adapter (--loop-adapter FILE): thinking turns run its passes, other turns the model alone
    std::unique_ptr<eng::Loop> loop;
    if (!loop_path.empty() && loop_passes >= 2) {
        loop = std::make_unique<eng::Loop>();
        std::string err;
        if (!loop->load(loop_path, loop_coda, loop_passes, e.h.n_layer, e.h.E, e.h.HC, std::min(n_cards(), 3), err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "%s\n", loop->summary.c_str());
        e.loop = loop.get();
        e.think_end = tok.id_of("</think>");
        S.loop_T = loop_passes;
        S.loop_desc = loop_path.substr(loop_path.find_last_of('/') + 1) + ", " + std::to_string(loop_passes) + " passes";
    }
    // LoRA adapters (--lora FILE, --lora-scaled FILE SCALE; GGUF as llama.cpp reads them), on every request
    eng::Lora lora;
    if (!lora_specs.empty()) {
        lora.specs = lora_specs;
        std::string err;
        if (!lora.load(e.h, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        std::fprintf(stderr, "%s\n", lora.summary.c_str());
        e.lora = &lora;
        for (const auto& sp : lora_specs) S.loras.push_back({sp.path.substr(sp.path.find_last_of('/') + 1), sp.scale});
    }
    set_wrap(S, "\n\n");
    std::unique_ptr<Model> mtp_file;
    std::unique_ptr<eng::Mtp> mtp;
    const std::string ar = m.arch + ".";
    const int nn = (int) m.i(ar + "nextn_predict_layers", 0);
    const bool embedded = nn >= 1 && m.find("blk." + std::to_string(m.i(ar + "block_count") - nn) + ".nextn.eh_proj.weight");
    if (mtp_opt == "auto") mtp_opt = embedded ? "model" : "off";
    if (mtp_opt != "off" && mtp_opt != "none") {
        if (mtp_opt != "model") mtp_file = std::make_unique<Model>(mtp_opt);
        mtp = std::make_unique<eng::Mtp>(e, mtp_file ? *mtp_file : m);
        e.MV = S.parallel > 1 ? MT_MAX : std::max(S.draft, S.ngram) + 1;
        e.after_cards = [&]() { mtp->load(); };
        S.mtp_desc = mtp_opt == "model" ? "model" : mtp_opt;
    }
    eng::Prompts quick;
    quick.plan(e);
    e.load();
    if (mtp) mtp->capture_all();
    S.e = &e;
    S.mtp = mtp.get();
    quick.make(e);
    S.lp = quick.ready ? &quick : nullptr;
    S.snaps = std::make_unique<srv::Snapshots<eng::Kit>>(e);
    S.snaps->init(S.n_snap * S.parallel);
    S.make_slots();
    srv::g_state = 1;
    if (e.kv_ctx < ctx) std::fprintf(stderr, "the KV holds %d positions to start with and grows with the sequence up to %d\n", e.kv_ctx, ctx);
    if (S.parallel > 1)
        std::fprintf(stderr, "%d chats at the same time, each with a context of %d and a KV of %d positions to start with\n", S.parallel, ctx, e.kv_ctx);
    std::fprintf(stderr, "ready: %s, context %d, MTP %s, Loop %s, chat format %s, %d prompt-cache snapshots of %.1f MiB, pictures %s\n", alias.c_str(), ctx,
                 S.mtp_desc.c_str(), S.loop_desc.c_str(), S.custom ? "your own" : S.fmt == chat::Fmt::Qwen4 ? "Qwen4" : "Qwen3.5/3.8", S.n_snap, S.snaps->total() / 1048576.0,
                 tower ? (S.vision_desc + " on " + std::to_string(tower->parts.size()) + " card" + (tower->parts.size() > 1 ? "s" : "") + ", " + std::to_string(vmin) + "-" +
                          std::to_string(vmax) + " tokens").c_str() : "off");
    S.worker();
    open.close();
    return 0;
}

// the picture reader alone: autumn-engine vision <mmproj.gguf> <picture>... [--cards 0,1,2] [--reps N] [--min-tokens N]
// [--max-tokens N] [--dump FILE] (the tokens as float32 rows) [--dump-pixels FILE] (the resized picture, RGB bytes)
static int vision_cmd(int argc, char** argv) {
    std::vector<std::string> pics;
    std::vector<int> cards;
    int reps = 3, mn = 1024, mx = 4096;
    std::string dump, dump_px;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--card" || a == "--cards") cards = parse_cards(val());
        else if (a == "--reps") reps = std::stoi(val());
        else if (a == "--min-tokens") mn = std::stoi(val());
        else if (a == "--max-tokens") mx = std::stoi(val());
        else if (a == "--dump") dump = val();
        else if (a == "--dump-pixels") dump_px = val();
        else pics.push_back(a);
    }
    if (cards.empty()) { int nd = 0; CK(cudaGetDeviceCount(&nd)); for (int c = 0; c < std::min(nd, 3); ++c) cards.push_back(c); }
    vis::Tower T;
    T.load(argv[2], cards, mn, mx);
    std::vector<uint8_t> px;
    for (const auto& p : pics) {
        FILE* f = std::fopen(p.c_str(), "rb");
        if (!f) { std::fprintf(stderr, "cannot open %s\n", p.c_str()); return 1; }
        std::vector<uint8_t> bytes;
        uint8_t buf[1 << 16];
        size_t r;
        while ((r = std::fread(buf, 1, sizeof buf, f)) > 0) bytes.insert(bytes.end(), buf, buf + r);
        std::fclose(f);
        for (int k = 0; k < std::max(1, reps); ++k) {
            T.debug_px = (k == 0 && !dump_px.empty()) ? &px : nullptr;
            int nx = 0, ny = 0;
            std::string err;
            const auto t0 = std::chrono::steady_clock::now();
            if (!T.encode_file(bytes.data(), bytes.size(), nx, ny, err)) { std::fprintf(stderr, "%s: %s\n", p.c_str(), err.c_str()); return 1; }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::printf("%s: %dx%d -> %d tokens (%dx%d) on %d card%s: read %.1f ms, resize and patches %.1f ms, tower %.1f ms, in all %.1f ms\n", p.c_str(),
                        T.last_w, T.last_h, nx * ny, nx, ny, T.last_parts, T.last_parts > 1 ? "s" : "", T.t_decode, T.t_prep, T.t_tower, ms);
            if (k == 0 && !dump.empty()) {
                FILE* o = std::fopen(dump.c_str(), "wb");
                std::fwrite(T.out_h, 4, (size_t) nx * ny * T.P, o);
                std::fclose(o);
            }
            if (T.debug_px) {
                FILE* o = std::fopen(dump_px.c_str(), "wb");
                std::fwrite(px.data(), 1, px.size(), o);
                std::fclose(o);
            }
        }
    }
    return 0;
}

// The sampler's speculative rules on the host, against the distribution they must reproduce: random logits for the
// model (a vocabulary of 64) and for a draft head, the request's shaping (temperature 1, top k 20, top p 0.95), and
// for each rule a million rounds of one draft: the drawn tokens' frequencies against the model's own distribution.
// Rules: a point draft (the head's most likely token, kept with p); a draft drawn from q, kept with min(1, p / q);
// the same with the gate on the drawn token (q cut to the tokens at 0.1 or more); a seeded sampler (Gumbel noise
// shared by the draft and the model's draw), whose token must also be the one drawn without a draft.
// autumn-engine spectest x [trials]
static int spec_test(int argc, char** argv) {
    const int V = 64, N = argc > 3 ? std::atoi(argv[3]) : 1000000;
    std::mt19937_64 g(123);
    std::normal_distribution<double> nd(0, 1.5);
    double worst_all = 0;
    for (int trial = 0; trial < 6; ++trial) {
        std::vector<float> lg(V), dl(V);
        for (int i = 0; i < V; ++i) { lg[i] = (float) nd(g); dl[i] = lg[i] + (float) (trial < 3 ? 0.5 * nd(g) : 2.0 * nd(g)); }
        eng::Sampler s;
        s.temp = 1.f; s.top_k = 20; s.top_p = 0.95f;
        // the model's distribution as the sampler shapes it
        std::vector<std::pair<float, int>> c;
        std::vector<double> p;
        std::vector<float> l2 = lg;
        s.cands(l2.data(), V, c, p);
        std::vector<double> ref(V, 0.0);
        double sum = 0;
        for (double v : p) sum += v;
        for (size_t i = 0; i < c.size(); ++i) ref[c[i].second] = p[i] / sum;
        // the draft head's top 20, most likely first
        std::vector<std::pair<float, int>> top;
        for (int i = 0; i < V; ++i) top.push_back({dl[i], i});
        std::sort(top.begin(), top.end(), [](auto& a, auto& b) { return a.first > b.first; });
        top.resize(20);
        // a seeded sampler (the answer's k-th token drawn by noise hashed from the seed and k): the draft drawn from q
        // with the same noise, kept when it is the model's token
        {
            eng::Sampler z;
            z.temp = 1.f; z.top_k = 20; z.top_p = 0.95f;
            z.set_seed(99 + trial);
            std::vector<double> cnt(V, 0.0);
            long same = 0;
            for (int t = 0; t < N; ++t) {
                z.at = t;
                std::vector<std::pair<int, double>> q;
                const int d = z.draw_q(top, q);
                bool ok = false;
                std::vector<float> row = lg;
                const int tok = z.spec(row.data(), V, d, ok, &q);
                std::vector<float> row2 = lg;
                if (tok != z(row2.data(), V)) { std::printf("FAIL: the seeded draw with a draft differs from the one without\n"); return 1; }
                cnt[tok] += 1;
                same += ok;
            }
            double worst = 0, tvd = 0;
            for (int i = 0; i < V; ++i) {
                const double f = cnt[i] / N, sd = std::sqrt(std::max(ref[i] * (1 - ref[i]), 1e-12) / N);
                worst = std::max(worst, std::fabs(f - ref[i]) / sd);
                tvd += 0.5 * std::fabs(f - ref[i]);
            }
            worst_all = std::max(worst_all, worst);
            std::printf("case %d (%s head), %s: drafts kept %.1f%%, total variation %.5f, largest deviation %.2f standard errors\n", trial,
                        trial < 3 ? "close" : "far", "seeded (same noise)", 100.0 * same / N, tvd, worst);
        }
        for (int rule = 0; rule < 3; ++rule) {
            std::vector<double> cnt(V, 0.0);
            long kept = 0;
            for (int t = 0; t < N; ++t) {
                bool ok = false;
                int tok;
                std::vector<float> row = lg;
                if (rule == 0) tok = s.spec(row.data(), V, top[0].second, ok);
                else {
                    std::vector<std::pair<int, double>> q;
                    const int d = s.draw_q(top, q);
                    double qd = 0;
                    for (auto& [id, w] : q) if (id == d) qd = w;
                    if (rule == 2 && (float) qd < 0.1f) tok = s(row.data(), V);   // no draft sent
                    else {
                        if (rule == 2) {
                            double z = 0;
                            std::vector<std::pair<int, double>> cut;
                            for (auto& [id, w] : q) if ((float) w >= 0.1f) { cut.push_back({id, w}); z += w; }
                            for (auto& tw : cut) tw.second /= z;
                            q = cut;
                        }
                        tok = s.spec(row.data(), V, d, ok, &q);
                    }
                }
                cnt[tok] += 1;
                kept += ok;
            }
            double worst = 0, tv = 0;
            for (int i = 0; i < V; ++i) {
                const double f = cnt[i] / N, sd = std::sqrt(std::max(ref[i] * (1 - ref[i]), 1e-12) / N);
                worst = std::max(worst, std::fabs(f - ref[i]) / sd);
                tv += 0.5 * std::fabs(f - ref[i]);
            }
            worst_all = std::max(worst_all, worst);
            std::printf("case %d (%s head), %s: drafts kept %.1f%%, total variation %.5f, largest deviation %.2f standard errors\n", trial,
                        trial < 3 ? "close" : "far", rule == 0 ? "point draft" : rule == 1 ? "drawn from q" : "drawn, gate 0.1", 100.0 * kept / N, tv, worst);
        }
    }
    std::printf("%s: largest deviation %.2f standard errors over %d tokens x 24 runs (about 4.5 by chance at most)\n", worst_all < 5.0 ? "PASS" : "FAIL", worst_all, V);
    return worst_all < 5.0 ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: autumn-engine run <model.gguf> -p TEXT [options]   (see run() in main.cu)\n"
                             "       autumn-engine serve <model.gguf> [--host H] [--port P] [-c N] [--mtp auto|model|off|FILE] (see serve())\n"
                             "       autumn-engine tokenize <model.gguf> TEXT\n"
                             "       autumn-engine inspect|plan|check|attn|bench <model.gguf> [context]\n");
        return 2;
    }
    std::string cmd = argv[1];
    if (cmd == "dotcheck") return dot_check();
    if (cmd == "spectest") return spec_test(argc, argv);
    if (cmd == "cpubench") return cpu_bench(argc, argv);
    if (cmd == "vision") return vision_cmd(argc, argv);
    Model m(argv[2]);
    if (cmd == "run") return run(m, argc, argv);
    if (cmd == "serve") return serve(m, argc, argv);
    if (cmd == "chat-template") return template_cmd<Server>(m, argc, argv);
    if (cmd == "arbench") {   // all-reduce latency over the 3 cards: flag-and-fence form vs the LL form
        const int cards = std::min(n_cards(), 3);
        for (int n : {2048, 2560, 9856, 13952})
            std::printf("n=%5d floats: fused %.1f us, LL %.1f us\n", n, allreduce_latency(cards, n, 20, true), allreduce_latency(cards, n, 20, true, true));
        return 0;
    }
    if (cmd == "gemmbench") {   // the batch's GEMMs on card 0 with one layer's real weights: gemmbench <model> [layer] [experts]
        const int layer = argc > 3 ? std::atoi(argv[3]) : 10, ne = argc > 4 ? std::atoi(argv[4]) : 76;
        if (const char* v = std::getenv("AE_GG_NT")) g_gg_nt = std::atoi(v);
        CK(cudaSetDevice(0));
        cudaStream_t s; CK(cudaStreamCreate(&s));
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        auto time_us = [&](auto&& f) {
            f(); CK(cudaStreamSynchronize(s));
            CK(cudaEventRecord(e0, s));
            for (int r = 0; r < 20; ++r) f();
            CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1));
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
            return ms * 1000.f / 20.f;
        };
        const std::string pre = "blk." + std::to_string(layer) + ".";
        const Tensor& tg = m.get(pre + "ffn_gate_exps.weight");
        const Tensor& td = m.get(pre + "ffn_down_exps.weight");
        DevMat g = upload(tg, 0, 0, ne, 0, tg.ne[1]), dn = upload(td, 0, 0, ne, 0, td.ne[1]);
        const int E = (int) tg.ne[0], ff = (int) tg.ne[1], K = 8;
        std::printf("layer %d: %d experts, gate %d x %d (%s), down %d x %d, grouped kernel %d tokens a pass\n", layer, ne, ff, E,
                    tg.type == T_Q8_0 ? "Q8_0" : "other", E, ff, g_gg_nt);
        std::mt19937 rng(1);
        for (int MB : {128, 256, 512}) {
            // every token picks K experts among 256 (uniform), those among the first ne are this card's
            std::vector<std::vector<int>> per(ne);
            for (int t = 0; t < MB; ++t) {
                std::vector<int> picks;
                while ((int) picks.size() < K) { int e = (int) (rng() % 256); if (std::find(picks.begin(), picks.end(), e) == picks.end()) picks.push_back(e); }
                for (int j = 0; j < K; ++j) if (picks[j] < ne) per[picks[j]].push_back(t * K + j);
            }
            std::vector<int> list, off(ne), cnt(ne);
            long items = 0;
            for (int e = 0; e < ne; ++e) { off[e] = (int) list.size(); cnt[e] = (int) per[e].size(); items += cnt[e]; for (int v : per[e]) list.push_back(v); }
            int *dl, *doff, *dcnt; float *x, *y, *y2;
            CK(cudaMalloc(&dl, std::max<size_t>(list.size(), 1) * 4)); CK(cudaMalloc(&doff, ne * 4)); CK(cudaMalloc(&dcnt, ne * 4));
            CK(cudaMemcpy(dl, list.data(), list.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(doff, off.data(), ne * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dcnt, cnt.data(), ne * 4, cudaMemcpyHostToDevice));
            std::vector<float> hx((size_t) MB * E);
            for (auto& v : hx) v = (float) ((int) (rng() % 2001) - 1000) / 1000.f;
            CK(cudaMalloc(&x, hx.size() * 4)); CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&y, (size_t) MB * K * std::max(E, ff) * 4)); CK(cudaMalloc(&y2, (size_t) MB * K * std::max(E, ff) * 4));
            CK(cudaMemset(y, 0, (size_t) MB * K * std::max(E, ff) * 4));
            const float tg_us = time_us([&] { gemm(g, x, E, y, ff, nullptr, MB, s, nullptr, 0.f, dl, doff, dcnt, K, ne); });
            const float td_us = time_us([&] { gemm(dn, y, ff, y2, E, nullptr, MB, s, y, 0.f, dl, doff, dcnt, 1, ne); });
            double wbytes = 0;
            for (int e = 0; e < ne; ++e) wbytes += cnt[e] ? (double) g.w_stride + (double) g.d_stride * 2 : 0;
            std::printf("  batch %3d: %4ld picks on %d experts (%.1f each): gate %6.1f us (%5.1f GB/s, %.2f TFLOP/s), down %6.1f us\n", MB, items, ne,
                        (double) items / ne, tg_us, wbytes / tg_us / 1e3, 2.0 * items * ff * E / tg_us / 1e6, td_us);
            CK(cudaFree(dl)); CK(cudaFree(doff)); CK(cudaFree(dcnt)); CK(cudaFree(x)); CK(cudaFree(y)); CK(cudaFree(y2));
        }
        // the dense GEMM on a layer's attention-side projection, all tokens
        const Tensor* tq = m.find(pre + "attn_qkv.weight");
        if (!tq) tq = m.find(pre + "ssm_in.weight");
        if (!tq) tq = m.find(pre + "attn_q.weight");
        if (tq) {
            DevMat q = upload(*tq, 0, 0, 1, 0, std::min<int64_t>(tq->ne[1], 4608));
            for (int MB : {128, 256, 512}) {
                float *x, *y;
                CK(cudaMalloc(&x, (size_t) MB * q.cols * 4)); CK(cudaMemset(x, 0, (size_t) MB * q.cols * 4));
                CK(cudaMalloc(&y, (size_t) MB * q.rows * 4));
                int* nb; CK(cudaMalloc(&nb, 4)); CK(cudaMemcpy(nb, &MB, 4, cudaMemcpyHostToDevice));
                const float us = time_us([&] { gemm(q, x, (int) q.cols, y, (int) q.rows, nb, MB, s); });
                std::printf("  dense %s %lld x %lld, batch %3d: %6.1f us (%.2f TFLOP/s)\n", tq->name.c_str(), (long long) q.rows, (long long) q.cols, MB, us,
                            2.0 * MB * q.rows * q.cols / us / 1e6);
                CK(cudaFree(x)); CK(cudaFree(y)); CK(cudaFree(nb));
            }
        }
        return 0;
    }
    if (cmd == "xbench") {   // the verify step's exchanges over the 3 cards: the batch pair against the fused forms, rows of 2048
        const int cards = std::min(n_cards(), 3), W = argc > 3 ? std::atoi(argv[3]) : 2048;
        const size_t slot_n = (size_t) MT_MAX * 16384;
        ArBig* ab = nullptr;
        CK(cudaHostAlloc(&ab, sizeof(ArBig) + (size_t) 8 * 2 * slot_n * 4, cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset((void*) ab, 0, sizeof(ArBig));
        for (int mode = 0; mode < 4; ++mode)
            for (int nb : {1, 2, 4, 8}) {
                const int G = mode == 0 ? 56 : mode == 1 ? 1 : mode == 2 ? 4 : 8;
                std::vector<cudaStream_t> s(cards);
                std::vector<float*> x(cards);
                std::vector<int*> ep(cards), nbd(cards);
                std::vector<unsigned*> cnt(cards);
                std::vector<cudaGraphExec_t> exec(cards);
                std::memset((void*) ab, 0, sizeof(ArBig));
                for (int c = 0; c < cards; ++c) {
                    CK(cudaSetDevice(c));
                    CK(cudaStreamCreateWithFlags(&s[c], cudaStreamNonBlocking));
                    CK(cudaMalloc(&x[c], (size_t) nb * W * 4)); CK(cudaMemset(x[c], 0, (size_t) nb * W * 4));
                    CK(cudaMalloc(&ep[c], 4)); CK(cudaMemset(ep[c], 0, 4));
                    CK(cudaMalloc(&cnt[c], 4)); CK(cudaMemset(cnt[c], 0, 4));
                    CK(cudaMalloc(&nbd[c], 4)); CK(cudaMemcpy(nbd[c], &nb, 4, cudaMemcpyHostToDevice));
                    cudaGraph_t g;
                    CK(cudaStreamBeginCapture(s[c], cudaStreamCaptureModeThreadLocal));
                    for (int r = 0; r < 100; ++r) {
                        if (mode == 0) {
                            ab_publish<<<56, 256, 0, s[c]>>>(x[c], ab, slot_n, c, W, nbd[c], ep[c], cnt[c]);
                            ab_gather<<<56, 256, 0, s[c]>>>(x[c], ab, slot_n, c, cards, W, nbd[c], ep[c], x[c], nullptr);
                            ab_next<<<1, 1, 0, s[c]>>>(ep[c]);
                        } else {
                            abv_fused<<<G, 512, 0, s[c]>>>(x[c], ab, slot_n, c, cards, W, nbd[c], ep[c], x[c], nullptr, cnt[c]);
                        }
                    }
                    CK(cudaStreamEndCapture(s[c], &g));
                    CK(cudaGraphInstantiate(&exec[c], g, 0));
                }
                auto run = [&]() {
                    for (int c = 0; c < cards; ++c) { CK(cudaSetDevice(c)); CK(cudaGraphLaunch(exec[c], s[c])); }
                    for (int c = 0; c < cards; ++c) { CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(s[c])); }
                };
                run();
                const double t0 = now_ms();
                for (int i = 0; i < 10; ++i) run();
                std::printf("%s G=%2d, %d rows of %d: %.1f us\n", mode == 0 ? "publish+gather" : "fused", G, nb, W, (now_ms() - t0) * 1000.0 / 1000.0);
                for (int c = 0; c < cards; ++c) { CK(cudaSetDevice(c)); cudaFree(x[c]); cudaFree(ep[c]); cudaFree(cnt[c]); cudaFree(nbd[c]); cudaGraphExecDestroy(exec[c]); cudaStreamDestroy(s[c]); }
            }
        std::printf("ar_fused, 1 row of %d: %.1f us\n", W, allreduce_latency(cards, W, 10, true));
        return 0;
    }
    if (cmd == "mtbench") {   // the verify step's multi-token GEMV against the one-token GEMV, card 0, real weights: mtbench <model> [layer]
        const int layer = argc > 3 ? std::atoi(argv[3]) : 10;
        CK(cudaSetDevice(0));
        ensure_mt(0);
        cudaStream_t s; CK(cudaStreamCreate(&s));
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        auto time_us = [&](auto&& f) {
            f(); CK(cudaStreamSynchronize(s));
            CK(cudaEventRecord(e0, s));
            for (int r = 0; r < 50; ++r) f();
            CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1));
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
            return ms * 1000.f / 50.f;
        };
        const std::string pre = "blk." + std::to_string(layer) + ".";
        std::vector<const Tensor*> ts;
        for (const Tensor& t : m.tensors)
            if ((t.name.rfind(pre, 0) == 0 || t.name == "output.weight") && t.ne[1] > 1 && t.ne[0] % 256 == 0) ts.push_back(&t);
        std::mt19937 rng(3);
        float *x, *y1, *y2; int* nb;
        CK(cudaMalloc(&x, (size_t) MT_MAX * 16384 * 4)); CK(cudaMalloc(&nb, 4));
        CK(cudaMalloc(&y1, (size_t) MT_MAX * 100000 * 4)); CK(cudaMalloc(&y2, (size_t) MT_MAX * 100000 * 4));
        std::vector<float> hx((size_t) MT_MAX * 16384);
        for (auto& v : hx) v = (float) ((int) (rng() % 2001) - 1000) / 1000.f;
        CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        double t1_all = 0, tm_all[MT_MAX + 1] = {};
        for (const Tensor* t : ts) {
            const int64_t nr = std::min<int64_t>(t->ne[1] >= 3000 ? t->ne[1] / 3 : t->ne[1], 100000);
            DevMat w = upload(*t, 0, 0, 1, 0, nr);
            const int R = (int) w.rows, Cc = (int) w.cols;
            if (Cc > 16384 || ((size_t) MT_MAX * Cc * 4 > (96u << 10) && Cc < 4096)) { std::printf("%-34s skipped (%d columns)\n", t->name.c_str(), Cc); continue; }
            const float one = time_us([&] { gemv(w, x, y1, 1, nullptr, 0, 0, s); });
            std::printf("%-34s %-5s %6d x %5d: 1 token %6.1f us |", t->name.c_str(), traits(t->type).name, R, Cc, one);
            t1_all += one;
            bool same = true;
            for (int n = 1; n <= MT_MAX; ++n) {
                CK(cudaMemcpy(nb, &n, 4, cudaMemcpyHostToDevice));
                const float us0 = time_us([&] { gemv_mt_l(w, x, Cc, y2, R, nb, n, s); });
                const float us1 = time_us([&] { gemv_pt_l(w, x, Cc, y2, R, nb, n, s); });
                const float us = std::min(us0, us1);
                tm_all[n] += us;
                std::printf(" %d:%5.1f/%5.1f", n, us0, us1);
                for (int k = 0; k < n; ++k) gemv(w, x + (size_t) k * Cc, y1 + (size_t) k * R, 1, nullptr, 0, 0, s);
                CK(cudaStreamSynchronize(s));
                std::vector<float> a((size_t) n * R), b((size_t) n * R);
                CK(cudaMemcpy(a.data(), y1, a.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), y2, b.size() * 4, cudaMemcpyDeviceToHost));
                same &= std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
                gemv_mt_l(w, x, Cc, y2, R, nb, n, s);
                CK(cudaStreamSynchronize(s));
                CK(cudaMemcpy(b.data(), y2, b.size() * 4, cudaMemcpyDeviceToHost));
                same &= std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
            }
            std::printf("  %s\n", same ? "bit-identical" : "DIFFERENT");
            release(w);
        }
        std::printf("all: 1 token %.1f us |", t1_all);
        for (int n = 1; n <= MT_MAX; ++n) std::printf(" %d:%6.1f", n, tm_all[n]);
        std::printf("\n");
        return 0;
    }
    if (cmd == "tcbench") {   // the prefill's tensor-core GEMMs against the CUDA-core ones on card 0, real weights: tcbench <model> [layer]
        const int layer = argc > 3 ? std::atoi(argv[3]) : 10;
        CK(cudaSetDevice(0));
        cudaStream_t s; CK(cudaStreamCreate(&s));
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        auto time_us = [&](auto&& f) {
            f(); CK(cudaStreamSynchronize(s));
            CK(cudaEventRecord(e0, s));
            for (int r = 0; r < 10; ++r) f();
            CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1));
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
            return ms * 1000.f / 10.f;
        };
        std::mt19937 rng(1);
        // max |a - b| / max |b| over n values
        auto err = [&](const float* da, const float* db, size_t n) {
            std::vector<float> a(n), b(n);
            CK(cudaMemcpy(a.data(), da, n * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), db, n * 4, cudaMemcpyDeviceToHost));
            double md = 0, mb = 0;
            for (size_t i = 0; i < n; ++i) { md = std::max(md, (double) std::fabs(a[i] - b[i])); mb = std::max(mb, (double) std::fabs(b[i])); }
            return md / std::max(mb, 1e-30);
        };
        // inputs like a normed activation: mostly within +-3, a few channels larger
        auto rand_x = [&](size_t N, int K) {
            std::vector<float> h(N * K);
            std::normal_distribution<float> nd(0.f, 1.f);
            for (size_t i = 0; i < h.size(); ++i) h[i] = nd(rng) * ((i % K) % 97 == 0 ? 8.f : 1.f);
            float* d; CK(cudaMalloc(&d, h.size() * 4)); CK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
            return d;
        };
        auto halves = [&](const float* x, size_t N, int K, float** rounded) {
            __half* h; CK(cudaMalloc(&h, N * K * 2));
            to_half(x, K, h, K, K, nullptr, (int) N, s);
            CK(cudaMalloc(rounded, N * K * 4));
            tc::k_half_to_float<<<256, 256, 0, s>>>(h, *rounded, N * K);
            return h;
        };
        const std::string pre = "blk." + std::to_string(layer) + ".";
        // dense: the layer's largest BF16 projection (as fp16), and a Q8 stack of experts as one matrix
        std::vector<std::pair<const Tensor*, int64_t>> dense;
        for (const char* nm : {"attn_qkv_gate.weight", "attn_q.weight", "ssm_out.weight", "attn_output.weight"})
            if (const Tensor* t = m.find(pre + nm)) dense.push_back({t, 1});
        dense.push_back({&m.get(pre + "ffn_up_exps.weight"), 24});
        for (auto [t, nm] : dense) {
            DevMat w = upload(*t, 0, 0, nm, 0, t->ne[1]);
            const int R = (int) (w.rows * nm), K = (int) w.cols;
            w.rows = R; w.mats = 1;
            DevMat wh = w;
            unsigned bad = 0;
            if (w.type == W_BF16) {
                unsigned* db; CK(cudaMalloc(&db, 4)); CK(cudaMemset(db, 0, 4));
                CK(cudaMalloc(&wh.w, (size_t) R * K * 2));
                tc::k_bf16_to_half<<<1024, 256, 0, s>>>(reinterpret_cast<const uint16_t*>(w.w), reinterpret_cast<__half*>(wh.w), (size_t) R * K, db);
                CK(cudaMemcpy(&bad, db, 4, cudaMemcpyDeviceToHost)); CK(cudaFree(db));
                wh.type = W_F16;
            }
            std::printf("%s %d x %d (%s%s)\n", t->name.c_str(), R, K, w.type == W_Q8 ? "Q8_0" : "BF16 as fp16",
                        w.type == W_BF16 ? (", " + std::to_string(bad) + " values outside fp16's normal range").c_str() : "");
            for (int N : {512, 1024, 2048, 4096}) {
                float* x = rand_x(N, K);
                float* xr;
                __half* xh = halves(x, N, K, &xr);
                float *y0, *y1, *y2;
                CK(cudaMalloc(&y0, (size_t) N * R * 4)); CK(cudaMalloc(&y1, (size_t) N * R * 4)); CK(cudaMalloc(&y2, (size_t) N * R * 4));
                tc::Args a; a.w = wh.w; a.d = wh.d; a.R = R; a.K = K; a.X = xh; a.x_ld = K; a.Y = y2; a.y_ld = R; a.n_static = N;
                int* nb; CK(cudaMalloc(&nb, 4)); CK(cudaMemcpy(nb, &N, 4, cudaMemcpyHostToDevice));
                const float t_old = time_us([&] { gemm(w, x, K, y0, R, nb, N, s); });
                gemm(w, xr, K, y1, R, nb, N, s);
                CK(cudaFree(nb));
                const float t128 = time_us([&] { gemm_h(wh.type, a, (unsigned) ((N + 127) / 128), s, 128); });
                const double e_k = err(y2, y1, (size_t) N * R), e_x = err(y2, y0, (size_t) N * R);
                const float t64 = time_us([&] { gemm_h(wh.type, a, (unsigned) ((N + 63) / 64), s, 64); });
                const double e_k64 = err(y2, y1, (size_t) N * R);
                const double fl = 2.0 * N * R * K;
                std::printf("  %4d tokens: CUDA cores %8.1f us (%5.2f TFLOP/s) | tensor 128: %8.1f us (%5.2f TFLOP/s) 64: %8.1f us (%5.2f) | "
                            "err vs same fp16 input %.1e / %.1e, vs fp32 input %.1e\n",
                            N, t_old, fl / t_old / 1e6, t128, fl / t128 / 1e6, t64, fl / t64 / 1e6, e_k, e_k64, e_x);
                CK(cudaFree(x)); CK(cudaFree(xr)); CK(cudaFree(xh)); CK(cudaFree(y0)); CK(cudaFree(y1)); CK(cudaFree(y2));
            }
            if (wh.w != w.w) CK(cudaFree(wh.w));
            release(w);
        }
        // grouped: all 256 experts' gate (2048 -> 512) and down (512 -> 2048), every token 8 distinct picks
        {
            const Tensor& tg = m.get(pre + "ffn_gate_exps.weight");
            const Tensor& td = m.get(pre + "ffn_down_exps.weight");
            const int ne = (int) tg.ne[2], E = (int) tg.ne[0], ff = (int) tg.ne[1], KP = 8;
            DevMat g = upload(tg, 0, 0, ne, 0, ff), dn = upload(td, 0, 0, ne, 0, E);
            std::vector<const uint8_t*> wg(ne), wd_(ne);
            std::vector<const __half*> dg(ne), dd(ne);
            for (int e = 0; e < ne; ++e) { wg[e] = g.w + e * g.w_stride; dg[e] = g.d + e * g.d_stride; wd_[e] = dn.w + e * dn.w_stride; dd[e] = dn.d + e * dn.d_stride; }
            auto dput = [&](auto& v) { void* p; CK(cudaMalloc(&p, v.size() * sizeof(v[0]))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice)); return p; };
            auto* dwg = (const uint8_t* const*) dput(wg); auto* ddg = (const __half* const*) dput(dg);
            auto* dwd = (const uint8_t* const*) dput(wd_); auto* ddd = (const __half* const*) dput(dd);
            std::printf("experts: %d x (gate %d x %d, down %d x %d), Q8_0, %d picks a token\n", ne, ff, E, E, ff, KP);
            for (int N : {1024, 2048, 4096, 8192}) {
                std::vector<std::vector<int>> per(ne);
                for (int t = 0; t < N; ++t) {
                    std::vector<int> picks;
                    while ((int) picks.size() < KP) { int e = (int) (rng() % ne); if (std::find(picks.begin(), picks.end(), e) == picks.end()) picks.push_back(e); }
                    for (int j = 0; j < KP; ++j) per[picks[j]].push_back(t * KP + j);
                }
                std::vector<int> list, off(ne), cnt(ne), ts128(ne + 1), ts64(ne + 1);
                for (int e = 0; e < ne; ++e) {
                    off[e] = (int) list.size(); cnt[e] = (int) per[e].size();
                    for (int v : per[e]) list.push_back(v);
                    ts128[e + 1] = ts128[e] + (cnt[e] + 127) / 128; ts64[e + 1] = ts64[e] + (cnt[e] + 63) / 64;
                }
                int *dl = (int*) dput(list), *doff = (int*) dput(off), *dcnt = (int*) dput(cnt), *dt128 = (int*) dput(ts128), *dt64 = (int*) dput(ts64);
                float* x = rand_x(N, E);
                float* xr;
                __half* xh = halves(x, N, E, &xr);
                const size_t P = (size_t) N * KP;
                float *y0, *y1, *y2, *z0, *z2;
                CK(cudaMalloc(&y0, P * ff * 4)); CK(cudaMalloc(&y1, P * ff * 4)); CK(cudaMalloc(&y2, P * ff * 4));
                CK(cudaMalloc(&z0, P * E * 4)); CK(cudaMalloc(&z2, P * E * 4));
                tc::Args a; a.wz = dwg; a.dz = ddg; a.R = ff; a.K = E; a.X = xh; a.x_ld = E; a.Y = y2; a.y_ld = ff;
                a.cnt = dcnt; a.off = doff; a.tstart = dt128; a.G = ne; a.list = dl; a.xdiv = KP;
                const float t_old = time_us([&] { gemm(g, x, E, y0, ff, nullptr, N, s, nullptr, 0.f, dl, doff, dcnt, KP, ne); });
                gemm(g, xr, E, y1, ff, nullptr, N, s, nullptr, 0.f, dl, doff, dcnt, KP, ne);
                const float t128 = time_us([&] { gemm_h(W_Q8, a, (unsigned) ts128[ne], s, 128); });
                const double e128 = err(y2, y1, P * ff), ex = err(y2, y0, P * ff);
                a.tstart = dt64;
                const float t64 = time_us([&] { gemm_h(W_Q8, a, (unsigned) ts64[ne], s, 64); });
                const double e64 = err(y2, y1, P * ff);
                const double fl = 2.0 * P * ff * E;
                std::printf("  gate, %4d tokens (%.0f a expert): CUDA cores %8.1f us (%5.2f TFLOP/s) | tensor 128: %7.1f us (%5.2f) 64: %7.1f us (%5.2f) | "
                            "err %.1e / %.1e, vs fp32 input %.1e\n", N, (double) P / ne, t_old, fl / t_old / 1e6, t128, fl / t128 / 1e6, t64, fl / t64 / 1e6,
                            e128, e64, ex);
                // down on the gate's output (fp16)
                __half* hh; CK(cudaMalloc(&hh, P * ff * 2));
                to_half(y0, ff, hh, ff, ff, nullptr, (int) P, s);
                float* hr; CK(cudaMalloc(&hr, P * ff * 4));
                tc::k_half_to_float<<<256, 256, 0, s>>>(hh, hr, P * ff);
                tc::Args b = a; b.wz = dwd; b.dz = ddd; b.R = E; b.K = ff; b.X = hh; b.x_ld = ff; b.Y = z2; b.y_ld = E; b.xdiv = 1; b.tstart = dt128;
                const float d_old = time_us([&] { gemm(dn, hr, ff, z0, E, nullptr, N, s, nullptr, 0.f, dl, doff, dcnt, 1, ne); });
                const float d128 = time_us([&] { gemm_h(W_Q8, b, (unsigned) ts128[ne], s, 128); });
                const double ed = err(z2, z0, P * E);
                b.tstart = dt64;
                const float d64 = time_us([&] { gemm_h(W_Q8, b, (unsigned) ts64[ne], s, 64); });
                std::printf("  down, %4d tokens: CUDA cores %8.1f us | tensor 128: %7.1f us (%5.2f TFLOP/s) 64: %7.1f us (%5.2f) | err %.1e\n", N, d_old, d128,
                            fl / d128 / 1e6, d64, fl / d64 / 1e6, ed);
                for (void* p : {(void*) dl, (void*) doff, (void*) dcnt, (void*) dt128, (void*) dt64, (void*) x, (void*) xr, (void*) xh, (void*) y0, (void*) y1,
                                (void*) y2, (void*) z0, (void*) z2, (void*) hh, (void*) hr})
                    CK(cudaFree(p));
            }
        }
        return 0;
    }
    if (cmd == "tokenize") {
        Tokenizer tok(m);
        std::string text = argc > 3 ? argv[3] : "";
        if (argc > 4 && std::string(argv[3]) == "-f") text = read_file(argv[4]);
        for (int t : tok.encode(text)) std::printf("%d ", t);
        std::printf("\n");
        return 0;
    }
    double ctx = argc > 3 ? std::atof(argv[3]) : 262144.0;
    if (m.arch != "qwen4exp") std::printf("note: %s is not qwen4exp; only the Qwen4 family is supported\n", m.arch.c_str());
    if (cmd == "inspect") { inspect(m); return 0; }
    if (cmd == "plan") { inspect(m); make_plan(m, ctx, true); return 0; }
    if (cmd == "check") return check(m);
    if (cmd == "bench") { inspect(m); make_plan(m, ctx, true); return bench(m, ctx); }
    if (cmd == "hybrid") {   // only the token with the CPU joined
        Arch a = arch_of(m);
        Plan p = make_plan(m, ctx, false);
        const int layers = a.n_layer - a.nextn, cards = std::min(n_cards(), 3);
        const int missed = (int) std::lround((1.0 - p.experts_on_cards) * a.n_used * layers);
        std::vector<int> counts = {missed, (int) std::lround(0.15 * a.n_used * layers), (int) std::lround(0.10 * a.n_used * layers)};
        if (const char* e = std::getenv("AE_CPU_EXPERTS")) {
            counts.clear();
            for (const char* q = e; *q;) { counts.push_back(std::atoi(q)); while (*q && *q != ',') ++q; if (*q) ++q; }
        }
        for (int cnt : counts) {
            std::string how;
            double t = hybrid_token(m, cards, cnt, &how);
            std::printf("%d of %d routed experts (%.0f%%) on the CPU (%s): %.2f ms, %.1f tok/s\n", cnt, a.n_used * layers,
                        100.0 * cnt / (a.n_used * layers), how.c_str(), t, 1000.0 / t);
        }
        return 0;
    }
    if (cmd == "prof") { prof(m); return 0; }
    if (cmd == "attn") { attention_bench(m, ctx); split_attn_bench(m, (int) ctx); return 0; }
    std::fprintf(stderr, "unknown command %s\n", cmd.c_str());
    return 2;
}
