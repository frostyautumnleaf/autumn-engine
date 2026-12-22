// autumn-engine: a Qwen4 (qwen4exp) decode engine core for one PC with three RTX 3060s.
//
//   autumn-engine inspect <model.gguf>             what the model holds, by kind of weight
//   autumn-engine plan    <model.gguf> [ctx]       where every weight and the fp16 KV cache go on the three cards
//   autumn-engine check   <model.gguf>             every kernel against a CPU reference on the model's own weights
//   autumn-engine bench   <model.gguf> [ctx]       one token's weight traffic: one card at a time (what a layer split
//                                                  does) against all three cards at once (tensor + expert parallel,
//                                                  with the in-graph all-reduce), and attention over an fp16 KV cache
#include "gguf.h"
#include "kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <regex>
#include <string>
#include <thread>
#include <vector>

using namespace ae;

#define CK(x)                                                                                                 \
    do {                                                                                                      \
        cudaError_t e_ = (x);                                                                                 \
        if (e_ != cudaSuccess) {                                                                              \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);      \
            std::exit(1);                                                                                     \
        }                                                                                                     \
    } while (0)

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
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
static void dequant_row(const Tensor& t, int64_t row, float* out) {
    const uint8_t* p = t.data + (size_t) row * t.row_bytes();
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

// ---- weights on a card --------------------------------------------------------------------------------------------

struct DevMat {
    int dev = 0, type = -1;
    int64_t rows = 0, cols = 0, mats = 1;   // a stack of `mats` matrices of rows x cols each
    size_t row_bytes = 0, w_stride = 0, d_stride = 0, bytes = 0;
    uint8_t* w = nullptr;
    __half* d = nullptr;
};

// rows [r0, r0+nr) of matrices [m0, m0+nm) of tensor t, on card `dev`
static DevMat upload(const Tensor& t, int dev, int64_t m0, int64_t nm, int64_t r0, int64_t nr) {
    DevMat m;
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
                    std::memcpy(&q[mi * m.w_stride + r * m.cols + 32 * b], p + 34 * b + 2, 32);
                }
            }
        CK(cudaMalloc(&m.w, q.size()));
        CK(cudaMalloc(&m.d, d.size() * 2));
        CK(cudaMemcpy(m.w, q.data(), q.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(m.d, d.data(), d.size() * 2, cudaMemcpyHostToDevice));
        m.bytes = q.size() + d.size() * 2;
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
static void release(DevMat& m) { if (m.w) { cudaSetDevice(m.dev); cudaFree(m.w); if (m.d) cudaFree(m.d); } m.w = nullptr; m.d = nullptr; }

static void gemv(const DevMat& m, const float* x, float* y, int items, const int* ids, int x_stride, int y_stride, cudaStream_t s) {
    dim3 grid((unsigned) ((m.rows + GEMV_WARPS - 1) / GEMV_WARPS), (unsigned) items);
    size_t smem = (size_t) m.cols * 4;
    switch (m.type) {
        case W_F32: gemv<W_F32><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, m.w_stride, m.d_stride, ids, x, x_stride, y, y_stride, (int) m.rows, (int) m.cols, (int) m.row_bytes); break;
        case W_BF16: gemv<W_BF16><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, m.w_stride, m.d_stride, ids, x, x_stride, y, y_stride, (int) m.rows, (int) m.cols, (int) m.row_bytes); break;
        case W_Q8: gemv<W_Q8><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, m.w_stride, m.d_stride, ids, x, x_stride, y, y_stride, (int) m.rows, (int) m.cols, (int) m.row_bytes); break;
        case W_Q6K: gemv<W_Q6K><<<grid, GEMV_WARPS * 32, smem, s>>>(m.w, m.d, m.w_stride, m.d_stride, ids, x, x_stride, y, y_stride, (int) m.rows, (int) m.cols, (int) m.row_bytes); break;
    }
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
static double split_attn_check();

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
    std::printf("%s\n", all ? "all kernels agree with the CPU" : "SOME KERNELS DISAGREE");
    return all ? 0 : 1;
}

// ---- attention --------------------------------------------------------------------------------------------------

static void attention(const __half* K, const __half* V, const float* q, int ctx, int n_q, int n_kv, float* part, float* out, cudaStream_t s, int* chunks_out) {
    const int G = n_q / n_kv;
    int chunk = 256;
    while ((ctx + chunk - 1) / chunk > 512) chunk *= 2;     // at most 512 x n_kv blocks
    const int chunks = (ctx + chunk - 1) / chunk;
    dim3 grid(chunks, n_kv);
    const float scale = 1.0f / std::sqrt((float) ATT_HD);
    switch (G) {
        case 8: attn_decode_partial<8><<<grid, 256, 0, s>>>(K, V, q, ctx, n_kv, chunk, scale, part); break;
        case 12: attn_decode_partial<12><<<grid, 256, 0, s>>>(K, V, q, ctx, n_kv, chunk, scale, part); break;
        case 4: attn_decode_partial<4><<<grid, 256, 0, s>>>(K, V, q, ctx, n_kv, chunk, scale, part); break;
        default: std::fprintf(stderr, "no attention kernel for %d query heads per KV head\n", G); std::exit(1);
    }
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

static double allreduce_latency(int cards, int n, int iters) {
    ArShared* sh = nullptr;
    CK(cudaHostAlloc(&sh, sizeof(ArShared), cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset((void*) sh, 0, sizeof(ArShared));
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
            ar_publish<<<1, 256, 0, s[c]>>>(x[c], sh, c, n, ep[c]);
            ar_gather<<<1, 256, 0, s[c]>>>(x[c], sh, cards, n, ep[c]);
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


// ---- a whole token's weights, layer by layer ------------------------------------------------------------------------
// What a decode step reads, in order, as one CUDA graph per card: each layer's mixer matrices (attention or GDN, the
// hyper-connection maps), an all-reduce, its FFN matrices (router, shared expert) and its routed experts (top-k, chosen
// at random each layer), an all-reduce; then the output head.  cards = 1: everything whole on one card (the bytes a
// layer split reads, one card at a time).  cards = 3: every matrix split by rows, each card a third of the experts.
// The cards cannot hold every layer's experts at once, so one layer's experts stand in for all of them.
static double token_pass(const Model& m, int cards, int iters, double* bytes_out) {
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
            if (kd == K_HEAD) cs[c].head.push_back(dm);
            else (ffn ? cs[c].ffn[l] : cs[c].mixer[l]).push_back(dm);
        }
        bytes += (double) t.nbytes;
    }
    bytes += (double) (tg.nbytes + tu.nbytes + td.nbytes) / E * k * layers;
    std::mt19937 rng(11);
    for (int l = 0; l < layers; ++l) {
        std::vector<int> all(E);
        for (int e = 0; e < E; ++e) all[e] = e;
        std::shuffle(all.begin(), all.end(), rng);
        for (int c = 0; c < cards; ++c) {
            int e0 = E * c / cards, e1 = E * (c + 1) / cards;
            std::vector<int> mine;
            for (int j = 0; j < k; ++j) if (all[j] >= e0 && all[j] < e1) mine.push_back(all[j] - e0);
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
        for (int l = 0; l < layers; ++l) {
            for (auto& dm : q.mixer[l]) gemv(dm, q.x, q.y, 1, nullptr, 0, 0, q.s);
            if (cards > 1) {
                ar_publish<<<1, 256, 0, q.s>>>(q.y, sh, c, a.n_embd, q.epoch);
                ar_gather<<<1, 256, 0, q.s>>>(q.x, sh, cards, a.n_embd, q.epoch);
            }
            for (auto& dm : q.ffn[l]) gemv(dm, q.x, q.y, 1, nullptr, 0, 0, q.s);
            const int cnt = q.count[l];
            if (cnt > 0) {
                gemv(q.g, q.x, q.gy, cnt, q.ids[l], 0, ff, q.s);
                gemv(q.u, q.x, q.uy, cnt, q.ids[l], 0, ff, q.s);
                silu_mul<<<(cnt * ff + 255) / 256, 256, 0, q.s>>>(q.gy, q.uy, q.h, cnt * ff);
                gemv(q.d, q.h, q.dy, cnt, q.ids[l], ff, n, q.s);
            }
            moe_combine<<<(n + 255) / 256, 256, 0, q.s>>>(q.dy, q.w, std::max(cnt, 1), n, q.out);
            if (cards > 1) {
                ar_publish<<<1, 256, 0, q.s>>>(q.out, sh, c, a.n_embd, q.epoch);
                ar_gather<<<1, 256, 0, q.s>>>(q.x, sh, cards, a.n_embd, q.epoch);
            }
        }
        for (auto& dm : q.head) gemv(dm, q.x, q.y, 1, nullptr, 0, 0, q.s);
        CK(cudaStreamEndCapture(q.s, &g));
        CK(cudaGraphInstantiate(&exec[c], g, 0));
    }
    auto run = [&]() {
        for (int c = 0; c < cards; ++c) { CK(cudaSetDevice(c)); CK(cudaGraphLaunch(exec[c], cs[c].s)); }
        for (int c = 0; c < cards; ++c) { CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(cs[c].s)); }
    };
    run(); run();
    double t0 = now_ms();
    for (int i = 0; i < iters; ++i) run();
    double ms = (now_ms() - t0) / iters;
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
    int chunk = 256;
    while ((n + chunk - 1) / chunk > 512) chunk *= 2;
    const int chunks = (n + chunk - 1) / chunk;
    dim3 grid(chunks, A.n_kv);
    const float scale = 1.0f / std::sqrt((float) ATT_HD);
    auto& p = A.kv[c][l];
    switch (G) {
        case 8: attn_decode_partial<8><<<grid, 256, 0, A.s[c]>>>(p.first, p.second, A.q[c], n, A.n_kv, chunk, scale, A.part[c]); break;
        case 12: attn_decode_partial<12><<<grid, 256, 0, A.s[c]>>>(p.first, p.second, A.q[c], n, A.n_kv, chunk, scale, A.part[c]); break;
        default: std::fprintf(stderr, "no attention kernel for %d query heads per KV head\n", G); std::exit(1);
    }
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

static int bench(const Model& m, double ctx) {
    Arch a = arch_of(m);
    const int cards = std::min(n_cards(), 3);
    for (int c = 0; c < cards; ++c) for (int d = 0; d < cards; ++d) if (c != d) {
        int can = 0; cudaDeviceCanAccessPeer(&can, c, d);
        if (can) std::printf("card %d can reach card %d directly (P2P)\n", c, d);
    }
    std::printf("all-reduce of %d floats over %d cards through mapped host memory, inside a CUDA graph: %.1f us\n", a.n_embd, cards,
                allreduce_latency(cards, a.n_embd, 20));
    double bytes = 0;
    double one = token_pass(m, 1, 10, &bytes);
    std::printf("one token's weights (%.2f GiB: every dense matrix of every layer, %d routed experts a layer, the head), one card: %.2f ms (%.0f GB/s), %.1f tok/s\n",
                gib(bytes), a.n_used, one, bytes / one / 1e6, 1000.0 / one);
    double three = token_pass(m, cards, 10, nullptr);
    std::printf("the same split over %d cards, two all-reduces a layer: %.2f ms (%.0f GB/s), %.1f tok/s: %.2fx\n", cards, three, bytes / three / 1e6,
                1000.0 / three, one / three);
    attention_bench(m, ctx);
    split_attn_bench(m, (int) ctx);
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: autumn-engine inspect|plan|check|bench <model.gguf> [context]\n");
        return 2;
    }
    std::string cmd = argv[1];
    Model m(argv[2]);
    double ctx = argc > 3 ? std::atof(argv[3]) : 262144.0;
    if (m.arch != "qwen4exp") std::printf("note: %s is not qwen4exp; only the Qwen4 family is supported\n", m.arch.c_str());
    if (cmd == "inspect") { inspect(m); return 0; }
    if (cmd == "plan") { inspect(m); make_plan(m, ctx, true); return 0; }
    if (cmd == "check") return check(m);
    if (cmd == "bench") { inspect(m); make_plan(m, ctx, true); return bench(m, ctx); }
    std::fprintf(stderr, "unknown command %s\n", cmd.c_str());
    return 2;
}
