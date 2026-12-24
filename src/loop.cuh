// autumn-engine: the Loop adapter of Qwen4-35B-A3B (Qwen4-35B-A3B-Loop.safetensors, format strata_dual_coda_loop_v1),
// the math Strata runs for Autumn Natter's `--loop-adapter` (Strata's engine/src/kernels/cuda/loop_adapter.cu, its
// dual-coda mode, and the trainer's forward it follows):
//   - pass 0 runs layers 0 .. ce-1 as usual; the streams entering layer cs are the anchor, the streams leaving
//     layer ce-1 are m_prev;
//   - each extra pass p = 1 .. T-1 starts again from the anchor and runs the core layers cs .. ce-1 once more, each
//     layer with its own recurrent state and KV cache for that pass, after a mixer on the streams
//         h += sigmoid(gate) * mix_b(silu(mix_a(rms(m_prev - h) * (1 + norm))))   (one RMS over all HC*E, eps 1e-6)
//     and with a LoRA on each of its two blocks: y += 0.25 * B(A x), x the block's mixed input, y its output before
//     the inject (core_lora.pass_p); m_prev = h after the pass;
//   - the coda layers ce .. n-1 then run once, with LoRAs of their own (coda_lora.universal, or .compact), whose delta
//     is multiplied by cd_omega[l - ce] (clamped to 0..1) on the tokens from the sequence's first </think> on
//     (inclusive; the trainer's cumsum(ids == </think>) > 0).
// Every weight is BF16 in the file and stays BF16 on the cards (exact), the products are summed in float. Each card
// keeps its own copy (the streams are on every card); a LoRA's B rows are split over the cards and added into each
// card's partial before the block's all-reduce, so the cards share that work.
#pragma once
#include "json.h"
#include "layer.cuh"

#include <algorithm>
#include <cstring>
#include <fstream>

namespace eng {
using namespace ae;

// t[tok][r] = act(sum_k W[r][k] x[tok][k]): a warp an output r, the tokens on blockIdx.y. W bf16 [R][K], K % 8 == 0.
// act 1: silu. The same bits for a token whatever the number of tokens (the decode, the verify and the batch agree).
__global__ void k_lr_a(const float* x, int ldx, const uint16_t* W, int R, int K, float* t, int ldt, int act, const int* nbp) {
    const int tok = blockIdx.y;
    if (nbp && tok >= *nbp) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= R) return;
    float acc = row_bf16(W + (size_t) r * K, x + (size_t) tok * ldx, K, lane);
    acc = warp_sum(acc);
    if (lane == 0) t[(size_t) tok * ldt + r] = act ? acc / (1.f + expf(-acc)) : acc;
}

// y[tok][o] += scale * sum_r W[o][r] t[tok][r] for the rows o = r0 .. r0 + n - 1 (W bf16 [rows][R], R even); scale: s,
// times cd on the tokens whose step says the thinking is closed (cd < 0: no such gate), times g[o] when g is given
__global__ void k_lr_b(const float* t, int ldt, const uint16_t* W, int R, int r0, int n, float* y, int ldy, float s, float cd,
                       const Step* st, const float* g, const int* nbp) {
    const int tok = blockIdx.y;
    if (nbp && tok >= *nbp) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int i = blockIdx.x * 8 + warp;
    if (i >= n) return;
    const int o = r0 + i;
    const uint16_t* w = W + (size_t) o * R;
    const float* tt = t + (size_t) tok * ldt;
    float acc = 0.f;
    for (int r = 2 * lane; r < R; r += 64) {
        const uint32_t ww = *reinterpret_cast<const uint32_t*>(w + r);
        acc += bf16_lo(ww) * tt[r] + bf16_hi(ww) * tt[r + 1];
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        float sc = s;
        if (cd >= 0.f && st[tok].closed) sc *= cd;
        if (g) sc *= g[o];
        y[(size_t) tok * ldy + o] += sc * acc;
    }
}

// Layer-split prefill only. A warp computes several tokens and rows together, keeping each
// lane's products and the warp reduction in the same order as row_bf16 and k_lr_b.
template<int NT, int NR, bool A>
__global__ void k_loop_tile(const float* __restrict__ x, int ldx, const uint16_t* __restrict__ W, int rows, int K,
                            float* __restrict__ y, int ldy, const int* nbp, bool act, float scale, float cd,
                            const Step* st, const float* gate) {
    const int tok = blockIdx.y * NT, lane = threadIdx.x & 31;
    const int row = (blockIdx.x * 8 + (threadIdx.x >> 5)) * NR;
    const int n = *nbp;
    if (row >= rows || tok >= n) return;
    float acc[NT][NR] = {};
    constexpr int vec = A ? 8 : 2;
    for (int k = lane * vec; k < K; k += 32 * vec) {
        float v[NT][vec];
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            const float* p = x + (size_t) min(tok + i, n - 1) * ldx + k;
#pragma unroll
            for (int a = 0; a < vec; ++a) v[i][a] = p[a];
        }
#pragma unroll
        for (int j = 0; j < NR; ++j) {
            const uint16_t* p = W + (size_t) min(row + j, rows - 1) * K + k;
            if constexpr (A) {
                const uint4 w = *reinterpret_cast<const uint4*>(p);
#pragma unroll
                for (int i = 0; i < NT; ++i)
                    acc[i][j] += bf16_lo(w.x) * v[i][0] + bf16_hi(w.x) * v[i][1] + bf16_lo(w.y) * v[i][2] + bf16_hi(w.y) * v[i][3] +
                                 bf16_lo(w.z) * v[i][4] + bf16_hi(w.z) * v[i][5] + bf16_lo(w.w) * v[i][6] + bf16_hi(w.w) * v[i][7];
            } else {
                const uint32_t w = *reinterpret_cast<const uint32_t*>(p);
#pragma unroll
                for (int i = 0; i < NT; ++i) acc[i][j] += bf16_lo(w) * v[i][0] + bf16_hi(w) * v[i][1];
            }
        }
    }
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < NR; ++j) {
            const float sum = warp_sum(acc[i][j]);
            if (lane == j) a = sum;
        }
        const int o = row + lane;
        if (lane < NR && o < rows && tok + i < n) {
            float& out = y[(size_t) (tok + i) * ldy + o];
            if constexpr (A) out = act ? a / (1.f + expf(-a)) : a;
            else {
                float sc = scale;
                if (cd >= 0.f && st[tok + i].closed) sc *= cd;
                if (gate) sc *= gate[o];
                out += sc * a;
            }
        }
    }
}

inline void loop_batch(cudaStream_t s, int n, const int* nb, const float* x, const uint16_t* a, const uint16_t* b,
                       int width, int rank, float* tmp, float* y, float scale, float cd, const Step* st, const float* gate) {
    k_loop_tile<4, 4, true><<<dim3((rank + 31) / 32, (n + 3) / 4), 256, 0, s>>>(
        x, width, a, rank, width, tmp, 256, nb, gate != nullptr, 1.f, -1.f, nullptr, nullptr);
    k_loop_tile<4, 4, false><<<dim3((width + 31) / 32, (n + 3) / 4), 256, 0, s>>>(
        tmp, 256, b, width, rank, y, width, nb, false, scale, cd, st, gate);
}

// dn = (m - x) * rsqrt(mean (m - x)^2 + eps) * w1 over a token's HD values (a block a token)
__global__ void k_loop_norm(const float* x, const float* m, const float* w1, float* dn, int HD, float eps, const int* nbp) {
    const int tok = blockIdx.x;
    if (nbp && tok >= *nbp) return;
    x += (size_t) tok * HD; m += (size_t) tok * HD; dn += (size_t) tok * HD;
    float ss = 0.f;
    for (int i = threadIdx.x; i < HD; i += blockDim.x) { const float d = m[i] - x[i]; ss += d * d; }
    ss = block_sum(ss);
    const float inv = rsqrtf(ss / (float) HD + eps);
    for (int i = threadIdx.x; i < HD; i += blockDim.x) dn[i] = (m[i] - x[i]) * inv * w1[i];
}

// rows of n floats (tokens on blockIdx.y)
__global__ void k_copy_rows(const float* src, float* dst, int n, const int* nbp) {
    const int tok = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if ((nbp && tok >= *nbp) || i >= n) return;
    dst[(size_t) tok * n + i] = src[(size_t) tok * n + i];
}

struct LoopCardW {
    std::vector<float*> w1, g;            // [core layer]: 1 + norm, sigmoid(gate), fp32 [HD]
    std::vector<uint16_t*> ma, mb;        // [core layer]: mix_a [r_mix][HD], mix_b [HD][r_mix]
    std::vector<uint16_t*> a, b;          // core LoRAs [((pass - 1) * core + i) * 2 + kind], coda [(T - 1) * core * 2 + j * 2 + kind]
};

struct Loop {
    std::string path, coda = "universal", summary;
    int T = 2, cs = 12, ce = 28, n_coda = 12, r_mix = 56, rank = 128, E = 0, HD = 0, n_layer = 0;
    std::vector<float> cd;                // cd_omega of the coda layers, clamped to 0..1
    std::vector<LoopCardW> dev;           // by card
    static constexpr float kScale = 0.25f;

    int core() const { return ce - cs; }
    bool is_core(int l) const { return l >= cs && l < ce; }
    bool is_coda(int l) const { return l >= ce && l < ce + n_coda; }
    // the LoRA of a block (kind 0: the token mixer, 1: the MoE) of layer l in pass p, or -1
    int lora(int l, int pass, int kind) const {
        if (pass >= 1 && is_core(l)) return ((pass - 1) * core() + (l - cs)) * 2 + kind;
        if (pass == 0 && is_coda(l)) return (T - 1) * core() * 2 + (l - ce) * 2 + kind;
        return -1;
    }
    // the order the layers run in: (layer, pass)
    std::vector<std::pair<int, int>> schedule() const {
        std::vector<std::pair<int, int>> s;
        for (int l = 0; l < ce; ++l) s.push_back({l, 0});
        for (int p = 1; p < T; ++p) for (int l = cs; l < ce; ++l) s.push_back({l, p});
        for (int l = ce; l < n_layer; ++l) s.push_back({l, 0});
        return s;
    }

    bool load(const std::string& file, const std::string& coda_sel, int passes, int n_layer_, int E_, int HC, int C, std::string& err) {
        path = file; coda = coda_sel; T = passes; n_layer = n_layer_; E = E_; HD = E_ * HC;
        if (T < 2 || T > 3) { err = "the loop runs 2 or 3 passes (the file holds core_lora.pass_1 and pass_2)"; return false; }
        if (coda != "universal" && coda != "compact") { err = "--loop-coda is universal or compact"; return false; }
        std::ifstream f(file, std::ios::binary);
        if (!f) { err = "cannot open " + file; return false; }
        uint64_t hn = 0;
        f.read(reinterpret_cast<char*>(&hn), 8);
        if (!f || hn == 0 || hn > (64u << 20)) { err = file + ": not a safetensors file"; return false; }
        std::string head(hn, '\0');
        f.read(&head[0], (std::streamsize) hn);
        js::Value H;
        std::string perr;
        if (!f || !js::parse(head, H, &perr) || !H.is_obj()) { err = file + ": its header does not parse (" + perr + ")"; return false; }
        const js::Value& meta = H["__metadata__"];
        if (meta["format"].str() != "strata_dual_coda_loop_v1") { err = file + ": not a strata_dual_coda_loop_v1 file"; return false; }
        int c0 = 0, c1 = 0, d0 = 0, d1 = 0;
        if (std::sscanf(meta["core_layers"].str().c_str(), "%d..%d", &c0, &c1) != 2 || std::sscanf(meta["coda_layers"].str().c_str(), "%d..%d", &d0, &d1) != 2 ||
            d0 != c1 + 1) {
            err = file + ": core_layers / coda_layers are missing or not next to each other";
            return false;
        }
        cs = c0; ce = c1 + 1; n_coda = d1 - d0 + 1;
        if (ce + n_coda != n_layer) { err = "the loop's layers do not fit this model's " + std::to_string(n_layer); return false; }
        const uint64_t data0 = 8 + hn;
        // a BF16 tensor's raw values, checked against the expected shape
        auto get = [&](const std::string& name, std::vector<int64_t> shape, std::vector<uint16_t>& out) -> bool {
            const js::Value& t = H[name];
            if (!t.is_obj()) { err = file + ": no tensor " + name; return false; }
            std::vector<int64_t> sh;
            for (const auto& v : t["shape"].a) sh.push_back(v.integer());
            if (t["dtype"].str() != "BF16" || sh != shape) { err = file + ": " + name + " is not BF16 of the expected shape"; return false; }
            const uint64_t a = (uint64_t) t["data_offsets"].a.at(0).integer(), b = (uint64_t) t["data_offsets"].a.at(1).integer();
            uint64_t n = 1;
            for (auto d : sh) n *= (uint64_t) d;
            if (b - a != n * 2) { err = file + ": " + name + " has the wrong size"; return false; }
            out.resize(n);
            f.seekg((std::streamoff) (data0 + a));
            f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) (n * 2));
            if (!f) { err = file + ": " + name + " is cut short"; return false; }
            return true;
        };
        auto f32 = [](uint16_t v) { const uint32_t w = (uint32_t) v << 16; float x; std::memcpy(&x, &w, 4); return x; };
        // the rank of the mixers and LoRAs, from the first ones
        {
            const js::Value& t = H["mixers." + std::to_string(cs) + ".mix_a.weight"];
            const js::Value& u = H["core_lora.pass_1." + std::to_string(cs) + ".attn_a.weight"];
            if (!t.is_obj() || !u.is_obj()) { err = file + ": no mixer or LoRA for layer " + std::to_string(cs); return false; }
            r_mix = (int) t["shape"].a.at(0).integer();
            rank = (int) u["shape"].a.at(0).integer();
            if (r_mix % 2 || rank % 2 || r_mix > 256 || rank > 256) { err = file + ": mixer rank " + std::to_string(r_mix) + " / LoRA rank " + std::to_string(rank) + " not supported"; return false; }
        }
        // read once, then a copy on every card
        struct Host { std::vector<float> w1, g; std::vector<uint16_t> ma, mb; };
        std::vector<Host> mix(core());
        for (int i = 0; i < core(); ++i) {
            const std::string p = "mixers." + std::to_string(cs + i) + ".";
            std::vector<uint16_t> nw, gw;
            if (!get(p + "norm.weight", {HD}, nw) || !get(p + "gate.weight", {HC, E}, gw) || !get(p + "mix_a.weight", {r_mix, HD}, mix[i].ma) ||
                !get(p + "mix_b.weight", {HD, r_mix}, mix[i].mb))
                return false;
            for (uint16_t v : nw) mix[i].w1.push_back(1.f + f32(v));
            for (uint16_t v : gw) mix[i].g.push_back(1.f / (1.f + std::exp(-f32(v))));
        }
        std::vector<std::vector<uint16_t>> la, lb;
        const char* kinds[2] = {"attn", "mlp"};
        for (int p = 1; p < T; ++p)
            for (int i = 0; i < core(); ++i)
                for (int k = 0; k < 2; ++k) {
                    const std::string b = "core_lora.pass_" + std::to_string(p) + "." + std::to_string(cs + i) + "." + kinds[k];
                    la.emplace_back(); lb.emplace_back();
                    if (!get(b + "_a.weight", {rank, E}, la.back()) || !get(b + "_b.weight", {E, rank}, lb.back())) return false;
                }
        for (int j = 0; j < n_coda; ++j)
            for (int k = 0; k < 2; ++k) {
                const std::string b = "coda_lora." + coda + "." + std::to_string(ce + j) + "." + kinds[k];
                la.emplace_back(); lb.emplace_back();
                if (!get(b + "_a.weight", {rank, E}, la.back()) || !get(b + "_b.weight", {E, rank}, lb.back())) return false;
            }
        {
            std::vector<uint16_t> c;
            if (!get("meta.cd_omega", {(int64_t) H["meta.cd_omega"]["shape"].a.at(0).integer()}, c)) return false;
            if ((int) c.size() < n_coda) { err = file + ": meta.cd_omega is shorter than the coda"; return false; }
            cd.clear();
            for (int j = 0; j < n_coda; ++j) cd.push_back(std::min(1.f, std::max(0.f, f32(c[j]))));
        }
        dev.assign(C, {});
        size_t bytes = 0;
        for (int c = 0; c < C; ++c) {
            CK(cudaSetDevice(c));
            LoopCardW& w = dev[c];
            auto upf = [&](const std::vector<float>& v) { float* p = nullptr; CK(cudaMalloc(&p, v.size() * 4)); CK(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice)); bytes += v.size() * 4; return p; };
            auto uph = [&](const std::vector<uint16_t>& v) { uint16_t* p = nullptr; CK(cudaMalloc(&p, v.size() * 2)); CK(cudaMemcpy(p, v.data(), v.size() * 2, cudaMemcpyHostToDevice)); bytes += v.size() * 2; return p; };
            for (auto& m : mix) { w.w1.push_back(upf(m.w1)); w.g.push_back(upf(m.g)); w.ma.push_back(uph(m.ma)); w.mb.push_back(uph(m.mb)); }
            for (size_t i = 0; i < la.size(); ++i) { w.a.push_back(uph(la[i])); w.b.push_back(uph(lb[i])); }
        }
        char b[320];
        std::snprintf(b, sizeof b, "loop T=%d core=[%d,%d) coda=%d (%s) mixer rank %d, LoRA rank %d, %zu LoRAs, cd_omega %.3f..%.3f, %.0f MiB a card", T, cs, ce,
                      n_coda, coda.c_str(), r_mix, rank, la.size(), *std::min_element(cd.begin(), cd.end()), *std::max_element(cd.begin(), cd.end()),
                      bytes / (double) C / 1048576.0);
        summary = b;
        return true;
    }
};

}  // namespace eng
