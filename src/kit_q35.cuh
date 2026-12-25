// autumn-engine: the dense Qwen3.5 engine as the server sees it (server.cuh).
#pragma once
#include "q35.cuh"
#include "server.cuh"
#include "vision.cuh"

namespace q35 {

// (every prompt goes the same way; this says only that a long one need not be cut small while others are answered)
struct Prompts { int min_tokens = 0; };

struct Kit {
    using Engine = q35::Engine;
    using Drafter = q35::Drafter;
    using Prompt = q35::Prompts;
    using Generator = q35::Generator;
    using Tower = ae::vis::Tower;
    static constexpr int ROWS = Engine::MV;
    static constexpr int BACK = 0, BACK_LIVE = 0;   // the recurrent state is of one position
    static constexpr const char* TURN_END = "<|im_end|>";
    static constexpr bool OWN_FORMAT = false;       // the template in the model's file is used as it is
    static constexpr bool BARE_TOOLS = true;        // the tools as Strata and autumn-conditioning's data write them
    static const char* const* picture() { static const char* const p[] = {"<|image_pad|>", "<|vision_start|>", "<|vision_end|>"}; return p; }
    static srv::Defaults defaults(bool thinking) { return thinking ? srv::Defaults{0.6f, 0.95f, 20} : srv::Defaults{0.7f, 0.8f, 20}; }
    // what a chat keeps besides its KV: the DeltaNet states and the conv's last tokens
    struct State {
        size_t a = 0, b = 0, n = 0;
        void init(Engine& e) {
            a = e.state_n() * 4;
            b = e.ring_n() * 4;
            for (const auto& k : e.L) n += k.attn ? 0 : a + b;
        }
        size_t bytes(int) const { return n; }
        void copy(Engine& e, int c, int seq, int, uint8_t* host, bool save) {
            size_t at = 0;
            for (auto& k : e.L) {
                if (k.attn) continue;
                for (auto [p, size] : {std::pair<uint8_t*, size_t>{(uint8_t*) k.state + a * seq, a}, {(uint8_t*) k.ring + b * seq, b}}) {
                    CK(cudaMemcpyAsync(save ? host + at : p, save ? p : host + at, size, save ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, e.cards[c].s));
                    at += size;
                }
            }
        }
    };
    static const char* read(Engine& e, Prompt*, const std::vector<int>& part, bool want) {
        e.prefill(part, want);
        return "batched";
    }
    static bool fast(const Engine&, const Prompt* p, int) { return p != nullptr; }
    static int piece(const Prompt&, int) { return 1024; }   // while other chats are being answered
    static bool see(Engine&, Tower& t, ae::vis::Raw& a, ae::vis::Raw* b, int& nx, int& ny, std::string& err) { return t.see(a, b, nx, ny, err); }
    template <class Line> static void metrics(const Engine& e, Line&& line) {
        double ms = 0;
        long long n = 0;
        for (size_t i = 0; i < std::size(e.t_verify); ++i) ms += e.t_verify[i], n += e.n_verify[i];
        line("batch_steps_total", "steps of the answers (a batch of tokens each)", "counter", (double) n);
        line("batch_step_seconds_total", "the time of these steps", "counter", ms / 1e3);
    }
    static const ae::RowFile* table(const Engine&) { return nullptr; }
    // a step's time by its rows, one against the other (RTX 5070 Ti, the 2B: 6.6 ms for one, 9.05 ms for eight)
    static double shape(int n) { static const double t[9] = {0, 1.0, 1.05, 1.11, 1.16, 1.21, 1.27, 1.32, 1.37}; return t[n]; }
};

}  // namespace q35
