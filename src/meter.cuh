// autumn-engine: how far the cards are with a long piece of work (a prompt, a picture), for the progress a server shows.
//
// The threads that queue the work record an event after each of its steps; whoever wants to know asks which of them the
// cards have passed.  Nothing waits for anything: the work itself runs as it does without it.
#pragma once
#include <cuda_runtime.h>

#include <atomic>
#include <memory>
#include <mutex>
#include <vector>

namespace ae {

struct Meter {
    static constexpr int LANES = 8, MOST = 8192;
    struct Lane {   // the steps queued on one stream, in order: they are passed in that order
        std::unique_ptr<cudaEvent_t[]> ev;
        int made = 0;               // events created (the queueing thread's)
        std::atomic<int> queued{0};
        int passed = 0;             // the asking thread's
    };
    Lane lane[LANES];
    std::atomic<int> total{0};   // the steps of the work (0: not begun, -1: over)
    std::mutex mu;

    // before the work is queued: how many steps it has on all lanes together
    void begin(int steps) {
        std::lock_guard<std::mutex> lk(mu);
        for (auto& l : lane) { l.queued.store(0, std::memory_order_relaxed); l.passed = 0; }
        total.store(steps, std::memory_order_release);
    }
    void end() { total.store(-1, std::memory_order_release); }
    void clear() { total.store(0, std::memory_order_release); }   // before work that may not use it
    // a step was queued on stream s of the current device; one lane belongs to one thread and one stream
    void mark(int i, cudaStream_t s) {
        if (i < 0 || i >= LANES || total.load(std::memory_order_relaxed) <= 0) return;
        Lane& l = lane[i];
        const int n = l.queued.load(std::memory_order_relaxed);
        if (n >= MOST) return;
        if (!l.ev) l.ev = std::make_unique<cudaEvent_t[]>(MOST);
        if (n == l.made) {
            if (cudaEventCreateWithFlags(&l.ev[n], cudaEventDisableTiming) != cudaSuccess) return;
            ++l.made;
        }
        if (cudaEventRecord(l.ev[n], s) != cudaSuccess) return;
        l.queued.store(n + 1, std::memory_order_release);
    }
    // the part of the work the cards are done with, 0 to 1
    double part() {
        std::lock_guard<std::mutex> lk(mu);
        const int t = total.load(std::memory_order_acquire);
        if (t <= 0) return t < 0 ? 1 : 0;
        int n = 0;
        for (auto& l : lane) {
            const int q = l.queued.load(std::memory_order_acquire);
            while (l.passed < q && cudaEventQuery(l.ev[l.passed]) == cudaSuccess) ++l.passed;
            n += l.passed;
        }
        return n >= t ? 1.0 : (double) n / t;
    }
};

}  // namespace ae
