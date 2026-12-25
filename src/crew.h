// autumn-engine: the threads that compute the CPU's experts, a part of each expert on either socket's memory.
//
// Work comes in pieces, and a thread fetches the next one when it is done with the last, those of its own socket first.  Other
// programs share the machine: with fixed shares, one thread that is pushed off its core holds up all the others in every
// layer.  Nobody waits for a thread that holds no piece, and a thread that sees another program take its core (its processor
// time falls behind the clock) steps aside for a while, so that it holds none: else a layer waits milliseconds for it, a time
// slice of the other program (tests/crew_test.cpp).  A piece should be a run of tens of KB or more: each start of one
// loses the memory's read-ahead (16 rows a piece took 1.4 times as long as 128: tests/cpu_rows_bench.cpp).
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <immintrin.h>
#include <pthread.h>
#include <thread>
#include <time.h>
#include <type_traits>
#include <vector>

namespace ae {

class Crew {
public:
    // c0, c1: the cores of the threads of socket 0 and 1.  The thread that calls run() works too, as one of socket 1's
    Crew(const std::vector<int>& c0, const std::vector<int>& c1) : n_{(int) c0.size(), (int) c1.size()} {
        if (const char* v = std::getenv("AE_CPU_ASIDE")) may_leave_ = std::atoi(v);
        for (int s = 0; s < 2; ++s)
            for (int i = 0; i < n_[s]; ++i) th_.emplace_back([this, s, i, core = (s ? c1 : c0)[i]]() { loop(s, i, core); });
        all();
    }
    ~Crew() {
        stop_ = true;
        gen_.fetch_add(1);
        for (auto& t : th_) t.join();
    }
    Crew(const Crew&) = delete;

    int most() const { return n_[0] + n_[1] + 1; }              // threads there are: f's first argument is below it
    int threads(int socket) const { return use_[socket] + socket; }
    // only the first a and b threads of the sockets (the others' cores have other work now)
    void only(int a, int b) { close(); use_[0] = std::min(a, n_[0]); use_[1] = std::min(b, n_[1]); }
    void all() { only(n_[0], n_[1]); }
    int aside() const { return aside_.load(std::memory_order_relaxed); }   // threads that have stepped aside just now
    long long left() const { return left_times_.load(std::memory_order_relaxed); }   // times one did
    long round() const { return gen_.load(std::memory_order_relaxed); }   // a number for each run()

    // f(thread, part, i) for i = 0 .. n0 - 1 of part 0 (socket 0's) and 0 .. n1 - 1 of part 1
    template <class F> void run(int n0, int n1, F&& f) {
        if (n0 + n1 <= 0) return;
        close();
        call_ = [](void* a, int t, int p, int i) { (*static_cast<std::remove_reference_t<F>*>(a))(t, p, i); };
        arg_ = (void*) &f;
        num_[0] = n0; num_[1] = n1;
        for (auto& x : next_) x.v.store(0, std::memory_order_relaxed);
        left_.v.store(n0 + n1, std::memory_order_relaxed);
        gen_.fetch_add(1);
        open_.store(true);
        work(n_[0] + n_[1], 1);
        while (left_.v.load(std::memory_order_acquire) > 0) _mm_pause();
    }

private:
    struct alignas(64) Count { std::atomic<int> v{0}; };
    const int n_[2];
    std::atomic<int> use_[2] = {};
    std::vector<std::thread> th_;
    alignas(64) std::atomic<long> gen_{0};
    std::atomic<bool> stop_{false};
    alignas(64) std::atomic<bool> open_{false};
    void (*call_)(void*, int, int, int) = nullptr;
    void* arg_ = nullptr;
    int num_[2] = {0, 0};
    int may_leave_ = (n_[0] + n_[1]) * 11 / 20;   // at most so many at once: with every core busy all of them stay
    std::atomic<int> aside_{0};
    std::atomic<long long> left_times_{0};
    Count next_[2], left_, in_[2];

    // nobody is inside, and nobody comes in, until open_ is set again
    void close() {
        open_.store(false);
        for (auto& x : in_) while (x.v.load() != 0) _mm_pause();
    }
    void work(int id, int s) {
        int done = 0;
        for (int q = 0; q < 2; ++q) {
            const int p = q ? 1 - s : s;
            for (int i; (i = next_[p].v.fetch_add(1, std::memory_order_relaxed)) < num_[p]; ++done) call_(arg_, id, p, i);
        }
        if (done) left_.v.fetch_sub(done, std::memory_order_acq_rel);
    }
    static double seconds(clockid_t c) { timespec t; clock_gettime(c, &t); return (double) t.tv_sec + 1e-9 * (double) t.tv_nsec; }
    // whether a thread still has its core for itself: looked at every 2 ms of work
    struct Watch {
        double at = 0, cpu = 0, pause = 0, back = 0;
        void start(double now) { at = now; cpu = seconds(CLOCK_THREAD_CPUTIME_ID); }
        // seconds to stay away, 0: none
        double look() {
            const double now = seconds(CLOCK_MONOTONIC);
            if (now - at < 2e-3) return 0;
            const double was = at, had = cpu;
            start(now);
            const double lost = (now - was) - (cpu - had);
            if (lost < 3e-4 || lost < 0.1 * (now - was)) return 0;
            pause = now - back > 10 ? 0.1 : std::min(3.0, 2 * pause);   // (again soon after the last time: longer)
            return pause;
        }
    };
    void loop(int s, int i, int core) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(core, &set);
        pthread_setaffinity_np(pthread_self(), sizeof set, &set);
        long seen = 0;
        Watch watch;
        bool slept = true;
        for (;;) {
            // between requests (not between layers) back off, so that an idle engine leaves its cores alone
            // (a thread that is not wanted at once: its core has other work)
            for (long spins = 0; gen_.load(std::memory_order_acquire) == seen || (i >= use_[s].load(std::memory_order_relaxed) && !stop_);) {
                if (++spins > 2000000 || i >= use_[s].load(std::memory_order_relaxed)) { std::this_thread::sleep_for(std::chrono::microseconds(50)); slept = true; }
                else _mm_pause();
            }
            if (stop_) return;
            in_[s].v.fetch_add(1);
            if (!open_.load()) {   // (being set up, or over)
                in_[s].v.fetch_sub(1);
                _mm_pause();
                continue;
            }
            seen = gen_.load();
            if (slept) { watch.start(seconds(CLOCK_MONOTONIC)); slept = false; }
            work(s ? n_[0] + i : i, s);
            in_[s].v.fetch_sub(1, std::memory_order_release);
            const double away = watch.look();
            if (away <= 0) continue;
            if (aside_.fetch_add(1) < may_leave_) {
                left_times_.fetch_add(1, std::memory_order_relaxed);
                for (double t = 0; t < away && !stop_; t += 0.02) std::this_thread::sleep_for(std::chrono::milliseconds(20));
                watch.back = seconds(CLOCK_MONOTONIC);
                slept = true;
            }
            aside_.fetch_sub(1);
        }
    }
};

}  // namespace ae
