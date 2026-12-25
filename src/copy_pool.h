// autumn-engine: threads that copy weights from ordinary memory into small pinned buffers, from where the cards fetch them.
// (Tens of GiB cannot be pinned on every machine; a ring of a few hundred MiB can.)  Each socket's threads take what lies in
// their own socket's memory first, then the other's.
#pragma once
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <immintrin.h>
#include <mutex>
#include <pthread.h>
#include <thread>
#include <utility>
#include <vector>

namespace ae {

class CopyPool {
public:
    struct Job { uint8_t* to; const uint8_t* from; size_t n; std::atomic<int>* left; };   // left: one less when it is done
    static constexpr size_t PIECE = (size_t) 512 << 10;

    // cores: (socket, core) of every thread
    void start(const std::vector<std::pair<int, int>>& cores) {
        for (const auto& [node, core] : cores) th.emplace_back([this, node = node, core = core]() { loop(node, core); });
    }
    ~CopyPool() {
        { std::lock_guard<std::mutex> g(m); stop = true; }
        cv.notify_all();
        for (auto& t : th) t.join();
    }
    // n bytes to a socket's list v, in pieces
    static void split(std::vector<Job>& v, uint8_t* to, const uint8_t* from, size_t n, std::atomic<int>* left) {
        for (size_t o = 0; o < n; o += PIECE) v.push_back({to + o, from + o, std::min(PIECE, n - o), left});
    }
    // the jobs of both sockets, all with the same `left`, which becomes their number
    void put(const std::vector<Job> (&v)[2], std::atomic<int>* left) {
        const int n = (int) (v[0].size() + v[1].size());
        left->store(n, std::memory_order_release);
        {
            std::lock_guard<std::mutex> g(m);
            for (int q = 0; q < 2; ++q) jobs[q].insert(jobs[q].end(), v[q].begin(), v[q].end());
            count.fetch_add(n, std::memory_order_release);
        }
        cv.notify_all();
    }
    static void wait(const std::atomic<int>& left) { while (left.load(std::memory_order_acquire) > 0) _mm_pause(); }

private:
    std::vector<std::thread> th;
    std::deque<Job> jobs[2];
    std::mutex m;
    std::condition_variable cv;
    bool stop = false;
    std::atomic<int> count{0};

    static void copy(uint8_t* to, const uint8_t* from, size_t n) {   // past the caches: nobody reads it but the bus
        size_t i = 0;
        if (((uintptr_t) to & 31) == 0)
            for (; i + 128 <= n; i += 128) {
                _mm_prefetch((const char*) from + i + 1024, _MM_HINT_T0);
                _mm_prefetch((const char*) from + i + 1088, _MM_HINT_T0);
                const __m256i a = _mm256_loadu_si256((const __m256i*) (from + i)), b = _mm256_loadu_si256((const __m256i*) (from + i + 32));
                const __m256i c = _mm256_loadu_si256((const __m256i*) (from + i + 64)), d = _mm256_loadu_si256((const __m256i*) (from + i + 96));
                _mm256_stream_si256((__m256i*) (to + i), a); _mm256_stream_si256((__m256i*) (to + i + 32), b);
                _mm256_stream_si256((__m256i*) (to + i + 64), c); _mm256_stream_si256((__m256i*) (to + i + 96), d);
            }
        _mm_sfence();
        if (i < n) std::memcpy(to + i, from + i, n - i);
    }
    void loop(int node, int core) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(core, &set);
        pthread_setaffinity_np(pthread_self(), sizeof set, &set);
        for (;;) {
            Job j;
            // spin a little while a prompt runs, sleep otherwise
            for (long s = 0; count.load(std::memory_order_acquire) == 0 && s < 20000; ++s) _mm_pause();
            {
                std::unique_lock<std::mutex> g(m);
                cv.wait(g, [&] { return stop || !jobs[0].empty() || !jobs[1].empty(); });
                if (stop) return;
                auto& q = jobs[node].empty() ? jobs[1 - node] : jobs[node];
                j = q.front();
                q.pop_front();
                count.fetch_sub(1, std::memory_order_relaxed);
            }
            copy(j.to, j.from, j.n);
            j.left->fetch_sub(1, std::memory_order_acq_rel);
        }
    }
};

}  // namespace ae
