// The threads of the CPU's experts (src/crew.h): every piece is done exactly once, also while other programs take some of their
// cores; and how long a layer's worth of pieces takes then, with threads that step aside and without.
//   crew_test [CORES0 CORES1 RIVALS]     lists like 33-39,1-7 17-31 1-4 (RIVALS: a busy thread of another kind on each)
// g++ -O3 -std=c++17 -march=native -pthread -o crew_test tests/crew_test.cpp
#include "../src/crew.h"
#include <cstdio>
#include <cstring>
#include <string>

static std::vector<int> cores(const std::string& s) {
    std::vector<int> v;
    for (size_t i = 0; i < s.size();) {
        size_t n;
        const int a = std::stoi(s.substr(i), &n);
        i += n;
        int z = a;
        if (i < s.size() && s[i] == '-') { z = std::stoi(s.substr(i + 1), &n); i += n + 1; }
        for (int c = a; c <= z; ++c) v.push_back(c);
        ++i;
    }
    return v;
}
static double now() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    const std::vector<int> c0 = cores(argc > 1 ? argv[1] : "33-39,1-7"), c1 = cores(argc > 2 ? argv[2] : "17-31"), riv = cores(argc > 3 ? argv[3] : "1-4");
    std::atomic<bool> stop{false};
    int bad = 0;
    for (int rivals = 0; rivals < 2; ++rivals) {
        std::vector<std::thread> r;
        stop = false;
        if (rivals)
            for (int c : riv) r.emplace_back([&, c] {
                cpu_set_t set; CPU_ZERO(&set); CPU_SET(c, &set); pthread_setaffinity_np(pthread_self(), sizeof set, &set);
                while (!stop) for (int i = 0; i < 1000; ++i) _mm_pause();
            });
        for (const char* leave : {"0", ""}) {
            if (*leave) setenv("AE_CPU_ASIDE", leave, 1); else unsetenv("AE_CPU_ASIDE");
            ae::Crew crew(c0, c1);
            constexpr int N = 120, RUNS = 6000;
            std::vector<std::atomic<int>> hit(2 * N);
            std::vector<double> us;
            for (int k = 0; k < RUNS; ++k) {
                for (auto& h : hit) h.store(0, std::memory_order_relaxed);
                const double t0 = now();
                crew.run(N, N, [&](int, int p, int i) { const double z = now() + 10; while (now() < z) _mm_pause(); hit[p * N + i].fetch_add(1, std::memory_order_relaxed); });
                us.push_back(now() - t0);
                for (auto& h : hit) bad += h.load() != 1;
            }
            double all = 0;
            for (size_t i = us.size() / 3; i < us.size(); ++i) all += us[i];
            all /= (double) (us.size() - us.size() / 3);
            std::sort(us.begin() + (long) us.size() / 3, us.end());
            std::printf("%s, %s: %d pieces of 10 us with %d threads: %.0f us on average, half below %.0f, 1 in 20 above %.0f; a thread stepped aside %lld times\n", rivals ? "rivals" : "alone",
                        *leave ? "all stay" : "threads may step aside", 2 * N, crew.most(), all, us[us.size() / 3 + us.size() / 3], us[us.size() * 29 / 30], crew.left());
        }
        stop = true;
        for (auto& t : r) t.join();
    }
    std::printf(bad ? "FAILED: %d pieces not done once\n" : "every piece was done once\n", bad);
    return bad != 0;
}
