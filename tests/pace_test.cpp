// g++ -O2 -std=c++17 -pthread -Isrc -o pace_test tests/pace_test.cpp && ./pace_test: Pace against a made-up drive that falls to 20 MB/s
// after 3 GB and recovers when it is left (almost) alone for 24 s.  Seven of eight threads must rest, one looks now and then.
#include "pace.h"
#include <atomic>
#include <cstdio>
#include <vector>
using Clock = std::chrono::steady_clock;
static double now_s() { static const auto t0 = Clock::now(); return std::chrono::duration<double>(Clock::now() - t0).count(); }
struct Drive {
    std::mutex m;
    double free_at = 0, tired_at = -1, window = 0;
    size_t since = 0, in_window = 0;
    void read(size_t n) {
        double until;
        {
            std::lock_guard<std::mutex> g(m);
            const double t = now_s();
            if (t - window > 3) { if (tired_at >= 0 && (double) in_window / 1e6 / (t - window) > 10) tired_at = t; window = t; in_window = 0; }   // kept busy: no better
            in_window += n; since += n;
            if (tired_at < 0 && since > 3000000000ull) tired_at = t;
            if (tired_at >= 0 && t - tired_at > 24) { tired_at = -1; since = 0; }
            free_at = std::max(free_at, t) + (double) n / (tired_at >= 0 ? 20e6 : 450e6);
            until = free_at;
        }
        std::this_thread::sleep_for(std::chrono::duration<double>(until - now_s()));
    }
};
int main() {
    Drive d;
    ae::Pace p;
    p.on = true;
    constexpr size_t PIECE = 512 << 10, ALL = 5000000000ull;
    std::atomic<size_t> next{0};
    std::vector<std::thread> th;
    for (int i = 0; i < 8; ++i) th.emplace_back([&] { while (next.fetch_add(PIECE) < ALL) { p.gate(); d.read(PIECE); p.done(PIECE, false); } });
    for (auto& t : th) t.join();
    const double s = now_s();
    std::printf("5 GB in %.0f s (11 at full speed, over 100 without a rest)\n", s);
    return s < 65 ? 0 : 1;
}
