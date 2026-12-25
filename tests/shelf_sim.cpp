// Which experts to keep in RAM: rules for --load-mode dio (src/shelf.h) tried on a recorded run, without the model.
//   AE_PICK_LOG=picks.bin autumn-engine serve ... (every expert in RAM); then shelf_sim picks.bin PLACES...
// Every rule sees the same picks; a miss is an expert read from the SSD.  Layers count as one class (one size).
// g++ -O3 -std=c++17 -march=native -o shelf_sim tests/shelf_sim.cpp
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

struct Ev { uint32_t now, call, i, n; };
int main(int argc, char** argv) {
    std::FILE* f = std::fopen(argv[1], "rb");
    uint32_t head[4];
    if (!f || std::fread(head, 4, 4, f) != 4) return 1;
    struct It { uint32_t i; float heat; };
    std::vector<It> list(head[1]);
    if (std::fread(list.data(), 8, list.size(), f) != list.size()) return 1;
    std::vector<Ev> ev;
    for (Ev e; std::fread(&e, 16, 1, f) == 1;) ev.push_back(e);
    const uint32_t tokens = ev.empty() ? 1 : ev.back().now;
    std::printf("%zu experts beside the cards, %zu picks in %u tokens\n", list.size(), ev.size(), tokens);
    uint32_t top = 0;
    for (auto& e : list) top = std::max(top, e.i);
    for (auto& e : ev) top = std::max({top, e.i, e.call ? 0u : e.n});
    // the next use of every pick, for the best there could be
    std::vector<uint32_t> next(ev.size()), at(top + 1, 0xffffffffu);
    for (size_t k = ev.size(); k-- > 0;) { if (!ev[k].call) continue; next[k] = at[ev[k].i]; at[ev[k].i] = (uint32_t) k; }
    const std::vector<uint32_t> first = at;
    for (int a = 2; a < argc; ++a) {
        const size_t places = std::min((size_t) std::atoi(argv[a]), list.size());
        // score(i): the lowest leaves.  use(k, i): pick number k is of i
        const auto run = [&](const char* name, std::function<void(size_t, uint32_t)> use, std::function<double(uint32_t, uint32_t)> score) {
            std::vector<char> in(top + 1, 0);
            std::vector<uint32_t> who, stamp(top + 1, 0);
            for (size_t j = 0; j < places; ++j) { who.push_back(list[j].i); in[list[j].i] = 1; }
            size_t miss = 0, long_miss = 0;
            uint32_t seed = 1;
            for (size_t k = 0; k < ev.size(); ++k) {
                const Ev& e = ev[k];
                if (!e.call) { if (in[e.i] && !in[e.n]) { in[e.i] = 0; in[e.n] = 1; for (auto& w : who) if (w == e.i) { w = e.n; break; } } continue; }   // (a card took it)
                use(k, e.i);
                stamp[e.i] = e.call;
                if (in[e.i]) continue;
                ++miss;
                if (e.n > 8) ++long_miss;
                int best = -1;
                double bw = 0;
                for (int t = 0, seen = 0; t < 400 && seen < 48; ++t) {
                    seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
                    const int s = (int) (seed % who.size());
                    if (stamp[who[s]] == e.call) continue;
                    const double w = score(who[s], e.now);
                    if (best < 0 || w < bw) { best = s; bw = w; }
                    ++seen;
                }
                in[who[best]] = 0; who[best] = e.i; in[e.i] = 1;
            }
            std::printf("  %5zu places, %-34s %7zu misses, %5.1f a token\n", places, name, miss, (double) miss / tokens);
        };
        std::vector<double> heat(top + 1), last(top + 1), prev(top + 1), h2(top + 1);
        std::vector<uint32_t> nx;
        const auto fresh = [&] { std::fill(heat.begin(), heat.end(), 0.); std::fill(h2.begin(), h2.end(), 0.); std::fill(last.begin(), last.end(), 0.); std::fill(prev.begin(), prev.end(), -1e9); };
        for (double half : {128., 256., 512., 1024., 4096., 16384.}) for (int cap : {0, 1}) {
            fresh();
            for (auto& e : list) heat[e.i] = e.heat * half / 1024;
            const auto warm = [&, half](uint32_t i, uint32_t now) { return heat[i] * std::exp2(-(now - last[i]) / half); };
            run(("used of late, half " + std::to_string((int) half) + (cap ? ", once a call" : "")).c_str(), [&, cap](size_t k, uint32_t i) { heat[i] = warm(i, ev[k].now) + (cap ? 1 : ev[k].n); last[i] = ev[k].now; }, warm);
        }
        fresh();
        run("last used", [&](size_t k, uint32_t i) { last[i] = (double) k; }, [&](uint32_t i, uint32_t) { return last[i]; });
        // two speeds together: the text's subject and the model's habits
        for (double q : {0.05, 0.15, 0.4}) for (double fast : {64., 256.}) {
            fresh();
            for (auto& e : list) h2[e.i] = e.heat * 8;
            run(("half " + std::to_string((int) fast) + " + " + std::to_string(q).substr(0, 4) + " x half 8192").c_str(),
                [&, fast](size_t k, uint32_t i) { const double d = ev[k].now - last[i]; heat[i] = heat[i] * std::exp2(-d / fast) + 1; h2[i] = h2[i] * std::exp2(-d / 8192) + 1; last[i] = ev[k].now; },
                [&, q, fast](uint32_t i, uint32_t now) { const double d = now - last[i]; return heat[i] * std::exp2(-d / fast) + q * h2[i] * std::exp2(-d / 8192); });
        }
        nx = first;
        run("the best there could be", [&](size_t k, uint32_t i) { nx[i] = next[k]; }, [&](uint32_t i, uint32_t) { return -(double) nx[i]; });
    }
}
