// Which experts the cards should hold while an answer is written: rules tried on a recorded run, without the model.
//   AE_ALL_PICKS=all.bin autumn-engine serve ...; then place_sim all.bin LAYERS EXPERTS PLACES
// PLACES: how many experts all cards hold together; the same number in each layer.  Prints how many of the picks of written
// tokens (records with a count of 1 from tokens one after the other) were on a card, and how many experts moved a token.
// g++ -O3 -std=c++17 -march=native -o place_sim tests/place_sim.cpp
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct R { uint32_t t, i, n; };
int main(int argc, char** argv) {
    std::FILE* f = std::fopen(argv[1], "rb");
    const int L = std::atoi(argv[2]), X = std::atoi(argv[3]), P = std::atoi(argv[4]) / L;
    std::vector<R> v;
    for (R r; std::fread(&r, 12, 1, f) == 1;) v.push_back(r);
    // steps: runs of the same token number; a prompt's has more picks than one token's 10 a layer
    struct Step { size_t a, b; bool prompt; uint32_t t; };
    std::vector<Step> st;
    for (size_t a = 0; a < v.size();) {
        size_t b = a;
        bool pr = false;
        while (b < v.size() && v[b].t == v[a].t) { pr |= v[b].n > 1; ++b; }
        st.push_back({a, b, pr, v[a].t});
        a = b;
    }
    size_t gen = 0;
    for (auto& s : st) gen += !s.prompt;
    std::printf("%zu records, %zu steps, %zu of them written rounds; %d places a layer\n", v.size(), st.size(), gen, P);
    struct Rule { double half; int every, most; double gain; };
    std::vector<Rule> rules;
    const double add = argc > 9 ? std::atof(argv[9]) : 0.5;
    if (argc > 5) rules.push_back({std::atof(argv[5]), std::atoi(argv[6]), std::atoi(argv[7]), std::atof(argv[8])});
    else for (double half : {64., 128., 256., 512., 1024.}) for (int most : {0, 4, 12, 24, 1000}) for (double gain : {1.2, 1.5, 2.}) if (most || (half == 64 && gain == 1.2)) rules.push_back({half, 1, most, gain});
    for (const Rule& R : rules) {
        const double half = R.half, gain = R.gain;
        const int every = R.every, most = R.most;
        std::vector<float> h(L * X, 0.f);
        std::vector<char> on(L * X, 0);
        for (int l = 0; l < L; ++l) for (int x = 0; x < P; ++x) on[l * X + x] = 1;   // (any: the first tokens are left out below)
        size_t hit = 0, all = 0, moved = 0, tokens = 0;
        int k = 0;
        for (size_t q = 0; q < st.size(); ++q) {
            const Step& s = st[q];
            const double T = q + 1 < st.size() ? st[q + 1].t - s.t : 1, w = s.prompt ? std::min(1.0, 1.44 * half / T) : 1;
            const float d = (float) std::exp2(-T / half);
            for (auto& x : h) x *= d;
            if (!s.prompt) {
                for (size_t j = s.a; j < s.b; ++j) { hit += on[v[j].i] ? v[j].n : 0; all += v[j].n; }
                ++tokens;
            }
            for (size_t j = s.a; j < s.b; ++j) h[v[j].i] += (float) (v[j].n * w);
            if (++k % every) continue;
            struct M { float g; int in, out; };
            std::vector<M> m;
            for (int l = 0; l < L; ++l) {
                std::vector<int> in, out;
                for (int x = l * X; x < (l + 1) * X; ++x) if (on[x]) out.push_back(x); else if (h[x] > 0.5f) in.push_back(x);
                std::sort(in.begin(), in.end(), [&](int a, int b) { return h[a] > h[b]; });
                std::sort(out.begin(), out.end(), [&](int a, int b) { return h[a] < h[b]; });
                for (size_t j = 0; j < in.size() && j < out.size(); ++j) { if (h[in[j]] < gain * h[out[j]] + add) break; m.push_back({h[in[j]] - h[out[j]], in[j], out[j]}); }
            }
            std::sort(m.begin(), m.end(), [](const M& a, const M& b) { return a.g > b.g; });
            if ((int) m.size() > most) m.resize(most);
            for (auto& x : m) { on[x.in] = 1; on[x.out] = 0; }
            if (!s.prompt) moved += m.size();
        }
        std::printf("half %5.0f, every %3d rounds at most %6d, gain %.1f: %5.1f%% on the cards, %6.1f moves a round\n", half, every, most, gain, 100.0 * hit / all, (double) moved / tokens);
    }
}
