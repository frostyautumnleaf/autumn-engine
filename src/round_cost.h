// autumn-engine: is one more draft worth its row?  Learned while answering, for each model, mix of cards, CPU and SSD.
//
// A verify batch takes about a + b * rows ms.  A draft that is kept with chance p brings p tokens for the b ms its row costs
// (and what drafting it took); at a rate of r tokens a ms these are worth it when p > b * r.  With every expert on the cards
// a row is cheap and nearly every draft pays; with experts on the CPU or the SSD few do.
#pragma once
#include <algorithm>

namespace eng {

struct RoundCost {
    // sums over the rounds so far, an old one counting less and less
    double w = 0, n = 0, t = 0, nn = 0, nt = 0, all = 0, tok = 0;
    double draft = 0;                     // ms of one more draft

    void round(int rows, double verify_ms, double all_ms, int tokens) {
        constexpr double F = 0.98;
        if (w > 10) verify_ms = std::min(verify_ms, 4 * t / w);   // (a single slow round, the first of a graph)
        w = F * w + 1; n = F * n + rows; t = F * t + verify_ms;
        nn = F * nn + (double) rows * rows; nt = F * nt + rows * verify_ms;
        all = F * all + all_ms; tok = F * tok + tokens;
    }
    void drafted(double ms) { draft = draft > 0 ? draft + 0.05 * (std::min(ms, 4 * draft) - draft) : ms; }
    bool known() const { return w > 6 && all > 0; }
    double rate() const { return tok / all; }   // tokens a ms
    double row() const {
        const double mn = n / w, mt = t / w, var = nn / w - mn * mn;
        // (all of one size: a guess, which changes the size now and then)
        return std::clamp(var > 0.05 ? (nt / w - mn * mt) / var : 0.3 * mt / mn, 0.0, mt / mn);
    }
};

}  // namespace eng
