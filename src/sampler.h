// autumn-engine: drawing tokens from logits (temperature, top k, top p, min p, penalties, seeds, forced tokens, thinking
// budgets) and the verification of drafts.
#pragma once
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace eng {

struct Sampler {
    float temp = 0.f, top_p = 0.95f, min_p = 0.f;
    int top_k = 20;
    // penalties over the tokens generated so far (note()): OpenAI's presence and frequency penalties, the
    // multiplicative repetition penalty (> 1 discourages); a bias added to given tokens' logits
    float presence = 0.f, frequency = 0.f, repetition = 1.f;
    std::vector<std::pair<int, float>> bias;
    std::unordered_map<int, int> seen;
    std::mt19937_64 rng{42};
    // a request's seed: the k-th token of the answer is then drawn by Gumbel noise hashed from (seed, k, token), the
    // most likely of log p + noise, and a draft (the most likely of log q + the same noise) stays when it is that
    // token. So the same seed gives the same answer with drafts or without, whatever state the draft model is in
    // (a prompt from the cache, a conversation's next turn). Without a seed drafts are verified by min(1, p / q),
    // which keeps more of them. at: the index in the answer of the token being drawn (the generator sets it)
    bool seeded = false;
    uint64_t seed = 0;
    long long at = 0;
    void set_seed(uint64_t s) { seeded = true; seed = s; rng.seed(s); }
    // no seed: the system's random numbers start the generator, so no two answers are drawn alike
    void set_random() {
        std::random_device d;
        std::seed_seq q{d(), d(), d(), d(), d(), d(), d(), d()};
        seeded = false;
        rng.seed(q);
    }
    // a seed as written: a whole number up to 2^64 - 1, or a negative one for none (a random one each time)
    struct Seed { bool ok = false, given = false; uint64_t v = 0; };
    static Seed read_seed(const std::string& t) {
        Seed r;
        const bool neg = !t.empty() && t[0] == '-';
        const std::string d = t.substr(neg ? 1 : 0);
        if (d.empty() || d.size() > 20 || d.find_first_not_of("0123456789") != std::string::npos) return r;
        errno = 0;
        r.v = std::strtoull(d.c_str(), nullptr, 10);
        r.ok = errno == 0;
        r.given = !neg;
        return r;
    }
    static uint64_t mix64(uint64_t x) {
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    }
    double gumbel(int tok) const {
        const uint64_t h = mix64(seed ^ mix64((uint64_t) at * 0x100000001B3ull + (uint64_t) (uint32_t) tok));
        const double u = ((double) (h >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        return -std::log(-std::log(u));
    }
    // the most likely of log w + noise among the candidates with a weight
    int draw_g(const std::vector<std::pair<float, int>>& c, const std::vector<double>& w) const {
        int best = c[0].second;
        double bv = -INFINITY;
        for (size_t i = 0; i < c.size(); ++i)
            if (w[i] > 0) { const double v = std::log(w[i]) + gumbel(c[i].second); if (v > bv) { bv = v; best = c[i].second; } }
        return best;
    }
    bool adjusts() const { return presence != 0.f || frequency != 0.f || repetition != 1.f || !bias.empty(); }
    // forced tokens (the start of a tool call a request requires): once the token `force_after` is noted (-1: from the
    // first token on), the next tokens are force_seq's whatever the logits say; a draft stays only if it is the forced one
    // After them, with one_of: the next tokens must spell one of those strings (a tool's name and ">\n"), each token
    // the likeliest that keeps the text on one of them (pieces: every token's bytes).
    std::vector<int> force_seq;
    int force_after = -1, force_at = -1;   // force_at: the next forced token's index once armed, -1 before
    std::vector<std::string> one_of;
    const std::vector<std::string>* pieces = nullptr;
    std::string typed;
    bool choosing = false;
    void force(std::vector<int> seq, int after, std::vector<std::string> choices = {}) {
        force_seq = std::move(seq);
        force_after = after;
        one_of = std::move(choices);
        force_at = after < 0 && !force_seq.empty() ? 0 : -1;
    }
    // a thinking budget (reasoning_budget_tokens): after `budget` tokens of thinking, at a clean point (a whole
    // character, no part of "</think>" held), the wrap-up (its own </think> included) is forced, then the answer
    int budget = 0, thought = 0, think_end = -1;
    bool thinking = false, wrapped = false;
    std::vector<int> wrap_seq;
    int wrap_at = -1;
    std::string tail;
    void set_budget(int n, int end_id, std::vector<int> wrap) {
        budget = n;
        think_end = end_id;
        wrap_seq = std::move(wrap);
        thinking = n > 0;
        thought = 0;
        wrapped = false;
        wrap_at = -1;
        tail.clear();
    }
    int forced() const {
        if (wrap_at >= 0 && wrap_at < (int) wrap_seq.size()) return wrap_seq[wrap_at];
        return force_at >= 0 && force_at < (int) force_seq.size() ? force_seq[force_at] : -1;
    }
    void watch_budget(int tok) {
        if (tok == think_end) { thinking = false; return; }
        if (!pieces || tok < 0 || tok >= (int) pieces->size()) return;
        tail += (*pieces)[tok];
        if (tail.find("</think>") != std::string::npos) { thinking = false; return; }
        if (tail.size() > 16) tail.erase(0, tail.size() - 16);
        if (++thought < budget) return;
        // clean: no character cut at the end, no start of "</think>" at the end
        size_t i = tail.size(), back = 0;
        while (i > 0 && back < 4 && ((unsigned char) tail[i - 1] & 0xC0) == 0x80) { --i; ++back; }
        if (i > 0) {
            const unsigned char c = (unsigned char) tail[i - 1];
            const size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
            if (tail.size() - (i - 1) < need) return;
        }
        static const std::string te = "</think>";
        for (size_t k = std::min(te.size() - 1, tail.size()); k > 0; --k)
            if (tail.compare(tail.size() - k, k, te, 0, k) == 0) return;
        thinking = false;
        wrapped = true;
        wrap_at = 0;
    }
    void note(int tok) {
        if (wrap_at >= 0 && wrap_at < (int) wrap_seq.size()) {
            ++wrap_at;
            if (force_at < 0 && !force_seq.empty() && tok == force_after) force_at = 0;   // a required call after it
        } else if (forced() >= 0) {
            if (++force_at == (int) force_seq.size() && !one_of.empty() && pieces) { choosing = true; typed.clear(); }
        } else if (choosing) {
            typed += (*pieces)[tok];
            for (const auto& c : one_of) if (typed == c) choosing = false;   // a whole one (the mask keeps it on them)
        } else {
            if (force_at < 0 && !force_seq.empty() && tok == force_after) force_at = 0;
            if (thinking) watch_budget(tok);
        }
        if (presence != 0.f || frequency != 0.f || repetition != 1.f) ++seen[tok];
    }
    // the choice's mask: a token stays if its bytes continue the text typed so far along one of the strings
    void mask(float* logits, int n) const {
        const int nv = std::min(n, (int) pieces->size());
        for (int i = 0; i < n; ++i) {
            bool ok = false;
            if (i < nv) {
                const std::string& p = (*pieces)[i];
                if (!p.empty())
                    for (const auto& c : one_of)
                        if (typed.size() + p.size() <= c.size() && c.compare(0, typed.size(), typed) == 0 && c.compare(typed.size(), p.size(), p) == 0) { ok = true; break; }
            }
            if (!ok) logits[i] = -INFINITY;
        }
    }
    void apply(float* logits, int n) const {
        for (const auto& [id, c] : seen) {
            if (id < 0 || id >= n) continue;
            float& l = logits[id];
            if (repetition != 1.f) l = l > 0 ? l / repetition : l * repetition;
            l -= frequency * (float) c + (c > 0 ? presence : 0.f);
        }
        for (const auto& [id, b] : bias) if (id >= 0 && id < n) logits[id] += b;
    }
    // the tokens that can be drawn (top k, then top p, then min p) and their weights (unnormalised), most likely first
    void cands(const float* logits, int n, std::vector<std::pair<float, int>>& c, std::vector<double>& p) {
        auto cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; };
        c.clear();
        if (top_k > 0 && top_k <= 4096) {
            const int kk = std::min(top_k, n);
            c.reserve(kk);
            for (int i = 0; i < n; ++i) {
                if ((int) c.size() < kk) { c.push_back({logits[i], i}); std::push_heap(c.begin(), c.end(), cmp); }
                else if (logits[i] > c.front().first) { std::pop_heap(c.begin(), c.end(), cmp); c.back() = {logits[i], i}; std::push_heap(c.begin(), c.end(), cmp); }
            }
        } else {
            // no top k (or a large one): every token whose weight is above e^-30 of the best one's (the rest hold
            // less than 1e-8 of the mass in all), then the top k of those
            float mx = logits[0];
            for (int i = 1; i < n; ++i) mx = std::max(mx, logits[i]);
            const float cut = mx - 30.f * std::max(temp, 1e-3f);
            for (int i = 0; i < n; ++i) if (logits[i] >= cut) c.push_back({logits[i], i});
            if (top_k > 0 && (int) c.size() > top_k) { std::partial_sort(c.begin(), c.begin() + top_k, c.end(), cmp); c.resize(top_k); }
        }
        std::sort(c.begin(), c.end(), cmp);
        shape(c, p);
    }
    // candidates sorted most likely first: their weights at the temperature, cut by top p, then min p
    void shape(std::vector<std::pair<float, int>>& c, std::vector<double>& p) const {
        const float mx = c[0].first;
        double sum = 0;
        p.assign(c.size(), 0.0);
        for (size_t i = 0; i < c.size(); ++i) { p[i] = std::exp((c[i].first - mx) / temp); sum += p[i]; }
        double acc = 0;
        size_t keep = c.size();
        for (size_t i = 0; i < c.size(); ++i) { acc += p[i] / sum; if (acc >= top_p) { keep = i + 1; break; } }
        if (min_p > 0.f) {
            size_t m = 1;
            while (m < keep && p[m] >= min_p * p[0]) ++m;
            keep = m;
        }
        c.resize(keep);
        p.resize(keep);
    }
    int draw(const std::vector<std::pair<float, int>>& c, const std::vector<double>& p) {
        if (seeded) return draw_g(c, p);
        double s2 = 0;
        for (double v : p) s2 += v;
        double r = std::uniform_real_distribution<double>(0, s2)(rng);
        for (size_t i = 0; i < p.size(); ++i) { if (p[i] <= 0) continue; r -= p[i]; if (r <= 0) return c[i].second; }
        for (size_t i = p.size(); i-- > 0;) if (p[i] > 0) return c[i].second;
        return c[0].second;
    }
    int operator()(float* logits, int n) {
        if (adjusts()) apply(logits, n);
        if (const int f = forced(); f >= 0) return f;
        if (choosing) mask(logits, n);
        int best = 0;
        for (int i = 1; i < n; ++i) if (logits[i] > logits[best]) best = i;
        if (temp <= 0.f) return best;
        std::vector<std::pair<float, int>> c;
        std::vector<double> p;
        cands(logits, n, c, p);
        return draw(c, p);
    }
    // a draft drawn from the draft head's most likely tokens (logits, most likely first) shaped as this sampler
    // shapes the model's (top k, temperature, top p, min p): the token, and q its distribution (token, probability)
    int draw_q(const std::vector<std::pair<float, int>>& top, std::vector<std::pair<int, double>>& q) {
        std::vector<std::pair<float, int>> c(top.begin(), top.begin() + std::min<size_t>(top.size(), top_k > 0 ? (size_t) top_k : top.size()));
        std::vector<double> p;
        shape(c, p);
        double sum = 0;
        for (double v : p) sum += v;
        q.clear();
        for (size_t i = 0; i < c.size(); ++i) q.push_back({c[i].second, p[i] / sum});
        return draw(c, p);   // seeded: the most likely under q with the noise of the token's index
    }
    // speculative decoding (draft < 0: none). Greedy: the draft stays when it is the most likely token. Sampling, a
    // draft that is the draft model's most likely token (q null): it stays with the probability the distribution
    // gives it, else the token is drawn from the distribution without it; a draft drawn from q (draw_q): it stays with
    // min(1, p / q), else the token is drawn from max(0, p - q). Either way the tokens are drawn as without drafts.
    int spec(float* logits, int n, int draft, bool& ok, const std::vector<std::pair<int, double>>* q = nullptr) {
        ok = false;
        if (adjusts()) apply(logits, n);
        if (const int f = forced(); f >= 0) { ok = draft == f; return f; }
        if (choosing) mask(logits, n);
        if (temp <= 0.f) {
            int best = 0;
            for (int i = 1; i < n; ++i) if (logits[i] > logits[best]) best = i;
            ok = draft >= 0 && best == draft;
            return best;
        }
        std::vector<std::pair<float, int>> c;
        std::vector<double> p;
        cands(logits, n, c, p);
        if (seeded) {   // the token is the noise's draw from p whatever the draft; the draft stays when it is that token
            const int t = draw_g(c, p);
            ok = draft >= 0 && draft == t;
            return t;
        }
        if (draft >= 0 && q) {
            double s2 = 0;
            for (double v : p) s2 += v;
            auto qof = [&](int id) { for (const auto& [t, w] : *q) if (t == id) return w; return 0.0; };
            double pd = 0;
            for (size_t i = 0; i < c.size(); ++i) if (c[i].second == draft) { pd = p[i] / s2; break; }
            const double qd = qof(draft);
            if (qd > 0 && std::uniform_real_distribution<double>(0, 1)(rng) * qd < pd) { ok = true; return draft; }
            std::vector<double> r(p.size());
            double rs = 0;
            for (size_t i = 0; i < c.size(); ++i) { r[i] = std::max(0.0, p[i] / s2 - qof(c[i].second)); rs += r[i]; }
            return rs > 0 ? draw(c, r) : draw(c, p);   // rs 0: p and q the same up to rounding
        }
        if (draft >= 0) {
            double s2 = 0;
            for (double v : p) s2 += v;
            for (size_t i = 0; i < c.size(); ++i)
                if (c[i].second == draft) {
                    if (std::uniform_real_distribution<double>(0, 1)(rng) < p[i] / s2) { ok = true; return draft; }
                    p[i] = 0;
                    break;
                }
        }
        return draw(c, p);
    }
};

}  // namespace eng
