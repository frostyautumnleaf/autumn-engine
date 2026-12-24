// autumn-engine: token generation after a prefill — plain steps, or speculative rounds with the MTP block's drafts and
// prompt-lookup (n-gram) drafts.  Shared by `run` and the HTTP server.
#pragma once
#include "mtp.cuh"

#include <functional>
#include <unordered_map>

namespace eng {

// prompt lookup: the latest earlier occurrence of the sequence's last three tokens, and what followed it
struct Ngram {
    std::unordered_map<uint64_t, int> last;   // a trigram -> the position of its last token (the latest one indexed)
    int indexed = 0;                          // trigrams ending before this position are indexed
    static uint64_t key(int a, int b, int c) { return ((uint64_t) (uint32_t) a * 0x9E3779B97F4A7C15ull) ^ ((uint64_t) (uint32_t) b << 21) ^ (uint64_t) (uint32_t) c; }
    void clear() { last.clear(); indexed = 0; }
    // index every trigram ending at positions < s.size() - 1 (the last one is the query, so a match is an earlier one)
    void sync(const std::vector<int>& s) {
        const int n = (int) s.size();
        if (indexed > n) clear();
        for (int j = std::max(indexed, 2); j < n - 1; ++j) last[key(s[j - 2], s[j - 1], s[j])] = j;
        indexed = std::max(indexed, n - 1);
    }
    // up to k tokens that followed the latest earlier occurrence of the last three; min_len: the match's length at least
    int find(const std::vector<int>& s, int k, int min_len, std::vector<int>& out) const {
        out.clear();
        const int n = (int) s.size();
        if (n < 4 || k <= 0) return 0;
        auto it = last.find(key(s[n - 3], s[n - 2], s[n - 1]));
        if (it == last.end()) return 0;
        const int j = it->second;
        if (s[j] != s[n - 1] || s[j - 1] != s[n - 2] || s[j - 2] != s[n - 3]) return 0;   // a hash collision
        int len = 3;
        while (len < 64 && j - len >= 0 && s[j - len] == s[n - 1 - len]) ++len;
        if (len < min_len) return 0;
        for (int i = j + 1; i < n && (int) out.size() < k; ++i) out.push_back(s[i]);
        return len;
    }
};

struct GenStats {
    long long rounds = 0, drafted = 0, accepted = 0, ngram_rounds = 0, ngram_drafted = 0, ngram_accepted = 0;
    long long by_drafts[MT_MAX + 1] = {};
    int swaps = 0;    // experts moved to the cards during the answer
    int caught = 0;   // prompt positions the MTP block caught up on
};

// Generation from the engine's state after a prefill (its logits in e.logits_h): every token is handed to on_token,
// which returns false to stop.  With an MTP block, rounds of verified drafts.  After a stop the engine's history and KV
// hold the tokens fed so far: up to the stopping token when it was a kept draft, else up to the token before it (the
// last token handed out is not fed, as in plain decoding).
struct Generator {
    Engine& e;
    Mtp* mtp = nullptr;
    Sampler& smp;
    int draft = 3;            // MTP drafts a round at most
    float min_p = 0.3f;       // an MTP draft the head gives less than this ends the round's drafts
    // the same when sampling (temperature above 0): fewer drafts are kept then, and a verify row costs more than a
    // draft that is kept less than half the time gives back (Natter's requests with the Loop: 2 and 0.1 the best)
    int draft_s = 2;
    float min_p_s = 0.1f;
    int ngram = 3;            // prompt-lookup drafts a round at most (0: off); used when they agree with the MTP's first
    int ngram_min = 3;        // the shortest match
    // sampling (temperature above 0, top k from 1 to Mtp::TOPK): the MTP's drafts are drawn from its head's distribution
    // shaped as the sampler's, and verified by min(1, p / q) (AE_DRAFT_SAMPLE=0: its most likely token, kept with p).
    // gate: what min_p is compared with, the head's most likely token's probability (0) or the drawn token's under q (1)
    int sample_drafts = -1, gate = 0;
    std::function<void(const float*, int)> on_logits;   // each token's row of logits, before the token is handed out
    std::function<void()> after_first;                  // once the first token is out, before the engine moves on
    int rb_every = 0;         // every this many tokens (0: never) move experts the answer picks from the CPU to the cards
    int rb_first = 16;        // the first time after this many
    int rb_swaps = 24;        // at most this many a time
    double rb_ms = 40;        // and for at most this long
    GenStats st;
    Ngram ng;

    Generator(Engine& e_, Mtp* m, Sampler& s) : e(e_), mtp(m), smp(s) {
        if (const char* v = std::getenv("AE_NGRAM_MIN")) ngram_min = std::max(3, std::atoi(v));
        if (const char* v = std::getenv("AE_DRAFT_SAMPLE")) sample_drafts = std::atoi(v);
        if (const char* v = std::getenv("AE_DRAFT_GATE")) gate = std::atoi(v);
    }

    int max_rows() const { return std::max(draft, ngram) + 1; }

    void generate(int n_max, const std::function<bool(int)>& on_token) {
        st = GenStats{};
        if (n_max <= 0) return;
        const int V = e.h.vocab;
        int produced = 0, rb_next = std::min(rb_first, rb_every);
        auto emit = [&](const float* row, int tk) -> bool {
            if (on_logits) on_logits(row, tk);
            ++produced;
            return on_token(tk) && produced < n_max;
        };
        // between steps or rounds (the engine idle)
        auto maybe_rebalance = [&]() {
            if (rb_every <= 0 || produced < rb_next) return;
            rb_next = produced + rb_every;
            st.swaps += e.rebalance(rb_swaps, rb_ms);
        };
        smp.at = 0;
        int t = smp(e.logits_h, V);
        smp.note(t);
        if (!mtp) {
            const bool go0 = emit(e.logits_h, t);
            if (after_first) after_first();
            if (!go0) return;
            for (;;) {
                maybe_rebalance();
                e.step(t, true);
                smp.at = produced;
                t = smp(e.logits_h, V);
                smp.note(t);
                if (!emit(e.logits_h, t)) return;
            }
        }
        // the first token out first: what follows (the snapshot, the MTP's catch-up) waits on the cards
        bool go = emit(e.logits_h, t);
        if (after_first) after_first();
        st.caught = mtp->catch_up();
        if (ngram > 0) ng.clear();
        // the first draft's trunk streams (of the last prompt position): from the h ring the prefill filled, else the
        // token path's
        const int from0 = e.HR > 0 && e.pos > 0 && e.h_lo <= e.pos - 1 ? 3 : 2;
        std::vector<int> dr, toks, cu, cont, seq;   // seq: every token so far, the drafts' context
        bool dr_ngram = false;
        const bool sampled = sample_drafts != 0 && smp.temp > 0.f && smp.top_k > 0 && smp.top_k <= Mtp::TOPK;
        const int dmax = smp.temp > 0.f ? std::min(draft, draft_s) : draft;
        const float min_p = smp.temp > 0.f ? min_p_s : this->min_p;
        mtp->topk = sampled ? smp.top_k : 0;
        std::vector<std::vector<std::pair<int, double>>> dq(std::max(draft, ngram) + 1);   // each sampled draft's q
        // the MTP's draft after a run: drawn from its head when sampling; pr: what the gate compares
        auto pick = [&](int best, float& pr, int i) -> int {
            if (!sampled) return best;
            smp.at = produced + i;   // the draft is for the answer's token at that index
            const int d = smp.draw_q(mtp->top, dq[i]);
            if (gate == 1) {
                // a draft goes out only when q gives it min_p or more, so the drafts sent are drawn from q cut to
                // those tokens: that is the q they are verified with
                for (const auto& [t, w] : dq[i]) if (t == d) { pr = (float) w; break; }
                if (pr >= min_p) {
                    double z = 0;
                    std::vector<std::pair<int, double>> cut;
                    for (const auto& [t, w] : dq[i]) if ((float) w >= min_p) { cut.push_back({t, w}); z += w; }   // as the gate compares
                    for (auto& tw : cut) tw.second /= z;
                    dq[i] = std::move(cut);
                }
            }
            return d;
        };
        // the drafts after the MTP rows: the first from the catch-up run; then the prompt lookup's continuation when it
        // starts with the same token, else the MTP's chain while its head is sure enough
        auto drafts = [&](const int* rows, int n, int p0, int from) {
            dr.clear();
            dr_ngram = false;
            const int left = n_max - produced - 1;
            const int nd = std::min(dmax, left);
            if (std::min(std::max(draft, ngram), left) <= 0) return;
            float pr = 1.f;
            const int d = mtp->run(rows, n, p0, from, &pr);
            if (ngram > 0 && left > 0) {
                // the tokens the drafts follow: the history before the first row, then the rows (it only grows from
                // round to round: the rows after a verify are its kept drafts and the new token)
                if ((int) seq.size() > p0 || seq.empty()) seq.assign(e.history.begin(), e.history.begin() + p0);
                else seq.insert(seq.end(), e.history.begin() + seq.size(), e.history.begin() + p0);
                seq.insert(seq.end(), rows, rows + n);
                ng.sync(seq);
                if (ng.find(seq, std::min(ngram, left), ngram_min, cont) && !cont.empty() && cont[0] == d) {
                    dr = cont;
                    dr_ngram = true;
                    ++st.ngram_rounds;
                    return;
                }
            }
            if (nd <= 0) return;
            const int d0 = pick(d, pr, 0);
            if (pr < min_p) return;
            dr.push_back(d0);
            for (int i = 1; i < nd; ++i) {
                const int d2 = mtp->run(&dr.back(), 1, p0 + n - 1 + i, 1, &pr);
                const int d2s = pick(d2, pr, i);
                if (pr < min_p) break;
                dr.push_back(d2s);
            }
        };
        if (go) drafts(&t, 1, e.pos, from0);
        while (go) {
            maybe_rebalance();
            toks.assign(1, t);
            toks.insert(toks.end(), dr.begin(), dr.end());
            const int D = (int) dr.size();
            const bool from_ngram = dr_ngram;
            ++st.by_drafts[std::min(D, MT_MAX)];
            if (D == 0) {   // nothing to verify: the token path's own step
                e.step(t, true);
                ++st.rounds;
                smp.at = produced;
                const int next = smp(e.logits_h, V);
                smp.note(next);
                go = emit(e.logits_h, next);
                if (!go) break;
                t = next;
                drafts(&t, 1, e.pos, 2);
                continue;
            }
            e.verify(toks.data(), D + 1);
            int n_acc = 0, next = 0;
            for (;;) {
                bool ok = false;
                smp.at = produced + n_acc;
                next = smp.spec(e.logits_v_h + (size_t) n_acc * V, V, n_acc < D ? toks[n_acc + 1] : -1, ok,
                                sampled && !from_ngram && n_acc < D ? &dq[n_acc] : nullptr);
                if (!ok) break;
                smp.note(toks[n_acc + 1]);
                ++n_acc;
            }
            smp.note(next);
            ++st.rounds; st.drafted += D; st.accepted += n_acc;
            if (from_ngram) { st.ngram_drafted += D; st.ngram_accepted += n_acc; }
            // the kept drafts, then the new token; a stop among the drafts keeps the rows up to it
            int keep = n_acc + 1;
            for (int i = 0; i < n_acc; ++i)
                if (!emit(e.logits_v_h + (size_t) i * V, toks[i + 1])) { keep = i + 2; go = false; break; }
            e.accept(keep);
            if (!go) break;
            go = emit(e.logits_v_h + (size_t) n_acc * V, next);
            if (!go) break;
            t = next;
            cu.assign(toks.begin() + 1, toks.begin() + 1 + n_acc);
            cu.push_back(next);
            drafts(cu.data(), n_acc + 1, e.pos - n_acc, 0);
        }
    }
};

}  // namespace eng
