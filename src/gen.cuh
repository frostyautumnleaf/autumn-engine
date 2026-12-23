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
    int caught = 0;   // prompt positions the MTP block caught up on
};

// Generation from the engine's state after a prefill (its logits in e.logits_h): every token is handed to on_token,
// which returns false to stop.  With an MTP block, rounds of verified drafts; the engine's history and KV then hold
// every token of the last round, even ones after a stop (they are valid continuations).
struct Generator {
    Engine& e;
    Mtp* mtp = nullptr;
    Sampler& smp;
    int draft = 3;            // MTP drafts a round at most
    float min_p = 0.3f;       // an MTP draft the head gives less than this ends the round's drafts
    int ngram = 3;            // prompt-lookup drafts a round at most (0: off); used when they agree with the MTP's first
    int ngram_min = 3;        // the shortest match
    GenStats st;
    Ngram ng;

    Generator(Engine& e_, Mtp* m, Sampler& s) : e(e_), mtp(m), smp(s) {
        if (const char* v = std::getenv("AE_NGRAM_MIN")) ngram_min = std::max(3, std::atoi(v));
    }

    int max_rows() const { return std::max(draft, ngram) + 1; }

    void generate(int n_max, const std::function<bool(int)>& on_token) {
        st = GenStats{};
        if (n_max <= 0) return;
        int produced = 0;
        auto emit = [&](int tk) -> bool { ++produced; return on_token(tk) && produced < n_max; };
        int t = smp(e.logits_h, e.h.vocab);
        if (!mtp) {
            if (!emit(t)) return;
            for (;;) {
                e.step(t, true);
                t = smp(e.logits_h, e.h.vocab);
                if (!emit(t)) return;
            }
        }
        st.caught = mtp->catch_up();
        if (ngram > 0) ng.clear();
        bool go = emit(t);
        std::vector<int> dr, toks, cu, cont, seq;   // seq: every token so far, the drafts' context
        bool dr_ngram = false;
        // the drafts after the MTP rows: the first from the catch-up run; then the prompt lookup's continuation when it
        // starts with the same token, else the MTP's chain while its head is sure enough
        auto drafts = [&](const int* rows, int n, int p0, int from) {
            dr.clear();
            dr_ngram = false;
            const int left = n_max - produced - 1;
            const int nd = std::min(draft, left);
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
            if (nd <= 0 || pr < min_p) return;
            dr.push_back(d);
            for (int i = 1; i < nd; ++i) {
                const int d2 = mtp->run(&dr.back(), 1, p0 + n - 1 + i, 1, &pr);
                if (pr < min_p) break;
                dr.push_back(d2);
            }
        };
        if (go) drafts(&t, 1, e.pos, 2);
        while (go) {
            toks.assign(1, t);
            toks.insert(toks.end(), dr.begin(), dr.end());
            const int D = (int) dr.size();
            const bool from_ngram = dr_ngram;
            ++st.by_drafts[std::min(D, MT_MAX)];
            if (D == 0) {   // nothing to verify: the token path's own step
                e.step(t, true);
                ++st.rounds;
                const int next = smp(e.logits_h, e.h.vocab);
                go = emit(next);
                if (!go) break;
                t = next;
                drafts(&t, 1, e.pos, 2);
                continue;
            }
            e.verify(toks.data(), D + 1);
            int n_acc = 0, next = 0;
            for (;;) {
                bool ok = false;
                next = smp.spec(e.logits_v_h + (size_t) n_acc * e.h.vocab, e.h.vocab, n_acc < D ? toks[n_acc + 1] : -1, ok);
                if (!ok) break;
                ++n_acc;
            }
            e.accept(n_acc + 1);
            ++st.rounds; st.drafted += D; st.accepted += n_acc;
            if (from_ngram) { st.ngram_drafted += D; st.ngram_accepted += n_acc; }
            for (int i = 0; i < n_acc && go; ++i) go = emit(toks[i + 1]);
            if (go) go = emit(next);
            if (!go) break;
            t = next;
            cu.assign(toks.begin() + 1, toks.begin() + 1 + n_acc);
            cu.push_back(next);
            drafts(cu.data(), n_acc + 1, e.pos - n_acc, 0);
        }
    }
};

}  // namespace eng
