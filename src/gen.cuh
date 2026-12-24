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
//
// generate() runs an answer to its end.  The server, which has several answers going at once (one a sequence of the
// engine), drives their parts itself: begin(), warm(), then a round at a time, either round() alone or, for several in
// one verify batch, run() / absorb() / (Engine::accept) / advance() of each.
struct Generator {
    Engine& e;
    Mtp* mtp = nullptr;
    Sampler& smp;
    int slot = 0;             // the engine's sequence the answer belongs to
    int draft = 3;            // MTP drafts a round at most
    float min_p = 0.3f;       // an MTP draft the head gives less than this ends the round's drafts
    // the same when sampling (temperature above 0): fewer drafts are kept then, and a verify row costs more than a
    // draft that is kept less than half the time gives back (Natter's requests with the Loop: 2 and 0.1 the best)
    int draft_s = 2;
    float min_p_s = 0.1f;
    int ngram = 3;            // prompt-lookup drafts a round at most (0: off); used when they agree with the MTP's first
    int ngram_min = 3;        // the shortest match
    int cap = MT_MAX;         // and at most this many drafts of either kind (the server's share of a batch for this answer)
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

    // the answer as it stands
    std::function<bool(int)> on_token;
    int n_max = 0, produced = 0;
    int t = 0;                // the last token handed out, not fed yet
    int next = 0;             // absorb()'s: the token after the kept drafts, for advance()
    int n_acc = 0;
    bool go = false;
    std::vector<int> dr;      // the drafts after t
    std::vector<float> dr_p;  // how likely each is to be kept, given that those before it are
    bool dr_ngram = false;

    Generator(Engine& e_, Mtp* m, Sampler& s) : e(e_), mtp(m), smp(s) {
        if (const char* v = std::getenv("AE_NGRAM_MIN")) ngram_min = std::max(3, std::atoi(v));
        if (const char* v = std::getenv("AE_DRAFT_SAMPLE")) sample_drafts = std::atoi(v);
        if (const char* v = std::getenv("AE_DRAFT_GATE")) gate = std::atoi(v);
    }

    int max_rows() const { return std::max(draft, ngram) + 1; }

    bool emit(const float* row, int tk) {
        if (on_logits) on_logits(row, tk);
        ++produced;
        return on_token(tk) && produced < n_max;
    }

    // the first token, from the prompt's logits
    bool begin(int n, std::function<bool(int)> cb) {
        st = GenStats{};
        on_token = std::move(cb);
        n_max = n;
        produced = 0;
        go = false;
        dr.clear();
        dr_ngram = false;
        if (n_max <= 0) return false;
        smp.at = 0;
        t = smp(e.logits_h, e.h.vocab);
        smp.note(t);
        go = emit(e.logits_h, t);
        return go;
    }

    // after the first token is out: the MTP block over the prompt's last positions, and the first drafts
    void warm() {
        if (!mtp) return;
        e.select(slot);
        st.caught = mtp->catch_up();
        ng.clear();
        seq.clear();
        stale = false;
        sampled = sample_drafts != 0 && smp.temp > 0.f && smp.top_k > 0 && smp.top_k <= Mtp::TOPK;
        dmax = smp.temp > 0.f ? std::min(draft, draft_s) : draft;
        gate_p = smp.temp > 0.f ? min_p_s : min_p;
        dq.assign(std::max(draft, ngram) + 1, {});
        // the first draft's trunk streams (of the last prompt position): from the h ring the prefill filled, else the
        // token path's
        if (go) drafts(&t, 1, e.pos, e.HR > 0 && e.pos > 0 && e.h_lo <= e.pos - 1 ? 3 : 2, 0);
    }

    // the round's rows: the last token, then its drafts
    const std::vector<int>& rows() {
        toks.assign(1, t);
        toks.insert(toks.end(), dr.begin(), dr.end());
        return toks;
    }
    void trim(int n) { if ((int) dr.size() > n) { dr.resize(n); dr_p.resize(n); } }

    // a round of this answer alone
    bool round() {
        if (!go) return false;
        e.select(slot);
        if (dr.empty()) {   // nothing to verify: the token path's own step
            ++st.by_drafts[0];
            e.step(t, true);
            ++st.rounds;
            smp.at = produced;
            const int nx = smp(e.logits_h, e.h.vocab);
            smp.note(nx);
            go = emit(e.logits_h, nx);
            if (!go) return false;
            t = nx;
            drafts(&t, 1, e.pos, 2, 0);
            return true;
        }
        rows();
        e.verify(toks.data(), (int) toks.size());
        const int keep = absorb(0);
        e.accept(keep);
        return advance(0);
    }

    // after a verify batch with this answer's rows() from row r0 on: the kept drafts handed out; how many rows stay
    int absorb(int r0) {
        const int V = e.h.vocab, D = (int) dr.size();
        ++st.by_drafts[std::min(D, MT_MAX)];
        n_acc = 0;
        for (;;) {
            bool ok = false;
            smp.at = produced + n_acc;
            next = smp.spec(e.logits_v_h + (size_t) (r0 + n_acc) * V, V, n_acc < D ? toks[n_acc + 1] : -1, ok,
                            sampled && !dr_ngram && n_acc < D ? &dq[n_acc] : nullptr);
            if (!ok) break;
            smp.note(toks[n_acc + 1]);
            ++n_acc;
        }
        smp.note(next);
        ++st.rounds; st.drafted += D; st.accepted += n_acc;
        if (dr_ngram) { st.ngram_drafted += D; st.ngram_accepted += n_acc; }
        for (int i = 0; i < D && i <= n_acc; ++i) keep_rate += 0.05f * ((i < n_acc ? 1.f : 0.f) - keep_rate);
        // the kept drafts, then the new token (advance); a stop among the drafts keeps the rows up to it
        for (int i = 0; i < n_acc; ++i)
            if (!emit(e.logits_v_h + (size_t) (r0 + i) * V, toks[i + 1])) { go = false; return i + 2; }
        return n_acc + 1;
    }
    // once the batch is accepted: the new token handed out, and the drafts after it
    bool advance(int r0) {
        if (!go) return false;
        go = emit(e.logits_v_h + (size_t) (r0 + n_acc) * e.h.vocab, next);
        if (!go) return false;
        t = next;
        e.select(slot);
        cu.assign(toks.begin() + 1, toks.begin() + 1 + n_acc);
        cu.push_back(next);
        drafts(cu.data(), n_acc + 1, e.pos - n_acc, 0, r0);
        return true;
    }

    void generate(int n, const std::function<bool(int)>& cb) {
        begin(n, cb);
        if (n_max <= 0) return;
        // the first token out first: what follows (the snapshot, the MTP's catch-up) waits on the cards
        if (after_first) after_first();
        warm();
        int rb_next = std::min(rb_first, rb_every);
        while (go) {
            if (rb_every > 0 && produced >= rb_next) {   // between rounds (the engine idle)
                rb_next = produced + rb_every;
                st.swaps += e.rebalance(rb_swaps, rb_ms);
            }
            round();
        }
    }

private:
    std::vector<int> toks, cu, cont, seq;   // seq: every token so far, the drafts' context
    bool sampled = false, stale = false;    // stale: the MTP's KV misses the last rounds' rows (cap was 0)
    int dmax = 0;
    float gate_p = 0, keep_rate = 0.6f;
    std::vector<std::vector<std::pair<int, double>>> dq;   // each sampled draft's q

    // the MTP's draft after a run: drawn from its head when sampling; pr: what the gate compares
    int pick(int best, float& pr, int i) {
        if (!sampled) return best;
        smp.at = produced + i;   // the draft is for the answer's token at that index
        const int d = smp.draw_q(mtp->top, dq[i]);
        if (gate == 1) {
            // a draft goes out only when q gives it min_p or more, so the drafts sent are drawn from q cut to
            // those tokens: that is the q they are verified with
            for (const auto& [t2, w] : dq[i]) if (t2 == d) { pr = (float) w; break; }
            if (pr >= gate_p) {
                double z = 0;
                std::vector<std::pair<int, double>> cut;
                for (const auto& [t2, w] : dq[i]) if ((float) w >= gate_p) { cut.push_back({t2, w}); z += w; }   // as the gate compares
                for (auto& tw : cut) tw.second /= z;
                dq[i] = std::move(cut);
            }
        }
        return d;
    }

    // the drafts after the MTP rows (n tokens from position p0 on, their streams from `from`; in the verify batch from
    // row r0): the first from the catch-up run; then the prompt lookup's continuation when it starts with the same
    // token, else the MTP's chain while its head is sure enough
    void drafts(const int* rows, int n, int p0, int from, int r0) {
        dr.clear();
        dr_p.clear();
        dr_ngram = false;
        if (!mtp) return;
        const int left = n_max - produced - 1;
        const int nd = std::min({dmax, left, cap});
        if (cap <= 0) { stale = true; return; }
        if (std::min(std::max(draft, ngram), left) <= 0) return;
        if (stale) { e.mtp_lo = p0; stale = false; }   // the window starts again here
        mtp->topk = sampled ? smp.top_k : 0;
        // the n-gram table on the SSD: the rows of the new token, then of each draft, come in while the MTP works
        const auto soon = [&]() {
            const int end = p0 + n + (int) dr.size();
            e.ple_soon([&](int q) { return q < p0 ? e.history[q] : q < p0 + n ? rows[q - p0] : dr[q - p0 - n]; }, end - 1);
        };
        soon();
        float pr = 1.f;
        const int d = mtp->run(rows, n, p0, from, &pr, r0);
        if (ngram > 0 && left > 0) {
            // the tokens the drafts follow: the history before the first row, then the rows (it only grows from
            // round to round: the rows after a verify are its kept drafts and the new token)
            if ((int) seq.size() > p0 || seq.empty()) seq.assign(e.history.begin(), e.history.begin() + p0);
            else seq.insert(seq.end(), e.history.begin() + seq.size(), e.history.begin() + p0);
            seq.insert(seq.end(), rows, rows + n);
            ng.sync(seq);
            if (ng.find(seq, std::min({ngram, left, cap}), ngram_min, cont) && !cont.empty() && cont[0] == d) {
                dr = cont;
                dr_p.assign(dr.size(), 0.8f);
                dr_ngram = true;
                ++st.ngram_rounds;
                return;
            }
        }
        if (nd <= 0) return;
        const int d0 = pick(d, pr, 0);
        if (pr < gate_p) return;
        dr.push_back(d0);
        soon();
        dr_p.push_back(sampled ? keep_rate : pr);
        for (int i = 1; i < nd; ++i) {
            const int d2 = mtp->run(&dr.back(), 1, p0 + n - 1 + i, 1, &pr);
            const int d2s = pick(d2, pr, i);
            if (pr < gate_p) break;
            dr.push_back(d2s);
            soon();
            dr_p.push_back(sampled ? keep_rate : pr);
        }
    }
};

}  // namespace eng
