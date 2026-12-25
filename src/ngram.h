// autumn-engine: prompt lookup (drafts from the text itself), and what is counted of an answer.
#pragma once
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace eng {

constexpr int ROWS_MAX = 8;   // rows of a verify batch at most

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
    long long by_drafts[ROWS_MAX + 1] = {};
    int swaps = 0;    // experts moved to the cards during the answer
    int caught = 0;   // prompt positions the MTP block caught up on
};

}  // namespace eng
