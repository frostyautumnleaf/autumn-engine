// autumn-engine: the Qwen byte-level BPE tokenizer.
//
// Pre-split: the qwen35 / qwen4 pattern of llama.cpp (from the model's tokenizer.json), matched by hand:
//   '(s|t|re|ve|m|ll|d)  |  [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+  |  \p{N}  |  ' '?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//   |  \s*[\r\n]+  |  \s+(?!\S)  |  \s+
// or, for DeepSeek's models (deepseek-v3, joyai-llm), numbers of up to three digits, then runs of Chinese and Japanese, then
//   [ascii punctuation][A-Za-z]+  |  [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+  |  ' '?[\p{P}\p{S}]+[\r\n]*  |  \s*[\r\n]+
//   |  \s+(?!\S)  |  \s+
// then each piece's bytes go through GPT-2's byte-to-unicode map and the merges, lowest rank first.
#include "tokenizer.h"

#include "gguf.h"
#include "unicode_tables.h"

#include <algorithm>
#include <climits>
#include <stdexcept>

namespace ae {

namespace {

bool in_table(const uint32_t (*t)[2], size_t n, uint32_t cp) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (cp < t[mid][0]) hi = mid;
        else if (cp > t[mid][1]) lo = mid + 1;
        else return true;
    }
    return false;
}
bool is_L(uint32_t c) { return in_table(UNI_L, sizeof(UNI_L) / sizeof(UNI_L[0]), c); }
bool is_M(uint32_t c) { return in_table(UNI_M, sizeof(UNI_M) / sizeof(UNI_M[0]), c); }
bool is_N(uint32_t c) { return in_table(UNI_N, sizeof(UNI_N) / sizeof(UNI_N[0]), c); }
bool is_PS(uint32_t c) { return in_table(UNI_PS, sizeof(UNI_PS) / sizeof(UNI_PS[0]), c); }
// llama.cpp's whitespace set
bool is_ws(uint32_t c) {
    return (c >= 0x09 && c <= 0x0D) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
           c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
bool is_nl(uint32_t c) { return c == '\r' || c == '\n'; }

void utf8_append(std::string& s, uint32_t cp) {
    if (cp < 0x80) s += (char) cp;
    else if (cp < 0x800) { s += (char) (0xC0 | (cp >> 6)); s += (char) (0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) { s += (char) (0xE0 | (cp >> 12)); s += (char) (0x80 | ((cp >> 6) & 0x3F)); s += (char) (0x80 | (cp & 0x3F)); }
    else { s += (char) (0xF0 | (cp >> 18)); s += (char) (0x80 | ((cp >> 12) & 0x3F)); s += (char) (0x80 | ((cp >> 6) & 0x3F)); s += (char) (0x80 | (cp & 0x3F)); }
}

// code points with their byte offsets; a byte that is not valid UTF-8 stands for itself
struct Cps { std::vector<uint32_t> cp; std::vector<size_t> off; };
Cps decode(const std::string& s) {
    Cps r;
    size_t i = 0;
    while (i < s.size()) {
        const uint8_t b = (uint8_t) s[i];
        uint32_t cp = b;
        size_t len = 1;
        if (b >= 0xF0 && i + 3 < s.size() + 0) { cp = b & 0x07; len = 4; }
        else if (b >= 0xE0) { cp = b & 0x0F; len = 3; }
        else if (b >= 0xC0) { cp = b & 0x1F; len = 2; }
        bool ok = len == 1 || i + len <= s.size();
        for (size_t k = 1; ok && k < len; ++k) {
            const uint8_t c = (uint8_t) s[i + k];
            if ((c & 0xC0) != 0x80) ok = false;
            else cp = (cp << 6) | (c & 0x3F);
        }
        if (!ok) { cp = b; len = 1; }
        r.cp.push_back(cp);
        r.off.push_back(i);
        i += len;
    }
    r.off.push_back(s.size());
    return r;
}

// the pre-split pieces of a run of text with no control tokens in it, as [begin, end) code point indices
std::vector<std::pair<size_t, size_t>> presplit(const std::vector<uint32_t>& c) {
    std::vector<std::pair<size_t, size_t>> out;
    const size_t n = c.size();
    size_t p = 0;
    auto LM = [&](size_t i) { return i < n && (is_L(c[i]) || is_M(c[i])); };
    while (p < n) {
        const uint32_t ch = c[p];
        // 1: contractions
        if (ch == '\'' && p + 1 < n) {
            auto lw = [&](size_t i) { return i < n ? (c[i] | 0x20u) : 0u; };
            size_t len = 0;
            const uint32_t a = lw(p + 1), b = lw(p + 2);
            if (a == 's' || a == 't' || a == 'm' || a == 'd') len = 2;
            if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) len = 3;
            // 's etc. must be ASCII letters: lw() of a non-letter cannot hit these, except for codes that alias by |0x20
            if (len && (c[p + 1] > 0x7F || (len == 3 && c[p + 2] > 0x7F))) len = 0;
            if (len) { out.push_back({p, p + len}); p += len; continue; }
        }
        // 2: an optional char (not CR/LF, letter, number) then letters and marks
        if (LM(p)) {
            size_t e = p;
            while (LM(e)) ++e;
            out.push_back({p, e}); p = e; continue;
        }
        if (!is_nl(ch) && !is_L(ch) && !is_N(ch) && LM(p + 1)) {
            size_t e = p + 1;
            while (LM(e)) ++e;
            out.push_back({p, e}); p = e; continue;
        }
        // 3: one number char
        if (is_N(ch)) { out.push_back({p, p + 1}); ++p; continue; }
        // 4: an optional space, then chars that are none of whitespace, letter, mark, number, then CR/LF
        auto other = [&](size_t i) { return i < n && !is_ws(c[i]) && !is_L(c[i]) && !is_M(c[i]) && !is_N(c[i]); };
        {
            size_t s = p;
            if (ch == ' ' && other(p + 1)) s = p + 1;
            if (other(s)) {
                size_t e = s;
                while (other(e)) ++e;
                while (e < n && is_nl(c[e])) ++e;
                out.push_back({p, e}); p = e; continue;
            }
        }
        // 5-7: whitespace
        if (is_ws(ch)) {
            size_t e = p;
            while (e < n && is_ws(c[e])) ++e;
            size_t last_nl = SIZE_MAX;
            for (size_t i = p; i < e; ++i) if (is_nl(c[i])) last_nl = i;
            if (last_nl != SIZE_MAX) { out.push_back({p, last_nl + 1}); p = last_nl + 1; continue; }
            if (e == n) { out.push_back({p, e}); p = e; continue; }
            if (e - p >= 2) { out.push_back({p, e - 1}); p = e - 1; continue; }
            out.push_back({p, e}); p = e; continue;
        }
        // cannot happen (every char is in one class), but keep going
        out.push_back({p, p + 1});
        ++p;
    }
    return out;
}

// the same for DeepSeek's pattern: three splits, each inside the pieces of the one before
std::vector<std::pair<size_t, size_t>> presplit_deepseek(const std::vector<uint32_t>& c) {
    std::vector<std::pair<size_t, size_t>> out;
    const size_t n = c.size();
    auto cj = [&](size_t i) { return (c[i] >= 0x4E00 && c[i] <= 0x9FA5) || (c[i] >= 0x3040 && c[i] <= 0x30FF); };
    auto az = [](uint32_t x) { return (x >= 'A' && x <= 'Z') || (x >= 'a' && x <= 'z'); };
    // what is neither a number nor one of those runs
    auto rest = [&](size_t p, const size_t n) {
        auto LM = [&](size_t i) { return i < n && (is_L(c[i]) || is_M(c[i])); };
        size_t gap = p;   // characters no part of the pattern takes: together as one piece
        auto put = [&](size_t e) { if (gap < p) out.push_back({gap, p}); out.push_back({p, e}); p = gap = e; };
        while (p < n) {
            const uint32_t ch = c[p];
            size_t e = p + 1;
            if (ch > 0x20 && ch < 0x7F && !az(ch) && !is_N(ch) && e < n && az(c[e])) {
                while (e < n && az(c[e])) ++e;
                put(e); continue;
            }
            if (LM(p) || (!is_nl(ch) && !is_PS(ch) && LM(e))) {
                while (LM(e)) ++e;
                put(e); continue;
            }
            const size_t s = ch == ' ' ? p + 1 : p;
            if (s < n && is_PS(c[s])) {
                for (e = s; e < n && is_PS(c[e]);) ++e;
                while (e < n && is_nl(c[e])) ++e;
                put(e); continue;
            }
            if (is_ws(ch)) {
                while (e < n && is_ws(c[e])) ++e;
                size_t nl = SIZE_MAX;
                for (size_t i = p; i < e; ++i) if (is_nl(c[i])) nl = i;
                put(nl != SIZE_MAX ? nl + 1 : e == n || e - p == 1 ? e : e - 1);
                continue;
            }
            ++p;
        }
        if (gap < p) out.push_back({gap, p});
    };
    for (size_t p = 0; p < n;) {
        size_t e = p;
        if (is_N(c[p])) { while (e < n && e - p < 3 && is_N(c[e])) ++e; out.push_back({p, e}); }
        else if (cj(p)) { while (e < n && cj(e) && !is_N(c[e])) ++e; out.push_back({p, e}); }
        else { while (e < n && !is_N(c[e]) && !cj(e)) ++e; rest(p, e); }
        p = e;
    }
    return out;
}

}  // namespace

Tokenizer::Tokenizer(const Model& m) {
    auto tk = m.kv.find("tokenizer.ggml.tokens");
    auto ty = m.kv.find("tokenizer.ggml.token_type");
    auto mg = m.kv.find("tokenizer.ggml.merges");
    if (tk == m.kv.end() || mg == m.kv.end()) throw std::runtime_error("the model has no BPE tokenizer");
    tokens_.reserve(tk->second.arr.size());
    for (const auto& v : tk->second.arr) tokens_.push_back(v.s);
    types_.assign(tokens_.size(), 1);
    if (ty != m.kv.end()) for (size_t i = 0; i < ty->second.arr.size() && i < types_.size(); ++i) types_[i] = (int) ty->second.arr[i].i;
    ids_.reserve(tokens_.size() * 2);
    for (size_t i = 0; i < tokens_.size(); ++i) ids_.emplace(tokens_[i], (int) i);
    ranks_.reserve(mg->second.arr.size() * 2);
    for (size_t i = 0; i < mg->second.arr.size(); ++i) ranks_.emplace(mg->second.arr[i].s, (int) i);
    eos = (int) m.i("tokenizer.ggml.eos_token_id", -1);
    const std::string pre = m.s("tokenizer.ggml.pre");
    deepseek_ = pre == "joyai-llm" || pre.compare(0, 11, "deepseek-v3") == 0;
    for (size_t i = 0; i < tokens_.size(); ++i)
        if (types_[i] == 3 || types_[i] == 4) specials_.push_back({tokens_[i], (int) i});
    std::sort(specials_.begin(), specials_.end(), [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    for (size_t i = 0; i < specials_.size(); ++i)
        if (!specials_[i].first.empty()) special_by_[(unsigned char) specials_[i].first[0]].push_back((int) i);
    // GPT-2's bytes_to_unicode: printable bytes stand for themselves, the rest go to 256, 257, ...
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        const bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        const uint32_t cp = keep ? (uint32_t) b : (uint32_t) (256 + extra++);
        utf8_append(byte_to_utf8_[b], cp);
        cp_to_byte_[cp] = (uint8_t) b;
    }
}

int Tokenizer::id_of(const std::string& tok) const {
    auto it = ids_.find(tok);
    return it == ids_.end() ? -1 : it->second;
}

void Tokenizer::bpe(const std::string& word, std::vector<int>& out) const {
    // symbols: the mapped UTF-8 chars of the word's bytes
    std::vector<std::string> sym;
    std::string whole;
    for (unsigned char b : word) { sym.push_back(byte_to_utf8_[b]); whole += byte_to_utf8_[b]; }
    // a word that is itself a token is taken whole (llama.cpp's ignore_merges, set for the qwen35/qwen4 pre-tokenizer)
    if (auto it = ids_.find(whole); !deepseek_ && it != ids_.end()) { out.push_back(it->second); return; }
    while (sym.size() > 1) {
        int best = INT_MAX;
        size_t at = 0;
        for (size_t i = 0; i + 1 < sym.size(); ++i) {
            auto it = ranks_.find(sym[i] + " " + sym[i + 1]);
            if (it != ranks_.end() && it->second < best) { best = it->second; at = i; }
        }
        if (best == INT_MAX) break;
        sym[at] += sym[at + 1];
        sym.erase(sym.begin() + (long) at + 1);
    }
    for (const auto& s : sym) {
        auto it = ids_.find(s);
        if (it != ids_.end()) { out.push_back(it->second); continue; }
        // not in the vocabulary: its single mapped chars (every byte is a token)
        Cps cs = decode(s);
        for (size_t k = 0; k < cs.cp.size(); ++k) {
            std::string one = s.substr(cs.off[k], cs.off[k + 1] - cs.off[k]);
            auto jt = ids_.find(one);
            if (jt != ids_.end()) out.push_back(jt->second);
        }
    }
}

std::vector<int> Tokenizer::encode(const std::string& text) const {
    std::vector<int> out;
    size_t pos = 0;
    auto plain = [&](const std::string& part) {
        if (part.empty()) return;
        Cps cs = decode(part);
        for (auto [b, e] : deepseek_ ? presplit_deepseek(cs.cp) : presplit(cs.cp)) bpe(part.substr(cs.off[b], cs.off[e] - cs.off[b]), out);
    };
    while (pos < text.size()) {
        // the earliest control token from here (the longest one at that place)
        size_t best_at = std::string::npos;
        int best_id = -1;
        size_t best_len = 0;
        for (const auto& [s, id] : specials_) {
            size_t f = text.find(s, pos);
            if (f != std::string::npos && (f < best_at || (f == best_at && s.size() > best_len))) { best_at = f; best_id = id; best_len = s.size(); }
        }
        if (best_id < 0) { plain(text.substr(pos)); break; }
        plain(text.substr(pos, best_at - pos));
        out.push_back(best_id);
        pos = best_at + best_len;
    }
    return out;
}

void Tokenizer::encode_plain(const std::string& text, std::vector<int>& out) const {
    size_t pos = 0;
    auto plain = [&](const std::string& part) {
        if (part.empty()) return;
        Cps cs = decode(part);
        for (auto [b, e] : deepseek_ ? presplit_deepseek(cs.cp) : presplit(cs.cp)) bpe(part.substr(cs.off[b], cs.off[e] - cs.off[b]), out);
    };
    while (pos < text.size()) {
        size_t best_at = std::string::npos;
        int best_id = -1;
        size_t best_len = 0;
        for (const auto& [s, id] : specials_) {
            if (types_[id] != 4) continue;
            size_t f = text.find(s, pos);
            if (f != std::string::npos && (f < best_at || (f == best_at && s.size() > best_len))) { best_at = f; best_id = id; best_len = s.size(); }
        }
        if (best_id < 0) { plain(text.substr(pos)); break; }
        plain(text.substr(pos, best_at - pos));
        out.push_back(best_id);
        pos = best_at + best_len;
    }
}

bool Tokenizer::next_special(const std::string& text, size_t from, size_t to, Special& out) const {
    to = std::min(to, text.size());
    for (size_t p = from; p < to; ++p)
        for (const int i : special_by_[(unsigned char) text[p]]) {
            const auto& [s, id] = specials_[i];
            if (p + s.size() > to || text.compare(p, s.size(), s) != 0) continue;
            out = {p, s.size(), id};
            return true;
        }
    return false;
}

std::vector<int> Tokenizer::encode_plain(const std::string& text) const {
    std::vector<int> out;
    encode_plain(text, out);
    return out;
}

std::string Tokenizer::piece(int id) const {
    if (id < 0 || id >= (int) tokens_.size()) return "";
    const std::string& t = tokens_[id];
    if (types_[id] == 3 || types_[id] == 4) return t;
    std::string out;
    Cps cs = decode(t);
    for (uint32_t cp : cs.cp) {
        auto it = cp_to_byte_.find(cp);
        if (it != cp_to_byte_.end()) out += (char) it->second;
        else utf8_append(out, cp);
    }
    return out;
}

}  // namespace ae
