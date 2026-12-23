// autumn-engine: a small JSON value, parser and writer for the HTTP server.  Objects keep their keys' order (the chat
// templates print tools and arguments in the order given); numbers keep their text, so they are written back as sent.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace js {

struct Value {
    enum Type { Null, Bool, Num, Str, Arr, Obj } t = Null;
    bool b = false;
    std::string s;                                    // Str: the text; Num: the number as written
    std::vector<Value> a;                             // Arr
    std::vector<std::pair<std::string, Value>> o;     // Obj, in order

    Value() = default;
    Value(std::nullptr_t) {}
    Value(bool v) : t(Bool), b(v) {}
    Value(int v) : t(Num), s(std::to_string(v)) {}
    Value(long v) : t(Num), s(std::to_string(v)) {}
    Value(long long v) : t(Num), s(std::to_string(v)) {}
    Value(unsigned v) : t(Num), s(std::to_string(v)) {}
    Value(unsigned long v) : t(Num), s(std::to_string(v)) {}
    Value(unsigned long long v) : t(Num), s(std::to_string(v)) {}
    Value(double v) : t(Num) {
        if (!std::isfinite(v)) { t = Null; return; }
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.*g", 10, v);
        s = buf;
    }
    Value(const char* v) : t(Str), s(v) {}
    Value(std::string v) : t(Str), s(std::move(v)) {}
    static Value array() { Value v; v.t = Arr; return v; }
    static Value object() { Value v; v.t = Obj; return v; }
    static Value number_text(std::string txt) { Value v; v.t = Num; v.s = std::move(txt); return v; }
    // a float with fixed decimals (timings)
    static Value fixed(double v, int dec) {
        if (!std::isfinite(v)) return Value();
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.*f", dec, v);
        return number_text(buf);
    }

    bool is_null() const { return t == Null; }
    bool is_bool() const { return t == Bool; }
    bool is_num() const { return t == Num; }
    bool is_str() const { return t == Str; }
    bool is_arr() const { return t == Arr; }
    bool is_obj() const { return t == Obj; }

    const Value* find(const std::string& k) const {
        if (t != Obj) return nullptr;
        for (auto& kv : o) if (kv.first == k) return &kv.second;
        return nullptr;
    }
    bool has(const std::string& k) const { const Value* v = find(k); return v && !v->is_null(); }
    const Value& operator[](const std::string& k) const {
        static const Value none;
        const Value* v = find(k);
        return v ? *v : none;
    }
    Value& set(const std::string& k, Value v) {
        if (t == Null) t = Obj;
        for (auto& kv : o) if (kv.first == k) { kv.second = std::move(v); return kv.second; }
        o.emplace_back(k, std::move(v));
        return o.back().second;
    }
    Value& push(Value v) {
        if (t == Null) t = Arr;
        a.push_back(std::move(v));
        return a.back();
    }
    size_t size() const { return t == Arr ? a.size() : t == Obj ? o.size() : 0; }

    double num(double dflt = 0) const {
        if (t == Num) return std::strtod(s.c_str(), nullptr);
        if (t == Bool) return b ? 1 : 0;
        return dflt;
    }
    long long integer(long long dflt = 0) const {
        if (t != Num) return t == Bool ? (b ? 1 : 0) : dflt;
        return (long long) std::llround(std::strtod(s.c_str(), nullptr));
    }
    bool truthy(bool dflt = false) const {
        if (t == Bool) return b;
        if (t == Num) return num() != 0;
        if (t == Null) return dflt;
        if (t == Str) return !s.empty();
        return size() > 0;
    }
    const std::string& str() const { static const std::string e; return t == Str ? s : e; }
};

// ---- parsing -------------------------------------------------------------------------------------------------------

struct Parser {
    const char* p;
    const char* end;
    std::string err;
    int depth = 0;

    void ws() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p; }
    bool fail(const char* m) { if (err.empty()) err = m; return false; }

    static void utf8(std::string& o, uint32_t cp) {
        if (cp < 0x80) o += (char) cp;
        else if (cp < 0x800) { o += (char) (0xC0 | (cp >> 6)); o += (char) (0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) { o += (char) (0xE0 | (cp >> 12)); o += (char) (0x80 | ((cp >> 6) & 0x3F)); o += (char) (0x80 | (cp & 0x3F)); }
        else { o += (char) (0xF0 | (cp >> 18)); o += (char) (0x80 | ((cp >> 12) & 0x3F)); o += (char) (0x80 | ((cp >> 6) & 0x3F)); o += (char) (0x80 | (cp & 0x3F)); }
    }
    bool hex4(uint32_t& v) {
        if (end - p < 4) return fail("bad \\u escape");
        v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = *p++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= c - '0';
            else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
            else return fail("bad \\u escape");
        }
        return true;
    }
    bool string(std::string& o) {
        ++p;   // the quote
        while (p < end) {
            const char* q = p;
            while (q < end && *q != '"' && *q != '\\' && (unsigned char) *q >= 0x20) ++q;
            o.append(p, q);
            p = q;
            if (p >= end) break;
            if (*p == '"') { ++p; return true; }
            if ((unsigned char) *p < 0x20) return fail("control character in a string");
            ++p;   // backslash
            if (p >= end) break;
            const char c = *p++;
            switch (c) {
                case '"': o += '"'; break;
                case '\\': o += '\\'; break;
                case '/': o += '/'; break;
                case 'b': o += '\b'; break;
                case 'f': o += '\f'; break;
                case 'n': o += '\n'; break;
                case 'r': o += '\r'; break;
                case 't': o += '\t'; break;
                case 'u': {
                    uint32_t cp;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp < 0xDC00 && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                        p += 2;
                        uint32_t lo;
                        if (!hex4(lo)) return false;
                        if (lo >= 0xDC00 && lo < 0xE000) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        else { utf8(o, 0xFFFD); cp = lo; }
                    } else if (cp >= 0xD800 && cp < 0xE000) cp = 0xFFFD;
                    utf8(o, cp);
                    break;
                }
                default: return fail("bad escape");
            }
        }
        return fail("unterminated string");
    }
    bool value(Value& v) {
        ws();
        if (p >= end) return fail("unexpected end");
        if (++depth > 512) return fail("nested too deep");
        bool ok = true;
        const char c = *p;
        if (c == '{') {
            v.t = Value::Obj;
            ++p;
            ws();
            if (p < end && *p == '}') { ++p; --depth; return true; }
            for (;;) {
                ws();
                if (p >= end || *p != '"') return fail("expected a key");
                std::string k;
                if (!string(k)) return false;
                ws();
                if (p >= end || *p != ':') return fail("expected ':'");
                ++p;
                Value x;
                if (!value(x)) return false;
                bool dup = false;
                for (auto& kv : v.o) if (kv.first == k) { kv.second = std::move(x); dup = true; break; }
                if (!dup) v.o.emplace_back(std::move(k), std::move(x));
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; break; }
                return fail("expected ',' or '}'");
            }
        } else if (c == '[') {
            v.t = Value::Arr;
            ++p;
            ws();
            if (p < end && *p == ']') { ++p; --depth; return true; }
            for (;;) {
                Value x;
                if (!value(x)) return false;
                v.a.push_back(std::move(x));
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; break; }
                return fail("expected ',' or ']'");
            }
        } else if (c == '"') {
            v.t = Value::Str;
            ok = string(v.s);
        } else if (c == 't' && end - p >= 4 && !std::memcmp(p, "true", 4)) { v.t = Value::Bool; v.b = true; p += 4; }
        else if (c == 'f' && end - p >= 5 && !std::memcmp(p, "false", 5)) { v.t = Value::Bool; v.b = false; p += 5; }
        else if (c == 'n' && end - p >= 4 && !std::memcmp(p, "null", 4)) { v.t = Value::Null; p += 4; }
        else if (c == '-' || (c >= '0' && c <= '9')) {
            const char* q = p;
            if (*q == '-') ++q;
            if (q >= end || !(*q >= '0' && *q <= '9')) return fail("bad number");
            while (q < end && *q >= '0' && *q <= '9') ++q;
            if (q < end && *q == '.') { ++q; if (q >= end || !(*q >= '0' && *q <= '9')) return fail("bad number"); while (q < end && *q >= '0' && *q <= '9') ++q; }
            if (q < end && (*q == 'e' || *q == 'E')) {
                ++q;
                if (q < end && (*q == '+' || *q == '-')) ++q;
                if (q >= end || !(*q >= '0' && *q <= '9')) return fail("bad number");
                while (q < end && *q >= '0' && *q <= '9') ++q;
            }
            v.t = Value::Num;
            v.s.assign(p, q);
            p = q;
        } else return fail("unexpected character");
        --depth;
        return ok;
    }
};

// parse text into v; false (and err) on a syntax error or trailing garbage
inline bool parse(const std::string& text, Value& v, std::string* err = nullptr) {
    Parser ps{text.data(), text.data() + text.size(), {}};
    bool ok = ps.value(v);
    if (ok) { ps.ws(); if (ps.p != ps.end) { ok = false; ps.err = "trailing characters"; } }
    if (!ok && err) *err = ps.err + " at byte " + std::to_string(ps.p - text.data());
    return ok;
}

// ---- writing -------------------------------------------------------------------------------------------------------

// pretty: Python's json.dumps defaults (", " and ": "), the form chat templates print with `tojson`; ascii: \u escapes
// for everything past ASCII (OpenAI's own responses do not need it; off)
inline void escape(std::string& o, const std::string& s, bool ascii = false) {
    o += '"';
    static const char* hx = "0123456789abcdef";
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = (unsigned char) s[i];
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            case '\b': o += "\\b"; break;
            case '\f': o += "\\f"; break;
            default:
                if (c < 0x20) { o += "\\u00"; o += hx[c >> 4]; o += hx[c & 15]; }
                else if (c < 0x80) o += (char) c;
                else {
                    // one UTF-8 character, checked: a byte that does not start a whole, well-formed one becomes U+FFFD
                    // (a model can produce such bytes: Swift once gave a lone 0xBE 69%; JSON text must be UTF-8)
                    const int n = c >= 0xC2 && c <= 0xDF ? 1 : c >= 0xE0 && c <= 0xEF ? 2 : c >= 0xF0 && c <= 0xF4 ? 3 : -1;
                    bool ok = n > 0 && i + (size_t) n < s.size();
                    for (int k = 1; ok && k <= n; ++k) {
                        const unsigned char d = (unsigned char) s[i + k];
                        unsigned char lo = 0x80, hi = 0xBF;
                        if (k == 1) {
                            if (c == 0xE0) lo = 0xA0;
                            else if (c == 0xED) hi = 0x9F;
                            else if (c == 0xF0) lo = 0x90;
                            else if (c == 0xF4) hi = 0x8F;
                        }
                        ok = d >= lo && d <= hi;
                    }
                    auto u4 = [&](uint32_t u) { o += "\\u"; for (int sh = 12; sh >= 0; sh -= 4) o += hx[(u >> sh) & 15]; };
                    if (!ok) {
                        if (ascii) u4(0xFFFD);
                        else o += "\xEF\xBF\xBD";
                        break;
                    }
                    if (ascii) {
                        uint32_t cp = n == 3 ? c & 7 : n == 2 ? c & 15 : c & 31;
                        for (int k = 1; k <= n; ++k) cp = (cp << 6) | ((unsigned char) s[i + k] & 0x3F);
                        if (cp >= 0x10000) { cp -= 0x10000; u4(0xD800 + (cp >> 10)); u4(0xDC00 + (cp & 0x3FF)); }
                        else u4(cp);
                    } else o.append(s, i, (size_t) n + 1);
                    i += (size_t) n;
                }
        }
    }
    o += '"';
}

inline void write(std::string& o, const Value& v, bool pretty = false) {
    switch (v.t) {
        case Value::Null: o += "null"; break;
        case Value::Bool: o += v.b ? "true" : "false"; break;
        case Value::Num: o += v.s; break;
        case Value::Str: escape(o, v.s); break;
        case Value::Arr:
            o += '[';
            for (size_t i = 0; i < v.a.size(); ++i) { if (i) o += pretty ? ", " : ","; write(o, v.a[i], pretty); }
            o += ']';
            break;
        case Value::Obj:
            o += '{';
            for (size_t i = 0; i < v.o.size(); ++i) {
                if (i) o += pretty ? ", " : ",";
                escape(o, v.o[i].first);
                o += pretty ? ": " : ":";
                write(o, v.o[i].second, pretty);
            }
            o += '}';
            break;
    }
}
inline std::string dump(const Value& v, bool pretty = false) { std::string o; write(o, v, pretty); return o; }

}  // namespace js
