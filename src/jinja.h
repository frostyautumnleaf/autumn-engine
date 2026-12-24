// autumn-engine: Jinja2 for chat templates (--chat-template, --chat-template-file), written after the language's own
// rules (Jinja2 3.1 with the settings Hugging Face transformers renders chat templates with: trim_blocks, lstrip_blocks,
// loop controls, the `generation` block, tojson as json.dumps writes it, raise_exception, strftime_now).  No includes,
// imports, blocks or inheritance: a chat template is one file.
//
// Every string remembers which of its bytes are the template's own words and which came in with the request (Text): the
// tokenizer matches control tokens only in the former, so no message can write <|im_start|> into a prompt.
//
//     jinja::Template t(source);              // throws jinja::Error (line and words) when it cannot be read
//     jinja::Text out = t.render(vars);       // vars: a js::Value object; throws when the template fails or refuses
#pragma once
#include "json.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace jinja {

struct Error : std::runtime_error { using std::runtime_error::runtime_error; };

// ---- text with its origin ------------------------------------------------------------------------------------------

struct Text {
    std::string s;
    std::vector<std::pair<size_t, size_t>> own;   // the byte ranges that are the template's words, in order

    Text() = default;
    Text(std::string v, bool mine) : s(std::move(v)) { if (mine && !s.empty()) own.push_back({0, s.size()}); }
    bool all_own() const { return s.empty() || (own.size() == 1 && own[0].first == 0 && own[0].second == s.size()); }
    void add_own(size_t a, size_t b) {
        if (a >= b) return;
        if (!own.empty() && own.back().second == a) own.back().second = b;
        else own.push_back({a, b});
    }
    void add(const Text& o) {
        const size_t n = s.size();
        s += o.s;
        for (auto& r : o.own) add_own(n + r.first, n + r.second);
    }
    void add(const std::string& t, bool mine) {
        const size_t n = s.size();
        s += t;
        if (mine) add_own(n, s.size());
    }
    Text sub(size_t a, size_t n = std::string::npos) const {
        Text r;
        a = std::min(a, s.size());
        const size_t b = n == std::string::npos ? s.size() : std::min(s.size(), a + n);
        r.s = s.substr(a, b - a);
        for (auto& x : own) if (x.first < b && x.second > a) r.add_own(std::max(x.first, a) - a, std::min(x.second, b) - a);
        return r;
    }
};

// ---- values --------------------------------------------------------------------------------------------------------

struct Value;
struct Interp;
using List = std::vector<Value>;
using Args = std::vector<Value>;
using Kw = std::vector<std::pair<std::string, Value>>;
using Fn = std::function<Value(Interp&, Args&, Kw&)>;

struct Obj;
struct Value {
    enum T { Undef, None, Bool, Int, Float, Str, Lst, Tuple, Dict, Space, Func } t = Undef;
    bool b = false;
    long long i = 0;
    double f = 0;
    std::shared_ptr<Obj> o;   // Str, Lst, Tuple, Dict, Space, Func; Undef: its name

    static Value none() { Value v; v.t = None; return v; }
    static Value boolean(bool x) { Value v; v.t = Bool; v.b = x; return v; }
    static Value integer(long long x) { Value v; v.t = Int; v.i = x; return v; }
    static Value number(double x) { Value v; v.t = Float; v.f = x; return v; }
    static Value text(Text x);
    static Value str(std::string x, bool mine = true) { return text(Text(std::move(x), mine)); }
    static Value list(List x = {});
    static Value tuple(List x);
    static Value dict();
    static Value func(Fn f);
    static Value undef(const std::string& name);

    bool is_str() const { return t == Str; }
    bool is_num() const { return t == Int || t == Float || t == Bool; }
    bool is_int() const { return t == Int || t == Bool; }
    bool is_seq() const { return t == Lst || t == Tuple; }
    bool is_undef() const { return t == Undef; }
    double num() const { return t == Int ? (double) i : t == Bool ? (double) b : f; }
    long long as_int() const { return t == Bool ? (long long) b : i; }
    const Text& tx() const;
    const std::string& s() const { return tx().s; }
    List& l() const;
    std::vector<std::pair<Value, Value>>& d() const;
};
struct Obj {
    Text s;
    List l;
    std::vector<std::pair<Value, Value>> d;
    Fn fn;
    std::string name;   // Undef: what was not there; Func: a macro's name
    bool loop = false;  // Space: a loop variable
};
inline Value Value::text(Text x) { Value v; v.t = Str; v.o = std::make_shared<Obj>(); v.o->s = std::move(x); return v; }
inline Value Value::list(List x) { Value v; v.t = Lst; v.o = std::make_shared<Obj>(); v.o->l = std::move(x); return v; }
inline Value Value::tuple(List x) { Value v = list(std::move(x)); v.t = Tuple; return v; }
inline Value Value::dict() { Value v; v.t = Dict; v.o = std::make_shared<Obj>(); return v; }
inline Value Value::func(Fn f) { Value v; v.t = Func; v.o = std::make_shared<Obj>(); v.o->fn = std::move(f); return v; }
inline Value Value::undef(const std::string& name) { Value v; v.o = std::make_shared<Obj>(); v.o->name = name; return v; }
inline const Text& Value::tx() const { return o->s; }
inline List& Value::l() const { return o->l; }
inline std::vector<std::pair<Value, Value>>& Value::d() const { return o->d; }

inline const char* type_name(const Value& v) {
    static const char* n[] = {"undefined", "None", "bool", "int", "float", "str", "list", "tuple", "dict", "namespace", "function"};
    return n[v.t];
}

// a request's JSON as values (its strings are not the template's words)
inline Value from_json(const js::Value& j, bool mine = false) {
    switch (j.t) {
        case js::Value::Null: return Value::none();
        case js::Value::Bool: return Value::boolean(j.b);
        case js::Value::Num:
            if (j.s.find_first_of(".eE") == std::string::npos && j.s.size() < 19) return Value::integer(std::strtoll(j.s.c_str(), nullptr, 10));
            return Value::number(std::strtod(j.s.c_str(), nullptr));
        case js::Value::Str: return Value::str(j.s, mine);
        case js::Value::Arr: {
            Value v = Value::list();
            for (auto& x : j.a) v.l().push_back(from_json(x, mine));
            return v;
        }
        case js::Value::Obj: {
            Value v = Value::dict();
            for (auto& kv : j.o) v.d().push_back({Value::str(kv.first, mine), from_json(kv.second, mine)});
            return v;
        }
    }
    return Value();
}

// ---- characters (positions and lengths of strings count them, not bytes) -------------------------------------------

inline bool cont(char c) { return ((unsigned char) c & 0xC0) == 0x80; }
inline size_t chars(const std::string& s) { size_t n = 0; for (char c : s) n += !cont(c); return n; }
inline size_t byte_at(const std::string& s, size_t k) {   // where character k begins
    size_t i = 0;
    while (i < s.size() && k > 0) { ++i; while (i < s.size() && cont(s[i])) ++i; --k; }
    return i;
}
// Python's str.strip(): the ASCII spaces and the Unicode ones that occur (bytes of the character at i, 0: none)
inline size_t space_len(const std::string& s, size_t i) {
    const unsigned char c = (unsigned char) s[i];
    if (c == ' ' || (c >= 9 && c <= 13) || (c >= 0x1c && c <= 0x1f)) return 1;
    if (c == 0xC2 && i + 1 < s.size() && ((unsigned char) s[i + 1] == 0x85 || (unsigned char) s[i + 1] == 0xA0)) return 2;
    if (i + 2 < s.size()) {
        const unsigned v = (unsigned) c << 16 | (unsigned) (unsigned char) s[i + 1] << 8 | (unsigned char) s[i + 2];
        if ((v >= 0xE28080 && v <= 0xE2808A) || v == 0xE280A8 || v == 0xE280A9 || v == 0xE280AF || v == 0xE2819F || v == 0xE38080 || v == 0xE19A80) return 3;
    }
    return 0;
}
inline Text strip(const Text& x, const std::string* set, bool left, bool right) {
    const std::string& s = x.s;
    auto in = [&](size_t i, size_t n) { return n > 0 && set->find(s.substr(i, n)) != std::string::npos; };
    size_t a = 0, b = s.size();
    auto len = [&](size_t i) { size_t n = 1; while (i + n < s.size() && cont(s[i + n])) ++n; return n; };
    if (left)
        while (a < b) {
            const size_t n = set ? (in(a, len(a)) ? len(a) : 0) : space_len(s, a);
            if (!n) break;
            a += n;
        }
    if (right)
        while (b > a) {
            size_t i = b - 1;
            while (i > a && cont(s[i])) --i;
            const size_t n = set ? (in(i, b - i) ? b - i : 0) : space_len(s, i);
            if (n != b - i) break;
            b = i;
        }
    return x.sub(a, b - a);
}

// ---- as text -------------------------------------------------------------------------------------------------------

inline std::string float_text(double v) {   // Python's repr
    if (std::isnan(v)) return "nan";
    if (std::isinf(v)) return v < 0 ? "-inf" : "inf";
    char b[64];
    int p = 1;
    for (; p <= 17; ++p) { std::snprintf(b, sizeof b, "%.*e", p - 1, v); if (std::strtod(b, nullptr) == v) break; }
    const int e = std::atoi(std::strchr(b, 'e') + 1);
    if (v != 0 && (e < -4 || e >= 16)) {
        std::string m(b, std::strchr(b, 'e'));
        char x[16];
        std::snprintf(x, sizeof x, "e%c%02d", e < 0 ? '-' : '+', std::abs(e));
        return m + x;
    }
    std::snprintf(b, sizeof b, "%.*f", std::max(1, p - 1 - e), v);
    return b;
}
inline std::string repr_str(const std::string& s) {
    const char q = s.find('\'') != std::string::npos && s.find('"') == std::string::npos ? '"' : '\'';
    std::string r(1, q);
    for (char c : s) {
        if (c == q || c == '\\') { r += '\\'; r += c; }
        else if (c == '\n') r += "\\n";
        else if (c == '\r') r += "\\r";
        else if (c == '\t') r += "\\t";
        else if ((unsigned char) c < 0x20 || c == 0x7f) { char b[8]; std::snprintf(b, sizeof b, "\\x%02x", (unsigned char) c); r += b; }
        else r += c;
    }
    return r + q;
}
inline void repr_to(const Value& v, Text& r, int depth = 0);
inline Text to_text(const Value& v) {
    if (v.t == Value::Str) return v.tx();
    if (v.is_undef()) return Text();
    Text r;
    repr_to(v, r);
    return r;
}
inline void repr_to(const Value& v, Text& r, int depth) {
    if (depth > 200) throw Error("a value nested too deeply");
    switch (v.t) {
        case Value::Undef: r.add("Undefined", true); break;
        case Value::None: r.add("None", true); break;
        case Value::Bool: r.add(v.b ? "True" : "False", true); break;
        case Value::Int: r.add(std::to_string(v.i), true); break;
        case Value::Float: r.add(float_text(v.f), true); break;
        case Value::Str: r.add(repr_str(v.s()), v.tx().all_own()); break;
        case Value::Lst: case Value::Tuple: {
            r.add(v.t == Value::Lst ? "[" : "(", true);
            for (size_t i = 0; i < v.l().size(); ++i) { if (i) r.add(", ", true); repr_to(v.l()[i], r, depth + 1); }
            r.add(v.t == Value::Lst ? "]" : v.l().size() == 1 ? ",)" : ")", true);
            break;
        }
        case Value::Dict: {
            r.add("{", true);
            bool first = true;
            for (auto& kv : v.d()) { if (!first) r.add(", ", true); first = false; repr_to(kv.first, r, depth + 1); r.add(": ", true); repr_to(kv.second, r, depth + 1); }
            r.add("}", true);
            break;
        }
        case Value::Space: r.add("<namespace>", true); break;
        case Value::Func: r.add("<function>", true); break;
    }
}

// json.dumps
struct JsonStyle { int indent = -1; bool ascii = false, sort = false; std::string item = ", ", key = ": "; };
inline void json_str(const std::string& s, bool ascii, std::string& r) {
    r += '"';
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = (unsigned char) s[i];
        char b[16];
        if (c == '"') r += "\\\"";
        else if (c == '\\') r += "\\\\";
        else if (c == '\n') r += "\\n";
        else if (c == '\r') r += "\\r";
        else if (c == '\t') r += "\\t";
        else if (c == '\b') r += "\\b";
        else if (c == '\f') r += "\\f";
        else if (c < 0x20) { std::snprintf(b, sizeof b, "\\u%04x", c); r += b; }
        else if (c < 0x80 || !ascii) { if (c == 0x7f && ascii) r += "\\u007f"; else r += (char) c; }
        else {
            const int n = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : 2;
            uint32_t cp = c & (0xFF >> (n + 1));
            for (int k = 1; k < n && i + k < s.size(); ++k) cp = cp << 6 | ((unsigned char) s[i + k] & 0x3F);
            i += n - 1;
            if (cp >= 0x10000) { cp -= 0x10000; std::snprintf(b, sizeof b, "\\u%04x\\u%04x", 0xD800 + (cp >> 10), 0xDC00 + (cp & 0x3FF)); }
            else std::snprintf(b, sizeof b, "\\u%04x", cp);
            r += b;
        }
    }
    r += '"';
}
inline void to_json(const Value& v, const JsonStyle& st, int level, std::string& r, bool& own) {
    if (level > 200) throw Error("tojson: a value nested too deeply");
    auto nl = [&](int l) { if (st.indent >= 0) { r += '\n'; r.append((size_t) st.indent * l, ' '); } };
    switch (v.t) {
        case Value::Undef: throw Error("tojson: Object of type Undefined is not JSON serializable" + (v.o && !v.o->name.empty() ? " ('" + v.o->name + "' is undefined)" : ""));
        case Value::None: r += "null"; break;
        case Value::Bool: r += v.b ? "true" : "false"; break;
        case Value::Int: r += std::to_string(v.i); break;
        case Value::Float: r += std::isnan(v.f) ? "NaN" : std::isinf(v.f) ? (v.f < 0 ? "-Infinity" : "Infinity") : float_text(v.f); break;
        case Value::Str: json_str(v.s(), st.ascii, r); own &= v.tx().all_own(); break;
        case Value::Lst: case Value::Tuple:
            if (v.l().empty()) { r += "[]"; break; }
            r += '[';
            for (size_t i = 0; i < v.l().size(); ++i) { if (i) r += st.item; nl(level + 1); to_json(v.l()[i], st, level + 1, r, own); }
            nl(level);
            r += ']';
            break;
        case Value::Dict: {
            if (v.d().empty()) { r += "{}"; break; }
            r += '{';
            std::vector<const std::pair<Value, Value>*> ks;
            for (auto& kv : v.d()) ks.push_back(&kv);
            if (st.sort) std::stable_sort(ks.begin(), ks.end(), [](auto* a, auto* b) { return to_text(a->first).s < to_text(b->first).s; });
            for (size_t i = 0; i < ks.size(); ++i) {
                if (i) r += st.item;
                nl(level + 1);
                const Value& k = ks[i]->first;
                if (k.t == Value::Str) { json_str(k.s(), st.ascii, r); own &= k.tx().all_own(); }
                else { r += '"'; to_json(k, st, level + 1, r, own); r += '"'; }
                r += st.key;
                to_json(ks[i]->second, st, level + 1, r, own);
            }
            nl(level);
            r += '}';
            break;
        }
        case Value::Space: case Value::Func: throw Error(std::string("tojson: Object of type ") + type_name(v) + " is not JSON serializable");
    }
}

// ---- comparing -----------------------------------------------------------------------------------------------------

inline bool truthy(const Value& v) {
    switch (v.t) {
        case Value::Undef: case Value::None: return false;
        case Value::Bool: return v.b;
        case Value::Int: return v.i != 0;
        case Value::Float: return v.f != 0;
        case Value::Str: return !v.s().empty();
        case Value::Lst: case Value::Tuple: return !v.l().empty();
        case Value::Dict: return !v.d().empty();
        default: return true;
    }
}
inline bool equal(const Value& a, const Value& b) {
    if (a.is_num() && b.is_num()) return a.is_int() && b.is_int() ? a.as_int() == b.as_int() : a.num() == b.num();
    if (a.t != b.t) return false;
    switch (a.t) {
        case Value::Undef: case Value::None: return true;
        case Value::Str: return a.s() == b.s();
        case Value::Lst: case Value::Tuple:
            if (a.l().size() != b.l().size()) return false;
            for (size_t i = 0; i < a.l().size(); ++i) if (!equal(a.l()[i], b.l()[i])) return false;
            return true;
        case Value::Dict:
            if (a.d().size() != b.d().size()) return false;
            for (auto& x : a.d()) {
                bool ok = false;
                for (auto& y : b.d()) if (equal(x.first, y.first)) { ok = equal(x.second, y.second); break; }
                if (!ok) return false;
            }
            return true;
        default: return a.o == b.o;
    }
}
inline int order(const Value& a, const Value& b) {   // <0, 0, >0
    if (a.is_num() && b.is_num()) return a.num() < b.num() ? -1 : a.num() > b.num();
    if (a.is_str() && b.is_str()) { const int c = a.s().compare(b.s()); return c < 0 ? -1 : c > 0; }
    if (a.is_seq() && a.t == b.t) {
        for (size_t i = 0; i < a.l().size() && i < b.l().size(); ++i) if (!equal(a.l()[i], b.l()[i])) return order(a.l()[i], b.l()[i]);
        return a.l().size() < b.l().size() ? -1 : a.l().size() > b.l().size();
    }
    throw Error(std::string("'<' and '>' do not compare ") + type_name(a) + " with " + type_name(b));
}
inline const Value* lookup(const Value& dict, const Value& key) {
    for (auto& kv : dict.d()) if (equal(kv.first, key)) return &kv.second;
    return nullptr;
}
inline const Value* lookup(const Value& dict, const std::string& key) {
    for (auto& kv : dict.d()) if (kv.first.is_str() && kv.first.s() == key) return &kv.second;
    return nullptr;
}
inline void put(const Value& dict, const Value& key, Value v) {
    for (auto& kv : dict.d()) if (equal(kv.first, key)) { kv.second = std::move(v); return; }
    dict.d().push_back({key, std::move(v)});
}
inline bool contains(const Value& where, const Value& x) {
    if (where.is_str()) {
        if (!x.is_str()) throw Error(std::string("'in <string>' requires string as left operand, not ") + type_name(x));
        return where.s().find(x.s()) != std::string::npos;
    }
    if (where.is_seq()) { for (auto& y : where.l()) if (equal(x, y)) return true; return false; }
    if (where.t == Value::Dict) return lookup(where, x) != nullptr;
    if (where.is_undef()) return false;
    throw Error(std::string("argument of type '") + type_name(where) + "' is not iterable");
}

// ---- tokens --------------------------------------------------------------------------------------------------------

struct Tok {
    enum K { Data, VarBegin, VarEnd, BlockBegin, BlockEnd, Name, StrLit, IntLit, FloatLit, Op, Eof } k = Eof;
    std::string s;
    int line = 1;
};

struct Lexer {
    const std::string src;
    std::vector<Tok> out;
    size_t p = 0;
    int line = 1;

    static std::string norm(const std::string& s) {   // one kind of line end; the last one is not of the text
        std::string r;
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] == '\r') { r += '\n'; if (i + 1 < s.size() && s[i + 1] == '\n') ++i; }
            else r += s[i];
        }
        if (!r.empty() && r.back() == '\n') r.pop_back();
        return r;
    }
    explicit Lexer(const std::string& s) : src(norm(s)) { run(); }
    [[noreturn]] void fail(const std::string& m, int at = 0) const { throw Error("line " + std::to_string(at ? at : line) + ": " + m); }
    void push(Tok::K k, std::string s = "") { Tok t; t.k = k; t.s = std::move(s); t.line = line; out.push_back(std::move(t)); }
    static bool sp(char c) { return c == ' ' || (c >= 9 && c <= 13); }
    void count(size_t a, size_t b) { for (; a < b && a < src.size(); ++a) line += src[a] == '\n'; }
    void to(size_t b) { count(p, b); p = b; }

    // the text before a tag at `tag`: its white space as the tag's sign says; block: lstrip_blocks applies
    void data(size_t from, size_t tag, char sign, bool block, bool line_starting) {
        std::string t = src.substr(from, tag - from);
        if (sign == '-') while (!t.empty() && sp(t.back())) t.pop_back();
        else if (sign != '+' && block) {
            const size_t nl = t.rfind('\n'), l = nl == std::string::npos ? 0 : nl + 1;
            if ((l > 0 || line_starting) && std::all_of(t.begin() + l, t.end(), sp)) t.resize(l);
        }
        if (!t.empty()) push(Tok::Data, t);
    }
    // behind the end of a tag at `at` (after its sign and its two characters)
    size_t after(size_t at, char sign, bool block) const {
        if (sign == '-') while (at < src.size() && sp(src[at])) ++at;
        else if (sign != '+' && block && at < src.size() && src[at] == '\n') ++at;
        return at;
    }
    // {% raw %} / {% endraw %} at q: where it ends (its inner end), 0: it is not one
    size_t word_tag(size_t q, const char* word, char& sign, char& end_sign) const {
        size_t i = q + 2;
        sign = i < src.size() && (src[i] == '-' || src[i] == '+') ? src[i++] : 0;
        while (i < src.size() && sp(src[i])) ++i;
        const size_t n = std::strlen(word);
        if (src.compare(i, n, word) != 0) return 0;
        i += n;
        while (i < src.size() && sp(src[i])) ++i;
        end_sign = i < src.size() && (src[i] == '-' || src[i] == '+') ? src[i++] : 0;
        return src.compare(i, 2, "%}") == 0 ? i + 2 : 0;
    }
    void run() {
        bool starting = true;   // the tag before ended with a line end
        for (;;) {
            size_t q = p;
            while (q < src.size() && !(src[q] == '{' && q + 1 < src.size() && (src[q + 1] == '{' || src[q + 1] == '%' || src[q + 1] == '#'))) ++q;
            if (q >= src.size()) { if (p < src.size()) push(Tok::Data, src.substr(p)); to(src.size()); break; }
            const char kind = src[q + 1];
            char sign = q + 2 < src.size() && (src[q + 2] == '-' || src[q + 2] == '+') ? src[q + 2] : 0;
            if (kind == '{' && sign == '+') sign = 0;
            data(p, q, sign, kind != '{', starting);
            to(q);
            if (kind == '#') {
                const size_t e = src.find("#}", q + 2 + (sign ? 1 : 0));
                if (e == std::string::npos) fail("a comment that is not closed");
                const char es = e > q + 2 && (src[e - 1] == '-' || src[e - 1] == '+') ? src[e - 1] : 0;
                to(after(e + 2, es, true));
            } else if (kind == '%') {
                char s1, s2;
                if (const size_t in = word_tag(q, "raw", s1, s2)) {
                    const size_t from = after(in, s2, true);
                    const int at = line;
                    size_t e = from;
                    char e1 = 0, e2 = 0;
                    size_t end = 0;
                    for (;; ++e) {
                        e = src.find("{%", e);
                        if (e == std::string::npos) fail("{% raw %} is not closed", at);
                        if ((end = word_tag(e, "endraw", e1, e2))) break;
                    }
                    data(from, e, e1, true, from > 0 && src[from - 1] == '\n');
                    to(after(end, e2, true));
                } else {
                    push(Tok::BlockBegin);
                    p = q + 2 + (sign ? 1 : 0);
                    inside("%}", true);
                }
            } else {
                push(Tok::VarBegin);
                p = q + 2 + (sign ? 1 : 0);
                inside("}}", false);
            }
            starting = p > 0 && src[p - 1] == '\n';
        }
        push(Tok::Eof);
    }
    void inside(const char* close, bool block) {
        const int began = line;
        std::string open;
        for (;;) {
            while (p < src.size() && sp(src[p])) { line += src[p] == '\n'; ++p; }
            if (p >= src.size()) fail(std::string("a tag that is not closed with ") + close, began);
            if (open.empty()) {
                const char sign = (src[p] == '-' || (block && src[p] == '+')) && src.compare(p + 1, 2, close) == 0 ? src[p] : 0;
                if (sign || src.compare(p, 2, close) == 0) {
                    push(block ? Tok::BlockEnd : Tok::VarEnd);
                    to(after(p + (sign ? 3 : 2), sign, block));
                    return;
                }
            }
            const char c = src[p];
            if (std::isalpha((unsigned char) c) || c == '_' || (unsigned char) c >= 0x80) {
                size_t e = p;
                while (e < src.size() && (std::isalnum((unsigned char) src[e]) || src[e] == '_' || (unsigned char) src[e] >= 0x80)) ++e;
                push(Tok::Name, src.substr(p, e - p));
                p = e;
            } else if (std::isdigit((unsigned char) c)) {
                std::string n;
                bool fl = false;
                size_t e = p;
                while (e < src.size() && (std::isdigit((unsigned char) src[e]) || src[e] == '_')) { if (src[e] != '_') n += src[e]; ++e; }
                if (e + 1 < src.size() && src[e] == '.' && std::isdigit((unsigned char) src[e + 1])) {
                    fl = true;
                    n += src[e++];
                    while (e < src.size() && (std::isdigit((unsigned char) src[e]) || src[e] == '_')) { if (src[e] != '_') n += src[e]; ++e; }
                }
                if (e < src.size() && (src[e] == 'e' || src[e] == 'E')) {
                    size_t x = e + 1;
                    if (x < src.size() && (src[x] == '+' || src[x] == '-')) ++x;
                    if (x < src.size() && std::isdigit((unsigned char) src[x])) {
                        while (x < src.size() && std::isdigit((unsigned char) src[x])) ++x;
                        n += src.substr(e, x - e);
                        e = x;
                        fl = true;
                    }
                }
                push(fl ? Tok::FloatLit : Tok::IntLit, n);
                p = e;
            } else if (c == '\'' || c == '"') {
                std::string v;
                size_t i = p + 1;
                const int at = line;
                for (; i < src.size() && src[i] != c; ++i) {
                    line += src[i] == '\n';
                    if (src[i] != '\\' || i + 1 >= src.size()) { v += src[i]; continue; }
                    const char x = src[++i];
                    auto hex = [&](int n) {
                        uint32_t cp = 0;
                        for (int k = 0; k < n; ++k) {
                            const char h = i + 1 < src.size() ? src[i + 1] : 0;
                            if (!std::isxdigit((unsigned char) h)) fail("a \\" + std::string(1, x) + " escape that is cut short");
                            cp = cp * 16 + (uint32_t) (std::isdigit((unsigned char) h) ? h - '0' : (h | 32) - 'a' + 10);
                            ++i;
                        }
                        js::Parser::utf8(v, cp);
                    };
                    switch (x) {
                        case 'n': v += '\n'; break;
                        case 't': v += '\t'; break;
                        case 'r': v += '\r'; break;
                        case 'b': v += '\b'; break;
                        case 'f': v += '\f'; break;
                        case 'v': v += '\v'; break;
                        case 'a': v += '\a'; break;
                        case '0': v += '\0'; break;
                        case '\\': case '\'': case '"': v += x; break;
                        case '\n': ++line; break;
                        case 'x': hex(2); break;
                        case 'u': hex(4); break;
                        case 'U': hex(8); break;
                        default: v += '\\'; v += x;
                    }
                }
                if (i >= src.size()) fail("a string that is not closed", at);
                push(Tok::StrLit, v);
                p = i + 1;
            } else {
                static const char* two[] = {"**", "//", "==", "!=", "<=", ">="};
                std::string op(1, c);
                for (auto* t : two) if (src.compare(p, 2, t) == 0) op = t;
                if (op.size() == 1 && !std::strchr("+-*/%~<>=()[]{}.,:|;", c)) fail(std::string("unexpected character '") + c + "'");
                if (c == '(' || c == '[' || c == '{') open += c == '(' ? ')' : c == '[' ? ']' : '}';
                if (c == ')' || c == ']' || c == '}') {
                    if (open.empty() || open.back() != c) fail(std::string("unexpected '") + c + "'");
                    open.pop_back();
                }
                push(Tok::Op, op);
                p += op.size();
            }
        }
    }
};

// ---- the tree ------------------------------------------------------------------------------------------------------

struct Node;
using P = std::shared_ptr<Node>;
struct Node {
    enum K {
        // expressions
        Lit, NameX, ListX, TupleX, DictX, Attr, Item, Slice, Call, Filter, Test, Not, Neg, Pos, Bin, Cmp, And, Or, Cond, Concat,
        // statements
        Body, Output, If, For, Set, SetBlock, Macro, CallBlock, FilterBlock, With, Break, Continue, Do
    } k;
    int line = 0;
    std::string s;            // a name, an operator, literal text
    Value v;                  // Lit
    std::vector<P> a;         // children
    std::vector<std::pair<std::string, P>> kw;   // named arguments; Macro: its parameters (default or null)
    std::vector<std::string> ops;                // Cmp
    P body, other, cond;      // For, If
    bool flag = false;        // Test: negated
};

struct Parser {
    std::vector<Tok> t;
    size_t p = 0;
    std::set<std::string> filters, tests;

    [[noreturn]] void fail(const std::string& m) const { throw Error("line " + std::to_string(t[p].line) + ": " + m); }
    const Tok& cur() const { return t[p]; }
    bool op(const char* s) const { return t[p].k == Tok::Op && t[p].s == s; }
    bool name(const char* s) const { return t[p].k == Tok::Name && t[p].s == s; }
    bool take_op(const char* s) { if (!op(s)) return false; ++p; return true; }
    bool take_name(const char* s) { if (!name(s)) return false; ++p; return true; }
    std::string shown() const {
        switch (cur().k) {
            case Tok::VarEnd: return "}}";
            case Tok::BlockEnd: return "%}";
            case Tok::Eof: return "the end of the template";
            default: return "'" + cur().s + "'";
        }
    }
    void want_op(const char* s) { if (!take_op(s)) fail(std::string("expected '") + s + "', got " + shown()); }
    std::string want_name() { if (cur().k != Tok::Name) fail("expected a name, got " + shown()); return t[p++].s; }
    P node(Node::K k) const { P n = std::make_shared<Node>(); n->k = k; n->line = t[p].line; return n; }

    // -- expressions
    P expr(bool cond = true) {
        if (!cond) return or_();
        P e = or_();
        while (name("if")) {
            P n = node(Node::Cond);
            ++p;
            P c = or_();
            P other = take_name("else") ? expr() : nullptr;
            n->a = {c, e, other};
            e = n;
        }
        return e;
    }
    P or_() { P l = and_(); while (name("or")) { P n = node(Node::Or); ++p; n->a = {l, and_()}; l = n; } return l; }
    P and_() { P l = not_(); while (name("and")) { P n = node(Node::And); ++p; n->a = {l, not_()}; l = n; } return l; }
    P not_() { if (name("not")) { P n = node(Node::Not); ++p; n->a = {not_()}; return n; } return cmp(); }
    P cmp() {
        P l = sum(), n;
        for (;;) {
            std::string o;
            if (cur().k == Tok::Op && (cur().s == "==" || cur().s == "!=" || cur().s == "<" || cur().s == ">" || cur().s == "<=" || cur().s == ">=")) { o = cur().s; ++p; }
            else if (name("in")) { o = "in"; ++p; }
            else if (name("not") && t[p + 1].k == Tok::Name && t[p + 1].s == "in") { o = "not in"; p += 2; }
            else break;
            if (!n) { n = node(Node::Cmp); n->a = {l}; }
            n->ops.push_back(o);
            n->a.push_back(sum());
        }
        return n ? n : l;
    }
    P bin(P l, P (Parser::*next)()) { P n = node(Node::Bin); n->s = cur().s; ++p; n->a = {l, (this->*next)()}; return n; }
    P sum() { P l = concat(); while (op("+") || op("-")) l = bin(l, &Parser::concat); return l; }
    P concat() {
        P l = mul();
        if (!op("~")) return l;
        P n = node(Node::Concat);
        n->a = {l};
        while (take_op("~")) n->a.push_back(mul());
        return n;
    }
    P mul() { P l = pow(); while (op("*") || op("/") || op("//") || op("%")) l = bin(l, &Parser::pow); return l; }
    P unary_f() { return unary(true); }
    P pow() { P l = unary(true); while (op("**")) l = bin(l, &Parser::unary_f); return l; }
    P unary(bool filt) {
        P e;
        if (op("-") || op("+")) { P n = node(op("-") ? Node::Neg : Node::Pos); ++p; n->a = {unary(false)}; e = n; }
        else e = postfix(primary());
        return filt ? filtered(e) : e;
    }
    P lit(Value v) const { P n = node(Node::Lit); n->v = std::move(v); return n; }
    P primary() {
        const Tok& c = cur();
        if (c.k == Tok::Name) {
            if (c.s == "true" || c.s == "True") { P n = lit(Value::boolean(true)); ++p; return n; }
            if (c.s == "false" || c.s == "False") { P n = lit(Value::boolean(false)); ++p; return n; }
            if (c.s == "none" || c.s == "None") { P n = lit(Value::none()); ++p; return n; }
            P n = node(Node::NameX);
            n->s = c.s;
            ++p;
            return n;
        }
        if (c.k == Tok::StrLit) {
            std::string s;
            P n = node(Node::Lit);
            while (cur().k == Tok::StrLit) s += t[p++].s;
            n->v = Value::str(s);
            return n;
        }
        if (c.k == Tok::IntLit) { P n = lit(Value::integer(std::strtoll(c.s.c_str(), nullptr, 10))); ++p; return n; }
        if (c.k == Tok::FloatLit) { P n = lit(Value::number(std::strtod(c.s.c_str(), nullptr))); ++p; return n; }
        if (op("(")) { ++p; P e = tuple(true, true); want_op(")"); return e; }
        if (op("[")) {
            P n = node(Node::ListX);
            ++p;
            while (!op("]")) { n->a.push_back(expr()); if (!take_op(",")) break; }
            want_op("]");
            return n;
        }
        if (op("{")) {
            P n = node(Node::DictX);
            ++p;
            while (!op("}")) { n->a.push_back(expr()); want_op(":"); n->a.push_back(expr()); if (!take_op(",")) break; }
            want_op("}");
            return n;
        }
        fail("unexpected " + shown());
    }
    bool tuple_end() const { return cur().k == Tok::VarEnd || cur().k == Tok::BlockEnd || op(")") || op("=") || name("in") || name("if") || name("recursive"); }
    P tuple(bool cond, bool paren = false) {   // a value, or several with commas
        P n = node(Node::TupleX);
        bool comma = false;
        while (!(paren ? op(")") : tuple_end())) {
            n->a.push_back(expr(cond));
            if (!take_op(",")) break;
            comma = true;
        }
        if (!comma) {
            if (n->a.empty() && !paren) fail("expected a value, got " + shown());
            if (n->a.size() == 1) return n->a[0];
        }
        return n;
    }
    void arguments(P n) {   // after the opening parenthesis
        while (!op(")")) {
            if (op("*") || op("**")) {   // f(*list, **mapping): kept among the named ones, by names no argument has
                const std::string k = cur().s;
                ++p;
                n->kw.push_back({k, expr()});
            } else if (cur().k == Tok::Name && t[p + 1].k == Tok::Op && t[p + 1].s == "=") {
                const std::string k = cur().s;
                p += 2;
                n->kw.push_back({k, expr()});
            } else {
                if (!n->kw.empty()) fail("a positional argument after a named or * one");
                n->a.push_back(expr());
            }
            if (!take_op(",")) break;
        }
        want_op(")");
    }
    P postfix(P e) {
        for (;;) {
            if (op(".")) {
                P n = node(Node::Attr);
                ++p;
                n->a = {e};
                if (cur().k == Tok::IntLit) { n->k = Node::Item; n->a.push_back(lit(Value::integer(std::atoll(cur().s.c_str())))); ++p; }
                else n->s = want_name();
                e = n;
            } else if (op("[")) {
                P n = node(Node::Item);
                ++p;
                P x[3];
                int i = 0;
                bool slice = false;
                while (!op("]")) {
                    if (take_op(":")) { slice = true; if (++i > 2) fail("a slice has at most three parts"); continue; }
                    if (x[i]) fail("expected ']', got " + shown());
                    x[i] = expr();
                }
                want_op("]");
                if (slice) { n->k = Node::Slice; n->a = {e, x[0], x[1], x[2]}; }
                else { if (!x[0]) fail("an empty subscript"); n->a = {e, x[0]}; }
                e = n;
            } else if (op("(")) e = call(e);
            else return e;
        }
    }
    P call(P e) { P n = node(Node::Call); ++p; n->a = {e}; arguments(n); return n; }
    P filter_after_pipe(P e) {
        P n = node(Node::Filter);
        n->s = want_name();
        if (!filters.count(n->s)) { --p; fail("no filter named '" + n->s + "'"); }
        n->a = {e};
        if (take_op("(")) arguments(n);
        return n;
    }
    P filtered(P e) {
        for (;;) {
            if (take_op("|")) e = filter_after_pipe(e);
            else if (name("is")) {
                P n = node(Node::Test);
                ++p;
                n->flag = take_name("not");
                if (op("==")) { n->s = "eq"; ++p; --p; fail("write == without 'is'"); }
                n->s = want_name();
                if (!tests.count(n->s)) { --p; fail("no test named '" + n->s + "'"); }
                n->a = {e};
                if (take_op("(")) arguments(n);
                else if ((cur().k == Tok::Name && !name("else") && !name("or") && !name("and") && !name("if") && !name("in") && !name("not") && !name("is") && !name("recursive")) ||
                         cur().k == Tok::StrLit || cur().k == Tok::IntLit || cur().k == Tok::FloatLit || op("[") || op("{"))
                    n->a.push_back(postfix(primary()));
                e = n;
            } else if (op("(")) e = call(e);
            else return e;
        }
    }

    // -- statements
    void block_end() { if (cur().k != Tok::BlockEnd) fail("expected '%}', got " + shown()); ++p; }
    // the statements up to one of the closing words, which is left to read
    P body(const std::vector<const char*>& until, const char* what, int at) {
        P b = node(Node::Body);
        for (;;) {
            const Tok& c = cur();
            if (c.k == Tok::Eof) { if (until.empty()) return b; throw Error("line " + std::to_string(at) + ": {% " + what + " %} is not closed"); }
            if (c.k == Tok::Data) { P n = node(Node::Output); n->a = {lit(Value::str(c.s))}; ++p; b->a.push_back(n); continue; }
            if (c.k == Tok::VarBegin) {
                P n = node(Node::Output);
                ++p;
                n->a = {tuple(true)};
                if (cur().k != Tok::VarEnd) fail("expected '}}', got " + shown());
                ++p;
                b->a.push_back(n);
                continue;
            }
            if (c.k != Tok::BlockBegin) fail("unexpected " + shown());
            for (auto* u : until) if (t[p + 1].k == Tok::Name && t[p + 1].s == u) { ++p; return b; }
            ++p;
            statement(b);
        }
    }
    P target() {   // what a for or a set gives a value to
        P n = node(Node::TupleX);
        const bool par = take_op("(");
        bool comma = false;
        for (;;) {
            P x = op("(") ? target() : node(Node::NameX);
            if (x->k == Node::NameX) {
                x->s = want_name();
                if (op(".")) { ++p; P a = node(Node::Attr); a->a = {x}; a->s = want_name(); x = a; }
            }
            n->a.push_back(x);
            if (!take_op(",")) break;
            comma = true;
            if (op(")") || name("in") || op("=")) break;
        }
        if (par) want_op(")");
        return comma ? n : n->a[0];
    }
    void statement(P b) {
        const int at = cur().line;
        const std::string w = want_name();
        P n = node(Node::Body);
        n->line = at;
        if (w == "if") {
            n->k = Node::If;
            P cur_if = n;
            cur_if->cond = tuple(true);
            block_end();
            for (;;) {
                cur_if->body = body({"elif", "else", "endif"}, "if", at);
                const std::string e = want_name();
                if (e == "elif") {
                    P x = node(Node::If);
                    x->cond = tuple(true);
                    block_end();
                    cur_if->other = x;
                    cur_if = x;
                } else if (e == "else") {
                    block_end();
                    cur_if->other = body({"endif"}, "if", at);
                    ++p;
                    block_end();
                    break;
                } else { block_end(); break; }
            }
        } else if (w == "for") {
            n->k = Node::For;
            n->a = {target()};
            if (!take_name("in")) fail("expected 'in', got " + shown());
            n->a.push_back(tuple(false));
            if (take_name("if")) n->cond = expr();
            if (name("recursive")) fail("a recursive loop is not supported");
            block_end();
            n->body = body({"else", "endfor"}, "for", at);
            if (want_name() == "else") { block_end(); n->other = body({"endfor"}, "for", at); ++p; }
            block_end();
        } else if (w == "set") {
            n->k = Node::Set;
            P to = target();
            if (take_op("=")) { n->a = {to, tuple(true)}; block_end(); }
            else {
                n->k = Node::SetBlock;
                P f;
                while (take_op("|")) f = filter_after_pipe(f);
                block_end();
                n->a = {to, f};
                n->body = body({"endset"}, "set", at);
                ++p;
                block_end();
            }
        } else if (w == "macro" || w == "call") {
            const bool mac = w == "macro";
            n->k = mac ? Node::Macro : Node::CallBlock;
            if (mac) n->s = want_name();
            if (mac || op("(")) {
                want_op("(");
                while (!op(")")) {
                    const std::string k = want_name();
                    n->kw.push_back({k, take_op("=") ? expr() : nullptr});
                    if (!take_op(",")) break;
                }
                want_op(")");
            }
            if (!mac) { P c = postfix(primary()); if (c->k != Node::Call) fail("{% call %} needs a call"); n->a = {c}; }
            block_end();
            n->body = body({mac ? "endmacro" : "endcall"}, w.c_str(), at);
            ++p;
            if (mac && cur().k == Tok::Name) ++p;
            block_end();
        } else if (w == "filter") {
            n->k = Node::FilterBlock;
            P f = filter_after_pipe(nullptr);
            while (take_op("|")) f = filter_after_pipe(f);
            n->a = {f};
            block_end();
            n->body = body({"endfilter"}, "filter", at);
            ++p;
            block_end();
        } else if (w == "with") {
            n->k = Node::With;
            while (cur().k != Tok::BlockEnd) {
                n->a.push_back(target());
                want_op("=");
                n->a.push_back(expr());
                if (!take_op(",")) break;
            }
            block_end();
            n->body = body({"endwith"}, "with", at);
            ++p;
            block_end();
        } else if (w == "generation") {   // marks the assistant's words for training; here only its inside
            block_end();
            P in = body({"endgeneration"}, "generation", at);
            ++p;
            block_end();
            n = in;
        } else if (w == "break" || w == "continue") {
            n->k = w == "break" ? Node::Break : Node::Continue;
            block_end();
        } else if (w == "do") {
            n->k = Node::Do;
            n->a = {tuple(true)};
            block_end();
        } else if (w == "include" || w == "import" || w == "from" || w == "extends" || w == "block") {
            --p;
            fail("{% " + w + " %} is not supported in a chat template");
        } else { --p; fail("unknown tag '" + w + "'"); }
        b->a.push_back(n);
    }
};

// ---- running -------------------------------------------------------------------------------------------------------

struct Scope {
    std::shared_ptr<Scope> up;
    std::vector<std::pair<std::string, Value>> v;
    Value* find(const std::string& k) { for (auto& x : v) if (x.first == k) return &x.second; return nullptr; }
    void set(const std::string& k, Value x) { if (Value* e = find(k)) *e = std::move(x); else v.push_back({k, std::move(x)}); }
};
using S = std::shared_ptr<Scope>;

struct Interp {
    enum Flow { Go, Brk, Cont };
    using Filt = std::function<Value(Interp&, const Value&, Args&, Kw&)>;
    using Tst = std::function<bool(Interp&, const Value&, Args&)>;
    static const std::map<std::string, Filt>& filters();
    static const std::map<std::string, Tst>& tests();

    S globals = std::make_shared<Scope>();
    long long steps = 0;
    int depth = 0;
    static constexpr long long MOST_STEPS = 50'000'000;   // a template that never ends is stopped

    struct Deep {
        Interp& in;
        explicit Deep(Interp& i) : in(i) { if (++in.depth > 400) { --in.depth; throw Error("the template calls itself too deeply"); } }
        ~Deep() { --in.depth; }
    };
    void tick() { if (++steps > MOST_STEPS) throw Error("the template runs without an end"); }
    [[noreturn]] static void undefined(const Value& v) { throw Error("'" + (v.o ? v.o->name : std::string("a value")) + "' is undefined"); }

    Value name(const S& sc, const std::string& n) const {
        for (Scope* s = sc.get(); s; s = s->up.get()) if (Value* v = s->find(n)) return *v;
        if (Value* v = globals->find(n)) return *v;
        return Value::undef(n);
    }
    List items(const Value& v) const {   // what a loop goes through
        List r;
        switch (v.t) {
            case Value::Undef: break;
            case Value::Lst: case Value::Tuple: return v.l();
            case Value::Dict: for (auto& kv : v.d()) r.push_back(kv.first); break;
            case Value::Str:
                for (size_t i = 0; i < v.s().size();) {
                    size_t n = 1;
                    while (i + n < v.s().size() && cont(v.s()[i + n])) ++n;
                    r.push_back(Value::text(v.tx().sub(i, n)));
                    i += n;
                }
                break;
            default: throw Error(std::string("'") + type_name(v) + "' object is not iterable");
        }
        return r;
    }

    // -- attributes and items
    Value method(const Value& o, const std::string& n) const;
    Value attr(const Value& o, const std::string& n) const {
        if (o.is_undef()) undefined(o);
        Value m = method(o, n);
        if (!m.is_undef()) return m;
        if (o.t == Value::Dict || o.t == Value::Space) if (const Value* v = lookup(o, n)) return *v;
        return Value::undef(std::string(type_name(o)) + " object' has no attribute '" + n);
    }
    static long long index_of(long long i, size_t n) { return i < 0 ? i + (long long) n : i; }
    Value item(const Value& o, const Value& k) const {
        if (o.is_undef()) undefined(o);
        if (o.t == Value::Dict || o.t == Value::Space) {
            if (const Value* v = lookup(o, k)) return *v;
        } else if (k.is_int() && (o.is_seq() || o.is_str())) {
            const size_t n = o.is_str() ? chars(o.s()) : o.l().size();
            const long long i = index_of(k.as_int(), n);
            if (i >= 0 && i < (long long) n) {
                if (!o.is_str()) return o.l()[(size_t) i];
                const size_t a = byte_at(o.s(), (size_t) i);
                size_t b = a + 1;
                while (b < o.s().size() && cont(o.s()[b])) ++b;
                return Value::text(o.tx().sub(a, b - a));
            }
            return Value::undef(std::string(type_name(o)) + " object' has no element '" + std::to_string(k.as_int()));
        }
        if (k.is_str()) { Value m = method(o, k.s()); if (!m.is_undef()) return m; }
        return Value::undef(std::string(type_name(o)) + " object' has no attribute '" + to_text(k).s);
    }
    Value slice(const Value& o, const Value& a, const Value& b, const Value& c) const {
        if (o.is_undef()) undefined(o);
        if (!o.is_seq() && !o.is_str()) throw Error(std::string("a '") + type_name(o) + "' cannot be sliced");
        const long long n = (long long) (o.is_str() ? chars(o.s()) : o.l().size());
        auto given = [](const Value& v) { if (v.is_undef() || v.t == Value::None) return false; if (!v.is_int()) throw Error("slice indices must be integers"); return true; };
        const long long st = given(c) ? c.as_int() : 1;
        if (st == 0) throw Error("slice step cannot be zero");
        auto clamp = [&](long long i) { if (i < 0) i += n; return st > 0 ? std::min(std::max(i, 0LL), n) : std::min(std::max(i, -1LL), n - 1); };
        const long long from = given(a) ? clamp(a.as_int()) : st > 0 ? 0 : n - 1, to = given(b) ? clamp(b.as_int()) : st > 0 ? n : -1;
        if (o.is_str() && st == 1) {
            if (to <= from) return Value::str("");
            const size_t x = byte_at(o.s(), (size_t) from), y = byte_at(o.s(), (size_t) to);
            return Value::text(o.tx().sub(x, y - x));
        }
        const List l = items(o);
        List r;
        for (long long i = from; st > 0 ? i < to : i > to; i += st) r.push_back(l[(size_t) i]);
        if (!o.is_str()) return o.t == Value::Tuple ? Value::tuple(std::move(r)) : Value::list(std::move(r));
        Text t;
        for (auto& x : r) t.add(x.tx());
        return Value::text(std::move(t));
    }

    Value call(const Value& f, Args& a, Kw& kw) {
        if (f.is_undef()) undefined(f);
        if (f.t != Value::Func) throw Error(std::string("'") + type_name(f) + "' object is not callable");
        Deep d(*this);
        return f.o->fn(*this, a, kw);
    }

    // -- arithmetic
    static Value arith(const std::string& op, const Value& a, const Value& b) {
        if (a.is_undef()) undefined(a);
        if (b.is_undef()) undefined(b);
        if (op == "+") {
            if (a.is_str() && b.is_str()) { Text t = a.tx(); t.add(b.tx()); return Value::text(std::move(t)); }
            if (a.is_seq() && a.t == b.t) { List l = a.l(); l.insert(l.end(), b.l().begin(), b.l().end()); return a.t == Value::Tuple ? Value::tuple(std::move(l)) : Value::list(std::move(l)); }
        }
        if (op == "*" && (a.is_str() || a.is_seq() || b.is_str() || b.is_seq())) {
            const Value& x = a.is_int() ? b : a;
            const Value& k = a.is_int() ? a : b;
            if (k.is_int()) {
                const long long n = std::max(0LL, k.as_int());
                if (n * (long long) (x.is_str() ? x.s().size() : x.l().size()) > 100'000'000) throw Error("a repetition that is too long");
                if (x.is_str()) { Text t; for (long long i = 0; i < n; ++i) t.add(x.tx()); return Value::text(std::move(t)); }
                List l;
                for (long long i = 0; i < n; ++i) l.insert(l.end(), x.l().begin(), x.l().end());
                return x.t == Value::Tuple ? Value::tuple(std::move(l)) : Value::list(std::move(l));
            }
        }
        if (op == "%" && a.is_str()) return percent(a, b.t == Value::Tuple ? b.l() : List{b});
        if (!a.is_num() || !b.is_num()) {
            if (op == "+" && a.is_str()) throw Error(std::string("can only concatenate str (not \"") + type_name(b) + "\") to str");
            throw Error("unsupported operand type(s) for " + op + ": '" + type_name(a) + "' and '" + type_name(b) + "'");
        }
        const bool ints = a.is_int() && b.is_int();
        const long long x = a.is_int() ? a.as_int() : 0, y = b.is_int() ? b.as_int() : 0;
        const double u = a.num(), w = b.num();
        if ((op == "/" || op == "//" || op == "%") && w == 0) throw Error("division by zero");
        if (op == "+") return ints ? Value::integer((long long) ((unsigned long long) x + (unsigned long long) y)) : Value::number(u + w);
        if (op == "-") return ints ? Value::integer((long long) ((unsigned long long) x - (unsigned long long) y)) : Value::number(u - w);
        if (op == "*") return ints ? Value::integer((long long) ((unsigned long long) x * (unsigned long long) y)) : Value::number(u * w);
        if (op == "/") return Value::number(u / w);
        if (op == "//") {
            if (!ints) return Value::number(std::floor(u / w));
            if (y == -1) return Value::integer((long long) (0ULL - (unsigned long long) x));
            return Value::integer(x / y - ((x % y != 0) && ((x % y < 0) != (y < 0))));
        }
        if (op == "%") {
            if (!ints) { const double m = std::fmod(u, w); return Value::number(m != 0 && (m < 0) != (w < 0) ? m + w : m); }
            if (y == -1) return Value::integer(0);
            const long long m = x % y;
            return Value::integer(m != 0 && (m < 0) != (y < 0) ? m + y : m);
        }
        if (op == "**") {
            if (ints && y >= 0) { long long r = 1; for (long long i = 0; i < y && i < 64; ++i) r = (long long) ((unsigned long long) r * (unsigned long long) x); return Value::integer(r); }
            return Value::number(std::pow(u, w));
        }
        throw Error("unknown operator " + op);
    }
    static Value percent(const Value& f, const List& a) {   // "%s" % x
        Text r;
        size_t k = 0;
        const std::string& s = f.s();
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] != '%') { r.add(f.tx().sub(i, 1)); continue; }
            if (i + 1 < s.size() && s[i + 1] == '%') { r.add("%", true); ++i; continue; }
            size_t e = i + 1;
            while (e < s.size() && std::strchr("0123456789.+-# ", s[e])) ++e;
            if (e >= s.size()) throw Error("incomplete format");
            if (k >= a.size()) throw Error("not enough arguments for format string");
            const Value& v = a[k++];
            const std::string spec = s.substr(i, e - i);
            char b[128];
            if (s[e] == 's') r.add(to_text(v));
            else if (s[e] == 'r') repr_to(v, r);
            else if (s[e] == 'd' && v.is_num()) { std::snprintf(b, sizeof b, (spec + "lld").c_str(), v.is_int() ? v.as_int() : (long long) v.f); r.add(b, true); }
            else if (std::strchr("feg", s[e]) && v.is_num()) { std::snprintf(b, sizeof b, (spec + s[e]).c_str(), v.num()); r.add(b, true); }
            else throw Error(std::string("unsupported format '") + spec + s[e] + "'");
            i = e;
        }
        if (k < a.size()) throw Error("not all arguments converted during string formatting");
        return Value::text(std::move(r));
    }

    // -- expressions
    void eval_args(const Node& n, size_t from, const S& sc, Args& a, Kw& kw) {
        for (size_t i = from; i < n.a.size(); ++i) a.push_back(eval(*n.a[i], sc));
        for (auto& x : n.kw) {
            Value v = eval(*x.second, sc);
            if (x.first == "*") { for (auto& y : items(v)) a.push_back(y); continue; }
            if (x.first != "**") { kw.push_back({x.first, std::move(v)}); continue; }
            if (v.t != Value::Dict) throw Error(std::string("argument after ** must be a mapping, not ") + type_name(v));
            for (auto& y : v.d()) {
                for (auto& z : kw) if (z.first == to_text(y.first).s) throw Error("got multiple values for keyword argument '" + z.first + "'");
                kw.push_back({to_text(y.first).s, y.second});
            }
        }
    }
    Value filter(const Node& n, const S& sc, const Value* in) {
        Value v = n.a[0] ? (n.a[0]->k == Node::Filter ? filter(*n.a[0], sc, in) : eval(*n.a[0], sc)) : *in;
        Args a;
        Kw kw;
        eval_args(n, 1, sc, a, kw);
        try { return filters().at(n.s)(*this, v, a, kw); }
        catch (const Error& e) { throw located(n, e); }
    }
    static Error located(const Node& n, const Error& e) {
        const std::string w = e.what();
        return Error(w.compare(0, 5, "line ") == 0 ? w : "line " + std::to_string(n.line) + ": " + w);
    }
    Value eval(const Node& n, const S& sc) {
        tick();
        switch (n.k) {   // those that cannot fail by themselves or keep a loop short
            case Node::Lit: return n.v;
            case Node::NameX: return name(sc, n.s);
            case Node::And: { Value l = eval(*n.a[0], sc); return truthy(l) ? eval(*n.a[1], sc) : l; }
            case Node::Or: { Value l = eval(*n.a[0], sc); return truthy(l) ? l : eval(*n.a[1], sc); }
            case Node::Not: return Value::boolean(!truthy(eval(*n.a[0], sc)));
            case Node::Cond: return truthy(eval(*n.a[0], sc)) ? eval(*n.a[1], sc) : n.a[2] ? eval(*n.a[2], sc) : Value::undef("the inline if-expression evaluated to false and no else section was defined");
            case Node::Filter: return filter(n, sc, nullptr);
            default: break;
        }
        try { return eval2(n, sc); }
        catch (const Error& e) { throw located(n, e); }
    }
    Value eval2(const Node& n, const S& sc) {
        switch (n.k) {
            case Node::ListX: { List l; for (auto& x : n.a) l.push_back(eval(*x, sc)); return Value::list(std::move(l)); }
            case Node::TupleX: { List l; for (auto& x : n.a) l.push_back(eval(*x, sc)); return Value::tuple(std::move(l)); }
            case Node::DictX: { Value d = Value::dict(); for (size_t i = 0; i < n.a.size(); i += 2) { Value k = eval(*n.a[i], sc); put(d, k, eval(*n.a[i + 1], sc)); } return d; }
            case Node::Attr: return attr(eval(*n.a[0], sc), n.s);
            case Node::Item: { Value o = eval(*n.a[0], sc); return item(o, eval(*n.a[1], sc)); }
            case Node::Slice: {
                Value o = eval(*n.a[0], sc);
                auto part = [&](int i) { return n.a[i] ? eval(*n.a[i], sc) : Value::none(); };
                Value a = part(1), b = part(2), c = part(3);
                return slice(o, a, b, c);
            }
            case Node::Call: {
                Value f = eval(*n.a[0], sc);
                Args a;
                Kw kw;
                eval_args(n, 1, sc, a, kw);
                return call(f, a, kw);
            }
            case Node::Test: {
                Value v = eval(*n.a[0], sc);
                Args a;
                Kw kw;
                eval_args(n, 1, sc, a, kw);
                return Value::boolean(tests().at(n.s)(*this, v, a) != n.flag);
            }
            case Node::Neg: case Node::Pos: {
                Value v = eval(*n.a[0], sc);
                if (v.is_undef()) undefined(v);
                if (!v.is_num()) throw Error(std::string("bad operand type for unary -: '") + type_name(v) + "'");
                if (n.k == Node::Pos) return v.t == Value::Bool ? Value::integer(v.b) : v;
                return v.is_int() ? Value::integer(-v.as_int()) : Value::number(-v.f);
            }
            case Node::Bin: { Value l = eval(*n.a[0], sc); return arith(n.s, l, eval(*n.a[1], sc)); }
            case Node::Concat: { Text t; for (auto& x : n.a) t.add(to_text(eval(*x, sc))); return Value::text(std::move(t)); }
            case Node::Cmp: {
                Value l = eval(*n.a[0], sc);
                for (size_t i = 0; i < n.ops.size(); ++i) {
                    Value r = eval(*n.a[i + 1], sc);
                    const std::string& o = n.ops[i];
                    bool ok;
                    if (o == "==") ok = equal(l, r);
                    else if (o == "!=") ok = !equal(l, r);
                    else if (o == "in") ok = contains(r, l);
                    else if (o == "not in") ok = !contains(r, l);
                    else {
                        if (l.is_undef()) undefined(l);
                        if (r.is_undef()) undefined(r);
                        const bool nan = (l.t == Value::Float && std::isnan(l.f)) || (r.t == Value::Float && std::isnan(r.f));
                        const int c = order(l, r);
                        ok = !nan && (o == "<" ? c < 0 : o == ">" ? c > 0 : o == "<=" ? c <= 0 : c >= 0);
                    }
                    if (!ok) return Value::boolean(false);
                    l = r;
                }
                return Value::boolean(true);
            }
            default: throw Error("not an expression");
        }
    }

    // -- statements
    void assign(const Node& to, Value v, const S& sc) {
        if (to.k == Node::NameX) { sc->set(to.s, std::move(v)); return; }
        if (to.k == Node::Attr) {
            Value o = name(sc, to.a[0]->s);
            if (o.t != Value::Space) throw Error("line " + std::to_string(to.line) + ": cannot assign attribute on non-namespace object '" + to.a[0]->s + "'");
            put(o, Value::str(to.s), std::move(v));
            return;
        }
        if (v.is_undef()) undefined(v);
        const List l = items(v);
        if (l.size() != to.a.size()) throw Error("line " + std::to_string(to.line) + ": " + std::to_string(l.size()) + " values for " + std::to_string(to.a.size()) + " names");
        for (size_t i = 0; i < l.size(); ++i) assign(*to.a[i], l[i], sc);
    }
    static S inner(const S& up) { S s = std::make_shared<Scope>(); s->up = up; return s; }
    Value macro(const Node& n, const S& def) {
        const Node* m = &n;
        Value f = Value::func([m, def](Interp& in, Args& a, Kw& kw) {
            S sc = inner(def);
            for (size_t i = 0; i < m->kw.size(); ++i) {
                const std::string& k = m->kw[i].first;
                const Value* named = nullptr;
                for (auto& x : kw) if (x.first == k) named = &x.second;
                if (i < a.size()) { if (named) throw Error("macro '" + m->s + "' got multiple values for argument '" + k + "'"); sc->set(k, a[i]); }
                else if (named) sc->set(k, *named);
                else sc->set(k, m->kw[i].second ? in.eval(*m->kw[i].second, sc) : Value::undef(k));
            }
            List rest(a.begin() + std::min(a.size(), m->kw.size()), a.end());
            Value more = Value::dict();
            for (auto& x : kw) {
                bool known = false;
                for (auto& y : m->kw) known |= y.first == x.first;
                if (x.first == "caller" && !known) { sc->set("caller", x.second); continue; }
                if (!known) put(more, Value::str(x.first), x.second);
            }
            const bool va = in.names(*m->body, "varargs"), ka = in.names(*m->body, "kwargs");
            if (!rest.empty() && !va) throw Error("macro '" + m->s + "' takes not more than " + std::to_string(m->kw.size()) + " argument(s)");
            if (!more.d().empty() && !ka) throw Error("macro '" + m->s + "' takes no keyword argument '" + more.d()[0].first.s() + "'");
            if (va) sc->set("varargs", Value::tuple(std::move(rest)));
            if (ka) sc->set("kwargs", more);
            Text out;
            in.run(*m->body, sc, out);
            return Value::text(std::move(out));
        });
        f.o->name = n.s;
        return f;
    }
    // does the body use the name
    static bool names(const Node& n, const char* w) {
        if (n.k == Node::NameX && n.s == w) return true;
        for (auto& x : n.a) if (x && names(*x, w)) return true;
        for (auto& x : n.kw) if (x.second && names(*x.second, w)) return true;
        return (n.body && names(*n.body, w)) || (n.other && names(*n.other, w)) || (n.cond && names(*n.cond, w));
    }
    Flow run(const Node& n, const S& sc, Text& out) {
        tick();
        switch (n.k) {
            case Node::Body:
                for (auto& x : n.a) { const Flow f = run(*x, sc, out); if (f != Go) return f; }
                return Go;
            case Node::Output: {
                Value v = eval(*n.a[0], sc);
                out.add(to_text(v));
                if (out.s.size() > 512'000'000) throw Error("the template writes without an end");
                return Go;
            }
            case Node::If: {
                const Node* i = &n;
                for (;;) {
                    if (truthy(eval(*i->cond, sc))) return run(*i->body, sc, out);
                    if (!i->other) return Go;
                    if (i->other->k != Node::If) return run(*i->other, sc, out);
                    i = i->other.get();
                }
            }
            case Node::For: return loop(n, sc, out);
            case Node::Set: assign(*n.a[0], eval(*n.a[1], sc), sc); return Go;
            case Node::SetBlock: {
                Text t;
                run(*n.body, inner(sc), t);
                Value v = Value::text(std::move(t));
                if (n.a[1]) v = filter(*n.a[1], sc, &v);
                assign(*n.a[0], v, sc);
                return Go;
            }
            case Node::FilterBlock: {
                Text t;
                run(*n.body, inner(sc), t);
                Value v = Value::text(std::move(t));
                out.add(to_text(filter(*n.a[0], sc, &v)));
                return Go;
            }
            case Node::Macro: sc->set(n.s, macro(n, sc)); return Go;
            case Node::CallBlock: {
                const Node& c = *n.a[0];
                Value f = eval(*c.a[0], sc);
                Args a;
                Kw kw;
                eval_args(c, 1, sc, a, kw);
                kw.push_back({"caller", macro(n, sc)});
                try { out.add(to_text(call(f, a, kw))); }
                catch (const Error& e) { throw located(n, e); }
                return Go;
            }
            case Node::With: {
                S s = inner(sc);
                for (size_t i = 0; i < n.a.size(); i += 2) assign(*n.a[i], eval(*n.a[i + 1], sc), s);
                return run(*n.body, s, out);
            }
            case Node::Do: eval(*n.a[0], sc); return Go;
            case Node::Break: return Brk;
            case Node::Continue: return Cont;
            default: throw Error("line " + std::to_string(n.line) + ": not a statement");
        }
    }
    Flow loop(const Node& n, const S& sc, Text& out) {
        List l;
        try { l = items(eval(*n.a[1], sc)); }
        catch (const Error& e) { throw located(n, e); }
        if (n.cond) {
            List k;
            for (auto& x : l) { S s = inner(sc); assign(*n.a[0], x, s); if (truthy(eval(*n.cond, s))) k.push_back(x); }
            l.swap(k);
        }
        if (l.empty()) return n.other ? run(*n.other, inner(sc), out) : Go;
        const bool uses = names(*n.body, "loop");
        const long long N = (long long) l.size();
        auto last = std::make_shared<List>();   // loop.changed
        for (long long i = 0; i < N; ++i) {
            S s = inner(sc);
            assign(*n.a[0], l[(size_t) i], s);
            if (uses) {
                Value v;
                v.t = Value::Space;
                v.o = std::make_shared<Obj>();
                v.o->loop = true;
                auto set = [&](const char* k, Value x) { v.d().push_back({Value::str(k), std::move(x)}); };
                set("index", Value::integer(i + 1));
                set("index0", Value::integer(i));
                set("first", Value::boolean(i == 0));
                set("last", Value::boolean(i == N - 1));
                set("length", Value::integer(N));
                set("revindex", Value::integer(N - i));
                set("revindex0", Value::integer(N - i - 1));
                set("depth", Value::integer(1));
                set("depth0", Value::integer(0));
                set("previtem", i ? l[(size_t) i - 1] : Value::undef("there is no previous item"));
                set("nextitem", i + 1 < N ? l[(size_t) i + 1] : Value::undef("there is no next item"));
                set("cycle", Value::func([i](Interp&, Args& a, Kw&) { if (a.empty()) throw Error("no items for cycling given"); return a[(size_t) i % a.size()]; }));
                set("changed", Value::func([last](Interp&, Args& a, Kw&) {
                    const bool same = last->size() == a.size() && !a.empty() && equal(Value::list(*last), Value::list(a));
                    *last = a;
                    return Value::boolean(!same);
                }));
                s->set("loop", v);
            }
            const Flow f = run(*n.body, s, out);
            if (f == Brk) break;
        }
        return Go;
    }
};

// ---- methods -------------------------------------------------------------------------------------------------------

inline const Value* arg(const Args& a, const Kw& kw, size_t i, const char* k) {
    if (i < a.size()) return &a[i];
    for (auto& x : kw) if (x.first == k) return &x.second;
    return nullptr;
}
inline const std::string& want_str(const Value* v, const char* what) {
    if (!v || !v->is_str()) throw Error(std::string(what) + " needs a string" + (v ? std::string(", not ") + type_name(*v) : ""));
    return v->s();
}
// ASCII, and the two-byte letters of Latin, Greek and Cyrillic whose other case is two bytes as well
inline std::string cased(std::string s, bool up) {
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = (unsigned char) s[i];
        if (c < 0x80) { if (up ? c >= 'a' && c <= 'z' : c >= 'A' && c <= 'Z') s[i] = (char) (c ^ 32); continue; }
        if ((c & 0xE0) != 0xC0 || i + 1 >= s.size()) continue;
        unsigned u = (c & 0x1Fu) << 6 | ((unsigned char) s[i + 1] & 0x3Fu);
        const unsigned v = u;
        if (up) {
            if ((u >= 0xE0 && u <= 0xFE && u != 0xF7) || (u >= 0x3B1 && u <= 0x3C9 && u != 0x3C2) || (u >= 0x430 && u <= 0x44F)) u -= 32;
            else if (u >= 0x450 && u <= 0x45F) u -= 80;
            else if (((u >= 0x100 && u <= 0x137 && u != 0x131) || (u >= 0x14A && u <= 0x177) || (u >= 0x460 && u <= 0x481)) && (u & 1)) --u;
            else if (((u >= 0x139 && u <= 0x148) || (u >= 0x179 && u <= 0x17E)) && !(u & 1)) --u;
        } else {
            if ((u >= 0xC0 && u <= 0xDE && u != 0xD7) || (u >= 0x391 && u <= 0x3A9 && u != 0x3A2) || (u >= 0x410 && u <= 0x42F)) u += 32;
            else if (u >= 0x400 && u <= 0x40F) u += 80;
            else if (((u >= 0x100 && u <= 0x137 && u != 0x130) || (u >= 0x14A && u <= 0x177) || (u >= 0x460 && u <= 0x481)) && !(u & 1)) ++u;
            else if (((u >= 0x139 && u <= 0x148) || (u >= 0x179 && u <= 0x17E)) && (u & 1)) ++u;
        }
        if (u != v) { s[i] = (char) (0xC0 | u >> 6); s[i + 1] = (char) (0x80 | (u & 0x3F)); }
        ++i;
    }
    return s;
}
inline std::string upper(std::string s) { return cased(std::move(s), true); }
inline std::string lower(std::string s) { return cased(std::move(s), false); }
inline Text same_places(const Text& t, std::string s) { Text r; r.s = std::move(s); r.own = t.own; return r; }   // as many bytes, changed in place
inline std::string titled(std::string s) {
    bool start = true;
    for (auto& c : s) {
        const bool al = std::isalpha((unsigned char) c) || (unsigned char) c >= 0x80;
        if (al) { if (start) { if (c >= 'a' && c <= 'z') c -= 32; } else if (c >= 'A' && c <= 'Z') c += 32; }
        start = !al;
    }
    return s;
}
inline Text replaced(const Text& t, const std::string& from, const Text& to, long long most) {
    Text r;
    size_t p = 0;
    if (from.empty()) {   // between every two characters
        size_t i = 0;
        while (most != 0) {
            r.add(to);
            --most;
            if (i >= t.s.size()) return r;
            size_t n = 1;
            while (i + n < t.s.size() && cont(t.s[i + n])) ++n;
            r.add(t.sub(i, n));
            i += n;
        }
        r.add(t.sub(i));
        return r;
    }
    while (most != 0) {
        const size_t f = t.s.find(from, p);
        if (f == std::string::npos) break;
        r.add(t.sub(p, f - p));
        r.add(to);
        p = f + from.size();
        --most;
    }
    r.add(t.sub(p));
    return r;
}
inline List split(const Text& t, const std::string* sep, long long most, bool right) {
    List r;
    const std::string& s = t.s;
    if (sep && sep->empty()) throw Error("empty separator");
    if (!sep) {   // at white space
        std::vector<std::pair<size_t, size_t>> w;
        for (size_t i = 0; i < s.size();) {
            size_t n;
            while (i < s.size() && (n = space_len(s, i))) i += n;
            if (i >= s.size()) break;
            const size_t a = i;
            while (i < s.size() && !space_len(s, i)) ++i;
            w.push_back({a, i});
        }
        if (most >= 0 && (long long) w.size() > most + 1) {
            if (!right) { w.resize((size_t) most + 1); w.back().second = s.size(); }
            else { const size_t cut = w.size() - (size_t) most; w[cut - 1].first = 0; w.erase(w.begin(), w.begin() + (long) cut - 1); }
        }
        for (auto& x : w) r.push_back(Value::text(t.sub(x.first, x.second - x.first)));
        return r;
    }
    if (!right) {
        size_t p = 0;
        while (most != 0) {
            const size_t f = s.find(*sep, p);
            if (f == std::string::npos) break;
            r.push_back(Value::text(t.sub(p, f - p)));
            p = f + sep->size();
            --most;
        }
        r.push_back(Value::text(t.sub(p)));
        return r;
    }
    size_t e = s.size();
    while (most != 0 && e >= sep->size()) {
        const size_t f = s.rfind(*sep, e - sep->size());
        if (f == std::string::npos) break;
        r.push_back(Value::text(t.sub(f + sep->size(), e - f - sep->size())));
        e = f;
        --most;
    }
    r.push_back(Value::text(t.sub(0, e)));
    std::reverse(r.begin(), r.end());
    return r;
}
inline Value joined(Interp& in, const Text& sep, const Value& l) {
    Text t;
    bool first = true;
    for (auto& x : in.items(l)) { if (!first) t.add(sep); first = false; t.add(to_text(x)); }
    return Value::text(std::move(t));
}
inline Value formatted(const Value& f, const Args& a, const Kw& kw) {   // "{} {name}".format(..), no format specs
    Text r;
    const std::string& s = f.s();
    size_t next = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        if ((s[i] == '{' || s[i] == '}') && i + 1 < s.size() && s[i + 1] == s[i]) { r.add(f.tx().sub(i, 1)); ++i; continue; }
        if (s[i] != '{') { r.add(f.tx().sub(i, 1)); continue; }
        const size_t e = s.find('}', i);
        if (e == std::string::npos) throw Error("expected '}' before end of string");
        const std::string k = s.substr(i + 1, e - i - 1);
        const Value* v = nullptr;
        if (k.empty()) { if (next < a.size()) v = &a[next++]; }
        else if (std::all_of(k.begin(), k.end(), [](char c) { return std::isdigit((unsigned char) c); })) { const size_t n = (size_t) std::atoi(k.c_str()); if (n < a.size()) v = &a[n]; }
        else for (auto& x : kw) if (x.first == k) v = &x.second;
        if (!v) throw Error("format: nothing for '{" + k + "}'");
        r.add(to_text(*v));
        i = e;
    }
    return Value::text(std::move(r));
}

inline Value Interp::method(const Value& o, const std::string& n) const {
    if (o.is_str()) {
        static const std::set<std::string> have = {"strip", "lstrip", "rstrip", "split", "rsplit", "splitlines", "startswith", "endswith", "replace", "upper", "lower", "title",
                                                   "capitalize", "find", "rfind", "index", "join", "count", "isdigit", "isnumeric", "isalpha", "isalnum", "isspace", "isupper", "islower", "removeprefix",
                                                   "removesuffix", "format", "zfill", "partition", "rpartition", "casefold", "ljust", "rjust"};
        if (!have.count(n)) return Value();
        return Value::func([o, n](Interp& in, Args& a, Kw& kw) -> Value {
            const Text& t = o.tx();
            const std::string& s = t.s;
            if (n == "strip" || n == "lstrip" || n == "rstrip") {
                const std::string* set = !a.empty() && a[0].is_str() ? &a[0].s() : nullptr;
                return Value::text(strip(t, set, n != "rstrip", n != "lstrip"));
            }
            if (n == "split" || n == "rsplit") {
                const Value* sep = arg(a, kw, 0, "sep");
                const Value* m = arg(a, kw, 1, "maxsplit");
                if (sep && sep->is_undef()) undefined(*sep);
                return Value::list(split(t, sep && sep->is_str() ? &sep->s() : nullptr, m && m->is_int() ? m->as_int() : -1, n == "rsplit"));
            }
            if (n == "splitlines") {
                List l;
                const bool keep = !a.empty() && truthy(a[0]);
                for (size_t i = 0; i < s.size();) {
                    size_t e = i;
                    while (e < s.size() && s[e] != '\n' && s[e] != '\r') ++e;
                    size_t x = e;
                    if (x < s.size()) x += s[x] == '\r' && x + 1 < s.size() && s[x + 1] == '\n' ? 2 : 1;
                    l.push_back(Value::text(t.sub(i, (keep ? x : e) - i)));
                    i = x;
                }
                return Value::list(std::move(l));
            }
            if (n == "startswith" || n == "endswith") {
                auto one = [&](const Value& v) {
                    const std::string& w = want_str(&v, n.c_str());
                    return w.size() <= s.size() && s.compare(n == "startswith" ? 0 : s.size() - w.size(), w.size(), w) == 0;
                };
                if (a.empty()) throw Error(n + " needs an argument");
                if (a[0].t == Value::Tuple) { for (auto& x : a[0].l()) if (one(x)) return Value::boolean(true); return Value::boolean(false); }
                return Value::boolean(one(a[0]));
            }
            if (n == "replace") {
                const Value* m = arg(a, kw, 2, "count");
                want_str(a.size() > 1 ? &a[1] : nullptr, "replace");
                return Value::text(replaced(t, want_str(&a[0], "replace"), a[1].tx(), m && m->is_int() ? m->as_int() : -1));
            }
            if (n == "upper") return Value::text(same_places(t, jinja::upper(s)));
            if (n == "lower" || n == "casefold") return Value::text(same_places(t, jinja::lower(s)));
            if (n == "title") return Value::text(same_places(t, titled(s)));
            if (n == "capitalize") { std::string r = jinja::lower(s); if (!r.empty() && r[0] >= 'a' && r[0] <= 'z') r[0] -= 32; return Value::text(same_places(t, r)); }
            if (n == "find" || n == "rfind" || n == "index") {
                const size_t f = n == "rfind" ? s.rfind(want_str(a.empty() ? nullptr : &a[0], "find")) : s.find(want_str(a.empty() ? nullptr : &a[0], "find"));
                if (f == std::string::npos) { if (n == "index") throw Error("substring not found"); return Value::integer(-1); }
                return Value::integer((long long) chars(s.substr(0, f)));
            }
            if (n == "join") {
                if (a.empty()) throw Error("join needs a list");
                for (auto& x : in.items(a[0])) if (!x.is_str()) throw Error(std::string("join: expected str instance, ") + type_name(x) + " found");
                return joined(in, t, a[0]);
            }
            if (n == "count") {
                const std::string& w = want_str(a.empty() ? nullptr : &a[0], "count");
                long long c = 0;
                if (w.empty()) return Value::integer((long long) chars(s) + 1);
                for (size_t p = 0; (p = s.find(w, p)) != std::string::npos; p += w.size()) ++c;
                return Value::integer(c);
            }
            if (n.compare(0, 2, "is") == 0) {
                bool ok = !s.empty(), any = false;
                for (size_t i = 0; i < s.size(); ++i) {
                    const unsigned char c = (unsigned char) s[i];
                    if (n == "isdigit" || n == "isnumeric") ok &= std::isdigit(c) != 0;
                    else if (n == "isalpha") ok &= c >= 0x80 || std::isalpha(c);
                    else if (n == "isalnum") ok &= c >= 0x80 || std::isalnum(c);
                    else if (n == "isspace") { const size_t k = space_len(s, i); ok &= k > 0; if (k) i += k - 1; }
                    else if (n == "isupper") { ok &= !(c >= 'a' && c <= 'z'); any |= c >= 'A' && c <= 'Z'; }
                    else { ok &= !(c >= 'A' && c <= 'Z'); any |= c >= 'a' && c <= 'z'; }
                }
                return Value::boolean(n == "isupper" || n == "islower" ? ok && any : ok);
            }
            if (n == "removeprefix" || n == "removesuffix") {
                const std::string& w = want_str(a.empty() ? nullptr : &a[0], n.c_str());
                if (w.empty() || w.size() > s.size()) return o;
                if (n == "removeprefix") return s.compare(0, w.size(), w) == 0 ? Value::text(t.sub(w.size())) : o;
                return s.compare(s.size() - w.size(), w.size(), w) == 0 ? Value::text(t.sub(0, s.size() - w.size())) : o;
            }
            if (n == "format") return formatted(o, a, kw);
            if (n == "zfill" || n == "ljust" || n == "rjust") {
                if (a.empty() || !a[0].is_int()) throw Error(n + " needs a width");
                const long long w = std::min(1'000'000LL, a[0].as_int()) - (long long) chars(s);
                if (w <= 0) return o;
                Text pad(std::string((size_t) w, n == "zfill" ? '0' : a.size() > 1 && a[1].is_str() && a[1].s().size() == 1 ? a[1].s()[0] : ' '), true), r;
                const bool sign = n == "zfill" && !s.empty() && (s[0] == '-' || s[0] == '+');
                if (sign) r.add(t.sub(0, 1));
                if (n == "ljust") { r.add(t); r.add(pad); } else { r.add(pad); r.add(sign ? t.sub(1) : t); }
                return Value::text(std::move(r));
            }
            // partition, rpartition
            const std::string& w = want_str(a.empty() ? nullptr : &a[0], n.c_str());
            if (w.empty()) throw Error("empty separator");
            const size_t f = n == "partition" ? s.find(w) : s.rfind(w);
            const Value e = Value::str("");
            if (f == std::string::npos) return n == "partition" ? Value::tuple({o, e, e}) : Value::tuple({e, e, o});
            return Value::tuple({Value::text(t.sub(0, f)), Value::text(t.sub(f, w.size())), Value::text(t.sub(f + w.size()))});
        });
    }
    if (o.t == Value::Dict) {
        if (n == "get") return Value::func([o](Interp&, Args& a, Kw& kw) {
            if (a.empty()) throw Error("get needs a key");
            const Value* v = lookup(o, a[0]);
            const Value* d = arg(a, kw, 1, "default");
            return v ? *v : d ? *d : Value::none();
        });
        if (n == "items") return Value::func([o](Interp&, Args&, Kw&) { List l; for (auto& kv : o.d()) l.push_back(Value::tuple({kv.first, kv.second})); return Value::list(std::move(l)); });
        if (n == "keys") return Value::func([o](Interp&, Args&, Kw&) { List l; for (auto& kv : o.d()) l.push_back(kv.first); return Value::list(std::move(l)); });
        if (n == "values") return Value::func([o](Interp&, Args&, Kw&) { List l; for (auto& kv : o.d()) l.push_back(kv.second); return Value::list(std::move(l)); });
        if (n == "copy") return Value::func([o](Interp&, Args&, Kw&) { Value d = Value::dict(); d.d() = o.d(); return d; });
        if (n == "update") return Value::func([o](Interp&, Args& a, Kw& kw) {
            if (!a.empty() && a[0].t == Value::Dict) { const auto from = a[0].d(); for (auto& kv : from) put(o, kv.first, kv.second); }
            for (auto& x : kw) put(o, Value::str(x.first), x.second);
            return Value::none();
        });
        if (n == "pop") return Value::func([o](Interp&, Args& a, Kw&) {
            if (a.empty()) throw Error("pop needs a key");
            auto& d = o.d();
            for (size_t i = 0; i < d.size(); ++i) if (equal(d[i].first, a[0])) { Value v = d[i].second; d.erase(d.begin() + (long) i); return v; }
            if (a.size() > 1) return a[1];
            throw Error("pop: no key '" + to_text(a[0]).s + "'");
        });
    }
    if (o.is_seq()) {
        if (n == "index" || n == "count") return Value::func([o, n](Interp&, Args& a, Kw&) {
            long long c = 0;
            for (size_t i = 0; i < o.l().size(); ++i) if (!a.empty() && equal(o.l()[i], a[0])) { if (n == "index") return Value::integer((long long) i); ++c; }
            if (n == "index") throw Error("the value is not in the list");
            return Value::integer(c);
        });
        if (o.t == Value::Lst) {
            if (n == "append") return Value::func([o](Interp&, Args& a, Kw&) { if (a.empty()) throw Error("append needs a value"); o.l().push_back(a[0]); return Value::none(); });
            if (n == "extend") return Value::func([o](Interp& in, Args& a, Kw&) { if (a.empty()) throw Error("extend needs a list"); const List l = in.items(a[0]); o.l().insert(o.l().end(), l.begin(), l.end()); return Value::none(); });
            if (n == "insert") return Value::func([o](Interp&, Args& a, Kw&) {
                if (a.size() < 2 || !a[0].is_int()) throw Error("insert needs a position and a value");
                const long long k = std::min<long long>(std::max(0LL, index_of(a[0].as_int(), o.l().size())), (long long) o.l().size());
                o.l().insert(o.l().begin() + k, a[1]);
                return Value::none();
            });
            if (n == "pop") return Value::func([o](Interp&, Args& a, Kw&) {
                const long long k = index_of(a.empty() ? -1 : a[0].as_int(), o.l().size());
                if (k < 0 || k >= (long long) o.l().size()) throw Error("pop index out of range");
                Value v = o.l()[(size_t) k];
                o.l().erase(o.l().begin() + k);
                return v;
            });
            if (n == "copy") return Value::func([o](Interp&, Args&, Kw&) { return Value::list(o.l()); });
            if (n == "reverse") return Value::func([o](Interp&, Args&, Kw&) { std::reverse(o.l().begin(), o.l().end()); return Value::none(); });
        }
    }
    return Value();
}

// ---- filters and tests ---------------------------------------------------------------------------------------------

// the value under a dotted path (map, selectattr, sort, join, sum: attribute="a.b")
inline Value by_path(Interp& in, Value v, const Value& path) {
    if (path.is_int()) return in.item(v, path);
    const std::string& p = want_str(&path, "attribute");
    for (size_t a = 0;;) {
        const size_t e = p.find('.', a);
        const std::string k = p.substr(a, e == std::string::npos ? e : e - a);
        const bool num = !k.empty() && std::all_of(k.begin(), k.end(), [](char c) { return std::isdigit((unsigned char) c); });
        v = in.item(v, num ? Value::integer(std::atoll(k.c_str())) : Value::str(k));
        if (e == std::string::npos) return v;
        a = e + 1;
    }
}

inline const std::map<std::string, Interp::Tst>& Interp::tests() {
    using V = const Value&;
    auto need = [](Args& a) -> const Value& { if (a.empty()) throw Error("the test needs an argument"); return a[0]; };
    static const std::map<std::string, Tst> m = [need] {
        std::map<std::string, Tst> t;
        t["defined"] = [](Interp&, V v, Args&) { return !v.is_undef(); };
        t["undefined"] = [](Interp&, V v, Args&) { return v.is_undef(); };
        t["none"] = [](Interp&, V v, Args&) { return v.t == Value::None; };
        t["string"] = [](Interp&, V v, Args&) { return v.is_str(); };
        t["mapping"] = [](Interp&, V v, Args&) { return v.t == Value::Dict; };
        t["sequence"] = [](Interp&, V v, Args&) { return v.is_str() || v.is_seq() || v.t == Value::Dict || v.is_undef(); };
        t["iterable"] = [](Interp&, V v, Args&) { return v.is_str() || v.is_seq() || v.t == Value::Dict || v.is_undef(); };
        t["number"] = [](Interp&, V v, Args&) { return v.is_num(); };
        t["integer"] = [](Interp&, V v, Args&) { return v.t == Value::Int; };
        t["float"] = [](Interp&, V v, Args&) { return v.t == Value::Float; };
        t["boolean"] = [](Interp&, V v, Args&) { return v.t == Value::Bool; };
        t["true"] = [](Interp&, V v, Args&) { return v.t == Value::Bool && v.b; };
        t["false"] = [](Interp&, V v, Args&) { return v.t == Value::Bool && !v.b; };
        t["callable"] = [](Interp&, V v, Args&) { return v.t == Value::Func; };
        t["odd"] = [](Interp&, V v, Args&) { if (!v.is_num()) throw Error("odd needs a number"); return v.as_int() % 2 != 0; };
        t["even"] = [](Interp&, V v, Args&) { if (!v.is_num()) throw Error("even needs a number"); return v.as_int() % 2 == 0; };
        t["divisibleby"] = [need](Interp&, V v, Args& a) { V d = need(a); if (!v.is_int() || !d.is_int() || d.as_int() == 0) throw Error("divisibleby needs whole numbers"); return v.as_int() % d.as_int() == 0; };
        t["eq"] = t["equalto"] = [need](Interp&, V v, Args& a) { return equal(v, need(a)); };
        t["ne"] = [need](Interp&, V v, Args& a) { return !equal(v, need(a)); };
        t["lt"] = t["lessthan"] = [need](Interp&, V v, Args& a) { return order(v, need(a)) < 0; };
        t["le"] = [need](Interp&, V v, Args& a) { return order(v, need(a)) <= 0; };
        t["gt"] = t["greaterthan"] = [need](Interp&, V v, Args& a) { return order(v, need(a)) > 0; };
        t["ge"] = [need](Interp&, V v, Args& a) { return order(v, need(a)) >= 0; };
        t["in"] = [need](Interp&, V v, Args& a) { return contains(need(a), v); };
        t["sameas"] = [need](Interp&, V v, Args& a) { V w = need(a); return v.t == w.t && (v.o ? v.o == w.o : equal(v, w)); };
        t["lower"] = [](Interp&, V v, Args&) { const std::string s = to_text(v).s; return s == jinja::lower(s) && s != jinja::upper(s); };
        t["upper"] = [](Interp&, V v, Args&) { const std::string s = to_text(v).s; return s == jinja::upper(s) && s != jinja::lower(s); };
        return t;
    }();
    return m;
}

inline const std::map<std::string, Interp::Filt>& Interp::filters() {
    using V = const Value&;
    static const std::map<std::string, Filt> m = [] {
        std::map<std::string, Filt> f;
        auto defined = [](V v) { if (v.is_undef()) undefined(v); };
        f["trim"] = [](Interp&, V v, Args& a, Kw& kw) { const Value* c = arg(a, kw, 0, "chars"); const Text t = to_text(v); return Value::text(strip(t, c && c->is_str() ? &c->s() : nullptr, true, true)); };
        f["length"] = f["count"] = [](Interp&, V v, Args&, Kw&) {
            if (v.is_str()) return Value::integer((long long) chars(v.s()));
            if (v.is_seq()) return Value::integer((long long) v.l().size());
            if (v.t == Value::Dict) return Value::integer((long long) v.d().size());
            if (v.is_undef()) return Value::integer(0);
            throw Error(std::string("object of type '") + type_name(v) + "' has no length");
        };
        f["tojson"] = [](Interp&, V v, Args& a, Kw& kw) {
            JsonStyle st;
            // transformers: tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False)
            const Value* asc = arg(a, kw, 0, "ensure_ascii");
            const Value* in = arg(a, kw, 1, "indent");
            const Value* sep = arg(a, kw, 2, "separators");
            const Value* so = arg(a, kw, 3, "sort_keys");
            if (asc) st.ascii = truthy(*asc);
            if (in && in->is_int()) { st.indent = (int) std::min(64LL, std::max(0LL, in->as_int())); st.item = ","; }
            if (sep && sep->is_seq() && sep->l().size() == 2) { st.item = to_text(sep->l()[0]).s; st.key = to_text(sep->l()[1]).s; }
            if (so) st.sort = truthy(*so);
            std::string r;
            bool own = true;
            to_json(v, st, 0, r, own);
            return Value::str(std::move(r), own);
        };
        f["string"] = [](Interp&, V v, Args&, Kw&) { return Value::text(to_text(v)); };
        f["safe"] = f["forceescape_off"] = f["string"];
        f["escape"] = f["e"] = [](Interp&, V v, Args&, Kw&) {
            const Text t = to_text(v);
            Text r;
            for (size_t i = 0; i < t.s.size(); ++i) {
                const char c = t.s[i];
                const char* e = c == '&' ? "&amp;" : c == '<' ? "&lt;" : c == '>' ? "&gt;" : c == '"' ? "&#34;" : c == '\'' ? "&#39;" : nullptr;
                if (e) r.add(e, true); else r.add(t.sub(i, 1));
            }
            return Value::text(std::move(r));
        };
        f["upper"] = [](Interp&, V v, Args&, Kw&) { const Text t = to_text(v); return Value::text(same_places(t, jinja::upper(t.s))); };
        f["lower"] = [](Interp&, V v, Args&, Kw&) { const Text t = to_text(v); return Value::text(same_places(t, jinja::lower(t.s))); };
        f["title"] = [](Interp&, V v, Args&, Kw&) {
            const Text t = to_text(v);
            std::string s = t.s;
            bool start = true;   // Jinja's own: a word begins after white space or -([{<
            for (auto& c : s) {
                if (start) { if (c >= 'a' && c <= 'z') c -= 32; } else if (c >= 'A' && c <= 'Z') c += 32;
                start = std::strchr("-([{<", c) != nullptr || Lexer::sp(c);
            }
            return Value::text(same_places(t, s));
        };
        f["capitalize"] = [](Interp&, V v, Args&, Kw&) { const Text t = to_text(v); std::string s = jinja::lower(t.s); if (!s.empty() && s[0] >= 'a' && s[0] <= 'z') s[0] -= 32; return Value::text(same_places(t, s)); };
        f["default"] = f["d"] = [](Interp&, V v, Args& a, Kw& kw) {
            const Value* d = arg(a, kw, 0, "default_value");
            const Value* b = arg(a, kw, 1, "boolean");
            return v.is_undef() || (b && truthy(*b) && !truthy(v)) ? (d ? *d : Value::str("")) : v;
        };
        f["join"] = [](Interp& in, V v, Args& a, Kw& kw) {
            const Value* d = arg(a, kw, 0, "d");
            const Value* at = arg(a, kw, 1, "attribute");
            Value l = v;
            if (at && at->t != Value::None) { List x; for (auto& y : in.items(v)) x.push_back(by_path(in, y, *at)); l = Value::list(std::move(x)); }
            return joined(in, d ? to_text(*d) : Text(), l);
        };
        f["first"] = [](Interp& in, V v, Args&, Kw&) { const List l = in.items(v); return l.empty() ? Value::undef("No first item, sequence was empty.") : l.front(); };
        f["last"] = [](Interp& in, V v, Args&, Kw&) { const List l = in.items(v); return l.empty() ? Value::undef("No last item, sequence was empty.") : l.back(); };
        f["replace"] = [](Interp&, V v, Args& a, Kw& kw) {
            const Value* m = arg(a, kw, 2, "count");
            if (a.size() < 2) throw Error("replace needs two arguments");
            return Value::text(replaced(to_text(v), to_text(a[0]).s, to_text(a[1]), m && m->is_int() ? m->as_int() : -1));
        };
        f["list"] = [](Interp& in, V v, Args&, Kw&) { return Value::list(in.items(v)); };
        f["items"] = [](Interp&, V v, Args&, Kw&) {
            List l;
            if (v.is_undef()) return Value::list();
            if (v.t != Value::Dict) throw Error("Can only get item pairs from a mapping.");
            for (auto& kv : v.d()) l.push_back(Value::tuple({kv.first, kv.second}));
            return Value::list(std::move(l));
        };
        auto key_of = [](V v, bool cs) { return !cs && v.is_str() ? Value::str(jinja::lower(v.s())) : v; };
        f["dictsort"] = [key_of](Interp&, V v, Args& a, Kw& kw) {
            if (v.t != Value::Dict) throw Error("dictsort needs a mapping");
            const Value* cs = arg(a, kw, 0, "case_sensitive");
            const Value* by = arg(a, kw, 1, "by");
            const Value* rev = arg(a, kw, 2, "reverse");
            const bool val = by && by->is_str() && by->s() == "value", c = cs && truthy(*cs), r = rev && truthy(*rev);
            auto d = v.d();
            std::stable_sort(d.begin(), d.end(), [&](auto& x, auto& y) { const int o = order(key_of(val ? x.second : x.first, c), key_of(val ? y.second : y.first, c)); return r ? o > 0 : o < 0; });
            List l;
            for (auto& kv : d) l.push_back(Value::tuple({kv.first, kv.second}));
            return Value::list(std::move(l));
        };
        f["sort"] = [key_of](Interp& in, V v, Args& a, Kw& kw) {
            const Value* rev = arg(a, kw, 0, "reverse");
            const Value* cs = arg(a, kw, 1, "case_sensitive");
            const Value* at = arg(a, kw, 2, "attribute");
            const bool c = cs && truthy(*cs), r = rev && truthy(*rev);
            std::vector<std::pair<Value, Value>> k;
            for (auto& x : in.items(v)) k.push_back({key_of(at && at->t != Value::None ? by_path(in, x, *at) : x, c), x});
            std::stable_sort(k.begin(), k.end(), [&](auto& x, auto& y) { const int o = order(x.first, y.first); return r ? o > 0 : o < 0; });
            List l;
            for (auto& x : k) l.push_back(x.second);
            return Value::list(std::move(l));
        };
        f["unique"] = [key_of](Interp& in, V v, Args& a, Kw& kw) {
            const Value* cs = arg(a, kw, 0, "case_sensitive");
            const Value* at = arg(a, kw, 1, "attribute");
            List seen, l;
            for (auto& x : in.items(v)) {
                const Value k = key_of(at && at->t != Value::None ? by_path(in, x, *at) : x, cs && truthy(*cs));
                bool had = false;
                for (auto& y : seen) had |= equal(k, y);
                if (!had) { seen.push_back(k); l.push_back(x); }
            }
            return Value::list(std::move(l));
        };
        f["reverse"] = [](Interp& in, V v, Args&, Kw&) {
            List l = in.items(v);
            std::reverse(l.begin(), l.end());
            if (!v.is_str()) return Value::list(std::move(l));
            Text t;
            for (auto& x : l) t.add(x.tx());
            return Value::text(std::move(t));
        };
        auto pick = [](bool want, bool attribute) {
            return [want, attribute](Interp& in, V v, Args& a, Kw&) {
                size_t i = 0;
                Value at;
                if (attribute) { if (a.empty()) throw Error("Missing parameter for attribute name"); at = a[i++]; }
                const Tst* t = nullptr;
                Args rest;
                if (i < a.size()) {
                    std::string n = want_str(&a[i++], "the test's name");
                    if (n == "==") n = "eq"; else if (n == "!=") n = "ne"; else if (n == "<") n = "lt"; else if (n == ">") n = "gt"; else if (n == "<=") n = "le"; else if (n == ">=") n = "ge";
                    auto it = Interp::tests().find(n);
                    if (it == Interp::tests().end()) throw Error("no test named '" + n + "'");
                    t = &it->second;
                    rest.assign(a.begin() + (long) i, a.end());
                }
                List l;
                for (auto& x : in.items(v)) { const Value y = attribute ? by_path(in, x, at) : x; if ((t ? (*t)(in, y, rest) : truthy(y)) == want) l.push_back(x); }
                return Value::list(std::move(l));
            };
        };
        f["select"] = pick(true, false);
        f["reject"] = pick(false, false);
        f["selectattr"] = pick(true, true);
        f["rejectattr"] = pick(false, true);
        f["map"] = [](Interp& in, V v, Args& a, Kw& kw) {
            List l;
            const Value *at = nullptr, *dv = nullptr;
            for (auto& x : kw) { if (x.first == "attribute") at = &x.second; if (x.first == "default") dv = &x.second; }
            if (a.empty() && at) {
                for (auto& x : in.items(v)) { Value y = by_path(in, x, *at); l.push_back(y.is_undef() && dv ? *dv : y); }
                return Value::list(std::move(l));
            }
            const std::string& n = want_str(a.empty() ? nullptr : &a[0], "map");
            auto it = Interp::filters().find(n);
            if (it == Interp::filters().end()) throw Error("no filter named '" + n + "'");
            Args rest(a.begin() + 1, a.end());
            for (auto& x : in.items(v)) l.push_back(it->second(in, x, rest, kw));
            return Value::list(std::move(l));
        };
        f["int"] = [](Interp&, V v, Args& a, Kw& kw) {
            const Value* d = arg(a, kw, 0, "default");
            const Value* b = arg(a, kw, 1, "base");
            if (v.is_int()) return Value::integer(v.as_int());
            if (v.t == Value::Float && std::isfinite(v.f)) return Value::integer((long long) v.f);
            if (v.is_str()) {
                const std::string s = strip(v.tx(), nullptr, true, true).s;
                char* e = nullptr;
                const long long x = std::strtoll(s.c_str(), &e, b && b->is_int() ? (int) b->as_int() : 10);
                if (!s.empty() && !*e) return Value::integer(x);
                const double g = std::strtod(s.c_str(), &e);
                if (!s.empty() && !*e && std::isfinite(g)) return Value::integer((long long) g);
            }
            return d ? *d : Value::integer(0);
        };
        f["float"] = [](Interp&, V v, Args& a, Kw& kw) {
            const Value* d = arg(a, kw, 0, "default");
            if (v.is_num()) return Value::number(v.num());
            if (v.is_str()) { const std::string s = strip(v.tx(), nullptr, true, true).s; char* e = nullptr; const double g = std::strtod(s.c_str(), &e); if (!s.empty() && !*e) return Value::number(g); }
            return d ? *d : Value::number(0);
        };
        f["round"] = [defined](Interp&, V v, Args& a, Kw& kw) {
            defined(v);
            if (!v.is_num()) throw Error("round needs a number");
            const Value* p = arg(a, kw, 0, "precision");
            const Value* m = arg(a, kw, 1, "method");
            const std::string how = m && m->is_str() ? m->s() : "common";
            const double k = std::pow(10.0, p && p->is_int() ? (double) p->as_int() : 0);
            return Value::number(how == "ceil" ? std::ceil(v.num() * k) / k : how == "floor" ? std::floor(v.num() * k) / k : std::nearbyint(v.num() * k) / k);
        };
        f["abs"] = [defined](Interp&, V v, Args&, Kw&) { defined(v); if (!v.is_num()) throw Error("abs needs a number"); return v.is_int() ? Value::integer(std::llabs(v.as_int())) : Value::number(std::fabs(v.f)); };
        f["sum"] = [](Interp& in, V v, Args& a, Kw& kw) {
            const Value* at = arg(a, kw, 0, "attribute");
            const Value* st = arg(a, kw, 1, "start");
            Value s = st ? *st : Value::integer(0);
            for (auto& x : in.items(v)) s = arith("+", s, at && at->t != Value::None ? by_path(in, x, *at) : x);
            return s;
        };
        auto most = [key_of](int sign) {
            return [sign, key_of](Interp& in, V v, Args& a, Kw& kw) {
                const Value* cs = arg(a, kw, 0, "case_sensitive");
                const Value* at = arg(a, kw, 1, "attribute");
                Value best, bk;
                for (auto& x : in.items(v)) {
                    const Value k = key_of(at && at->t != Value::None ? by_path(in, x, *at) : x, cs && truthy(*cs));
                    if (best.is_undef() || order(k, bk) * sign > 0) { best = x; bk = k; }
                }
                return best;
            };
        };
        f["max"] = most(1);
        f["min"] = most(-1);
        f["indent"] = [](Interp&, V v, Args& a, Kw& kw) {
            const Value* w = arg(a, kw, 0, "width");
            const Value* fi = arg(a, kw, 1, "first");
            const Value* bl = arg(a, kw, 2, "blank");
            const std::string pad = w && w->is_str() ? w->s() : std::string((size_t) (w && w->is_int() ? std::max(0LL, std::min(1000LL, w->as_int())) : 4), ' ');
            const Text t = to_text(v);
            Text r;
            size_t p = 0;
            bool first = true;
            for (;;) {
                const size_t e = t.s.find('\n', p);
                const size_t n = (e == std::string::npos ? t.s.size() : e) - p;
                if (first ? fi && truthy(*fi) : n > 0 || (bl && truthy(*bl))) r.add(pad, true);
                first = false;
                r.add(t.sub(p, e == std::string::npos ? std::string::npos : n + 1));
                if (e == std::string::npos) break;
                p = e + 1;
            }
            return Value::text(std::move(r));
        };
        f["batch"] = [](Interp& in, V v, Args& a, Kw& kw) {
            const Value* n = arg(a, kw, 0, "linecount");
            const Value* fill = arg(a, kw, 1, "fill_with");
            if (!n || !n->is_int() || n->as_int() < 1) throw Error("batch needs a size");
            List r, one;
            for (auto& x : in.items(v)) { if ((long long) one.size() == n->as_int()) { r.push_back(Value::list(one)); one.clear(); } one.push_back(x); }
            if (!one.empty()) { while (fill && fill->t != Value::None && (long long) one.size() < n->as_int()) one.push_back(*fill); r.push_back(Value::list(one)); }
            return Value::list(std::move(r));
        };
        f["groupby"] = [key_of](Interp& in, V v, Args& a, Kw& kw) {
            const Value* at = arg(a, kw, 0, "attribute");
            const Value* d = arg(a, kw, 1, "default");
            if (!at) throw Error("groupby needs an attribute");
            std::vector<std::pair<Value, Value>> k;
            for (auto& x : in.items(v)) { Value y = by_path(in, x, *at); k.push_back({y.is_undef() && d ? *d : y, x}); }
            std::stable_sort(k.begin(), k.end(), [&](auto& x, auto& y) { return order(key_of(x.first, false), key_of(y.first, false)) < 0; });
            List r;
            for (size_t i = 0; i < k.size();) {
                List g;
                const Value name = k[i].first;
                for (; i < k.size() && equal(key_of(k[i].first, false), key_of(name, false)); ++i) g.push_back(k[i].second);
                r.push_back(Value::tuple({name, Value::list(std::move(g))}));
            }
            return Value::list(std::move(r));
        };
        f["wordcount"] = [](Interp&, V v, Args&, Kw&) {
            long long n = 0;
            bool in_word = false;
            for (unsigned char c : to_text(v).s) { const bool w = std::isalnum(c) || c == '_' || c >= 0x80; n += w && !in_word; in_word = w; }
            return Value::integer(n);
        };
        f["truncate"] = [](Interp&, V v, Args& a, Kw& kw) {
            const Value* l = arg(a, kw, 0, "length");
            const Value* kill = arg(a, kw, 1, "killwords");
            const Value* end = arg(a, kw, 2, "end");
            const Value* lee = arg(a, kw, 3, "leeway");
            const long long len = l && l->is_int() ? l->as_int() : 255, le = lee && lee->is_int() ? lee->as_int() : 5;
            const Text t = to_text(v), e = end ? to_text(*end) : Text("...", true);
            if ((long long) chars(t.s) <= len + le) return Value::text(t);
            Text r = t.sub(0, byte_at(t.s, (size_t) std::max(0LL, len - (long long) chars(e.s))));
            if (!(kill && truthy(*kill))) { const size_t sp = r.s.rfind(' '); if (sp != std::string::npos) r = r.sub(0, sp); }
            r.add(e);
            return Value::text(std::move(r));
        };
        f["format"] = [](Interp&, V v, Args& a, Kw&) { return percent(Value::text(to_text(v)), a); };
        f["pprint"] = [](Interp&, V v, Args&, Kw&) { Text t; repr_to(v, t); return Value::text(std::move(t)); };
        return f;
    }();
    return m;
}

// ---- a template ----------------------------------------------------------------------------------------------------

class Template {
public:
    explicit Template(const std::string& source) {
        Lexer lx(source);
        Parser ps;
        ps.t = std::move(lx.out);
        for (auto& f : Interp::filters()) ps.filters.insert(f.first);
        for (auto& t : Interp::tests()) ps.tests.insert(t.first);
        root_ = ps.body({}, "", 0);
    }
    Text render(const js::Value& vars) const {
        Interp in;
        std_globals(in);
        S top = std::make_shared<Scope>();
        for (auto& kv : vars.o) top->set(kv.first, from_json(kv.second));
        Text out;
        in.run(*root_, top, out);
        return out;
    }
    // does it use the name anywhere
    bool uses(const char* name) const { return Interp::names(*root_, name); }

private:
    P root_;
    static void std_globals(Interp& in) {
        auto set = [&](const char* k, Fn f) { in.globals->set(k, Value::func(std::move(f))); };
        set("range", [](Interp&, Args& a, Kw&) {
            if (a.empty() || a.size() > 3) throw Error("range needs one to three numbers");
            for (auto& x : a) if (!x.is_int()) throw Error(std::string("range: '") + type_name(x) + "' object cannot be interpreted as an integer");
            const long long from = a.size() > 1 ? a[0].as_int() : 0, to = a.size() > 1 ? a[1].as_int() : a[0].as_int(), st = a.size() > 2 ? a[2].as_int() : 1;
            if (st == 0) throw Error("range() arg 3 must not be zero");
            if (std::llabs(to - from) / std::llabs(st) > 1'000'000) throw Error("range: too many numbers");
            List l;
            for (long long i = from; st > 0 ? i < to : i > to; i += st) l.push_back(Value::integer(i));
            return Value::list(std::move(l));
        });
        set("namespace", [](Interp&, Args& a, Kw& kw) {
            Value v = Value::dict();
            if (!a.empty() && a[0].t == Value::Dict) v.d() = a[0].d();
            for (auto& x : kw) put(v, Value::str(x.first), x.second);
            v.t = Value::Space;
            return v;
        });
        set("dict", [](Interp& i, Args& a, Kw& kw) {
            Value v = Value::dict();
            if (!a.empty()) {
                if (a[0].t == Value::Dict) v.d() = a[0].d();
                else for (auto& x : i.items(a[0])) { if (!x.is_seq() || x.l().size() != 2) throw Error("dict needs pairs"); put(v, x.l()[0], x.l()[1]); }
            }
            for (auto& x : kw) put(v, Value::str(x.first, false), x.second);
            return v;
        });
        set("raise_exception", [](Interp&, Args& a, Kw&) -> Value { throw Error(a.empty() ? "the template refused the messages" : to_text(a[0]).s); });
        set("strftime_now", [](Interp&, Args& a, Kw&) {
            const std::time_t now = std::time(nullptr);
            std::tm tm{};
            localtime_r(&now, &tm);
            char b[512];
            const size_t n = std::strftime(b, sizeof b, want_str(a.empty() ? nullptr : &a[0], "strftime_now").c_str(), &tm);
            return Value::str(std::string(b, n));
        });
        set("joiner", [](Interp&, Args& a, Kw& kw) {
            const Value* s = arg(a, kw, 0, "sep");
            const Value sep = s ? *s : Value::str(", ");
            auto calls = std::make_shared<int>(0);
            return Value::func([sep, calls](Interp&, Args&, Kw&) { return (*calls)++ ? sep : Value::str(""); });
        });
    }
};

}  // namespace jinja
