// autumn-engine: a chat template of the user's own (--chat-template, --chat-template-file) in place of the written-out
// ones of chat.h.  jinja.h runs it; here are the request made into what templates expect, and what the server has to
// know of a template: how it takes pictures, how a tool call begins, whether it leaves the reasoning open.  All of that
// is found by rendering small conversations once at the start, not by looking for words in the source.
#pragma once
#include "chat.h"
#include "jinja.h"

#include <optional>
#include <string>
#include <vector>

namespace chat {

class Custom {
public:
    // throws jinja::Error when the text is no template that can be read
    Custom(std::string source, const ae::Tokenizer& tk, std::string bos, std::string eos)
        : tk_(tk), src_(std::move(source)), t_(src_), bos_(std::move(bos)), eos_(std::move(eos)) { learn(); }

    struct Ask {
        const js::Value* messages = nullptr;
        js::Value tools;                       // null: none
        const js::Value* kwargs = nullptr;     // chat_template_kwargs, as they came
        std::string effort;                    // reasoning_effort as asked for; empty: not
        int thinking = -1;                     // enable_thinking: -1 not said
        bool add_gen = true;
    };
    struct Out {
        Prompt p;
        bool open = false;     // the prompt ends inside <think>
        bool closed = false;   // it ends behind </think>: the model does not reason
    };

    Out render(const Ask& a) const {
        if (!a.messages->is_arr() || a.messages->a.empty()) throw Error("No messages provided.");
        for (const auto& m : a.messages->a) if (!m.is_obj() || !m["role"].is_str()) throw Error("every message needs a role");
        Out o;
        Prompt& P = o.p;
        js::Value v = vars(a);
        v.set("messages", messages(*a.messages, P.image_urls));
        jinja::Text x;
        try { x = t_.render(v); }
        catch (const jinja::Error& e) { throw Error(std::string("the chat template: ") + e.what()); }
        P.text = std::move(x.s);
        P.tmpl = std::move(x.own);
        P.every_control = true;
        // the part that stays the same from one conversation to the next, for the prompt cache: as far as a conversation
        // with the same beginning and another question has the same text, back to the start of the turn it differs in
        js::Value lead = js::Value::array();
        for (const auto& m : v["messages"].a) {
            if (m["role"].str() != "system" && m["role"].str() != "developer") break;
            lead.push(m);
        }
        lead.push(message("user", js::Value(std::string("\x01?"))));
        v.set("messages", std::move(lead));
        if (auto s = attempt(v)) {
            size_t n = 0;
            while (n < P.text.size() && n < s->s.size() && P.text[n] == s->s[n]) ++n;
            const size_t c = last_control(*s, n);
            P.static_end = c != std::string::npos && c > 0 ? c : n >= 512 ? n : 0;   // the first turn has it all, or there is none
        }
        for (const auto& r : P.tmpl)
            for (size_t p = P.text.find(place_, r.first); p != std::string::npos && p + place_.size() <= r.second; p = P.text.find(place_, p + 1)) ++P.images;
        P.mark_pictures();
        if (!pictures_) P.images = (int) P.image_urls.size();
        if (P.images != (int) P.image_urls.size())
            throw Error("the chat template wrote " + std::to_string(P.images) + " place" + (P.images == 1 ? "" : "s") + " for " + std::to_string(P.image_urls.size()) + " pictures");
        const size_t end = P.text.find_last_not_of(" \t\r\n") + 1;
        o.open = ends_own(P, end, "<think>");
        o.closed = ends_own(P, end, "</think>");
        return o;
    }

    // how a call to `name` begins, for tool_choice: in front of the name, and behind it.  between: what stands between
    // </think> and the call.  known: the template writes calls in <tool_call> tags or DeepSeek's, so that the server can
    // read them
    struct Call { bool known = false; std::string between, before, after; } call;
    CallTags tags;
    bool uses_tools() const { return t_.uses("tools"); }
    bool takes_pictures() const { return pictures_; }
    const std::string& source() const { return src_; }
    std::string trouble;       // what a short conversation without anything special says, when it fails

private:
    std::string place_ = "<|vision_start|><|image_pad|><|vision_end|>";   // what a picture's part becomes
    const ae::Tokenizer& tk_;
    std::string src_;
    jinja::Template t_;
    std::string bos_, eos_;
    bool parts_ = false;          // a content may be a list of parts
    bool only_parts_ = false;     // and has to be
    bool pictures_ = false;       // a picture's part becomes its place in the prompt
    bool url_part_ = false;       // ... when it is of the type image_url, not image
    bool null_ok_ = true;         // a null content is not written as "None"
    bool args_text_ = false;      // a call's arguments are to be JSON text, not an object
    bool developer_ = false;

    static bool ends_own(const Prompt& P, size_t end, const std::string& tag) {
        if (end < tag.size() || P.text.compare(end - tag.size(), tag.size(), tag) != 0) return false;
        for (const auto& r : P.tmpl) if (r.first <= end - tag.size() && r.second >= end) return true;
        return false;
    }
    // the start of the last control token of the template's own that begins in front of n
    size_t last_control(const jinja::Text& x, size_t n) const {
        size_t last = std::string::npos;
        for (const auto& r : x.own) {
            size_t p = r.first;
            ae::Tokenizer::Special f;
            while (p < std::min(n, r.second) && tk_.next_special(x.s, p, r.second, f) && f.at < n) { last = f.at; p = f.at + f.len; }
        }
        return last;
    }
    static js::Value message(const char* role, js::Value content) {
        js::Value m = js::Value::object();
        m.set("role", role);
        m.set("content", std::move(content));
        return m;
    }
    std::optional<jinja::Text> attempt(const js::Value& v) const {
        try { return t_.render(v); } catch (const jinja::Error&) { return std::nullopt; }
    }

    js::Value vars(const Ask& a) const {
        js::Value v = js::Value::object();
        v.set("messages", js::Value());
        v.set("tools", a.tools.is_arr() && !a.tools.a.empty() ? a.tools : js::Value());
        v.set("documents", js::Value());
        v.set("add_generation_prompt", a.add_gen);
        v.set("bos_token", bos_);
        v.set("eos_token", eos_);
        // keep the reasoning of earlier turns, as the written-out formats do: what was read stays in the cache
        if (t_.uses("preserve_thinking")) v.set("preserve_thinking", true);
        std::string low = a.effort;
        for (auto& c : low) c = (char) std::tolower((unsigned char) c);
        const bool off = low == "off" || low == "none" || low == "minimal" || low == "false" || low == "disabled";
        const int think = a.thinking >= 0 ? a.thinking : a.effort.empty() ? -1 : !off;
        if (think >= 0) {
            v.set("enable_thinking", think == 1);
            if (t_.uses("thinking")) v.set("thinking", think == 1);
        }
        if (off) {   // no reasoning: the template's own word for it, when it has one
            for (const std::string& w : {low, std::string("off"), std::string("none")})
                if (src_.find("'" + w + "'") != std::string::npos || src_.find("\"" + w + "\"") != std::string::npos) { v.set("reasoning_effort", w); break; }
        } else if (!a.effort.empty()) {
            const bool number = a.effort.size() < 6 && a.effort.find_first_not_of("0123456789") == std::string::npos;
            v.set("reasoning_effort", number ? js::Value(std::atoi(a.effort.c_str())) : js::Value(a.effort));
        }
        if (a.kwargs && a.kwargs->is_obj())
            for (const auto& kv : a.kwargs->o)
                if (kv.first != "messages" && kv.first != "enable_thinking" && kv.first != "reasoning_effort") v.set(kv.first, kv.second);
        return v;
    }

    // the request's messages as Hugging Face's templates take them
    js::Value messages(const js::Value& in, std::vector<std::string>& urls) const {
        js::Value out = js::Value::array();
        for (const auto& m : in.a) {
            js::Value r = js::Value::object();
            for (const auto& kv : m.o) {
                if (kv.first == "content") r.set("content", content(kv.second, urls));
                else if (kv.first == "role") r.set("role", kv.second.s == "developer" && !developer_ ? js::Value("system") : kv.second);
                else if (kv.first == "tool_calls") { if (kv.second.is_arr() && !kv.second.a.empty()) r.set("tool_calls", calls(kv.second)); }
                else if ((kv.first == "reasoning_content" || kv.first == "reasoning") && !kv.second.is_null()) {
                    if (kv.first == "reasoning" && m.has("reasoning_content")) continue;
                    r.set("reasoning_content", content_text(kv.second, nullptr, false));
                } else r.set(kv.first, kv.second);
            }
            if (!r.find("content")) r.set("content", content(js::Value(), urls));
            out.push(std::move(r));
        }
        return out;
    }
    static js::Value text_part(const std::string& s) {
        js::Value p = js::Value::object();
        p.set("type", "text");
        p.set("text", s);
        return p;
    }
    js::Value content(const js::Value& c, std::vector<std::string>& urls) const {
        if (c.is_null()) return only_parts_ ? js::Value::array() : null_ok_ ? c : js::Value("");
        if (!c.is_arr()) {
            if (!only_parts_) return c;
            js::Value a = js::Value::array();
            a.push(text_part(c.is_str() ? c.s : js::dump(c, true)));
            return a;
        }
        Prompt P;   // the text of the parts, pictures as marks in it (and the complaints about parts nobody can read)
        std::string flat = content_text(c, &P, false);
        const bool keep = parts_ && (pictures_ || P.image_urls.empty());
        js::Value a = js::Value::array();
        size_t n = 0;
        if (keep)
            for (const auto& it : c.a) {
                const std::string ty = it["type"].str();
                if (it.is_str()) a.push(text_part(it.s));
                else if (ty == "text" || ty == "input_text" || (ty.empty() && it.has("text"))) a.push(text_part(it["text"].str()));
                else { a.push(picture_part(url_part_)); ++n; }
            }
        for (auto& u : P.image_urls) urls.push_back(std::move(u));
        if (keep) return a;
        if (!only_parts_) return js::Value(std::move(flat));
        a.push(text_part(flat));
        return a;
    }
    static js::Value picture_part(bool url) {
        js::Value p = js::Value::object();
        if (url) {
            js::Value u = js::Value::object();
            u.set("url", "picture");
            p.set("type", "image_url");
            p.set("image_url", std::move(u));
        } else p.set("type", "image");
        return p;
    }
    js::Value calls(const js::Value& in) const {
        js::Value out = js::Value::array();
        for (const auto& c : in.a) {
            const js::Value& fn = c["function"].is_obj() ? c["function"] : c;
            if (!fn["name"].is_str()) throw Error("Tool call is missing a function name.");
            js::Value args = call_args(fn), f = js::Value::object(), r = js::Value::object();
            f.set("name", fn["name"]);
            f.set("arguments", args_text_ ? js::Value(js::dump(args, true)) : std::move(args));
            if (c.has("id")) r.set("id", c["id"]);
            r.set("type", "function");
            r.set("function", std::move(f));
            out.push(std::move(r));
        }
        return out;
    }

    void learn() {
        static const std::string N = "Qzneedle7";
        auto with = [&](std::vector<js::Value> ms, js::Value tools = js::Value()) {
            Ask a;
            a.tools = std::move(tools);
            js::Value v = vars(a), l = js::Value::array();
            for (auto& m : ms) l.push(std::move(m));
            v.set("messages", std::move(l));
            return v;
        };
        auto has = [](const std::optional<jinja::Text>& x, const std::string& w) { return x && x->s.find(w) != std::string::npos; };
        developer_ = src_.find("developer") != std::string::npos;
        const auto plain = attempt(with({message("user", N)}));
        js::Value l = js::Value::array();
        l.push(text_part(N));
        const auto listed = attempt(with({message("user", l)}));
        parts_ = has(listed, N) && listed->s.find("'type'") == std::string::npos && listed->s.find("\"type\"") == std::string::npos;
        only_parts_ = parts_ && !has(plain, N);
        if (!has(plain, N) && !only_parts_) {
            try { t_.render(with({message("user", N)})); trouble = "a message's text is not in the prompt it writes"; }
            catch (const jinja::Error& e) { trouble = e.what(); }
        }
        if (parts_)
            for (const bool url : {false, true}) {
                js::Value p = l;
                p.push(picture_part(url));
                const auto x = attempt(with({message("user", p)}));
                if (!x) continue;
                for (const std::string& w : {std::string("<|vision_start|><|image_pad|><|vision_end|>"), std::string("<｜deepseek_image｜>")}) {
                    const size_t f = x->s.find(w);
                    for (const auto& r : x->own)
                        if (f != std::string::npos && r.first <= f && r.second >= f + w.size()) { pictures_ = true; url_part_ = url; place_ = w; }
                }
                if (pictures_) break;
            }

        // a call: {"Qzkey": "Qzval"} to Qzcall, after a reasoning
        js::Value fn = js::Value::object(), args = js::Value::object(), tool = js::Value::object(), par = js::Value::object(), props = js::Value::object(), one = js::Value::object();
        one.set("type", "string");
        props.set("Qzkey", one);
        par.set("type", "object");
        par.set("properties", props);
        fn.set("name", "Qzcall");
        fn.set("description", "A tool.");
        fn.set("parameters", par);
        tool.set("type", "function");
        tool.set("function", fn);
        js::Value tools = js::Value::array();
        tools.push(tool);
        args.set("Qzkey", "Qzval");
        auto turn = [&](js::Value content, bool text) {
            js::Value c = js::Value::object(), f = js::Value::object(), cs = js::Value::array();
            f.set("name", "Qzcall");
            f.set("arguments", text ? js::Value(js::dump(args, true)) : args);
            c.set("id", "call_1");
            c.set("type", "function");
            c.set("function", f);
            cs.push(c);
            js::Value m = message("assistant", std::move(content));
            m.set("reasoning_content", "Qzwhy");
            m.set("tool_calls", cs);
            Ask a;
            js::Value v = with({message("user", only_parts_ ? l : js::Value(N)), m}, tools);
            v.set("add_generation_prompt", false);
            return v;
        };
        const js::Value empty = only_parts_ ? js::Value::array() : js::Value("");
        auto x = attempt(turn(empty, false));
        if (!has(x, "Qzval") || has(x, "{'Qzkey'")) {   // an object fails, or stands there as Python would print it
            const auto y = attempt(turn(empty, true));
            if (has(y, "Qzval")) { args_text_ = true; x = y; }
        }
        if (has(x, "Qzval")) {
            const auto z = attempt(turn(js::Value(), args_text_));
            null_ok_ = z && z->s == x->s;
            const size_t at = x->s.rfind("Qzcall");
            size_t tag = x->s.rfind(tags.open, at);
            const CallTags ds = dsml_tags();
            if (const size_t t = x->s.rfind(ds.open, at); t != std::string::npos && (tag == std::string::npos || t > tag)) { tag = t; tags = ds; }
            const size_t user = x->s.rfind(N), key = x->s.find("Qzkey", at);
            if (tag != std::string::npos && user != std::string::npos && tag > user && key != std::string::npos) {
                call.before = x->s.substr(tag, at - tag);
                const std::string behind = x->s.substr(at + 6, key - at - 6);
                const size_t gt = tags.dsml ? behind.find('>') : behind[0] == '>' ? 0 : std::string::npos;
                const size_t cut = gt != std::string::npos ? behind.find_first_not_of(" \t\r\n", gt + 1) : behind.find('{');
                call.after = behind.substr(0, cut);
                while (!call.after.empty() && call.after.back() == ' ') call.after.pop_back();   // the model's next token has it
                call.known = !call.after.empty();
                const size_t th = x->s.rfind("</think>", tag);
                if (th != std::string::npos && th > user && x->s.find_first_not_of(" \t\r\n", th + 8) == tag) call.between = x->s.substr(th + 8, tag - th - 8);
            }
        } else null_ok_ = false;
    }
};

}  // namespace chat
