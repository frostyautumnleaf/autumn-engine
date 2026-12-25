// autumn-engine: OpenAI chat messages to a Qwen prompt (the Qwen4 and the Qwen3.5/3.8 chat templates, written out),
// and the model's output back to OpenAI fields: reasoning_content, content, tool_calls, stop strings, UTF-8-safe
// streaming.
#pragma once
#include "base64.h"
#include "json.h"
#include "tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace chat {

struct Error : std::runtime_error { using std::runtime_error::runtime_error; };

enum class Fmt { Qwen4, Qwen38 };

// Qwen4 (Swift): a system turn that always sets the reasoning effort, a `tool` role, <think></think> with no padding.
// Qwen3.5 / 3.8: reasoning instructions only for xhigh/low, tool results as <tool_response> in a user turn,
// <think>\n ... \n</think>\n\n.
inline Fmt detect(const std::string& tmpl) {
    if (tmpl.find("Supported efforts are xhigh, high, low and off") != std::string::npos ||
        tmpl.find("'Reasoning effort is set to ' + effort") != std::string::npos || tmpl.find("<|im_start|>tool") != std::string::npos)
        return Fmt::Qwen4;
    return Fmt::Qwen38;
}

inline bool is_ws(unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }
inline std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && is_ws((unsigned char) s[a])) ++a;
    while (b > a && is_ws((unsigned char) s[b - 1])) --b;
    return s.substr(a, b - a);
}

// the prompt as text, with the byte ranges written by the template (control tokens are matched only there: message
// text can never become <|im_start|> and such), the end of the static part (system turn and tools: a cache point)
struct Prompt {
    std::string text;
    std::vector<std::pair<size_t, size_t>> tmpl;
    size_t static_end = 0;
    int images = 0;
    bool every_control = false;   // a template of the user's own: any control token of the tokenizer counts in its words
    // the pictures, in the order of their placeholders: a URL, or the files of a video's two frames that are read as one
    struct Picture { std::string url; std::vector<uint8_t> file, next; };
    std::vector<Picture> pictures;
    std::vector<std::vector<std::string>> videos;   // of each video, the words in front of each of its pictures
    // a picture's place while the messages are written (message text is data; this is made template text after)
    static constexpr const char* PIC = "\x1b\x1b<|ae-picture|>\x1b\x1b";
    // each PIC in the text becomes the vision placeholder, as template text (its control tokens count)
    void mark_pictures() {
        static const std::string pic = PIC, rep = "<|vision_start|><|image_pad|><|vision_end|>";
        if (text.find(pic) == std::string::npos) return;
        std::string out;
        std::vector<std::pair<size_t, size_t>> nt;
        auto add_range = [&](size_t a, size_t b) {
            if (a >= b) return;
            if (!nt.empty() && nt.back().second == a) nt.back().second = b;
            else nt.push_back({a, b});
        };
        size_t ri = 0, pos = 0;
        // walk the text: copy it, remapping the template ranges, and put the placeholder (a template range) for PIC
        auto copy_upto = [&](size_t until) {
            while (pos < until) {
                while (ri < tmpl.size() && tmpl[ri].second <= pos) ++ri;
                size_t stop = until;
                bool in_t = false;
                if (ri < tmpl.size()) {
                    if (tmpl[ri].first <= pos) { in_t = true; stop = std::min(stop, tmpl[ri].second); }
                    else stop = std::min(stop, tmpl[ri].first);
                }
                const size_t o0 = out.size();
                out.append(text, pos, stop - pos);
                if (in_t) add_range(o0, out.size());
                pos = stop;
            }
        };
        size_t new_static = static_end;
        while (true) {
            const size_t f = text.find(pic, pos);
            if (f == std::string::npos) break;
            copy_upto(f);
            const size_t o0 = out.size();
            out += rep;
            add_range(o0, out.size());
            if (static_end > f) new_static += rep.size() - pic.size();
            pos = f + pic.size();
        }
        copy_upto(text.size());
        text.swap(out);
        tmpl.swap(nt);
        static_end = new_static;
    }
    void t(const std::string& s) {
        if (s.empty()) return;
        if (!tmpl.empty() && tmpl.back().second == text.size()) tmpl.back().second += s.size();
        else tmpl.push_back({text.size(), text.size() + s.size()});
        text += s;
    }
    void d(const std::string& s) { text += s; }
    // the tokens; *static_tokens: how many of them the static part is (0 if it does not end at a token boundary)
    std::vector<int> tokens(const ae::Tokenizer& tk, size_t* static_tokens = nullptr) const {
        std::vector<int> out;
        encode(tk, 0, text.size(), out);
        if (static_tokens) {
            *static_tokens = 0;
            if (static_end > 0 && static_end < text.size()) {
                std::vector<int> pre;
                encode(tk, 0, static_end, pre);
                if (pre.size() < out.size() && std::equal(pre.begin(), pre.end(), out.begin())) *static_tokens = pre.size();
            }
        }
        return out;
    }

private:
    // control tokens matched inside the template's ranges, the text between them tokenized as data
    void encode(const ae::Tokenizer& tk, size_t b, size_t e, std::vector<int>& out) const {
        static const char* ctl[] = {"<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
                                    "<tool_response>", "</tool_response>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>",
                                    "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>"};
        size_t from = b;
        for (auto [r0, r1] : tmpl) {
            r0 = std::max(r0, b);
            r1 = std::min(r1, e);
            if (r0 >= r1) continue;
            size_t p = r0;
            if (every_control) {
                ae::Tokenizer::Special f;
                while (p < r1 && tk.next_special(text, p, r1, f)) {
                    tk.encode_plain(text.substr(from, f.at - from), out);
                    out.push_back(f.id);
                    from = p = f.at + f.len;
                }
                continue;
            }
            const std::string_view range(text.data(), r1);   // searches stay inside the template's range
            while (p < r1) {
                size_t best = std::string::npos, blen = 0;
                int bid = -1;
                for (const char* c : ctl) {
                    const size_t f = range.find(c, p);
                    const size_t n = std::strlen(c);
                    if (f == std::string::npos || f + n > r1) continue;
                    const int id = tk.id_of(c);
                    if (id < 0) continue;
                    if (f < best || (f == best && n > blen)) { best = f; blen = n; bid = id; }
                }
                if (bid < 0) break;
                tk.encode_plain(text.substr(from, best - from), out);
                out.push_back(bid);
                from = p = best + blen;
            }
        }
        if (from < e) tk.encode_plain(text.substr(from, e - from), out);
    }
};

// ---- reading the request -------------------------------------------------------------------------------------------

// a video's frames, {"type": "video_frames", "frames": [{"t": seconds, "jpeg": base64}, ...]} ("data" or "url" for "jpeg"
// too, a data: URI as well): the model reads them in pairs, each pair one picture's worth of tokens with the middle of
// its two times in front ("<1.5 seconds>").  A frame left alone at the end is read as a still picture
inline void video_frames(const js::Value& part, Prompt& P) {
    const js::Value& fr = part["frames"];
    if (!fr.is_arr() || fr.a.empty()) throw Error("video_frames: \"frames\" must be a list of {\"t\": seconds, \"jpeg\": base64}, not empty");
    if (fr.a.size() > 1536) throw Error("video_frames: at most 1536 frames in one part");
    std::vector<double> t;
    std::vector<std::vector<uint8_t>> file(fr.a.size());
    for (size_t i = 0; i < fr.a.size(); ++i) {
        const js::Value& f = fr.a[i];
        const std::string at = "video_frames: frame " + std::to_string(i + 1);
        if (!f.is_obj()) throw Error(at + " is not an object");
        const js::Value* s = f.find("t");
        if (s && !s->is_null() && (!s->is_num() || !std::isfinite(s->num()))) throw Error(at + ": \"t\" is not a time in seconds");
        t.push_back(s && s->is_num() ? s->num() : i * 0.5);
        if (i && t[i] < t[i - 1]) throw Error(at + " is earlier than the one before it");
        const js::Value* b = nullptr;
        for (const char* k : {"jpeg", "data", "url"}) if (!b && f[k].is_str() && !f[k].s.empty()) b = &f[k];
        if (!b) throw Error(at + " has no picture");
        const size_t from = b->s.compare(0, 5, "data:") == 0 ? b->s.find(',') + 1 : 0;
        if (!ae::img::b64decode(b->s.data() + from, b->s.size() - from, file[i])) throw Error(at + " is not base64");
        if (file[i].size() < 16) throw Error(at + " is empty");
    }
    std::vector<std::string> words;
    for (size_t i = 0; i < file.size(); i += 2) {
        const bool two = i + 1 < file.size();
        char w[64];
        std::snprintf(w, sizeof w, "<%.1f seconds>", two ? (t[i] + t[i + 1]) / 2 : t[i]);
        words.push_back(w);
        P.pictures.push_back({"", std::move(file[i]), two ? std::move(file[i + 1]) : std::vector<uint8_t>()});
        ++P.images;
    }
    P.videos.push_back(std::move(words));
}

// a content value (a string, a list of parts, null) as text; images counted and written as the vision placeholder
inline std::string content_text(const js::Value& c, Prompt* P, bool system) {
    if (c.is_null()) return "";
    if (c.is_str()) return c.s;
    if (c.is_arr()) {
        std::string o;
        for (const auto& it : c.a) {
            if (it.is_str()) { o += it.s; continue; }
            const std::string ty = it["type"].str();
            if (ty == "text" || ty == "input_text" || (ty.empty() && it.has("text"))) o += it["text"].str();
            else if (ty == "image_url" || ty == "image" || ty == "input_image" || it.has("image_url")) {
                if (system) throw Error("System message cannot contain images.");
                if (P) {
                    ++P->images;
                    const js::Value& u = it["image_url"];
                    std::string url = u.is_str() ? u.s : u["url"].str();
                    if (url.empty()) url = it["image"].str();
                    if (url.empty()) url = it["url"].str();
                    if (url.empty()) throw Error("an image part has no url");
                    P->pictures.push_back({std::move(url), {}, {}});
                    o += Prompt::PIC;
                } else o += "<|vision_start|><|image_pad|><|vision_end|>";
            } else if (ty == "video_frames") {
                if (system || !P) throw Error("a video cannot stand here (only in a user's or a tool's message)");
                video_frames(it, *P);
                for (const auto& w : P->videos.back()) o += w + Prompt::PIC;
            } else if (ty == "video" || ty == "video_url" || ty == "input_video") {   // (the server makes frames of them, clip.h)
                throw Error("video input is not supported here");
            } else if (ty == "input_audio" || ty == "audio" || ty == "audio_url") {
                throw Error("audio input is not supported");
            } else throw Error("Unexpected content part type '" + ty + "'.");
        }
        return o;
    }
    return js::dump(c, true);
}

// tool_calls[].function.arguments as an object (OpenAI sends a JSON string)
inline js::Value call_args(const js::Value& fn) {
    const js::Value& a = fn["arguments"];
    if (a.is_obj()) return a;
    if (a.is_null()) return js::Value::object();
    if (a.is_str()) {
        if (trim(a.s).empty()) return js::Value::object();
        js::Value v;
        if (js::parse(a.s, v) && v.is_obj()) return v;
        throw Error("tool call arguments of '" + fn["name"].str() + "' are not a JSON object");
    }
    throw Error("tool call arguments of '" + fn["name"].str() + "' must be an object or a JSON string");
}

inline void tool_calls(Prompt& P, const js::Value& calls, Fmt f, bool content_nonempty) {
    if (!calls.is_arr()) return;
    for (size_t j = 0; j < calls.a.size(); ++j) {
        const js::Value& tc = calls.a[j];
        const js::Value& fn = tc["function"].is_obj() ? tc["function"] : tc;
        if (!fn["name"].is_str()) throw Error("Tool call is missing a function name.");
        if (f == Fmt::Qwen38) P.t(j == 0 ? (content_nonempty ? "\n\n<tool_call>\n<function=" : "<tool_call>\n<function=") : "\n<tool_call>\n<function=");
        else P.t("<tool_call>\n<function=");
        P.d(fn["name"].s);
        P.t(">\n");
        const js::Value args = call_args(fn);
        for (const auto& kv : args.o) {
            P.t("<parameter=");
            P.d(kv.first);
            P.t(">\n");
            P.d(kv.second.is_str() ? kv.second.s : js::dump(kv.second, true));
            P.t("\n</parameter>\n");
        }
        P.t("</function>\n</tool_call>");
    }
}

// the effort the request resolves to: Qwen4 xhigh/high/low/off, Qwen3.8 xhigh/medium/low/off
inline std::string resolve_effort(Fmt f, const std::string& req, int enable_thinking /* -1 unset, 0, 1 */, const std::string& dflt) {
    auto norm = [&](std::string e) -> std::string {
        for (auto& ch : e) ch = (char) std::tolower((unsigned char) ch);
        if (e == "none" || e == "minimal" || e == "off" || e == "false" || e == "disabled") return "off";
        if (e == "max" || e == "xhigh" || e == "maximum") return "xhigh";
        if (f == Fmt::Qwen4) {
            if (e == "medium") return "high";
            if (e == "high" || e == "low") return e;
        } else {
            if (e == "high") return "xhigh";
            if (e == "medium" || e == "low") return e;
        }
        throw Error("Unexpected reasoning effort '" + e + "'");
    };
    std::string e = req.empty() ? norm(dflt) : norm(req);
    if (enable_thinking == 0) {
        if (!req.empty() && e != "off") throw Error("Conflicting thinking settings: enable_thinking=false with reasoning_effort=" + req + ".");
        return "off";
    }
    if (enable_thinking == 1 && e == "off") {
        if (!req.empty()) throw Error("Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.");
        e = norm(dflt == "off" ? "high" : dflt);
        if (e == "off") e = f == Fmt::Qwen4 ? "high" : "xhigh";
    }
    return e;
}

inline const char* role_of(const js::Value& m) {
    static thread_local std::string r;
    r = m["role"].str();
    if (r == "developer") r = "system";
    return r.c_str();
}

inline void render_qwen4(Prompt& P, const js::Value& msgs, const js::Value& tools, const std::string& effort, bool preserve, bool add_gen) {
    P.t("<|im_start|>system\nReasoning effort is set to " + effort + ".");
    if (tools.is_arr() && !tools.a.empty()) {
        P.t("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within "
            "<tools></tools> XML tags:\n<tools>\n");
        for (const auto& tool : tools.a) {
            if (!tool.is_obj()) throw Error("Unexpected tool spec. Expected a function schema dict.");
            js::Value w;
            if (tool["type"].str() == "function" && tool.find("function")) w = tool;
            else {
                w = js::Value::object();
                w.set("type", "function");
                w.set("function", tool.find("function") ? tool["function"] : tool);
            }
            P.d(js::dump(w, true));
            P.t("\n");
        }
        P.t("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n"
            "<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    }
    P.t("<|im_end|>\n");
    P.static_end = P.text.size();
    int last_user = -1;
    if (!preserve)
        for (size_t i = 0; i < msgs.a.size(); ++i) if (std::string(role_of(msgs.a[i])) == "user") last_user = (int) i;
    bool lead = true;
    for (size_t i = 0; i < msgs.a.size(); ++i) {
        const js::Value& m = msgs.a[i];
        const std::string role = role_of(m);
        if (role == "system" || role == "user") {
            P.t("<|im_start|>" + role + "\n");
            P.d(content_text(m["content"], &P, false));
            P.t("<|im_end|>\n");
        } else if (role == "assistant") {
            std::string reasoning;
            if (!preserve && (int) i < last_user) reasoning = "";
            else if (m.find("reasoning_content")) reasoning = trim(content_text(m["reasoning_content"], nullptr, false));
            else if (m.find("reasoning")) reasoning = trim(content_text(m["reasoning"], nullptr, false));
            const std::string content = trim(content_text(m["content"], &P, false));
            P.t("<|im_start|>assistant\n<think>");
            P.d(reasoning);
            P.t("</think>");
            P.d(content);
            tool_calls(P, m["tool_calls"], Fmt::Qwen4, !content.empty());
            P.t("<|im_end|>\n");
        } else if (role == "tool") {
            P.t("<|im_start|>tool\n");
            P.d(content_text(m["content"], &P, false));
            P.t("\n<|im_end|>\n");
        } else throw Error("Unexpected message role '" + role + "'. Supported roles are system, developer, user, assistant and tool.");
        if (lead && role == "system") P.static_end = P.text.size();
        else lead = false;
    }
    if (add_gen) P.t(std::string("<|im_start|>assistant\n<think>") + (effort == "off" ? "</think>" : ""));
}

inline void render_qwen38(Prompt& P, const js::Value& msgs, const js::Value& tools, const std::string& effort, bool preserve, bool add_gen) {
    const size_t n = msgs.a.size();
    size_t nsys = 0;
    std::string merged;
    for (; nsys < n; ++nsys) {
        const std::string role = role_of(msgs.a[nsys]);
        if (role != "system") break;
        const std::string c = trim(content_text(msgs.a[nsys]["content"], nullptr, true));
        if (!c.empty()) merged += (merged.empty() ? "" : "\n") + c;
    }
    std::string instr;
    if (effort == "xhigh")
        instr = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible "
                "alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
    else if (effort == "low")
        instr = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary "
                "elaboration.";
    if (tools.is_arr() && !tools.a.empty()) {
        P.t("<|im_start|>system\n");
        if (!instr.empty()) P.t(instr + "\n\n");
        P.t("# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for (const auto& tool : tools.a) { P.t("\n"); P.d(js::dump(tool, true)); }
        P.t("\n</tools>");
        P.t("\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n"
            "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\n"
            "that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the "
            "specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required "
            "parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function "
            "call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do "
            "not tell the user about function calls\n</IMPORTANT>");
        if (!merged.empty()) { P.t("\n\n"); P.d(merged); }
        P.t("<|im_end|>\n");
    } else if (!merged.empty()) {
        P.t("<|im_start|>system\n" + (instr.empty() ? std::string() : instr + "\n\n"));
        P.d(merged);
        P.t("<|im_end|>\n");
    } else if (!instr.empty()) P.t("<|im_start|>system\n" + instr + "<|im_end|>\n");
    P.static_end = P.text.size();
    // the last user turn that is not only tool responses
    int last_query = (int) n - 1;
    for (int i = (int) n - 1; i >= 0; --i) {
        if (std::string(role_of(msgs.a[i])) != "user") continue;
        const std::string c = trim(content_text(msgs.a[i]["content"], nullptr, false));
        if (!(c.rfind("<tool_response>", 0) == 0 && c.size() >= 16 && c.compare(c.size() - 16, 16, "</tool_response>") == 0)) { last_query = i; break; }
    }
    for (size_t i = nsys; i < n; ++i) {
        const js::Value& m = msgs.a[i];
        const std::string role = role_of(m);
        const std::string content = trim(content_text(m["content"], role == "system" ? nullptr : &P, role == "system"));
        // A system message behind the first turns: the model's template refuses it; here it is a turn of its own where it
        // stands, so that what was read in front of it stays in the cache.
        if (role == "user" || role == "system") {
            P.t("<|im_start|>" + role + "\n");
            P.d(content);
            P.t("<|im_end|>\n");
        } else if (role == "assistant") {
            const std::string reasoning = m["reasoning_content"].is_str() ? trim(m["reasoning_content"].s) : "";
            if (preserve || (int) i > last_query) {
                P.t("<|im_start|>assistant\n<think>\n");
                P.d(reasoning);
                P.t("\n</think>\n\n");
            } else P.t("<|im_start|>assistant\n");
            P.d(content);
            tool_calls(P, m["tool_calls"], Fmt::Qwen38, !content.empty());
            P.t("<|im_end|>\n");
        } else if (role == "tool") {
            if (i > 0 && std::string(role_of(msgs.a[i - 1])) != "tool") P.t("<|im_start|>user");
            P.t("\n<tool_response>\n");
            P.d(content);
            P.t("\n</tool_response>");
            if (i + 1 == n || std::string(role_of(msgs.a[i + 1])) != "tool") P.t("<|im_end|>\n");
        } else throw Error("Unexpected message role '" + role + "'.");
    }
    if (add_gen) P.t(effort == "off" ? "<|im_start|>assistant\n<think>\n\n</think>\n\n" : "<|im_start|>assistant\n<think>\n");
}

inline Prompt render(Fmt f, const js::Value& msgs, const js::Value& tools, const std::string& effort, bool preserve, bool add_gen) {
    if (!msgs.is_arr() || msgs.a.empty()) throw Error("No messages provided.");
    for (const auto& m : msgs.a) if (!m.is_obj() || !m["role"].is_str()) throw Error("every message needs a role");
    Prompt P;
    if (f == Fmt::Qwen4) render_qwen4(P, msgs, tools, effort, preserve, add_gen);
    else render_qwen38(P, msgs, tools, effort, preserve, add_gen);
    P.mark_pictures();
    return P;
}

// ---- the model's output --------------------------------------------------------------------------------------------

struct ToolCall { std::string id, name, args; };

inline std::string rand_id(const char* prefix, int n = 24) {
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    static const char* al = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    std::string s = prefix;
    for (int i = 0; i < n; ++i) s += al[rng() % 62];
    return s;
}

// the JSON type a tool's schema gives a parameter ("" if none)
inline std::string param_type(const js::Value& tools, const std::string& fn, const std::string& key) {
    if (!tools.is_arr()) return "";
    for (const auto& t : tools.a) {
        const js::Value& f = t["function"].is_obj() ? t["function"] : t;
        if (f["name"].str() != fn) continue;
        const js::Value& pr = f["parameters"]["properties"][key];
        if (!pr.is_obj()) return "";
        auto first = [](const js::Value& ty) -> std::string {
            if (ty.is_str()) return ty.s;
            if (ty.is_arr()) for (const auto& x : ty.a) if (x.is_str() && x.s != "null") return x.s;
            return "";
        };
        std::string ty = first(pr["type"]);
        if (ty.empty())
            for (const char* alt : {"anyOf", "oneOf"})
                if (pr[alt].is_arr())
                    for (const auto& o : pr[alt].a) { ty = first(o["type"]); if (!ty.empty()) break; }
        if (ty.empty() && pr["enum"].is_arr() && !pr["enum"].a.empty()) ty = pr["enum"].a[0].is_str() ? "string" : "";
        return ty;
    }
    return "";
}

inline js::Value param_value(const std::string& v, const std::string& ty) {
    if (ty == "string") return js::Value(v);
    js::Value x;
    const std::string tv = trim(v);
    const bool ok = js::parse(tv, x);
    if (ty == "integer" || ty == "number") return ok && x.is_num() ? x : js::Value(v);
    if (ty == "boolean") {
        std::string l = tv;
        for (auto& c : l) c = (char) std::tolower((unsigned char) c);
        if (l == "true" || l == "false") return js::Value(l == "true");
        return js::Value(v);
    }
    if (ty == "null") return ok && x.is_null() ? x : js::Value(v);
    if (ty == "object" || ty == "array") return ok && (x.is_obj() || x.is_arr()) ? x : js::Value(v);
    return ok && (x.is_obj() || x.is_arr()) ? x : js::Value(v);   // no schema: JSON objects and arrays as such
}

// <function=NAME>\n<parameter=K>\nV\n</parameter>\n...</function> (or Qwen2.5's {"name": ..., "arguments": {...}})
inline bool parse_call(const std::string& body, const js::Value& tools, ToolCall& tc) {
    const size_t f = body.find("<function=");
    if (f == std::string::npos) {
        js::Value v;
        if (!js::parse(trim(body), v) || !v.is_obj() || !v["name"].is_str()) return false;
        tc.name = v["name"].s;
        const js::Value& a = v["arguments"].is_null() ? v["parameters"] : v["arguments"];
        tc.args = a.is_str() ? a.s : a.is_obj() ? js::dump(a) : "{}";
        tc.id = rand_id("call_");
        return true;
    }
    const size_t g = body.find('>', f);
    if (g == std::string::npos) return false;
    tc.name = trim(body.substr(f + 10, g - f - 10));
    if (tc.name.empty()) return false;
    js::Value args = js::Value::object();
    size_t p = g + 1;
    const size_t fend = body.find("</function>", p);
    for (;;) {
        const size_t a = body.find("<parameter=", p);
        if (a == std::string::npos || (fend != std::string::npos && a > fend)) break;
        const size_t q = body.find('>', a);
        if (q == std::string::npos) break;
        const std::string key = trim(body.substr(a + 11, q - a - 11));
        size_t vend = body.find("</parameter>", q + 1);
        const size_t next = body.find("<parameter=", q + 1);
        size_t after;
        if (vend == std::string::npos || (next != std::string::npos && next < vend)) {
            vend = next != std::string::npos ? next : fend != std::string::npos ? fend : body.size();
            after = vend;
        } else after = vend + 12;
        std::string v = body.substr(q + 1, vend - q - 1);
        if (!v.empty() && v[0] == '\n') v.erase(0, 1);
        if (!v.empty() && v.back() == '\n') v.pop_back();
        args.set(key, param_value(v, param_type(tools, tc.name, key)));
        p = after;
    }
    tc.args = js::dump(args);
    tc.id = rand_id("call_");
    return true;
}

// a part of a tool call as it is written: a call's first part has its id and name, every part more of the text of its
// arguments (JSON; the parts of a call put together are the whole)
struct CallPart { int index = 0; std::string id, name, args; };

// what the parser released since the last take
struct Delta {
    std::string reasoning, content;
    std::vector<CallPart> calls;
    bool empty() const { return reasoning.empty() && content.empty() && calls.empty(); }
    void append(Delta&& o) {
        reasoning += o.reasoning;
        content += o.content;
        for (auto& c : o.calls) add(std::move(c));
    }
    void add(CallPart&& c) {
        if (!calls.empty() && calls.back().index == c.index && c.id.empty()) calls.back().args += c.args;
        else calls.push_back(std::move(c));
    }
};

// how much of the end of s could be the start of one of the markers
inline size_t partial_end(const std::string& s, const std::vector<std::string>& marks) {
    size_t best = 0;
    for (const auto& m : marks)
        for (size_t k = std::min(m.size() - 1, s.size()); k > best; --k)
            if (s.compare(s.size() - k, k, m, 0, k) == 0) { best = k; break; }
    return best;
}

// JSON text of an array or object as the model writes it, passed on piece by piece: it ends where its brackets close
// (what follows is dropped), and a line break or tab inside a string, which JSON does not allow as such, is escaped.
struct JsonText {
    std::string open;        // the closing brackets still owed
    bool str = false, esc = false, done = false;
    std::string put(const std::string& s) {
        std::string r;
        for (char c : s) {
            if (done) break;
            if (str) {
                if ((unsigned char) c < 0x20) { std::string q = js::dump(js::Value(std::string(1, c))); r += q.substr(1, q.size() - 2); esc = false; continue; }
                r += c;
                if (esc) esc = false;
                else if (c == '\\') esc = true;
                else if (c == '"') str = false;
                continue;
            }
            r += c;
            if (c == '"') str = true;
            else if (c == '{') open += '}';
            else if (c == '[') open += ']';
            else if ((c == '}' || c == ']') && !open.empty()) { open.pop_back(); done = open.empty(); }
        }
        return r;
    }
    std::string end() {   // what closes a text that stopped early
        std::string r;
        if (str) r = esc ? "\\\"" : "\"";
        while (!open.empty()) { r += open.back(); open.pop_back(); }
        str = esc = false;
        done = true;
        return r;
    }
};

// The inside of a <tool_call> block, read as it is written: <function=NAME>, then <parameter=KEY>VALUE</parameter> for
// each argument.  The name goes out as soon as it is whole, a string argument as its text comes (all but an end that
// could be the start of a closing tag), an array or object as its JSON text comes; numbers, booleans and values of no
// known type that look like JSON when they are whole.
struct CallReader {
    const js::Value* schema = nullptr;
    std::vector<ToolCall>* calls = nullptr;   // the calls so far; the one being written is the last
    Delta* out = nullptr;

    bool begun() const { return n_ > 0; }     // a call of this block has gone out
    void start() { st_ = 0; n_ = 0; buf_.clear(); }
    void feed(const std::string& s) {
        buf_ += s;
        while (step(false)) {}
    }
    // the block is over (cut: the answer was cut off inside it, so nothing is made whole)
    void end(bool cut) {
        while (step(!cut)) {}
        if (cut || st_ == 0) return;
        if (st_ == 2) close_value(buf_);
        close_call();
    }

private:
    int st_ = 0;            // 0 before a call's name, 1 between its arguments, 2 inside a value
    int n_ = 0, args_ = 0;
    std::string buf_, key_, type_;
    int kind_ = 0;          // the value: 0 not known yet, 1 a string that goes out as it comes, 2 JSON text likewise, 3 whole at its end
    bool head_ = true;      // the line break after the opening tag is still to come
    JsonText json_;

    void put(const std::string& t) {
        if (t.empty()) return;
        calls->back().args += t;
        CallPart p;
        p.index = (int) calls->size() - 1;
        p.args = t;
        out->add(std::move(p));
    }
    void open_call(const std::string& name) {
        ToolCall tc;
        tc.id = rand_id("call_");
        tc.name = name;
        CallPart p;
        p.index = (int) calls->size();
        p.id = tc.id;
        p.name = name;
        calls->push_back(std::move(tc));
        out->add(std::move(p));
        ++n_;
        args_ = 0;
        put("{");
    }
    void close_call() { put("}"); st_ = 0; }
    static std::string quoted(const std::string& t) { const std::string q = js::dump(js::Value(t)); return q.substr(1, q.size() - 2); }
    void open_value(const std::string& key) {
        key_ = key;
        type_ = schema ? param_type(*schema, calls->back().name, key) : "";
        kind_ = type_ == "string" ? 1 : type_ == "array" || type_ == "object" || type_.empty() ? 0 : 3;
        head_ = true;
        json_ = JsonText{};
        put((args_++ ? "," : "") + js::dump(js::Value(key)) + ":" + (kind_ == 1 ? "\"" : ""));
        st_ = 2;
    }
    // text of the value that is certain to be of it
    void value(std::string t) {
        if (t.empty()) return;
        if (kind_ == 1) put(quoted(t));
        else if (kind_ == 2) put(json_.put(t));
    }
    void close_value(std::string rest) {
        if (head_ && !rest.empty() && rest[0] == '\n') rest.erase(0, 1);
        if (!rest.empty() && rest.back() == '\n') rest.pop_back();
        if (kind_ == 1) { value(rest); put("\""); }
        else if (kind_ == 2) { value(rest); put(json_.end()); }
        else put(js::dump(param_value(rest, type_)));
        st_ = 1;
    }
    bool step(bool last) {
        if (st_ == 0) {
            const size_t f = buf_.find("<function=");
            if (f == std::string::npos) return false;
            const size_t g = buf_.find('>', f);
            if (g == std::string::npos) return false;
            const std::string name = trim(buf_.substr(f + 10, g - f - 10));
            buf_.erase(0, g + 1);
            if (name.empty()) return true;
            open_call(name);
            st_ = 1;
            return true;
        }
        if (st_ == 1) {
            const size_t a = buf_.find("<parameter="), b = buf_.find("</function>");
            if (b != std::string::npos && (a == std::string::npos || b < a)) {
                buf_.erase(0, b + 11);
                close_call();
                return true;
            }
            if (a == std::string::npos) return false;
            const size_t q = buf_.find('>', a);
            if (q == std::string::npos) return false;
            const std::string key = trim(buf_.substr(a + 11, q - a - 11));
            buf_.erase(0, q + 1);
            open_value(key);
            return true;
        }
        // inside a value: up to its closing tag, or the next one's opening, or the end of the call
        if (head_ && !buf_.empty()) {
            if (buf_[0] == '\n') buf_.erase(0, 1);
            head_ = false;
        }
        if (kind_ == 0) {   // JSON or words: its first character says
            size_t i = 0;
            while (i < buf_.size() && is_ws((unsigned char) buf_[i])) ++i;
            if (i < buf_.size() && buf_[i] != '<') {
                const bool js = buf_[i] == (type_ == "object" ? '{' : '[') || (type_.empty() && buf_[i] == '{');
                kind_ = type_.empty() ? (js ? 3 : 1) : js ? 2 : 3;
                if (kind_ == 1) put("\"");
                if (kind_ == 2) buf_.erase(0, i);
            }
        }
        const size_t e = buf_.find("</parameter>"), nx = buf_.find("<parameter=");
        size_t fe = buf_.find("</function>");
        while (fe != std::string::npos) {   // the end of the call only when nothing but the block's end follows
            size_t i = fe + 11;
            while (i < buf_.size() && is_ws((unsigned char) buf_[i])) ++i;
            if (i == buf_.size()) break;
            fe = buf_.find("</function>", fe + 11);
        }
        const size_t at = std::min(e, nx);
        if (at != std::string::npos) {
            const std::string v = buf_.substr(0, at);
            buf_.erase(0, at == e ? at + 12 : at);
            close_value(v);
            return true;
        }
        if (fe != std::string::npos) {
            if (!last) { release(fe); return false; }
            const std::string v = buf_.substr(0, fe);
            buf_.erase(0, fe);
            close_value(v);
            return true;
        }
        release(buf_.size());
        return false;
    }
    void release(size_t n) {
        if (kind_ != 1 && kind_ != 2) return;
        static const std::vector<std::string> marks = {"</parameter>", "\n</parameter>", "<parameter=", "\n<parameter=", "</function>", "\n</function>"};
        std::string t = buf_.substr(0, n);
        t.resize(t.size() - partial_end(t, marks));
        if (n < buf_.size() && !t.empty() && t.back() == '\n') t.pop_back();
        value(t);
        buf_.erase(0, t.size());
    }
};

// token pieces in, OpenAI fields out.  Text is released as soon as it cannot be part of a marker ("</think>",
// "<tool_call>", a stop string) and ends on a whole UTF-8 character; reasoning and content are trimmed as the chat
// template trims them when the turn comes back.
struct OutParser {
    bool reasoning = false;    // the prompt ended inside <think>
    bool may_think = false;    // the model may open <think> itself, as the first thing it writes
    bool tools = false;        // parse <tool_call> blocks
    bool trim_text = true;     // chat: trim reasoning and content; completions: the text as it is
    const js::Value* schema = nullptr;
    std::vector<std::string> stops;

    bool stopped = false;      // a stop string was hit
    std::string full_reasoning, full_content;
    std::vector<ToolCall> calls;
    Delta out;

    void feed(const std::string& piece) {
        if (stopped) return;
        pend_ += piece;
        size_t ok = complete_utf8(pend_);
        if (ok == 0) return;
        std::string text = pend_.substr(0, ok);
        pend_.erase(0, ok);
        process(text);
    }
    // cut: the answer ran into its limit or was stopped, so a call that is being written stays unfinished
    void finish(bool cut = false) {
        if (!stopped && !pend_.empty()) { process(pend_); }   // a cut character, as it is
        pend_.clear();
        if (stopped) return;
        if (mode_ == 0) put_reasoning(buf_, true);
        else if (mode_ == 1) put_content(buf_, true);
        else {
            call_.feed(buf_.substr(fed_));
            end_call(cut);
        }
        buf_.clear();
    }
    Delta take() { Delta d = std::move(out); out = Delta{}; return d; }
    void start() { mode_ = reasoning ? 0 : 1; call_.schema = schema; call_.calls = &calls; call_.out = &out; }

private:
    std::string pend_, buf_, hold_r_, hold_c_;
    int mode_ = 1;            // 0 reasoning, 1 content, 2 inside a tool call
    CallReader call_;
    size_t fed_ = 0;          // how much of buf_ (the block so far) the reader has
    bool started_r_ = false, started_c_ = false;

    static size_t complete_utf8(const std::string& s) {
        // the length of s without a trailing incomplete character
        size_t n = s.size(), i = n;
        int back = 0;
        while (i > 0 && back < 4) {
            const unsigned char c = (unsigned char) s[i - 1];
            if ((c & 0xC0) != 0x80) {
                const int need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
                return (n - (i - 1)) >= (size_t) need ? n : i - 1;
            }
            --i;
            ++back;
        }
        return n;
    }
    void put(std::string s, bool final, bool& started, std::string& hold, std::string& delta, std::string& full) {
        if (!trim_text) { delta += s; full += s; return; }
        if (!started) {
            size_t a = 0;
            while (a < s.size() && is_ws((unsigned char) s[a])) ++a;
            s.erase(0, a);
            if (s.empty()) return;
            started = true;
        }
        s = hold + s;
        hold.clear();
        if (!final) {
            size_t b = s.size();
            while (b > 0 && is_ws((unsigned char) s[b - 1])) --b;
            hold = s.substr(b);
            s.resize(b);
        } else {
            while (!s.empty() && is_ws((unsigned char) s.back())) s.pop_back();
        }
        delta += s;
        full += s;
    }
    void put_reasoning(const std::string& s, bool final) { put(s, final, started_r_, hold_r_, out.reasoning, full_reasoning); }
    void put_content(const std::string& s, bool final) { put(s, final, started_c_, hold_c_, out.content, full_content); }
    // the block in buf_ is over
    void end_call(bool cut) {
        call_.end(cut);
        if (call_.begun()) return;
        // not in the tags' form: {"name": .., "arguments": {..}}, or several of them with the </tool_call> between two
        // forgotten, or no call at all
        std::vector<ToolCall> got(1);
        const js::Value sch = schema ? *schema : js::Value();
        if (!parse_call(buf_, sch, got[0])) {
            static const std::string open = "<tool_call>";
            got.clear();
            for (size_t a = 0; a <= buf_.size();) {
                const size_t b = std::min(buf_.find(open, a), buf_.size());
                got.emplace_back();
                if (b == buf_.size() && a == 0) { got.clear(); break; }
                if (!parse_call(buf_.substr(a, b - a), sch, got.back())) { got.clear(); break; }
                a = b == buf_.size() ? b + 1 : b + open.size();
            }
        }
        if (got.empty()) { put_content("<tool_call>" + buf_ + (cut ? "" : "</tool_call>"), cut); return; }
        for (ToolCall& tc : got) {
            CallPart p;
            p.index = (int) calls.size();
            p.id = tc.id; p.name = tc.name; p.args = tc.args;
            calls.push_back(std::move(tc));
            out.add(std::move(p));
        }
    }
    void process(std::string text) {
        while (!text.empty() && !stopped) {
            buf_ += text;
            text.clear();
            if (mode_ == 0) {
                const size_t f = buf_.find("</think>");
                if (f != std::string::npos) {
                    put_reasoning(buf_.substr(0, f), true);
                    text = buf_.substr(f + 8);
                    buf_.clear();
                    mode_ = 1;
                    continue;
                }
                const size_t h = partial_end(buf_, {"</think>"});
                put_reasoning(buf_.substr(0, buf_.size() - h), false);
                buf_.erase(0, buf_.size() - h);
            } else if (mode_ == 1) {
                if (may_think) {
                    size_t a = 0;
                    while (a < buf_.size() && is_ws((unsigned char) buf_[a])) ++a;
                    static const std::string open = "<think>";
                    const size_t n = std::min(open.size(), buf_.size() - a);
                    if (buf_.compare(a, n, open, 0, n) == 0) {
                        if (n < open.size()) return;   // the rest of it may still come
                        text = buf_.substr(a + n);
                        buf_.clear();
                        mode_ = 0;
                        may_think = false;
                        continue;
                    }
                    may_think = false;
                }
                size_t sf = std::string::npos;
                for (const auto& s : stops) {
                    if (s.empty()) continue;
                    const size_t f = buf_.find(s);
                    if (f != std::string::npos && f < sf) sf = f;
                }
                const size_t tf = tools ? buf_.find("<tool_call>") : std::string::npos;
                if (sf != std::string::npos && (tf == std::string::npos || sf < tf)) {
                    put_content(buf_.substr(0, sf), true);
                    buf_.clear();
                    stopped = true;
                    return;
                }
                if (tf != std::string::npos) {
                    put_content(buf_.substr(0, tf), false);
                    hold_c_.clear();   // whitespace before a call is the template's
                    text = buf_.substr(tf + 11);
                    buf_.clear();
                    mode_ = 2;
                    call_.start();
                    fed_ = 0;
                    continue;
                }
                std::vector<std::string> marks = stops;
                if (tools) marks.push_back("<tool_call>");
                const size_t h = marks.empty() ? 0 : partial_end(buf_, marks);
                put_content(buf_.substr(0, buf_.size() - h), false);
                buf_.erase(0, buf_.size() - h);
            } else {
                const size_t f = buf_.find("</tool_call>", fed_ > 11 ? fed_ - 11 : 0);
                const size_t n = f != std::string::npos ? f : buf_.size() - partial_end(buf_, {"</tool_call>"});
                if (n > fed_) { call_.feed(buf_.substr(fed_, n - fed_)); fed_ = n; }
                if (f == std::string::npos) return;
                text = buf_.substr(f + 12);
                buf_.resize(f);
                end_call(false);
                buf_.clear();
                mode_ = 1;
                started_c_ = started_c_ && calls.empty();   // whitespace between calls is dropped
            }
        }
    }
};

}  // namespace chat
