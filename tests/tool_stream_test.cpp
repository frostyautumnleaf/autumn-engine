// The tool calls the output parser gives piece by piece, against the same text parsed whole (chat::parse_call): random
// calls cut at random places.  g++ -std=c++17 -O2 -Isrc -o /path/tool_stream_test tests/tool_stream_test.cpp
#include <cstdio>
#include <random>
#include "chat.h"
#include <tuple>
using js::Value;

static int fails = 0;
static void check(bool ok, const std::string& what) { if (!ok) { ++fails; std::printf("FAIL %s\n", what.c_str()); } }

struct Got { std::string content, reasoning; std::vector<chat::ToolCall> calls; int parts = 0; std::string longest; };
static Got run(const std::string& text, const Value& tools, std::mt19937& rng, int most, bool cut, bool dsml = false) {
    chat::OutParser p;
    p.tools = true;
    if (dsml) p.tag = chat::dsml_tags();
    p.schema = &tools;
    p.start();
    Got g;
    auto take = [&] {
        chat::Delta d = p.take();
        g.content += d.content;
        for (auto& c : d.calls) {
            ++g.parts;
            if (!c.id.empty()) { check(c.index == (int) g.calls.size(), "a new call's index"); g.calls.push_back({c.id, c.name, ""}); }
            check(c.index < (int) g.calls.size(), "a part of a call that has begun");
            if (c.index < (int) g.calls.size()) g.calls[c.index].args += c.args;
        }
    };
    for (size_t i = 0; i < text.size();) {
        const size_t n = 1 + rng() % most;
        p.feed(text.substr(i, n));
        i += n;
        take();
    }
    p.finish(cut);
    take();
    check(p.calls.size() == g.calls.size(), "as many calls as were sent");
    for (size_t i = 0; i < std::min(p.calls.size(), g.calls.size()); ++i) check(p.calls[i].args == g.calls[i].args && p.calls[i].id == g.calls[i].id, "the parts are the whole");
    return g;
}

int main() {
    // JSON calls, one of them not closed; and text that is no call
    for (const auto& [text, want] : std::vector<std::pair<std::string, size_t>>{
             {"<tool_call>\n{\"name\": \"a\", \"arguments\": {\"x\": \"<tool_call>\"}}\n</tool_call>", 1},
             {"<tool_call>\n{\"name\": \"a\", \"arguments\": {}}\n<tool_call>\n{\"name\": \"b\", \"arguments\": {\"y\": 2}}\n</tool_call>", 2},
             {"<tool_call>\nnot a call\n<tool_call>\n{\"name\": \"b\", \"arguments\": {}}\n</tool_call>", 0}}) {
        chat::OutParser p;
        p.tools = true;
        p.start();
        std::string shown;
        for (const char c : text) { p.feed(std::string(1, c)); shown += p.take().content; }
        p.finish();
        shown += p.take().content;
        if (p.calls.size() != want || (want == 0) != (shown == text)) { std::printf("FAIL JSON calls: %zu of %zu, shown %s\n", p.calls.size(), want, shown.c_str()); return 1; }
    }
    // a template that leaves <think> to the model
    for (const auto& [text, think, say] : std::vector<std::tuple<std::string, std::string, std::string>>{
             {"\n<think>\nwhy\n</think>\n\nbecause <think>", "why", "because <think>"}, {"<thin air", "", "<thin air"}, {"plain", "", "plain"}}) {
        chat::OutParser p;
        p.may_think = true;
        p.start();
        for (const char c : text) p.feed(std::string(1, c));
        p.finish();
        if (p.full_reasoning != think || p.full_content != say) { std::printf("FAIL a <think> of the model's: %s | %s\n", p.full_reasoning.c_str(), p.full_content.c_str()); return 1; }
    }

    Value tools;
    if (!js::parse(R"([{"type":"function","function":{"name":"write_file","parameters":{"type":"object","properties":{
        "path":{"type":"string"},"text":{"type":"string"},"mode":{"type":"integer"},"ratio":{"type":"number"},"force":{"type":"boolean"},
        "edits":{"type":"array"},"meta":{"type":"object"},"free":{}}}}}])", tools)) return 1;
    std::mt19937 rng(1);
    const std::vector<std::string> str = {"a", " b", "\n", "\n\n", "  x = \"q\"\\n", "\t", "é", "日本", "😀", "<", "</", "</p>", "<parameter", "</param", "{\"k\": [1, 2]}", "</functio", "\"", "\\",
                                          "if a < b:\n    return", "</function> more", "123", "<tool_call"};
    const std::vector<std::string> arr = {"[]", "[1, 2, 3]", "[{\"old\": \"a\\nb\", \"new\": \"c \\\"d\\\"\"}]", "[\n  {\"name\": \"x\", \"v\": [true, null]},\n  {\"y\": {\"z\": 1.5}}\n]"};
    const std::vector<std::string> obj = {"{}", "{\"a\": 1}", "{\"a\": {\"b\": [\"}\", \"]\"]}}"};
    int n = 0;
    for (int trial = 0; trial < 20000; ++trial) {
        std::string body = "\n<function=write_file>\n";
        std::vector<std::string> keys = {"path", "text", "mode", "ratio", "force", "edits", "meta", "free", "unknown"};
        std::shuffle(keys.begin(), keys.end(), rng);
        const int nk = rng() % 6;
        bool odd = false;
        for (int i = 0; i < nk; ++i) {
            std::string v;
            if (keys[i] == "mode") v = rng() % 5 ? "42" : "many";
            else if (keys[i] == "ratio") v = "0.25";
            else if (keys[i] == "force") v = rng() % 2 ? "True" : "false";
            else if (keys[i] == "edits") v = arr[rng() % arr.size()];
            else if (keys[i] == "meta") v = obj[rng() % obj.size()];
            else for (int k = rng() % 8; k > 0; --k) v += str[rng() % str.size()];
            odd |= v.find("</function>") != std::string::npos;   // the whole parser takes the rest of such a call for text after it
            body += "<parameter=" + keys[i] + ">\n" + v + "\n</parameter>\n";
        }
        body += "</function>\n";
        chat::ToolCall whole;
        check(chat::parse_call(body, tools, whole), "the whole parser reads it");
        const std::string text = "Some words.\n\n<tool_call>" + body + "</tool_call>";
        const Got g = run(text, tools, rng, 1 + rng() % 12, false);
        check(g.content == "Some words.", "the words before it: " + g.content);
        check(g.calls.size() == 1 && g.calls[0].name == "write_file", "one call");
        if (g.calls.size() != 1) continue;
        Value a, b;
        check(js::parse(g.calls[0].args, a), "the arguments are JSON: " + g.calls[0].args);
        js::parse(whole.args, b);
        if (!odd) check(js::dump(a) == js::dump(b), "the same arguments:\n  " + js::dump(a) + "\n  " + js::dump(b));
        ++n;
    }
    // a call goes out while it is written, one that is cut off stays open, two in one answer, the other form, no call
    {
        const std::string text = "<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n<parameter=text>\n" + std::string(400, 'z');
        Got g = run(text, tools, rng, 5, true);
        check(g.calls.size() == 1 && g.parts > 50 && g.calls[0].args == "{\"path\":\"a.txt\",\"text\":\"" + std::string(400, 'z'), "cut off: " + std::to_string(g.parts) + " parts");
        g = run(text, tools, rng, 5, false);
        check(g.calls.size() == 1 && g.calls[0].args.size() > 420 && g.calls[0].args.substr(g.calls[0].args.size() - 3) == "z\"}", "ended by the model without its tags");
        g = run("<tool_call>\n<function=write_file>\n<parameter=edits>\n[{\"a\": \"x\ny\"}, 5", tools, rng, 3, false);
        check(g.calls.size() == 1 && g.calls[0].args == "{\"edits\":[{\"a\": \"x\\ny\"}, 5]}", "an array left open: " + (g.calls.empty() ? "" : g.calls[0].args));
        const std::string one = "<tool_call>\n<function=write_file>\n<parameter=mode>\n1\n</parameter>\n</function>\n</tool_call>";
        g = run(one + "\n" + one, tools, rng, 7, false);
        check(g.calls.size() == 2 && g.calls[1].args == "{\"mode\":1}" && g.content.empty(), "two calls");
        g = run("<tool_call>\n{\"name\": \"write_file\", \"arguments\": {\"mode\": 2}}\n</tool_call>", tools, rng, 7, false);
        check(g.calls.size() == 1 && g.calls[0].name == "write_file" && g.calls[0].args == "{\"mode\":2}", "the JSON form");
        g = run("<tool_call>\nnothing\n</tool_call> after", tools, rng, 7, false);
        check(g.calls.empty() && g.content == "<tool_call>\nnothing\n</tool_call> after", "no call: " + g.content);
        g = run("<tool_call>\n<function=noargs>\n</function>\n</tool_call>", tools, rng, 7, false);
        check(g.calls.size() == 1 && g.calls[0].args == "{}", "no arguments");
    }
    // DeepSeek's tags: the values stand as they are, a flag says which are strings
    {
        const std::string D = "｜DSML｜ ";
        for (int trial = 0; trial < 20000; ++trial) {
            std::string text = "Some words.\n\n<" + D + "calls>";
            std::vector<std::string> want;
            const int nc = 1 + rng() % 3;
            for (int c = 0; c < nc; ++c) {
                std::vector<std::string> keys = {"path", "text", "mode", "ratio", "force", "edits", "meta", "free", "unknown"};
                std::shuffle(keys.begin(), keys.end(), rng);
                Value args = Value::object();
                text += "\n<" + D + "invoke name=\"write_file\">\n";
                for (int i = 0, nk = rng() % 6; i < nk; ++i) {
                    std::string v;
                    bool txt = false;
                    if (keys[i] == "mode") v = "42";
                    else if (keys[i] == "ratio") v = "0.25";
                    else if (keys[i] == "force") v = rng() % 2 ? "true" : "false";
                    else if (keys[i] == "edits") v = arr[rng() % arr.size()];
                    else if (keys[i] == "meta") v = obj[rng() % obj.size()];
                    else if (keys[i] == "unknown" && rng() % 2) v = rng() % 2 ? "[1, {\"a\": null}]" : "7";
                    else { txt = true; for (int k = rng() % 8; k > 0; --k) v += str[rng() % str.size()]; }
                    Value x;
                    if (!txt) js::parse(v, x);
                    args.set(keys[i], txt ? Value(v) : x);
                    text += "<" + D + "parameter name=\"" + keys[i] + "\" string=\"" + (txt ? "true" : "false") + "\">" + v + "</" + D + "parameter>\n";
                }
                text += "</" + D + "invoke>";
                want.push_back(js::dump(args));
            }
            text += "\n</" + D + "calls>";
            const Got g = run(text, tools, rng, 1 + rng() % 12, false, true);
            check(g.content == "Some words.", "DSML: the words before it: " + g.content);
            check(g.calls.size() == want.size(), "DSML: as many calls");
            for (size_t c = 0; c < std::min(want.size(), g.calls.size()); ++c) {
                Value a;
                check(g.calls[c].name == "write_file" && js::parse(g.calls[c].args, a) && js::dump(a) == want[c], "DSML: the same arguments:\n  " + g.calls[c].args + "\n  " + want[c]);
            }
            ++n;
        }
        Got g = run("<" + D + "calls>\n<" + D + "invoke name=\"write_file\">\n<" + D + "parameter name=\"text\" string=\"true\">" + std::string(400, 'z'), tools, rng, 5, true, true);
        check(g.calls.size() == 1 && g.parts > 50 && g.calls[0].args == "{\"text\":\"" + std::string(400, 'z'), "DSML: cut off: " + std::to_string(g.parts) + " parts");
        g = run("<" + D + "calls>\nnothing\n</" + D + "calls> after", tools, rng, 7, false, true);
        check(g.calls.empty() && g.content == "<" + D + "calls>\nnothing\n</" + D + "calls> after", "DSML: no call: " + g.content);
        g = run("<" + D + "calls>\n<" + D + "invoke name=\"noargs\">\n</" + D + "invoke>\n</" + D + "calls>", tools, rng, 7, false, true);
        check(g.calls.size() == 1 && g.calls[0].name == "noargs" && g.calls[0].args == "{}", "DSML: no arguments");
        g = run("<" + D + "calls>\n<" + D + "invoke name=\"write_file\">\n<" + D + "parameter name=\"mode\" string=\"true\">7</" + D + "parameter>\n</" + D + "invoke>\n</" + D + "calls>", tools, rng, 7, false, true);
        check(g.calls.size() == 1 && g.calls[0].args == "{\"mode\":7}", "DSML: a number marked as a string: " + (g.calls.empty() ? "" : g.calls[0].args));
    }
    std::printf("%d random calls, %s\n", n, fails ? (std::to_string(fails) + " FAILED").c_str() : "all ok");
    return fails != 0;
}
