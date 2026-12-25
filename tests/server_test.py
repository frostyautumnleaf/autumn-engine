#!/usr/bin/env python3
# End-to-end checks of `autumn-engine serve` (standard library only).
# usage: python3 server_test.py [--port 8080] [--ref FILE] [--only NAME,...]
import argparse, http.client, json, socket, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8080)
ap.add_argument("--ref", help="a plain greedy `run` output of the CSV prompt (160 tokens, effort off) to compare with")
ap.add_argument("--only", default="")
ap.add_argument("--code", help="a long prompt file (the layer-split prefill)")
ap.add_argument("--ref-code", help="a plain greedy `run` output of that prompt (300 tokens, effort off)")
args = ap.parse_args()
CSV = "Write a Python function that parses a CSV file and returns the rows as dictionaries, with error handling."
fails = []


def call(method, path, body=None, timeout=600):
    c = http.client.HTTPConnection(args.host, args.port, timeout=timeout)
    c.request(method, path, body=json.dumps(body) if body is not None else None, headers={"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, json.loads(data) if data and data[:1] in (b"{", b"[") else data.decode()


def stream(path, body, stop_after=None):
    """the SSE events of a streamed request (stop_after: close the connection after that many chunks)"""
    c = http.client.HTTPConnection(args.host, args.port, timeout=600)
    c.request("POST", path, body=json.dumps(dict(body, stream=True)), headers={"Content-Type": "application/json"})
    r = c.getresponse()
    assert r.status == 200, (r.status, r.read())
    ev, times = [], []
    while True:
        line = r.readline()
        if not line:
            break
        line = line.decode().strip()
        if not line.startswith("data: "):
            continue
        d = line[6:]
        if d == "[DONE]":
            break
        ev.append(json.loads(d))
        times.append(time.time())
        if stop_after and len(ev) >= stop_after:
            c.sock.shutdown(socket.SHUT_RDWR)
            c.close()
            return ev, times
    c.close()
    return ev, times


def check(name, cond, info=""):
    print(("ok   " if cond else "FAIL ") + name + (" -- " + info if info else ""))
    if not cond:
        fails.append(name)


def want(name):
    return not args.only or name in args.only.split(",")


def call_parts(ev):
    """the tool calls of a stream, their parts put together by their index"""
    calls = {}
    for e in ev:
        for tc in (e["choices"][0]["delta"].get("tool_calls") or []) if e.get("choices") else []:
            c = calls.setdefault(tc["index"], {"id": "", "function": {"name": "", "arguments": ""}})
            c["id"] += tc.get("id") or ""
            for k in ("name", "arguments"):
                c["function"][k] += tc["function"].get(k) or ""
    return [calls[i] for i in sorted(calls)]


def chat(msgs, **kw):
    b = dict(messages=msgs, **kw)
    return call("POST", "/v1/chat/completions", b)


for _ in range(600):
    try:
        s, b = call("GET", "/health", timeout=5)
        if s == 200:
            break
    except OSError:
        pass
    time.sleep(1)
check("health", s == 200, str(b))
s, b = call("GET", "/v1/models")
check("models", s == 200 and b["data"][0]["id"], str(b)[:200])
s, props = call("GET", "/props")
print("props:", json.dumps(props)[:400])

greedy = dict(temperature=0, max_tokens=160, reasoning_effort="off")
first = None
if want("greedy"):
    s, r = chat([{"role": "user", "content": CSV}], **greedy)
    first = r["choices"][0]["message"]["content"]
    t = r["timings"]
    print("greedy: %d prompt (%d cached) %.0f ms, %d tokens %.1f tok/s, TTFT %.0f ms, drafts %s/%s" % (
        t["prompt_n"], t["cache_n"], t["prompt_ms"], t["predicted_n"], t["predicted_per_second"], t["ttft_ms"], t.get("draft_n_accepted"), t.get("draft_n")))
    check("greedy finish", r["choices"][0]["finish_reason"] == "length", r["choices"][0]["finish_reason"])
    check("usage", r["usage"]["completion_tokens"] == 160 and r["usage"]["prompt_tokens"] == t["prompt_n"] + t["cache_n"], json.dumps(r["usage"]))
    if args.ref:
        ref = open(args.ref, encoding="utf-8", errors="replace").read()
        check("greedy == run's output", first == ref.strip(), "first difference at %d" % next((i for i, (a, b2) in enumerate(zip(first, ref.strip())) if a != b2), min(len(first), len(ref))))

    # the same request again: the whole prompt from the cache, the same text
    s, r2 = chat([{"role": "user", "content": CSV}], **greedy)
    t2 = r2["timings"]
    check("repeat: prompt from the cache", t2["prompt_n"] == 0 and t2["cache_n"] == t["prompt_n"], "prompt_n %d cache_n %d ttft %.0f ms" % (t2["prompt_n"], t2["cache_n"], t2["ttft_ms"]))
    check("repeat: same text", r2["choices"][0]["message"]["content"] == first)

    # streamed: the same text, chunk by chunk, with timings in the chunks
    ev, times = stream("/v1/chat/completions", dict(messages=[{"role": "user", "content": CSV}], **greedy))
    text = "".join(e["choices"][0]["delta"].get("content") or "" for e in ev if e.get("choices"))
    fin = [e for e in ev if e.get("choices") and e["choices"][0].get("finish_reason")]
    check("stream: same text", text == first, "%d chars vs %d" % (len(text), len(first)))
    check("stream: one finish chunk", len(fin) == 1 and fin[0]["choices"][0]["finish_reason"] == "length")
    check("stream: per-chunk timings", all("timings" in e for e in ev), "")
    print("stream: %d chunks over %.2f s; last timings %s" % (len(ev), times[-1] - times[0], json.dumps(fin[0]["timings"])[:300]))

    # no cache: the same text from a fresh sequence (the reset is complete)
    s, r3 = chat([{"role": "user", "content": CSV}], cache_prompt=False, **greedy)
    check("no cache: same text", r3["choices"][0]["message"]["content"] == first and r3["timings"]["cache_n"] == 0)

if want("multiturn"):
    m1 = [{"role": "user", "content": "Name three prime numbers."}]
    s, r = chat(m1, temperature=0, max_tokens=60, reasoning_effort="off")
    a = r["choices"][0]["message"]["content"]
    m2 = m1 + [{"role": "assistant", "content": a}, {"role": "user", "content": "Now add them up."}]
    s, r2 = chat(m2, temperature=0, max_tokens=60, reasoning_effort="off")
    t = r2["timings"]
    check("multiturn: earlier turns from the cache", t["cache_n"] >= r["usage"]["prompt_tokens"] + r["usage"]["completion_tokens"] - 2,
          "cache_n %d of %d (previous prompt %d + answer %d)" % (t["cache_n"], t["cache_n"] + t["prompt_n"], r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"]))
    # the same conversation in a fresh sequence: the same answer
    s, r3 = chat(m2, temperature=0, max_tokens=60, reasoning_effort="off", cache_prompt=False)
    check("multiturn: cached = fresh", r3["choices"][0]["message"]["content"] == r2["choices"][0]["message"]["content"],
          repr(r2["choices"][0]["message"]["content"][:80]) + " vs " + repr(r3["choices"][0]["message"]["content"][:80]))

if want("thinking"):
    s, r = chat([{"role": "user", "content": "What is 17 * 23? Answer with the number."}], temperature=0, max_tokens=600, reasoning_effort="low")
    msg = r["choices"][0]["message"]
    check("thinking: reasoning_content and content", bool(msg.get("reasoning_content")) and "391" in (msg.get("content") or ""),
          repr((msg.get("reasoning_content") or "")[:60]) + " / " + repr((msg.get("content") or "")[:60]))
    check("thinking: reasoning tokens counted", r["usage"]["completion_tokens_details"]["reasoning_tokens"] > 0, json.dumps(r["usage"]))
    ev, _ = stream("/v1/chat/completions", dict(messages=[{"role": "user", "content": "What is 17 * 23? Answer with the number."}], temperature=0, max_tokens=600, reasoning_effort="low"))
    rs = "".join(e["choices"][0]["delta"].get("reasoning_content") or "" for e in ev if e.get("choices"))
    cs = "".join(e["choices"][0]["delta"].get("content") or "" for e in ev if e.get("choices"))
    check("thinking: streamed = whole", rs == msg.get("reasoning_content") and cs == msg.get("content"), repr(rs[-40:]) + " | " + repr(cs[:40]))

tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather in a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                                                          "days": {"type": "integer"}}, "required": ["city"]}}}]
if want("tools"):
    q = [{"role": "user", "content": "What's the weather in Paris for the next 3 days, in celsius? Use the tool."}]
    s, r = chat(q, tools=tools, temperature=0, max_tokens=400, reasoning_effort="off")
    ch = r["choices"][0]
    calls = ch["message"].get("tool_calls") or []
    ok = ch["finish_reason"] == "tool_calls" and calls and calls[0]["function"]["name"] == "get_weather"
    args_ = json.loads(calls[0]["function"]["arguments"]) if calls else {}
    check("tools: a call", ok and args_.get("city") == "Paris" and args_.get("days") == 3, json.dumps(ch)[:300])
    ev, _ = stream("/v1/chat/completions", dict(messages=q, tools=tools, temperature=0, max_tokens=400, reasoning_effort="off"))
    sc = call_parts(ev)
    check("tools: streamed call", sc and sc[0]["function"]["name"] == "get_weather" and json.loads(sc[0]["function"]["arguments"]) == args_, json.dumps(sc)[:200])
    if calls:
        q2 = q + [{"role": "assistant", "content": ch["message"].get("content"), "tool_calls": calls},
                  {"role": "tool", "tool_call_id": calls[0]["id"], "content": json.dumps({"forecast": ["sunny 22C", "cloudy 19C", "rain 16C"]})}]
        s, r2 = chat(q2, tools=tools, temperature=0, max_tokens=200, reasoning_effort="off")
        c2 = r2["choices"][0]
        check("tools: answer from the result", c2["finish_reason"] == "stop" and "22" in (c2["message"]["content"] or ""), (c2["message"]["content"] or "")[:120])
        check("tools: the call turn from the cache", r2["timings"]["cache_n"] > 0, "cache_n %d" % r2["timings"]["cache_n"])

if want("tool_choice"):
    tools2 = tools + [{"type": "function", "function": {"name": "get_time", "description": "Get the current time in a time zone",
                       "parameters": {"type": "object", "properties": {"zone": {"type": "string"}}, "required": ["zone"]}}}]
    q = [{"role": "user", "content": "Hello! How are you today?"}]   # nothing a tool is needed for
    s, r = chat(q, tools=tools2, temperature=0, max_tokens=200, reasoning_effort="off")
    check("tool_choice auto: no call for a greeting", s == 200 and not r["choices"][0]["message"].get("tool_calls"), json.dumps(r["choices"][0])[:200])
    for eff in ("off", "low"):
        s, r = chat(q, tools=tools2, temperature=0, max_tokens=600, reasoning_effort=eff, tool_choice="required")
        c0 = r["choices"][0] if s == 200 else {"message": {}, "finish_reason": None}
        calls = c0["message"].get("tool_calls") or []
        check("tool_choice required (effort %s): a call" % eff, c0["finish_reason"] == "tool_calls" and calls and calls[0]["function"]["name"] in ("get_weather", "get_time"),
              json.dumps(r)[:300])
        s, r = chat(q, tools=tools2, temperature=0, max_tokens=600, reasoning_effort=eff, tool_choice={"type": "function", "function": {"name": "get_time"}})
        c0 = r["choices"][0] if s == 200 else {"message": {}, "finish_reason": None}
        calls = c0["message"].get("tool_calls") or []
        check("tool_choice named (effort %s): that function" % eff, bool(calls) and calls[0]["function"]["name"] == "get_time" and bool(json.loads(calls[0]["function"]["arguments"]).get("zone")),
              json.dumps(r)[:300])
    # with thinking on, the call is forced only once the reasoning is over
    s, r = chat([{"role": "user", "content": "What is 17 * 23? Work it out, then also check the time in Tokyo."}], tools=tools2, temperature=0, max_tokens=1500,
                reasoning_effort="high", tool_choice={"type": "function", "function": {"name": "get_time"}})
    c0 = r["choices"][0] if s == 200 else {"message": {}, "finish_reason": None}
    calls = c0["message"].get("tool_calls") or []
    check("tool_choice named (effort high): reasoning, then the call", bool(c0["message"].get("reasoning_content")) and bool(calls) and calls[0]["function"]["name"] == "get_time",
          json.dumps(r)[:300])
    ev, _ = stream("/v1/chat/completions", dict(messages=q, tools=tools2, temperature=0, max_tokens=600, reasoning_effort="off", tool_choice={"type": "function", "function": {"name": "get_time"}}))
    sc = call_parts(ev)
    check("tool_choice named: streamed", sc and sc[0]["function"]["name"] == "get_time", json.dumps(sc)[:200])
    s, r = chat(q, tools=tools2, max_tokens=50, tool_choice={"type": "function", "function": {"name": "nope"}})
    check("tool_choice: an unknown function -> 400", s == 400, str(r)[:120])
    s, r = chat(q, max_tokens=50, tool_choice="required")
    check("tool_choice required without tools -> 400", s == 400, str(r)[:120])

if want("stop"):
    s, r = chat([{"role": "user", "content": "Count from 1 to 20, separated by commas."}], temperature=0, max_tokens=100, reasoning_effort="off", stop=["7"])
    c = r["choices"][0]["message"]["content"]
    check("stop string", r["choices"][0]["finish_reason"] == "stop" and "7" not in c and c.rstrip().endswith("6,"), repr(c))

if want("completions"):
    s, r = call("POST", "/v1/completions", dict(prompt="The capital of France is", max_tokens=8, temperature=0))
    check("completions", s == 200 and "Paris" in r["choices"][0]["text"], json.dumps(r)[:200])
    ev, _ = stream("/v1/completions", dict(prompt="The capital of France is", max_tokens=8, temperature=0))
    check("completions: streamed", "".join(e["choices"][0]["text"] for e in ev if e.get("choices")) == r["choices"][0]["text"])

if want("logprobs"):
    s, r = chat([{"role": "user", "content": "Say yes."}], temperature=0, max_tokens=5, reasoning_effort="off", logprobs=True, top_logprobs=3)
    lp = r["choices"][0]["logprobs"]["content"]
    check("logprobs", len(lp) >= 1 and len(lp[0]["top_logprobs"]) == 3 and lp[0]["logprob"] <= 0, json.dumps(lp[:1])[:200])

if want("sampling"):
    b = dict(temperature=0.8, top_p=0.95, max_tokens=80, reasoning_effort="off", seed=11)
    s, r1 = chat([{"role": "user", "content": "Write a haiku about autumn."}], **b)
    s, r2 = chat([{"role": "user", "content": "Write a haiku about autumn."}], **b)
    check("sampling: a seed repeats", r1["choices"][0]["message"]["content"] == r2["choices"][0]["message"]["content"], repr(r1["choices"][0]["message"]["content"][:60]))
    f = dict(b); f.pop("seed")
    for name, x in (("no seed", {}), ("seed -1", {"seed": -1})):
        t = {chat([{"role": "user", "content": "Write a haiku about autumn."}], **f, **x)[1]["choices"][0]["message"]["content"] for _ in range(4)}
        check("sampling: %s is random each time" % name, len(t) >= 3, "%d different of 4" % len(t))
    big = {chat([{"role": "user", "content": "Write a haiku about autumn."}], **f, seed=2**64 - 1)[1]["choices"][0]["message"]["content"] for _ in range(2)}
    check("sampling: the largest seed repeats", len(big) == 1, "")
    for bad in ("x", 1.5, True, 2**64):
        s, r = chat([{"role": "user", "content": "Hi"}], max_tokens=1, seed=bad)
        check("sampling: seed %r is refused" % (bad,), s == 400, str(r)[:120])
    s, r3 = chat([{"role": "user", "content": "Write a haiku about autumn."}], presence_penalty=1.5, **b)
    check("sampling: presence penalty runs", s == 200 and r3["choices"][0]["message"]["content"], "")

if want("cancel"):
    ev, _ = stream("/v1/chat/completions", dict(messages=[{"role": "user", "content": "Write a long story about a lighthouse."}], temperature=0, max_tokens=2000, reasoning_effort="off"), stop_after=5)
    time.sleep(1.0)
    t0 = time.time()
    s, r = chat([{"role": "user", "content": "Say hi."}], temperature=0, max_tokens=5, reasoning_effort="off")
    check("cancel: the next request is served at once", s == 200 and time.time() - t0 < 10, "%.1f s" % (time.time() - t0))

if want("snapshot"):
    # a long system prompt shared by two conversations: the second starts from the snapshot at the system part's end
    # (its question has one certain answer, and only the system part tells it: a near-tie would fall either way as experts move)
    rules = " ".join("Rule %d: answer politely, cite sources when you can, and keep each answer under %d words." % (i, 50 + i) for i in range(40))
    sys_m = {"role": "system", "content": "You are a support assistant. " + rules}
    s, r1 = chat([sys_m, {"role": "user", "content": "What is rule 7?"}], temperature=0, max_tokens=40, reasoning_effort="off")
    s, r2 = chat([sys_m, {"role": "user", "content": "What is the word limit of rule 12? Answer with the number only."}], temperature=0, max_tokens=40, reasoning_effort="off")
    s, r3 = chat([sys_m, {"role": "user", "content": "What is the word limit of rule 12? Answer with the number only."}], temperature=0, max_tokens=40, reasoning_effort="off", cache_prompt=False)
    t2 = r2["timings"]
    check("snapshot: second conversation from the system part", t2["cache_n"] > 500 and t2["prompt_n"] < 40, "cache_n %d prompt_n %d restore %.1f ms" % (t2["cache_n"], t2["prompt_n"], t2["restore_ms"]))
    check("snapshot: read", "62" in r2["choices"][0]["message"]["content"], repr(r2["choices"][0]["message"]["content"][:60]))
    check("snapshot: restored = fresh", r2["choices"][0]["message"]["content"] == r3["choices"][0]["message"]["content"],
          repr(r2["choices"][0]["message"]["content"][:60]) + " vs " + repr(r3["choices"][0]["message"]["content"][:60]))

if want("late"):
    # a system message in the middle of a chat (a chat program's word that a tool was switched): answered, read, and what was read before it kept.
    # The question has one certain answer, and only that message tells it: a near-tie would fall either way as experts move between the cards and the CPU.
    m = [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Name three rivers in Europe."}]
    b = dict(tools=tools, temperature=0, max_tokens=120, reasoning_effort="off")
    s, r1 = chat(m, **b)
    m += [{"role": "assistant", "content": r1["choices"][0]["message"]["content"]},
          {"role": "system", "content": "The tool get_weather was switched off by Marguerite."},
          {"role": "user", "content": "Who switched the tool off? Answer with the first name only."}]
    s, r2 = chat(m, **b)
    check("late system message: answered", s == 200, str(r2)[:160])
    if s == 200:
        c0, t = r2["choices"][0], r2["timings"]
        check("late system message: read", not c0["message"].get("tool_calls") and "Marguerite" in (c0["message"]["content"] or ""), json.dumps(c0)[:200])
        check("late system message: the turns before it from the cache", t["cache_n"] >= r1["usage"]["prompt_tokens"] + r1["usage"]["completion_tokens"] - 2, "cache_n %d of %d" % (t["cache_n"], r2["usage"]["prompt_tokens"]))
        s, r3 = chat(m, cache_prompt=False, **b)
        check("late system message: cached = fresh", r3["choices"][0]["message"]["content"] == c0["message"]["content"], repr(r3["choices"][0]["message"]["content"])[:100])

if want("long") and args.code:
    code = open(args.code, encoding="utf-8").read()
    s, r = chat([{"role": "user", "content": code}], temperature=0, max_tokens=300, reasoning_effort="off", cache_prompt=False)
    t = r["timings"]
    print("long: %d prompt tokens in %.0f ms (%s, %.0f tok/s), %d tokens at %.1f tok/s" % (t["prompt_n"], t["prompt_ms"], t["prompt_path"], t["prompt_per_second"], t["predicted_n"], t["predicted_per_second"]))
    if args.ref_code:
        ref = open(args.ref_code, encoding="utf-8", errors="replace").read()
        c = r["choices"][0]["message"]["content"]
        check("long: == run's output", c == ref.strip(), "first difference at %d" % next((i for i, (a2, b2) in enumerate(zip(c, ref.strip())) if a2 != b2), min(len(c), len(ref))))
    m2 = [{"role": "user", "content": code}, {"role": "assistant", "content": r["choices"][0]["message"]["content"]}, {"role": "user", "content": "Summarize that in one sentence."}]
    s, r2 = chat(m2, temperature=0, max_tokens=60, reasoning_effort="off")
    t2 = r2["timings"]
    check("long: follow-up from the cache", t2["cache_n"] > t["prompt_n"], "cache_n %d prompt_n %d, %.0f ms" % (t2["cache_n"], t2["prompt_n"], t2["prompt_ms"]))

if want("errors"):
    s, r = call("POST", "/v1/chat/completions", {"messages": "nope"})
    check("errors: bad messages -> 400", s == 400 and "error" in r, str(r)[:120])
    s, r = call("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x" * 10}], "n": 3})
    check("errors: n > 1 -> 400", s == 400, str(r)[:120])
    s, r = call("GET", "/nothing")
    check("errors: 404", s == 404)

s, m = call("GET", "/metrics")
print("\n".join(l for l in m.splitlines() if not l.startswith("#")))
print("FAILED: " + ", ".join(fails) if fails else "all passed")
sys.exit(1 if fails else 0)
