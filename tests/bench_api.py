#!/usr/bin/env python3
# The same requests against any OpenAI-compatible server, timed on the client from the stream: time to the first
# token, the decode rate after it, the prompt's size from the usage.  Each request starts with a fresh nonce, so no
# server can take its prompt from a cache (the follow-up case then measures the cache on purpose).
# usage: python3 bench_api.py PORT LABEL [--code FILE] [--long FILE] [--only a,b] [--reps N]
import argparse, http.client, json, random, string, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("port", type=int)
ap.add_argument("label")
ap.add_argument("--code", help="a code prompt file (about 4,400 tokens)")
ap.add_argument("--long", help="a long prompt file (tens of thousands of tokens)")
ap.add_argument("--only", default="")
ap.add_argument("--reps", type=int, default=1)
ap.add_argument("--out", default="")
args = ap.parse_args()


def nonce():
    return "Request " + "".join(random.choice(string.ascii_lowercase) for _ in range(12)) + ".\n"


def run(messages, max_tokens, tools=None):
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    if tools:
        body["tools"] = tools
    c = http.client.HTTPConnection("127.0.0.1", args.port, timeout=1800)
    t0 = time.time()
    c.request("POST", "/v1/chat/completions", body=json.dumps(body), headers={"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError("%d %s" % (r.status, r.read()[:300]))
    t_first = t_last = None
    n_chunks, usage, text, timings = 0, None, "", None
    while True:
        line = r.readline()
        if not line:
            break
        line = line.decode("utf-8", "replace").strip()
        if not line.startswith("data: "):
            continue
        d = line[6:]
        if d == "[DONE]":
            break
        e = json.loads(d)
        if e.get("usage"):
            usage = e["usage"]
        if e.get("timings"):
            timings = e["timings"]
        for ch in e.get("choices") or []:
            dl = ch.get("delta") or {}
            piece = (dl.get("content") or "") + (dl.get("reasoning_content") or "") + (dl.get("reasoning") or "")
            if piece or dl.get("tool_calls"):
                now = time.time()
                if t_first is None:
                    t_first = now
                t_last = now
                n_chunks += 1
                text += piece
    c.close()
    t_end = time.time()
    n = usage["completion_tokens"] if usage else n_chunks
    pt = usage["prompt_tokens"] if usage else 0
    ttft = (t_first - t0) if t_first else float("nan")
    dec = (n - 1) / (t_last - t_first) if t_first and t_last > t_first and n > 1 else float("nan")
    return dict(prompt_tokens=pt, completion_tokens=n, ttft_s=ttft, decode_tps=dec, total_s=t_end - t0, chunks=n_chunks, text=text,
                server_timings=timings)


prompts = ["Write a Python function that parses a CSV file and returns the rows as dictionaries, with error handling.",
           "Write a detailed explanation of how a hash map works, with an example in C.",
           "Tell a long story about a lighthouse keeper who finds a strange map.",
           "Explain the causes of the French Revolution in depth."]
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather in a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                                                          "days": {"type": "integer"}}, "required": ["city"]}}}]
rules = " ".join("Rule %d: answer politely, cite sources when you can, and keep each answer under %d words." % (i, 50 + i) for i in range(40))

cases = []
for i, p in enumerate(prompts):
    cases.append(("decode%d" % i, lambda p=p: [{"role": "user", "content": nonce() + p}], 500, None))
cases.append(("tools", lambda: [{"role": "user", "content": nonce() + "What's the weather in Paris for the next 3 days, in celsius? Use the tool."}], 100, tools))
cases.append(("system990", lambda: [{"role": "system", "content": nonce() + "You are a support assistant. " + rules}, {"role": "user", "content": "What is rule 7?"}], 60, None))
if args.code:
    code = open(args.code, encoding="utf-8").read()
    cases.append(("code4k", lambda: [{"role": "user", "content": nonce() + code}], 300, None))
if args.long:
    longp = open(args.long, encoding="utf-8").read()
    cases.append(("long", lambda: [{"role": "user", "content": nonce() + longp}], 100, None))

results = []
for name, mk, mt, tl in cases:
    if args.only and name not in args.only.split(","):
        continue
    for rep in range(args.reps):
        msgs = mk()
        r = run(msgs, mt, tl)
        results.append(dict(case=name, rep=rep, **{k: v for k, v in r.items() if k != "text"}))
        print("%-10s %-9s prompt %6d  TTFT %7.3f s (%7.0f prompt tok/s)  %4d tokens  decode %6.1f tok/s  total %6.2f s" % (
            args.label, name, r["prompt_tokens"], r["ttft_s"], r["prompt_tokens"] / r["ttft_s"] if r["ttft_s"] > 0 else 0, r["completion_tokens"],
            r["decode_tps"], r["total_s"]), flush=True)
        if name == "system990" and rep == args.reps - 1:
            # the follow-up turn of the same conversation: what a server's cache gives
            msgs2 = msgs + [{"role": "assistant", "content": r["text"]}, {"role": "user", "content": "And rule 12?"}]
            r2 = run(msgs2, 60)
            results.append(dict(case="followup", rep=0, **{k: v for k, v in r2.items() if k != "text"}))
            print("%-10s %-9s prompt %6d  TTFT %7.3f s  %4d tokens  decode %6.1f tok/s" % (args.label, "followup", r2["prompt_tokens"], r2["ttft_s"],
                                                                                         r2["completion_tokens"], r2["decode_tps"]), flush=True)
if args.out:
    json.dump(results, open(args.out, "w"), indent=1)
