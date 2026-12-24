#!/usr/bin/env python3
# What a client sees while it waits, on a running `autumn-engine serve`: the progress of the prompt and of its pictures
# (return_progress), the speeds with every piece, and a tool call as it is written (standard library only).
# usage: python3 stream_test.py [--port 8080] [--picture FILE] [--text FILE] [--only progress,picture,speed,tools]
import argparse, base64, http.client, json, struct, sys, time, zlib

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8080)
ap.add_argument("--picture", help="a PNG or JPEG file (the server runs with --mmproj)")
ap.add_argument("--text", help="a long text file, for the prompt whose progress is watched")
ap.add_argument("--chars", type=int, default=120000, help="how much of it")
ap.add_argument("--only", default="")
args = ap.parse_args()
fails = []


def check(name, ok, more=""):
    print(("ok    " if ok else "FAIL  ") + name + (": " + more if more else ""), flush=True)
    if not ok:
        fails.append(name)


def want(name):
    return not args.only or name in args.only.split(",")


def stream(body, stop_after=None):
    """[(seconds since the request, event)]"""
    c = http.client.HTTPConnection(args.host, args.port, timeout=600)
    t0 = time.time()
    c.request("POST", "/v1/chat/completions", body=json.dumps(dict(body, stream=True)), headers={"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        return r.status, json.loads(r.read())
    ev = []
    for line in r:
        line = line.decode().strip()
        if line == "data: [DONE]":
            break
        if line.startswith("data: "):
            ev.append((time.time() - t0, json.loads(line[6:])))
            if stop_after and len(ev) >= stop_after:
                break
    c.close()
    return 200, ev


def progress(ev):
    return [(t, e["prompt_progress"]) for t, e in ev if "prompt_progress" in e]


def first_words(ev):
    for t, e in ev:
        d = (e.get("choices") or [{}])[0].get("delta") or {}
        if d.get("content") or d.get("reasoning_content") or d.get("tool_calls"):
            return t
    return 0


stamp = "%d " % time.time_ns()   # a beginning no cached prompt has
if want("progress"):
    text = open(args.text, errors="replace").read()[: args.chars] if args.text else "".join("Line %d of a long list of numbers: %d.\n" % (i, i * i * 7919 % 100003) for i in range(6000))
    msgs = [{"role": "user", "content": stamp + text + "\n\nHow many lines are there? One sentence."}]
    b = dict(messages=msgs, temperature=0, max_tokens=24, reasoning_effort="off", return_progress=True, timings_per_token=True)
    s, ev = stream(b)
    p = progress(ev)
    n = [x["processed"] for _, x in p]
    tot = p[0][1]["total"]
    gaps = [b[0] - a[0] for a, b in zip(p, p[1:])]
    tf = first_words(ev)
    check("progress: it only grows, to the whole prompt", n == sorted(n) and n[-1] == tot, "%d pieces, %d tokens in %.1f s" % (len(p), tot, tf))
    check("progress: often enough", len(p) >= min(10, tf / 0.25) and max(gaps) < max(1.0, tf / 4), "longest pause %.2f s" % max(gaps))
    check("progress: it starts at once", p[0][0] < 0.5, "%.2f s" % p[0][0])
    at = [next((round(t / tf, 2) for t, x in p if x["processed"] >= q * tot), 1) for q in (0.25, 0.5, 0.75)]
    check("progress: near the clock", all(abs(a - q) < 0.3 for a, q in zip(at, (0.25, 0.5, 0.75))), "a quarter, half and three quarters at %s of the time" % at)
    sp = [x["processed"] / x["time_ms"] * 1000 for _, x in p if x["time_ms"] > 0]
    last = ev[-1][1]["timings"]["prompt_per_second"]
    check("progress: the speed comes to the final one", abs(sp[-1] / last - 1) < 0.02, "%.0f then %.0f, at the end %.0f tok/s" % (sp[0], sp[len(sp) // 2], last))
    s, ev = stream(dict(b, messages=msgs + [{"role": "assistant", "content": "Many."}, {"role": "user", "content": "Are you sure?"}]))
    p = progress(ev)
    check("progress: a cached beginning is told as such", p[0][1]["cache"] > 0.9 * p[0][1]["total"] and p[0][1]["processed"] >= p[0][1]["cache"], json.dumps(p[0][1]))
    s, ev = stream({k: v for k, v in b.items() if k != "return_progress"} | {"messages": [{"role": "user", "content": "Hi"}]})
    check("progress: only when it is asked for", not progress(ev))

if want("picture") and args.picture:
    raw = open(args.picture, "rb").read()
    url = "data:image/%s;base64," % ("png" if raw[:4] == b"\x89PNG" else "jpeg") + base64.b64encode(raw).decode()
    msgs = [{"role": "user", "content": [{"type": "text", "text": stamp + "What is in these two pictures? One sentence."}] + [{"type": "image_url", "image_url": {"url": url}}] * 2}]
    s, ev = stream(dict(messages=msgs, temperature=0, max_tokens=24, reasoning_effort="off", return_progress=True))
    p = progress(ev)
    order = []
    for _, x in p:
        if not order or order[-1] != x["image"]:
            order.append(x["image"])
    parts = {i: [x["image_part"] for _, x in p if x["image"] == i] for i in (1, 2)}
    check("picture: first the pictures, then the text", order == [1, 2, 0] and p[0][1]["images"] == 2, "%s, %d pieces in %.2f s" % (order, len(p), first_words(ev)))
    check("picture: how far each is", all(v == sorted(v) and v[-1] == 1 for v in parts.values()), json.dumps(parts))
    part = lambda k, d: struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
    broken = b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", 640, 480, 8, 2, 0, 0, 0)) + part(b"IDAT", b"not a picture") + part(b"IEND", b"")
    broken = "data:image/png;base64," + base64.b64encode(broken).decode()
    s, ev = stream(dict(messages=[{"role": "user", "content": [{"type": "text", "text": stamp}, {"type": "image_url", "image_url": {"url": broken}}]}], max_tokens=5, return_progress=True))
    e = ev if s != 200 else next((x for _, x in ev if "error" in x), {})
    check("picture: one that cannot be read is an error in the stream", "error" in e, json.dumps(e)[:160])

if want("speed"):
    s, ev = stream(dict(messages=[{"role": "user", "content": stamp + "Write a Python class for a bank account with deposits, withdrawals and a history."}], temperature=0, max_tokens=300, reasoning_effort="off", timings_per_token=True))
    t = [e["timings"] for _, e in ev if "timings" in e]
    keys = ("prompt_n", "cache_n", "prompt_per_second", "predicted_n", "predicted_per_second")
    check("speed: every piece has the numbers of both", all(all(k in x for k in keys) and x["prompt_per_second"] > 0 for x in t), "%d pieces" % len(t))
    r = [x["recent_per_second"] for x in t if "recent_per_second" in x and x["predicted_n"] > 20]
    check("speed: the speed of now is near that of the whole", all(0.4 < x / t[-1]["predicted_per_second"] < 2 for x in r), "%.0f to %.0f, over the whole %.0f tok/s" % (min(r), max(r), t[-1]["predicted_per_second"]))
    gaps = [b[0] - a[0] for a, b in zip(ev, ev[1:])]
    check("speed: no long pause between pieces", max(gaps) < 0.6, "%.2f s" % max(gaps))

if want("tools"):
    tools = [{"type": "function", "function": {"name": "write_file", "description": "Write a file.", "parameters": {"type": "object", "properties": {
        "path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "integer"}, "tags": {"type": "array", "items": {"type": "string"}}}, "required": ["path", "content"]}}}]
    msgs = [{"role": "user", "content": stamp + "Write a Python file snake.py with a complete terminal snake game of about 80 lines, with mode 420 and the tags game and demo. Call the tool, say nothing else."}]
    b = dict(messages=msgs, tools=tools, temperature=0, max_tokens=2500, reasoning_effort="off")
    s, ev = stream(b)
    calls, times, bad = {}, [], 0
    for t, e in ev:
        for x in ((e.get("choices") or [{}])[0].get("delta") or {}).get("tool_calls") or []:
            c = calls.setdefault(x["index"], {"id": "", "name": "", "args": ""})
            c["id"] += x.get("id") or ""
            c["name"] += x["function"].get("name") or ""
            c["args"] += x["function"].get("arguments") or ""
            times.append(t)
    fin = ev[-1][1]["choices"][0]["finish_reason"]
    c = calls.get(0, {"args": "null", "name": "", "id": ""})
    a = json.loads(c["args"]) or {}
    check("tools: a call in parts", len(times) > 50 and c["name"] == "write_file" and c["id"].startswith("call_") and fin == "tool_calls", "%d parts over %.1f s" % (len(times), times[-1] - times[0]))
    check("tools: the parts make its arguments", set(a) >= {"path", "content"} and "def " in a["content"] and a.get("mode", 420) == 420 and isinstance(a.get("tags", []), list), "%d characters, %s" % (len(a.get("content", "")), sorted(a)))
    c2 = http.client.HTTPConnection(args.host, args.port, timeout=600)
    c2.request("POST", "/v1/chat/completions", body=json.dumps(b), headers={"Content-Type": "application/json"})
    m = json.loads(c2.getresponse().read())["choices"][0]
    w = json.loads(m["message"]["tool_calls"][0]["function"]["arguments"])
    check("tools: the same call without a stream", m["finish_reason"] == "tool_calls" and set(w) == set(a), "content %s" % ("equal" if w == a else "differs (a last bit of the cards)"))
    s, ev = stream(dict(b, max_tokens=60))
    got = "".join(x["function"].get("arguments") or "" for _, e in ev for x in ((e.get("choices") or [{}])[0].get("delta") or {}).get("tool_calls") or [])
    check("tools: one cut off by its limit stays unfinished", ev[-1][1]["choices"][0]["finish_reason"] == "length" and got and not got.endswith("}"), repr(got[-30:]))

print("%d failed" % len(fails) if fails else "all ok")
sys.exit(1 if fails else 0)
