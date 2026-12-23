#!/usr/bin/env python3
# Pictures through any OpenAI-compatible server: each request sends one synthetic 1920x1080 picture (tests/
# make_pictures.py) as a base64 data URI with a question whose answer is known, streams the answer and times it on the
# client (time to the first token, decode rate). Every request changes one pixel of the picture and starts with a
# fresh nonce, so no server can take the picture's encoding or the prompt from a cache.
# usage: python3 bench_pictures.py PORT LABEL --dir PICTURES [--only ui,chart] [--fmt png|jpg|both] [--reps N] [--out FILE]
import argparse, base64, http.client, io, json, random, re, string, sys, time
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("port", type=int)
ap.add_argument("label")
ap.add_argument("--dir", default="pictures")
ap.add_argument("--only", default="")
ap.add_argument("--fmt", default="both")
ap.add_argument("--reps", type=int, default=1)
ap.add_argument("--describe", type=int, default=0, help="also ask for a description of this many tokens (decode speed with a picture)")
ap.add_argument("--out", default="")
args = ap.parse_args()

CASES = [
    ("ui", "What is the total amount on this invoice? Answer with the amount only.", lambda a: "1,284.50" in a or "1284.50" in a),
    ("chart", "Which day had the most visitors, and how many? Answer in a few words.", lambda a: re.search(r"thu", a, re.I) and "25" in a),
    ("scene", "How many trees are in this picture? Answer with a number only.", lambda a: re.search(r"\b(3|three)\b", a, re.I)),
    ("noise", "What word is written in large letters in this picture? Answer with the word only.", lambda a: "AUTUMN" in a.upper()),
]


def nonce():
    return "Request " + "".join(random.choice(string.ascii_lowercase) for _ in range(12)) + ".\n"


def picture(name, fmt):
    im = Image.open("%s/%s.%s" % (args.dir, name, fmt)).convert("RGB")
    im.putpixel((random.randrange(1920), random.randrange(1080)), (random.randrange(256), random.randrange(256), random.randrange(256)))
    b = io.BytesIO()
    im.save(b, "PNG" if fmt == "png" else "JPEG", quality=90)
    return "data:image/%s;base64,%s" % ("png" if fmt == "png" else "jpeg", base64.b64encode(b.getvalue()).decode())


def run(url, question, max_tokens):
    msgs = [{"role": "user", "content": [{"type": "text", "text": nonce()}, {"type": "image_url", "image_url": {"url": url}},
                                         {"type": "text", "text": question}]}]
    body = json.dumps({"messages": msgs, "max_tokens": max_tokens, "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
                       "chat_template_kwargs": {"enable_thinking": False}})
    c = http.client.HTTPConnection("127.0.0.1", args.port, timeout=1800)
    t0 = time.time()
    c.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        return {"error": "%d %s" % (r.status, r.read()[:300])}
    t_first = t_last = None
    n = 0
    text = ""
    usage = timings = None
    buf = b""
    while True:
        chunk = r.read1(65536) if hasattr(r, "read1") else r.read(1)
        if not chunk:
            break
        buf += chunk
        while b"\n\n" in buf:
            ev, buf = buf.split(b"\n\n", 1)
            for line in ev.split(b"\n"):
                if not line.startswith(b"data: "):
                    continue
                d = line[6:]
                if d == b"[DONE]":
                    continue
                o = json.loads(d)
                if o.get("usage"):
                    usage = o["usage"]
                if o.get("timings"):
                    timings = o["timings"]
                for ch in o.get("choices") or []:
                    piece = (ch.get("delta") or {}).get("content") or ""
                    if piece:
                        now = time.time()
                        if t_first is None:
                            t_first = now
                        t_last = now
                        n += 1
                        text += piece
    t_end = time.time()
    res = {"ttft": (t_first or t_end) - t0, "total": t_end - t0, "text": text, "chunks": n}
    if usage:
        res["prompt_tokens"] = usage.get("prompt_tokens")
        res["completion_tokens"] = usage.get("completion_tokens")
        if res["completion_tokens"] and t_first and t_last > t_first:
            res["decode"] = (res["completion_tokens"] - 1) / (t_last - t_first)
    if timings:
        res["timings"] = timings
    return res


results = []
fmts = ["png", "jpg"] if args.fmt == "both" else [args.fmt]
for rep in range(args.reps):
    for name, q, ok in CASES:
        if args.only and name not in args.only.split(","):
            continue
        for fmt in fmts:
            url = picture(name, fmt)
            r = run(url, q, 40)
            if "error" in r:
                print("%-8s %-6s %-4s ERROR %s" % (args.label, name, fmt, r["error"]), flush=True)
                continue
            r.update(case=name, fmt=fmt, bytes=len(url), correct=bool(ok(r["text"])))
            results.append(r)
            print("%-8s %-6s %-4s prompt %5s  TTFT %6.3f s  answer %-40s %s" % (args.label, name, fmt, r.get("prompt_tokens"), r["ttft"],
                  repr(r["text"].strip()[:38]), "ok" if r["correct"] else "WRONG"), flush=True)
            if args.describe:
                r2 = run(picture(name, fmt), "Describe this picture in detail.", args.describe)
                if "error" not in r2:
                    r2.update(case=name + "_describe", fmt=fmt)
                    results.append(r2)
                    print("%-8s %-6s %-4s describe: TTFT %6.3f s, %s tokens at %.1f tok/s" % (args.label, name, fmt, r2["ttft"], r2.get("completion_tokens"),
                          r2.get("decode", 0)), flush=True)
if args.out:
    json.dump(results, open(args.out, "w"), indent=1)
