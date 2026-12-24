#!/usr/bin/env python3
# The requests Autumn Natter sends, against any OpenAI-compatible server: its body (stream with usage, progress and
# per-token timings) and its sampling fields, sent with every request:
#     temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, repeat_penalty 1.0, presence_penalty 0.0,
#     reasoning_budget_tokens 4096
# and no thinking switch (the server's own default: thinking on). Each request starts with a fresh nonce, so nothing
# comes from a prompt cache. Timed on the client from the stream.
#
#   decode    short questions, answered with thinking; the stream is read up to --tokens tokens (the request is not
#             changed: the client stops reading and closes it). Tokens are counted from each chunk's timings.predicted_n
#             (a chunk can carry several tokens); "pieces" are the chunks with text
#   prompt    a long text cut to about --sizes tokens, then a question; the time to the first token is the prompt's
#             time (the stream is closed after a few tokens)
#   picture   a 1920x1080 picture (tests/make_pictures.py) and a question; --full reads the whole answer and checks it
#
# usage: python3 bench_natter.py PORT LABEL [--only decode,prompt,picture] [--reps N] [--tokens N]
#        [--long FILE --sizes 1700,3300,...] [--pictures DIR] [--full] [--out FILE.json]
import argparse, base64, http.client, json, os, random, re, string, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("port", type=int)
ap.add_argument("label")
ap.add_argument("--only", default="decode,prompt,picture")
ap.add_argument("--reps", type=int, default=2)
ap.add_argument("--tokens", type=int, default=1000)
ap.add_argument("--long", default="long256k.txt")
ap.add_argument("--sizes", default="1700,3300,7000,17000")
ap.add_argument("--chars-per-token", type=float, default=3.41)
ap.add_argument("--pictures", default="pictures")
ap.add_argument("--full", action="store_true")
ap.add_argument("--out", default="")
ap.add_argument("--seed", type=int, help="repeat the same client-side nonces and image edits")
args = ap.parse_args()
if args.seed is not None:
    random.seed(args.seed)

NATTER = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "repeat_penalty": 1.0, "presence_penalty": 0.0,
          "reasoning_budget_tokens": 4096}


def nonce():
    return "Request " + "".join(random.choice(string.ascii_lowercase) for _ in range(12)) + ".\n"


def run(messages, stop_after):
    body = {"messages": messages, "stream": True, "stream_options": {"include_usage": True}, "return_progress": True,
            "timings_per_token": True}
    body.update(NATTER)
    c = http.client.HTTPConnection("127.0.0.1", args.port, timeout=3600)
    t0 = time.time()
    c.request("POST", "/v1/chat/completions", body=json.dumps(body), headers={"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError("%d %s" % (r.status, r.read()[:300]))
    t_first = t_last = answer_start = None
    stages = {}
    n, usage, content, reasoning, cut = 0, None, "", "", False
    # tokens: the timings' predicted_n of each chunk (both servers send it with timings_per_token); a chunk may carry
    # several tokens (the engine sends a round of kept drafts at once), so pieces undercount them
    pn = pn_first = pn_last = None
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
        if isinstance(e.get("timings"), dict) and e["timings"].get("predicted_n") is not None:
            pn = e["timings"]["predicted_n"]
        if isinstance(e.get("timings"), dict):
            for key in ("image_tokens", "image_ms", "prompt_ms", "cache_n", "loop_passes"):
                if key in e["timings"]:
                    stages[key] = e["timings"][key]
        for ch in e.get("choices") or []:
            dl = ch.get("delta") or {}
            c_piece = dl.get("content") or ""
            r_piece = (dl.get("reasoning_content") or "") + (dl.get("reasoning") or "")
            if c_piece or r_piece:
                now = time.time()
                if t_first is None:
                    t_first = now
                    pn_first = pn
                if c_piece and answer_start is None:
                    answer_start = now - t0
                t_last = now
                pn_last = pn
                n += 1
                content += c_piece
                reasoning += r_piece
        if stop_after and (pn_last if pn_last is not None else n) >= stop_after:
            cut = True
            break
    c.close()
    ttft = (t_first - t0) if t_first else None
    rate = (n - 1) / (t_last - t_first) if t_first and t_last and t_last > t_first and n > 1 else None
    tok_rate = ((pn_last - pn_first) / (t_last - t_first) if pn_first is not None and pn_last is not None and t_last > t_first
                and pn_last > pn_first else None)
    toks = (usage or {}).get("completion_tokens")
    return {**stages, "answer_start": answer_start, "ttft": ttft, "pieces": n, "rate": rate, "tokens": pn_last, "tok_rate": tok_rate, "prompt_tokens": (usage or {}).get("prompt_tokens"),
            "completion_tokens": toks, "cut": cut, "content": content, "reasoning_chars": len(reasoning),
            "wall": time.time() - t0}


results = []


def show(case, r, extra=""):
    def f(v, fmt):
        return fmt % v if v is not None else "-"
    print("%-9s %-28s prompt %6s  ttft %7s s  %5d pieces %7s/s  %5s tokens %7s tok/s  %s%s" % (
        args.label, case, r["prompt_tokens"] or "?", f(r["ttft"], "%.3f"), r["pieces"], f(r["rate"], "%.1f"),
        r["tokens"] if r["tokens"] is not None else "?", f(r["tok_rate"], "%.1f"),
        "cut" if r["cut"] else "done", extra), flush=True)
    rr = dict(r)
    rr["case"] = case
    results.append(rr)


only = set(args.only.split(","))
QUESTIONS = [
    ("csv", "Write a Python function that parses a CSV file and returns the rows as dictionaries, with error handling."),
    ("hashmap", "Write a detailed explanation of how a hash map works, with an example in C."),
    ("story", "Tell a long story about a lighthouse keeper who finds a strange map."),
]
if "decode" in only:
    for rep in range(args.reps):
        for name, q in QUESTIONS:
            show("decode/" + name, run([{"role": "user", "content": nonce() + q}], args.tokens))

if "prompt" in only:
    text = open(args.long, encoding="utf-8").read()
    for size in [int(s) for s in args.sizes.split(",") if s]:
        for rep in range(args.reps):
            part = text[:int(size * args.chars_per_token)]
            msg = nonce() + part + "\n\nIn one sentence: what is the text above about?"
            show("prompt/%d" % size, run([{"role": "user", "content": msg}], 4))

if "picture" in only:
    from PIL import Image
    import io
    cases = [
        ("ui", "What is the total amount on this invoice? Answer with the amount only.", lambda a: "1,284.50" in a or "1284.50" in a),
        ("chart", "Which day had the most visitors, and how many? Answer in a few words.", lambda a: re.search(r"thu", a, re.I) and "25" in a),
        ("scene", "How many trees are in this picture? Answer with a number only.", lambda a: re.search(r"\b(3|three)\b", a, re.I)),
        ("noise", "What word is written in large letters in this picture? Answer with the word only.", lambda a: "AUTUMN" in a.upper()),
    ]

    def picture(name, fmt):   # one changed pixel: no server takes the picture from a cache
        im = Image.open(os.path.join(args.pictures, "%s.%s" % (name, fmt))).convert("RGB")
        im.putpixel((random.randrange(1920), random.randrange(1080)), (random.randrange(256), random.randrange(256), random.randrange(256)))
        b = io.BytesIO()
        im.save(b, "PNG" if fmt == "png" else "JPEG", quality=90)
        return "data:image/%s;base64,%s" % ("png" if fmt == "png" else "jpeg", base64.b64encode(b.getvalue()).decode())

    for rep in range(args.reps):
        for name, q, good in cases:
            for fmt in ("png", "jpg"):
                msgs = [{"role": "user", "content": [{"type": "text", "text": nonce() + q},
                                                     {"type": "image_url", "image_url": {"url": picture(name, fmt)}}]}]
                r = run(msgs, 0 if args.full else 4)
                ok = ""
                if args.full:
                    r["correct"] = bool(good(r["content"]))
                    ok = "  answer %r %s" % (r["content"].strip()[-50:], "right" if r["correct"] else "WRONG")
                show("picture/%s.%s" % (name, fmt), r, ok)

if args.out:
    json.dump(results, open(args.out, "w"), indent=1)
