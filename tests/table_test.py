#!/usr/bin/env python3
# The same requests to a server, its answers and speeds to a file; with a second file, the two compared: a start with
# --offload-ngram-table must answer word for word what one without it does (both with --no-rebalance).
#   python3 table_test.py PORT OUT.json [OTHER.json] [--long TEXTFILE]
import http.client, json, sys, time
args = [a for a in sys.argv[1:]]
long_text = ""
if "--long" in args:
    i = args.index("--long")
    long_text = open(args[i + 1], encoding="utf-8", errors="replace").read()
    del args[i:i + 2]
port, out = int(args[0]), args[1]


def ask(path, body):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    c.request("POST", path, json.dumps(body), {"content-type": "application/json"})
    r = json.loads(c.getresponse().read())
    c.close()
    return r


STORY = "Tell a story of about 500 words about a clockmaker who repairs a clock that runs backwards."
CODE = "Write a Python class for a least-recently-used cache with get, put and a size limit, with doctests. Then explain it briefly."
res = {}
def one(name, text, n, **kw):
    r = ask("/v1/chat/completions", dict({"messages": [{"role": "user", "content": text}], "max_tokens": n, "reasoning_effort": "off", "cache_prompt": False}, **kw))
    if "choices" not in r: print(name, r); sys.exit(1)
    t = r["timings"]
    res[name] = {"text": r["choices"][0]["message"]["content"], "prompt_n": t["prompt_n"], "prompt": t["prompt_per_second"], "path": t.get("prompt_path"), "gen_n": t["predicted_n"], "gen": t["predicted_per_second"], "ttft": t["ttft_ms"]}
    print("%-26s %6d prompt tokens %7.0f tok/s  TTFT %6.0f ms | %4d written at %6.1f tok/s" % (name, t["prompt_n"], t["prompt_per_second"], t["ttft_ms"], t["predicted_n"], t["predicted_per_second"]), flush=True)

one("warm-up", "Say hello.", 30, temperature=0)
for k in range(2):
    one("code %d" % (k + 1), CODE, 400, temperature=0)
    one("story %d" % (k + 1), STORY, 400, temperature=0)
one("story, seed 5", STORY, 400, temperature=1.0, top_p=0.95, top_k=20, seed=5)
if long_text:
    for name, a, n in (("900 tokens", 100000, 3600), ("4,000 tokens", 200000, 16000), ("30,000 tokens", 300000, 120000), ("30,000 tokens again", 300000, 120000)):
        one(name, long_text[a:a + n] + "\n\nWhat is this text about? Two sentences.", 60, temperature=0)
json.dump(res, open(out, "w"))
if len(args) > 2:
    other = json.load(open(args[2]))
    bad = [k for k in res if k in other and res[k]["text"] != other[k]["text"]]
    print("answers the same: %d of %d%s" % (len(res) - len(bad), len(res), "; not: " + ", ".join(bad) if bad else ""))
    for k in res: print("%-26s prompt %6.0f against %6.0f tok/s (%+.1f%%), writing %6.1f against %6.1f (%+.1f%%)" % (k, res[k]["prompt"], other[k]["prompt"], 100 * (res[k]["prompt"] / max(1, other[k]["prompt"]) - 1), res[k]["gen"], other[k]["gen"], 100 * (res[k]["gen"] / max(.1, other[k]["gen"]) - 1)))
    sys.exit(1 if bad else 0)
