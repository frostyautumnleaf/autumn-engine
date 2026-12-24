#!/usr/bin/env python3
# Several chats at once on `autumn-engine serve --parallel N` (standard library only).  Start the server with
# --no-rebalance: an expert that moves between a card and the CPU changes the last bits, and with them now and then a word.
#   same     greedy answers of N chats that run together, token for token those of each chat alone; then the same with
#            fixed seeds
#   stop     one of them stopped half way: the others unchanged, the slot free again
#   follow   each chat's next turn, all at once: read from its own cache
#   share    a long beginning that chats have in common is copied from one slot to the others
#   mixed    a long prompt that arrives while others answer: they go on meanwhile
#   speed    tokens a second for 1, 2, .. N chats
# usage: python3 parallel_test.py PORT [--n 4] [--tokens 160] [--only NAME,...] [--long FILE]
import argparse, http.client, json, socket, sys, threading, time

ap = argparse.ArgumentParser()
ap.add_argument("port", type=int)
ap.add_argument("--n", type=int, default=4)
ap.add_argument("--tokens", type=int, default=160)
ap.add_argument("--only", default="")
ap.add_argument("--long", default="")
args = ap.parse_args()
fails = []
ASK = ["Write a Python function that parses a CSV file and returns the rows as dictionaries, with error handling.",
       "Explain in detail how a transistor works, for a curious twelve year old.",
       "Tell a short story about a lighthouse keeper who finds a message in a bottle.",
       "List the planets of the solar system with two facts about each.",
       "Write a C program that sorts an array with quicksort, and explain each step.",
       "What are the causes of the French Revolution? Answer in a few paragraphs.",
       "Give me a recipe for a vegetable lasagne with exact amounts.",
       "Compare TCP and UDP and say when to use each."]


def check(name, cond, info=""):
    print(("ok   " if cond else "FAIL ") + name + (" -- " + info if info else ""), flush=True)
    if not cond:
        fails.append(name)


def get(path):
    c = http.client.HTTPConnection("127.0.0.1", args.port, timeout=60)
    c.request("GET", path)
    r = c.getresponse()
    return json.loads(r.read())


def ask(messages, tokens, slot=-1, stop_after=None, on_token=None, **kw):
    """a streamed chat request: its tokens, text, final timings, and when each chunk came"""
    b = {"messages": messages, "stream": True, "max_tokens": tokens, "temperature": 0, "return_tokens": True, "reasoning_effort": "off",
         "id_slot": slot}
    b.update(kw)
    c = http.client.HTTPConnection("127.0.0.1", args.port, timeout=600)
    t0 = time.time()
    c.request("POST", "/v1/chat/completions", body=json.dumps(b), headers={"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"{r.status} {r.read().decode()}")
    out = {"tokens": [], "text": "", "times": [], "t0": t0}
    while True:
        line = r.readline().decode()
        if not line or line.startswith("data: [DONE]"):
            break
        if not line.startswith("data: "):
            continue
        d = json.loads(line[6:])
        for ch in d.get("choices", []):
            x = ch.get("delta", {})
            out["text"] += (x.get("reasoning_content") or "") + (x.get("content") or "")
            if ch.get("finish_reason"):
                out["finish"] = ch["finish_reason"]
        if d.get("tokens"):
            out["tokens"] += d["tokens"]
            out["times"].append((time.time(), len(out["tokens"])))
            if on_token:
                on_token(len(out["tokens"]))
        if d.get("timings"):
            out["timings"] = d["timings"]
        if stop_after and len(out["tokens"]) >= stop_after:
            c.sock.shutdown(socket.SHUT_RDWR)
            break
    c.close()
    return out


def together(calls):
    res = [None] * len(calls)

    def go(i):
        try:
            res[i] = calls[i]()
        except Exception as e:
            res[i] = {"tokens": [], "text": "", "times": [], "error": str(e), "timings": {}}
            print("     error:", e)
    th = [threading.Thread(target=go, args=(i,)) for i in range(len(calls))]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return res


def user(t):
    return [{"role": "user", "content": t}]


def first_diff(a, b):
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), n if len(a) != len(b) else -1)


def want(n):
    return not args.only or n in args.only.split(",")


N, T = args.n, args.tokens
Q = [user(ASK[i % len(ASK)]) for i in range(N)]
slots = get("/slots")
check("slots", len(slots) >= N and not any(s["is_processing"] for s in slots), f"{len(slots)} slots")
alone = None
if want("same") or want("stop") or want("follow"):
    alone = [ask(Q[i], T, i) for i in range(N)]
if want("same"):
    for name, kw in (("greedy", {}), ("seeded", {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": 7})):
        ref = alone if name == "greedy" else [ask(Q[i], T, i, **kw) for i in range(N)]
        seen = []
        t0 = time.time()
        got = together([lambda i=i: ask(Q[i], T, i, on_token=(lambda n: seen.append(sum(s["is_processing"] for s in get("/slots"))) if n == 20 else None) if i == 0 else None, **kw)
                        for i in range(N)])
        dt = time.time() - t0
        for i in range(N):
            d = first_diff(ref[i]["tokens"], got[i]["tokens"])
            check(f"same {name} chat {i}", d < 0 and got[i]["tokens"], f"{len(got[i]['tokens'])} tokens" + (f", first difference at {d}" if d >= 0 else ""))
        check(f"same {name}: all at once", seen and max(seen) == N, f"{seen} slots busy; {sum(len(g['tokens']) for g in got) / dt:.0f} tok/s in all")
if want("stop"):
    got = together([lambda i=i: ask(Q[i], T, i, stop_after=T // 3 if i == 1 else None) for i in range(N)])
    for i in range(N):
        if i != 1:
            d = first_diff(alone[i]["tokens"], got[i]["tokens"])
            check(f"stop: chat {i} unchanged", d < 0, "" if d < 0 else f"first difference at {d}")
    time.sleep(0.5)
    check("stop: every slot free", not any(s["is_processing"] for s in get("/slots")))
    again = ask(Q[1], T, 1)
    check("stop: the stopped chat again", first_diff(alone[1]["tokens"], again["tokens"]) < 0, f"{again['timings'].get('cache_n')} tokens cached")
if want("follow"):
    F = [Q[i] + [{"role": "assistant", "content": alone[i]["text"]}, {"role": "user", "content": "Now say it again in two sentences."}] for i in range(N)]
    one = [ask(F[i], 60, i) for i in range(N)]
    got = together([lambda i=i: ask(F[i], 60, i) for i in range(N)])
    for i in range(N):
        d = first_diff(one[i]["tokens"], got[i]["tokens"])
        check(f"follow: chat {i}", d < 0, f"first turn: {one[i]['timings'].get('cache_n')} of {one[i]['timings'].get('cache_n', 0) + one[i]['timings'].get('prompt_n', 0)} cached"
              + ("" if d < 0 else f"; first difference at {d}"))
if want("share"):
    sys_text = "You are a careful assistant. " + " ".join(f"Rule {i}: keep answer number {i} short and exact." for i in range(200)) + f" Stamp {time.time()}."
    M = lambda i: [{"role": "system", "content": sys_text}] + user(ASK[i])
    a = ask(M(0), 40, 0)
    b = together([lambda i=i: ask(M(i), 40, i) for i in range(1, N)])
    for i, x in enumerate(b):
        check(f"share: slot {i + 1}", x["timings"].get("cache_n", 0) > 1500, f"{x['timings'].get('cache_n')} cached, {x['timings'].get('prompt_n')} new (first: {a['timings'].get('prompt_n')} new)")
    c = ask(M(1), 40, 0)   # the same from the slot that read the beginning: the same start, so the same words
    d = first_diff(c["tokens"], b[0]["tokens"])
    check("share: the copy is exact", d < 0 and c["timings"].get("cache_n") == b[0]["timings"].get("cache_n"), "" if d < 0 else f"first difference at {d}")
if want("mixed") and args.long:
    text = open(args.long).read()[:60000]
    res = {}
    gap = []

    def late():
        time.sleep(0.7)
        res["long"] = ask(user(f"{time.time()} " + text + "\n\nSummarise this in one sentence."), 30, N - 1)
    th = threading.Thread(target=late)
    th.start()
    got = together([lambda i=i: ask(Q[i], 300, i) for i in range(N - 1)])
    th.join()
    for g in got:
        ts = [t for t, _ in g["times"]]
        gap.append(max(b - a for a, b in zip(ts, ts[1:])))
    lt = res["long"]["timings"]
    check("mixed: a long prompt among answers", len(res["long"]["tokens"]) > 0, f"{lt['prompt_n']} tokens at {lt['prompt_per_second']:.0f} tok/s ({lt['prompt_path']}), "
          f"first token after {lt['ttft_ms'] / 1000:.1f} s; the others' longest pause {max(gap):.2f} s")
if want("speed"):
    for n in range(1, N + 1):
        t0 = time.time()
        got = together([lambda i=i: ask(Q[i], 256, i) for i in range(n)])
        rate = [g["timings"]["predicted_per_second"] for g in got]
        # while all of them answer
        a = max(g["times"][0][0] for g in got)
        b = min(g["times"][-1][0] for g in got)
        cnt = sum(sum(1 for _ in [0]) * (max([k for t, k in g["times"] if t <= b], default=0) - max([k for t, k in g["times"] if t <= a], default=0)) for g in got)
        print(f"     {n} chat{'s' if n > 1 else ' '}: {cnt / (b - a):6.1f} tok/s in all, each {', '.join(f'{r:.0f}' for r in rate)}; drafts kept "
              f"{sum(g['timings'].get('draft_n_accepted', 0) for g in got)}/{sum(g['timings'].get('draft_n', 0) for g in got)}")
print("FAILED: " + ", ".join(fails) if fails else "all ok")
sys.exit(1 if fails else 0)
