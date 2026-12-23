#!/usr/bin/env python3
# The server with a Loop adapter (serve --loop-adapter FILE): which turns run the passes, and the thinking budget.
#   python3 tests/loop_budget_test.py PORT
# Checks:
#   - a thinking turn runs the passes; a turn without thinking, and loop_passes 1, the model alone (timings.loop_passes)
#   - reasoning_budget_tokens N: the thinking stops after about N tokens with Strata's wrap-up words, then an answer
#     comes; streamed and not, with and without the MTP's drafts (the server's own), and the aliases
#   - a bad budget is a 400
import http.client, json, sys

port = int(sys.argv[1])
WRAP = "I have thought about this long enough; time to give my answer."
fails = 0


def post(body, path="/v1/chat/completions"):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=1800)
    c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read()
    return r.status, json.loads(data) if data else None


def stream(body):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=1800)
    c.request("POST", "/v1/chat/completions", json.dumps({**body, "stream": True}), {"Content-Type": "application/json"})
    r = c.getresponse()
    reasoning, content, timings, finish = "", "", None, None
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        o = json.loads(line[6:])
        for ch in o.get("choices", []):
            d = ch.get("delta", {})
            reasoning += d.get("reasoning_content") or ""
            content += d.get("content") or ""
            finish = ch.get("finish_reason") or finish
        if o.get("timings"):
            timings = o["timings"]
    return reasoning, content, timings, finish


def check(name, ok, detail=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + (": " + detail if detail else ""))
    fails += 0 if ok else 1


Q = [{"role": "user", "content": "How many prime numbers are there below 100? List them and count them."}]
NAT = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "repeat_penalty": 1.0, "presence_penalty": 0.0}

# the passes by the turn
st, o = post({"messages": Q, "max_tokens": 24, **NAT})
check("thinking turn runs the passes", st == 200 and o["timings"].get("loop_passes", 0) >= 2, str(o["timings"].get("loop_passes")))
st, o = post({"messages": Q, "max_tokens": 24, "chat_template_kwargs": {"enable_thinking": False}, **NAT})
check("turn without thinking: the model alone", st == 200 and o["timings"].get("loop_passes") == 1, str(o["timings"].get("loop_passes")))
st, o = post({"messages": Q, "max_tokens": 24, "loop_passes": 1, **NAT})
check("loop_passes 1: the model alone", st == 200 and o["timings"].get("loop_passes") == 1, str(o["timings"].get("loop_passes")))
st, o = post({"messages": Q, "max_tokens": 24, "loop_passes": 2, **NAT})
check("loop_passes 2: the passes", st == 200 and o["timings"].get("loop_passes", 0) >= 2, str(o["timings"].get("loop_passes")))

# the budget
for name, extra in [("reasoning_budget_tokens 96", {"reasoning_budget_tokens": 96}),
                    ("thinking_budget 96 (alias)", {"thinking_budget": 96}),
                    ("greedy, budget 96", {"reasoning_budget_tokens": 96, "temperature": 0, "top_k": 1})]:
    st, o = post({"messages": Q, "max_tokens": 900, **NAT, **extra})
    m = o["choices"][0]["message"] if st == 200 else {}
    r, c = m.get("reasoning_content") or "", m.get("content") or ""
    ok = st == 200 and r.rstrip().endswith(WRAP) and len(c.strip()) > 0
    check(name, ok, f"thinking {o['usage']['completion_tokens'] if st == 200 else '?'} tokens in all, ends {r[-80:]!r}, answer {c[:80]!r}")
r, c, t, fin = stream({"messages": Q, "max_tokens": 900, **NAT, "reasoning_budget_tokens": 64})
check("streamed, budget 64", r.rstrip().endswith(WRAP) and len(c.strip()) > 0, f"ends {r[-60:]!r}, answer {c[:60]!r}, {fin}")
st, o = post({"messages": Q, "max_tokens": 900, **NAT, "reasoning_budget_tokens": 0})
r = (o["choices"][0]["message"].get("reasoning_content") or "") if st == 200 else ""
check("budget 0: none", st == 200 and WRAP not in r)
st, o = post({"messages": Q, "max_tokens": 8, **NAT, "reasoning_budget_tokens": "lots"})
check("a bad budget is a 400", st == 400, str(st))
st, o = post({"messages": Q, "max_tokens": 8, **NAT, "reasoning_budget_tokens": 1.5})
check("a fraction is a 400", st == 400, str(st))
print("all passed" if fails == 0 else f"{fails} failed")
sys.exit(1 if fails else 0)
