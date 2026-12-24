# The layer-split prefill continuing a cached sequence (the take-over of every layer state, the Loop's second pass's
# too) against the same prompt read from the start: the first answer token's top logprobs, greedy.
#   python3 conv_lp_test.py PORT PROMPT_FILE
# The server must run with --loop-adapter (the requests think, so they run the Loop); a request without thinking in
# between makes the engine start afresh.
import http.client, json, math, sys

port = int(sys.argv[1])
text = open(sys.argv[2] if len(sys.argv) > 2 else "grow_prompt.txt").read()
P1, P2 = text[:9000], text[9000:18000]
NATTER = {"temperature": 0.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "repeat_penalty": 1.0, "presence_penalty": 0.0,
          "reasoning_budget_tokens": 4096}


def ask(messages, extra=None):
    body = {"messages": messages, "max_tokens": 1, "logprobs": True, "top_logprobs": 8}
    body.update(NATTER)
    if extra:
        body.update(extra)
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    c.request("POST", "/v1/chat/completions", body=json.dumps(body), headers={"Content-Type": "application/json"})
    r = json.loads(c.getresponse().read())
    lp = r["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    return {d["token"]: d["logprob"] for d in lp}, r.get("timings", {})


def kl(p, q):
    return sum(math.exp(lp) * (lp - q.get(t, -20.0)) for t, lp in p.items())


conv1 = [{"role": "user", "content": "Read this, I will ask about it next.\n\n" + P1}]
conv2 = conv1 + [{"role": "assistant", "content": "Ready."},
                 {"role": "user", "content": "And this part too, then say what both are about.\n\n" + P2}]
off = {"reasoning_effort": "none"}
ask(conv1)
b, tb = ask(conv2)                        # continues the cached first turn
ask([{"role": "user", "content": "hi"}], off)
c, tc = ask(conv2)                        # the same prompt from the start
ask([{"role": "user", "content": "hi"}], off)
d, td = ask(conv2)                        # and from the start again
top = lambda x: sorted(x.items(), key=lambda kv: -kv[1])[:3]
print("turn 2 continued: ", top(b), "prompt", tb.get("prompt_n"), "cached", tb.get("cache_n"))
print("turn 2 from start:", top(c), "prompt", tc.get("prompt_n"), "cached", tc.get("cache_n"))
print("KL(continued || from start) %.5f, KL(from start || from start again) %.5f" % (kl(b, c), kl(c, d)))
