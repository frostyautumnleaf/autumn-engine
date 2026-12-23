#!/usr/bin/env python3
# Five answers in a row on one server (prose, then code), greedy: each one's decode rate, the share of its experts the
# CPU computed, and how many experts the server moved to the cards during it (and between them, in its log).
# usage: python3 turns.py PORT
import json, sys, time, urllib.request
port = int(sys.argv[1])
def ask(msgs, n):
    body = json.dumps({"messages": msgs, "max_tokens": n, "temperature": 0, "reasoning_effort": "off"}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=900))
    t = r["timings"]
    return r["choices"][0]["message"]["content"], t
for label, p, n in [("story", "Tell a long story about a lighthouse keeper who finds a strange map.", 400),
                    ("french", "Explain the causes of the French Revolution in depth.", 400),
                    ("letter", "Write a heartfelt letter from a grandmother to her grandson who is leaving for university.", 400),
                    ("csv", "Write a Python function that parses a CSV file and returns the rows as dictionaries, with error handling.", 300),
                    ("hashmap", "Write a detailed explanation of how a hash map works, with an example in C.", 400)]:
    c, t = ask([{"role": "user", "content": p}], n)
    print("%-8s %4d tokens at %6.1f tok/s, CPU %4.1f%% of the picks, %3d experts moved during it, TTFT %4.0f ms" % (label, t["predicted_n"], t["predicted_per_second"], 100 * t["cpu_experts_share"], t.get("experts_moved", 0), t["ttft_ms"]), flush=True)
    time.sleep(4)
