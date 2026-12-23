#!/usr/bin/env python3
# A later turn with the cache (the prefill continues the sequence) against the same prompt computed whole
# (cache_prompt false): text (code_prompt.txt in two turns) and pictures (pictures/ui.png, scene.jpg) after a short turn.
# usage: python3 turn_check.py PORT [SAVE.json [TAG]]   (run in the folder with code_prompt.txt and pictures/)
import json, base64, urllib.request, time, sys, math
port = sys.argv[1]
save = sys.argv[2] if len(sys.argv) > 2 else ""
saved = {}
def ask(msgs, mt, cache=True, lp=5):
    body = {"messages": msgs, "max_tokens": mt, "temperature": 0, "cache_prompt": cache, "logprobs": True, "top_logprobs": lp,
            "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % port, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}))
    d = json.loads(r.read())
    c = d["choices"][0]
    return c["message"]["content"], d.get("timings", {}), (c.get("logprobs") or {}).get("content", [])
def cmp(a, b):
    n = min(len(a), len(b)); same = 0; md = 0.0
    for x, y in zip(a, b):
        if x["token"] != y["token"]: break
        same += 1
        tx = {t["token"]: t["logprob"] for t in x["top_logprobs"]}
        for t in y["top_logprobs"]:
            if t["token"] in tx: md = max(md, abs(tx[t["token"]] - t["logprob"]))
    return same, n, md
def tm(t): return " ".join("%s=%s" % (k, t.get(k)) for k in ("cache_n", "prompt_n", "prompt_path", "image_ms", "prompt_ms", "ttft_ms"))
tag = sys.argv[3] + " " if len(sys.argv) > 3 else "r%d " % (time.time() * 1000)
code = open("code_prompt.txt").read()
half = len(code) // 2
cases = []
# text: a long first turn, then a long second one
m1 = [{"role": "user", "content": tag + code[:half] + "\n\nWhat does this code do? One sentence."}]
cases.append(("text", m1, lambda a1: m1 + [{"role": "assistant", "content": a1}, {"role": "user", "content": code[half:] + "\n\nAnd this part? Explain in detail."}], 60))
# pictures: a short first turn, then a picture
for pic, q in (("pictures/ui.png", "What is the total amount shown? Answer briefly."), ("pictures/scene.jpg", "Describe this picture in detail.")):
    mime = "image/png" if pic.endswith(".png") else "image/jpeg"
    b = base64.b64encode(open(pic, "rb").read()).decode()
    m = [{"role": "user", "content": tag + pic + " Hello! Please say hi back in five words."}]
    cases.append((pic, m, lambda a1, m=m, b=b, mime=mime, q=q: m + [{"role": "assistant", "content": a1}, {"role": "user", "content": [{"type": "text", "text": q}, {"type": "image_url", "image_url": {"url": "data:%s;base64,%s" % (mime, b)}}]}], 60))
for name, m1, mk2, mt in cases:
    a1, t1, _ = ask(m1, 12)
    m2 = mk2(a1)
    a2, t2, l2 = ask(m2, mt)                 # the sequence continues: the prefix from the cache
    a3, t3, l3 = ask(m2, mt, cache=False)    # the whole prompt again
    same, n, md = cmp(l2, l3)
    saved[name] = {"cached": l2, "whole": l3, "a_cached": a2, "a_whole": a3}
    print("%-18s turn 1: %s" % (name, tm(t1)))
    print("%-18s cached: %s" % ("", tm(t2)))
    print("%-18s whole:  %s" % ("", tm(t3)))
    print("%-18s %s: %d of %d tokens the same, top-5 logprobs at most %.4f apart; %r" % ("", "SAME" if a2 == a3 else "DIFF", same, n, md, a2[:70]))
    if a2 != a3: print("%-18s whole: %r" % ("", a3[:70]))

if save: json.dump(saved, open(save, "w"))
