#!/usr/bin/env python3
# Two pic_quality.py results side by side: per request, how many answer tokens agree, the chosen token's logprob
# difference while they agree, and whether the other's choice is in one's top 5 where they part.
# usage: python3 pic_quality_cmp.py A.json B.json
import json, sys
A, B = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
tot_same = tot = 0
for a, b in zip(A, B):
    la, lb = a["logprobs"], b["logprobs"]
    same = 0; d = []
    for x, y in zip(la, lb):
        if x["token"] != y["token"]: break
        same += 1; d.append(abs(x["logprob"] - y["logprob"]))
    n = min(len(la), len(lb))
    part = ""
    if same < n:
        x, y = la[same], lb[same]
        ta = {t["token"]: t["logprob"] for t in x["top_logprobs"]}
        tb = {t["token"]: t["logprob"] for t in y["top_logprobs"]}
        part = "; parts at %d: %r (%.2f, the other's %s) / %r (%.2f, the other's %s)" % (
            same, x["token"], x["logprob"], "%.2f" % ta[y["token"]] if y["token"] in ta else "-", y["token"], y["logprob"],
            "%.2f" % tb[x["token"]] if x["token"] in tb else "-")
    tot_same += same; tot += n
    print("%-9s %-62s tokens %4s/%-4s %2d of %2d alike, logprob diff mean %.3f max %.3f%s" % (
        a["picture"], a["question"][:62], a["prompt_tokens"], b["prompt_tokens"], same, n, sum(d) / max(1, len(d)), max(d or [0]), part))
    if a["answer"] != b["answer"]: print("          A: %r\n          B: %r" % (a["answer"][:110], b["answer"][:110]))
print("in all: %d of %d answer tokens alike before the answers part" % (tot_same, tot))
