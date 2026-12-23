#!/usr/bin/env python3
# The picture questions of bench_pictures.py (the pictures as they are, no nonce) to an OpenAI-compatible server at
# temperature 0 with the top logprobs of each answer token, saved for pic_quality_cmp: the same requests to the engine
# and to another server (llama.cpp) show whether they read the pictures alike.
# usage: python3 pic_quality.py PORT OUT.json [--dir pictures] [--tokens 24]
import argparse, base64, json, time, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument("port", type=int)
ap.add_argument("out")
ap.add_argument("--dir", default="pictures")
ap.add_argument("--tokens", type=int, default=24)
args = ap.parse_args()
QS = [
    ("ui", "What is the total amount on this invoice? Answer with the amount only."),
    ("chart", "Which day had the most visitors, and how many? Answer in a few words."),
    ("scene", "How many trees are in this picture? Answer with a number only."),
    ("noise", "What word is written in large letters in this picture? Answer with the word only."),
    ("scene", "Describe this picture in two sentences."),
    ("ui", "List the line items on this invoice."),
]
res = []
for name, q in QS:
    for fmt in ("png", "jpg"):
        b = base64.b64encode(open("%s/%s.%s" % (args.dir, name, fmt), "rb").read()).decode()
        url = "data:image/%s;base64,%s" % ("png" if fmt == "png" else "jpeg", b)
        msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": q}]}]
        body = {"messages": msgs, "max_tokens": args.tokens, "temperature": 0, "logprobs": True, "top_logprobs": 5,
                "chat_template_kwargs": {"enable_thinking": False}}
        t0 = time.time()
        r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % args.port, data=json.dumps(body).encode(),
                                                          headers={"Content-Type": "application/json"}), timeout=3600)
        d = json.loads(r.read())
        c = d["choices"][0]
        res.append({"picture": "%s.%s" % (name, fmt), "question": q, "answer": c["message"]["content"], "logprobs": (c.get("logprobs") or {}).get("content", []),
                    "prompt_tokens": d.get("usage", {}).get("prompt_tokens"), "seconds": time.time() - t0})
        print("%-10s %5s tokens %6.1f s  %r" % (res[-1]["picture"], res[-1]["prompt_tokens"], res[-1]["seconds"], res[-1]["answer"][:80]), flush=True)
json.dump(res, open(args.out, "w"))
