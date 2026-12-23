#!/usr/bin/env python3
# one picture request (non-streaming), its timings: pic_one.py PORT PICTURE [MAX_TOKENS ...]
import json, base64, urllib.request, time, sys
port, pic = sys.argv[1], sys.argv[2]
mts = [int(x) for x in sys.argv[3:]] or [2]
mime = "image/png" if pic.endswith(".png") else "image/jpeg"
b = base64.b64encode(open(pic, "rb").read()).decode()
for mt in mts:
    body = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "n%d. How many trees are in the picture? Answer with a number, then describe the scene." % (time.time() * 1000)},
        {"type": "image_url", "image_url": {"url": "data:%s;base64,%s" % (mime, b)}}]}],
        "max_tokens": mt, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % port, data=json.dumps(body).encode(),
                                                     headers={"Content-Type": "application/json"}))
    d = json.loads(r.read())
    t = d.get("timings", {})
    print(mt, repr(d["choices"][0]["message"]["content"][:50]),
          " ".join("%s=%s" % (k, t[k]) for k in ("image_ms", "prompt_ms", "ttft_ms", "predicted_n", "predicted_ms", "predicted_per_second", "total_ms") if k in t))
