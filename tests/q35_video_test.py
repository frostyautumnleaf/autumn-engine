#!/usr/bin/env python3
# A chat with a pair of a video's frames and a picture, from the files to the answer's probabilities: the server's
# against the two numpy references (vit_ref.py reads the pictures, q35_ref.py the text), for a dense Qwen3.5 model.
#   autumn-engine serve MODEL --mmproj MMPROJ --port PORT
#   python3 q35_video_test.py MODEL MMPROJ http://127.0.0.1:PORT       (needs numpy and Pillow)
import base64, io, json, os, subprocess, sys, tempfile, urllib.request
import numpy as np
from PIL import Image, ImageDraw

model, mmproj, url = sys.argv[1:4]
here = os.path.dirname(os.path.abspath(__file__))
tmp = tempfile.mkdtemp(prefix="ae-video-")
at = lambda n: os.path.join(tmp, n)


def post(path, body):
    r = urllib.request.Request(url + path, json.dumps(body).encode(), {"content-type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=120).read())


def screen(name, w, h, x):
    im = Image.new("RGB", (w, h), (30, 34, 46))
    d = ImageDraw.Draw(im)
    d.rectangle((0, h - 30, w, h), fill=(230, 230, 235))
    d.rectangle((w // 4, h // 4, w // 2, h // 2), fill=(250, 250, 250))
    d.text((w // 4 + 8, h // 4 + 8), "Save changes?", fill=(10, 10, 10))
    d.ellipse((x, h // 2, x + 40, h // 2 + 40), fill=(220, 60, 40))
    im.save(at(name))
    return base64.b64encode(open(at(name), "rb").read()).decode()


a, b, c = screen("a.png", 448, 256, 40), screen("b.png", 448, 256, 300), screen("c.png", 320, 256, 90)
n = 16
req = {"messages": [{"role": "user", "content": [
    {"type": "video_frames", "frames": [{"t": 1.0, "jpeg": a}, {"t": 1.5, "jpeg": b}]},
    {"type": "text", "text": "Which way does the red circle move, and what does the window say?"},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + c}}]}],
    "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0, "max_tokens": n, "logprobs": True, "top_logprobs": 10, "cache_prompt": False}
text = post("/apply-template", req)["prompt"]
assert "<1.2 seconds><|vision_start|>" in text or "<1.3 seconds><|vision_start|>" in text, text
ids, spans = [], []
grids = [(14, 8), (10, 8)]
for t in post("/tokenize", {"content": text})["tokens"]:
    if t == 248056:
        nx, ny = grids[len(spans)]
        spans.append("%d,%d,%d" % (len(ids), nx, ny))
        ids += [t] * (nx * ny)
    else: ids.append(t)
ans = post("/v1/chat/completions", req)
lp = ans["choices"][0]["logprobs"]["content"]
assert ans["usage"]["prompt_tokens"] == len(ids), (ans["usage"], len(ids))
print("the answer:", ans["choices"][0]["message"]["content"])
open(at("ids"), "w").write(" ".join(map(str, ids)))
ref = [sys.executable, os.path.join(here, "vit_ref.py"), mmproj]
env = dict(os.environ, REF_THREADS="8", OPENBLAS_NUM_THREADS="1")
for args in ([at("a.png"), "--second", at("b.png"), "--out", at("ab.f32")], [at("c.png"), "--out", at("c.f32")]):
    subprocess.run(ref + args + ["--min-tokens", "4" if "--second" in args else "64"], check=True, stderr=subprocess.DEVNULL, env=env)
open(at("rows"), "wb").write(open(at("ab.f32"), "rb").read() + open(at("c.f32"), "rb").read())
forced = " ".join(str(e["id"]) for e in lp)
subprocess.run([sys.executable, os.path.join(here, "q35_ref.py"), model, at("ids"), forced, "--spans", ";".join(spans), "--rows", at("rows"), "--out", at("out.f32")], check=True)
out = np.fromfile(at("out.f32"), np.float32).reshape(len(lp), -1).astype(np.float64)
p = np.exp(out - out.max(1, keepdims=True))
p /= p.sum(1, keepdims=True)
worst, top = 0, 0
for i, e in enumerate(lp):
    for t in e["top_logprobs"]: worst = max(worst, abs(np.exp(t["logprob"]) - p[i][t["id"]]))
    top += int(p[i].argmax()) == e["id"]
print("%d tokens: a probability differs by at most %.4f; the likeliest token is the same %d times of %d" % (len(lp), worst, top, len(lp)))
sys.exit(not (worst < 0.05 and top >= len(lp) - 1))
