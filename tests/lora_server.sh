#!/bin/bash
# the server with a LoRA: /props lists it, and a greedy /completion of p3_code's ids gives run's text with the same adapter
cd /mnt/servers/ai/autumn_conditioning_dev/cmp
M=/mnt/servers/ai_models/unsloth_ud/Qwen4-35B-A3B-Q8-SWIFT/Swift-Qwen4-35B-A3B-Q8_K_XL-00001-of-00002.gguf
E=../autumn-engine/autumn-engine
P=fixhome/.cache/autumn-engine/Swift-Qwen4-35B-A3B-Q8_K_XL-00001-of-00002.gguf.experts
cp prof_fixed.experts $P
HOME=$PWD/fixhome AE_LP=0 $E run $M --ids "$(cat p3_code.ids)" -n 64 -c 65536 --lora lora/syn16.gguf > sl_run.txt 2> sl_run.err
HOME=$PWD/fixhome AE_LP=0 $E run $M --ids "$(cat p3_code.ids)" -n 64 -c 65536 > sl_run0.txt 2> sl_run0.err
cp prof_fixed.experts $P
HOME=$PWD/fixhome $E serve $M --port 35998 -c 65536 --lora lora/syn16.gguf > sl_srv.log 2>&1 &
SP=$!
for i in $(seq 1 120); do curl -s -m 2 http://127.0.0.1:35998/health | grep -q ok && break; sleep 3; done
curl -s http://127.0.0.1:35998/props | python3 -c "import json,sys; d=json.load(sys.stdin); print('props lora:', d.get('lora'))"
python3 - <<PY
import json, urllib.request
ids = [int(x) for x in open("p3_code.ids").read().split()]
req = {"prompt": ids, "n_predict": 64, "temperature": 0, "cache_prompt": False}
r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:35998/completion", json.dumps(req).encode(), {"Content-Type": "application/json"})))
srv = r["content"] if "content" in r else r["choices"][0]["text"]
run = open("sl_run.txt").read()[:-1]    # run ends its output with a newline
run0 = open("sl_run0.txt").read()[:-1]
print("server with the LoRA == run with the LoRA:", srv == run, "| run with the LoRA == run without:", run == run0)
if srv != run:
    n = next((i for i, (a, b) in enumerate(zip(srv, run)) if a != b), min(len(srv), len(run)))
    print("  part at char", n, repr(srv[max(0,n-20):n+40]), "|", repr(run[max(0,n-20):n+40]))
PY
kill $SP; wait $SP 2>/dev/null
grep -h "LoRA" sl_srv.log sl_run.err | head -3
echo ALL-DONE
