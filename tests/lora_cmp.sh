#!/bin/bash
# LoRA adapters against llama.cpp: llama-server with the adapter (its scale 0, then 1) gives each prompt's greedy tokens
# and top-8 per step; the engine, forced along those tokens, gives its own; compare.py says how far apart. Then the
# engine alone: the layer-split prefill against the batched one, and MTP drafting against none, with the adapter.
#   bash lora_cmp.sh LORA.gguf [tag]      (in cmp/, with ref_query.py, compare.py and the prompt id files)
cd /mnt/servers/ai/autumn_conditioning_dev/cmp
M=/mnt/servers/ai_models/unsloth_ud/Qwen4-35B-A3B-Q8-SWIFT/Swift-Qwen4-35B-A3B-Q8_K_XL-00001-of-00002.gguf
LS=/mnt/servers/ai/autumn_conditioning_dev/llama.cpp-stock/build/bin/llama-server
E=../autumn-engine/autumn-engine
LO=$1
T=${2:-syn}
N=48
PF=fixhome/.cache/autumn-engine/Swift-Qwen4-35B-A3B-Q8_K_XL-00001-of-00002.gguf.experts
run() { cp prof_fixed.experts $PF; HOME=$PWD/fixhome "$@"; }

if [ -z "$SKIP_REF" ]; then
  $LS -m $M -ngl 99 -ot exps=CPU -c 4096 --port 36001 -t 32 --lora $LO --lora-init-without-apply > lora_ref_server_$T.log 2>&1 &
  LP=$!
  for i in $(seq 1 120); do curl -s -m 2 http://127.0.0.1:36001/health | grep -q ok && break; sleep 5; done
  for p in p3_code p1_sky p5_256; do
    for sc in 0 1; do
      curl -s -X POST http://127.0.0.1:36001/lora-adapters -H "Content-Type: application/json" -d "[{\"id\": 0, \"scale\": $sc}]" > /dev/null
      python3 ref_query.py 36001 $p.ids $N lref_${T}_${p}_s$sc.json
    done
  done
  kill $LP; wait $LP 2>/dev/null
fi

for p in p3_code p1_sky p5_256; do
  for sc in 0 1; do
    X=""; [ $sc = 1 ] && X="--lora $LO"
    F=$(python3 -c "import json; print(','.join(map(str, json.load(open('lref_${T}_${p}_s$sc.json'))['tokens'])))")
    run $E run $M --ids "$(cat $p.ids)" -c 4096 $X --force $F --dump leng_${T}_${p}_s$sc.jsonl > /dev/null 2> leng_${T}_${p}_s$sc.err
    echo "$p, adapter scale $sc: engine vs llama.cpp"
    python3 compare.py lref_${T}_${p}_s$sc.json leng_${T}_${p}_s$sc.jsonl | head -1
  done
  echo "$p: llama.cpp with the adapter vs llama.cpp without (the adapter's own effect)"
  python3 - lref_${T}_${p}_s0.json lref_${T}_${p}_s1.json <<'PY'
import json, sys
a, b = json.load(open(sys.argv[1]))["tokens"], json.load(open(sys.argv[2]))["tokens"]
same = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
print("   the greedy tokens part after %d of %d" % (same, min(len(a), len(b))))
PY
done
grep -h "LoRA" leng_${T}_p3_code_s1.err | head -2

# the layer-split prefill against the batched one, with the adapter, on a 6.3K-token prompt
AE_LP=0 run $E run $M -f grow_prompt.txt -n 120 -c 16384 --lora $LO --dump lgl_${T}_A.jsonl > /dev/null 2> lgl_${T}_A.err
F=$(python3 -c "import json; print(','.join(str(json.loads(l)['top'][0][0]) for l in open('lgl_${T}_A.jsonl')))")
run $E run $M -f grow_prompt.txt -c 16384 --lora $LO --force $F --dump lgl_${T}_B.jsonl > /dev/null 2> lgl_${T}_B.err
# MTP drafting (the verify step) against plain decoding, greedy: the same tokens expected
run $E run $M --ids "$(cat p3_code.ids)" -n 200 -c 4096 --lora $LO > lmtp_${T}_plain.txt 2> lmtp_${T}_plain.err
run $E run $M --ids "$(cat p3_code.ids)" -n 200 -c 4096 --lora $LO --mtp model > lmtp_${T}_mtp.txt 2> lmtp_${T}_mtp.err
python3 - lgl_${T}_A.jsonl lgl_${T}_B.jsonl <<'PY'
import json, math, sys
A = [json.loads(l)["top"] for l in open(sys.argv[1])]
B = [json.loads(l)["top"] for l in open(sys.argv[2])]
n = min(len(A), len(B)); agree = sum(a[0][0] == b[0][0] for a, b in zip(A, B))
kl = sum(sum(p * math.log(p / max(dict(b).get(i, 1e-6), 1e-6)) for i, p in a) for a, b in zip(A[:n], B[:n])) / n
print("layer-split vs batched prefill, with the adapter: %d steps, top-1 agree %d, mean KL %.5f" % (n, agree, kl))
PY
grep -h "prefill:" lgl_${T}_A.err lgl_${T}_B.err
cmp -s lmtp_${T}_plain.txt lmtp_${T}_mtp.txt && echo "MTP drafting: the same text as plain decoding" || echo "MTP drafting: DIFFERENT text from plain decoding"
grep -h "generated" lmtp_${T}_plain.err lmtp_${T}_mtp.err
echo ALL-DONE
