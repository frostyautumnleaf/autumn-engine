#!/bin/bash
# The KV grown in the middle of an answer (the indexer's pooled keys copied): a 3,964-token prompt and 500 tokens,
# A with the whole KV, B from 4,096 positions (it grows at the answer's 132nd token), C the whole KV with fewer
# experts on the cards (another placement's noise). B and C follow A's tokens.
cd /mnt/servers/ai/autumn_conditioning_dev/cmp
M=/mnt/servers/ai_models/unsloth_ud/Qwen4-35B-A3B-Q8-SWIFT/Swift-Qwen4-35B-A3B-Q8_K_XL-00001-of-00002.gguf
P=fixhome/.cache/autumn-engine/Swift-Qwen4-35B-A3B-Q8_K_XL-00001-of-00002.gguf.experts
run() { cp prof_fixed.experts $P; HOME=$PWD/fixhome "$@"; }
E=../autumn-engine/autumn-engine
head -c 14200 grow_prompt.txt > gm_prompt.txt
echo "
Summarise the text above in detail, section by section." >> gm_prompt.txt
run $E run $M -f gm_prompt.txt -n 500 -c 65536 --effort off --dump gm_A.jsonl > gm_A.txt 2> gm_A.err
F=$(python3 -c "import json; print(','.join(str(json.loads(l)['top'][0][0]) for l in open('gm_A.jsonl')))")
run $E run $M -f gm_prompt.txt -c 65536 --kv-initial 4096 --effort off --force $F --dump gm_B.jsonl > gm_B.txt 2> gm_B.err
AE_VRAM_MARGIN_MIB=1100 run $E run $M -f gm_prompt.txt -c 65536 --effort off --force $F --dump gm_C.jsonl > gm_C.txt 2> gm_C.err
python3 - <<PY
import json, math
def rows(f): return [json.loads(l)["top"] for l in open(f)]
A, B, C = rows("gm_A.jsonl"), rows("gm_B.jsonl"), rows("gm_C.jsonl")
def cmp(X, name, a0=0):
    n = min(len(A), len(X)); agree = 0; kl = 0.0
    for a, x in zip(A[a0:n], X[a0:n]):
        agree += a[0][0] == x[0][0]
        pa = {i: p for i, p in a}; px = {i: p for i, p in x}
        kl += sum(p * math.log(p / max(px.get(i, 1e-6), 1e-6)) for i, p in pa.items())
    print("%s, steps %d-%d: top-1 agree %d of %d, mean KL over the top 8 %.5f" % (name, a0, n, agree, n - a0, kl / max(n - a0, 1)))
for a0 in (0, 250):
    cmp(B, "B (KV grown mid-answer) vs A", a0)
    cmp(C, "C (no growth, fewer experts on the cards) vs A", a0)
PY
grep -h "grew\|routed experts on\|prefill:" gm_*.err
echo ALL-DONE
