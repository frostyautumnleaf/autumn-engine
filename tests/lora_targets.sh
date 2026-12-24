#!/bin/bash
# Each kind of weight a LoRA may change, alone, in every layer, strong enough to change the text early: the engine
# forced along llama.cpp's greedy tokens with the same adapter (compare.py), and how soon that adapter changes
# llama.cpp's own greedy text. Then the split names (attn_qkv + attn_gate, ssm_beta + ssm_alpha) against the merged
# ones with the same numbers: the engine's output must be the same, bit for bit. Then the decode's cost.
#   bash lora_targets.sh      (in cmp/, after lora_cmp.sh: it takes lref_syn_p3_code_s0.json for the text without)
cd /mnt/servers/ai/autumn_conditioning_dev/cmp
M=/mnt/servers/ai_models/unsloth_ud/Qwen4-35B-A3B-Q8-SWIFT/Swift-Qwen4-35B-A3B-Q8_K_XL-00001-of-00002.gguf
LS=/mnt/servers/ai/autumn_conditioning_dev/llama.cpp-stock/build/bin/llama-server
E=../autumn-engine/autumn-engine
PF=fixhome/.cache/autumn-engine/Swift-Qwen4-35B-A3B-Q8_K_XL-00001-of-00002.gguf.experts
run() { cp prof_fixed.experts $PF; HOME=$PWD/fixhome "$@"; }
N=32
# TG="..." BSTD=0.3 SKIP_REST=1: only these weights, stronger (a weight whose adapter does not change the text tests nothing)
TG=${TG:-"attn_qkv_gate ssm_beta_alpha ssm_out attn_q attn_k attn_v attn_output ffn_gate_inp ffn_gate_inp_shexp ffn_gate_shexp ffn_up_shexp ffn_down_shexp"}
ARGS=""
for t in $TG; do
  python3 make_lora.py lora/t_$t${BSTD:+_$BSTD}.gguf --rank 8 --layers all --only $t --b-std ${BSTD:-0.03} > /dev/null
  ARGS="$ARGS${ARGS:+,}lora/t_$t${BSTD:+_$BSTD}.gguf"
done
$LS -m $M -ngl 99 -ot exps=CPU -c 4096 --port 36001 -t 32 --lora $ARGS --lora-init-without-apply > lora_tg_server.log 2>&1 &
LP=$!
for i in $(seq 1 120); do curl -s -m 2 http://127.0.0.1:36001/health | grep -q ok && break; sleep 5; done
i=0
for t in $TG; do
  S=$(python3 -c "import json; print(json.dumps([{'id': j, 'scale': 1.0 if j == $i else 0.0} for j in range(len('$TG'.split()))]))")
  curl -s -X POST http://127.0.0.1:36001/lora-adapters -H "Content-Type: application/json" -d "$S" > /dev/null
  python3 ref_query.py 36001 p3_code.ids $N ltg_ref_$t${BSTD:+_$BSTD}.json > /dev/null
  i=$((i + 1))
done
kill $LP; wait $LP 2>/dev/null
for t in $TG; do
  F=$(python3 -c "import json; print(','.join(map(str, json.load(open('ltg_ref_$t${BSTD:+_$BSTD}.json'))['tokens'])))")
  run $E run $M --ids "$(cat p3_code.ids)" -c 4096 --lora lora/t_$t${BSTD:+_$BSTD}.gguf --force $F --dump ltg_eng_$t${BSTD:+_$BSTD}.jsonl > /dev/null 2> ltg_eng_$t${BSTD:+_$BSTD}.err
  P=$(python3 - lref_syn_p3_code_s0.json ltg_ref_$t${BSTD:+_$BSTD}.json <<'PY'
import json, sys
a, b = json.load(open(sys.argv[1]))["tokens"], json.load(open(sys.argv[2]))["tokens"]
print(next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), "none of %d" % min(len(a), len(b))))
PY
)
  printf "%-20s llama.cpp's text changes at token %-10s engine vs llama.cpp: %s\n" $t "$P" "$(python3 compare.py ltg_ref_$t${BSTD:+_$BSTD}.json ltg_eng_$t${BSTD:+_$BSTD}.jsonl | head -1)"
  grep -h "rror\|LoRA" ltg_eng_$t${BSTD:+_$BSTD}.err | head -1
done
[ -n "$SKIP_REST" ] && { echo ALL-DONE; exit 0; }
# the split names against the merged ones, the same numbers
python3 make_lora.py lora/m16.gguf --layers all --rank 16 > /dev/null
python3 make_lora.py lora/s16.gguf --layers all --rank 16 --split > /dev/null
for v in m16 s16; do
  run $E run $M --ids "$(cat p3_code.ids)" -n 64 -c 4096 --lora lora/$v.gguf --dump ltg_$v.jsonl > ltg_$v.txt 2> ltg_$v.err
  grep -h "LoRA" ltg_$v.err
done
cmp -s ltg_m16.jsonl ltg_s16.jsonl && echo "split names: the same output as the merged ones, bit for bit" || echo "split names: DIFFERENT output from the merged ones"
# the decode's cost: none, the 6-layer adapter of lora_cmp.sh, every weight in every layer (rank 16), twice each
for rep in 1 2; do
  for v in none syn16 m16; do
    X=""; [ $v != none ] && X="--lora lora/$v.gguf"
    run $E run $M --ids "$(cat p3_code.ids)" -n 256 -c 4096 $X > /dev/null 2> ltg_speed_$v.err
    echo "decode, LoRA $v: $(grep -h generated ltg_speed_$v.err)"
  done
done
echo ALL-DONE
