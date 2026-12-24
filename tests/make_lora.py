# A synthetic LoRA adapter for Qwen4-35B-A3B (arch qwen4exp) in llama.cpp's GGUF format, for testing: random A and B
# on every kind of weight the engine takes, in a few layers of both kinds (DeltaNet and attention).
#   python3 make_lora.py OUT.gguf [--type f16|f32] [--rank 16] [--alpha 32] [--b-std 0.02] [--layers 0,3,14,15,30,31|all]
#                        [--only attn_q,ssm_out,...] [--split]
# --split: the same numbers written as attn_qkv + attn_gate and ssm_beta + ssm_alpha instead of the merged weights
# (a model with merged weights takes only the merged names in llama.cpp; the engine takes both).
# gguf-py comes from a llama.cpp checkout (GGUF_PY, default llama.cpp-stock's).
import argparse, os, sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--type", default="f16")
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--alpha", type=float, default=32.0)
ap.add_argument("--b-std", type=float, default=0.02)
ap.add_argument("--layers", default="0,3,14,15,30,31")
ap.add_argument("--split", action="store_true")
ap.add_argument("--only", default="")
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()
sys.path.insert(0, os.environ.get("GGUF_PY", "/mnt/servers/ai/autumn_conditioning_dev/llama.cpp-stock/gguf-py"))
import gguf  # noqa: E402

# Qwen4-35B-A3B: E 2048, DeltaNet 16 key heads / 32 value heads of 128, 16 query heads of 256 (q and gate), 2 KV heads,
# 256 experts, shared expert 512; attention every fourth layer
E, NK, NV, SD, NH, HD, NKV, NEXP, FSH = 2048, 16, 32, 128, 16, 256, 2, 256, 512
QKV = (2 * NK + NV) * SD
gdn = {"attn_qkv_gate": (E, QKV + NV * SD), "ssm_beta_alpha": (E, 2 * NV), "ssm_out": (NV * SD, E)}
parts = {"attn_qkv_gate": [("attn_qkv", 0, QKV), ("attn_gate", QKV, NV * SD)], "ssm_beta_alpha": [("ssm_beta", 0, NV), ("ssm_alpha", NV, NV)]}
only = set(x for x in a.only.split(",") if x)
att = {"attn_q": (E, NH * 2 * HD), "attn_k": (E, NKV * HD), "attn_v": (E, NKV * HD), "attn_output": (NH * HD, E)}
ffn = {"ffn_gate_inp": (E, NEXP), "ffn_gate_shexp": (E, FSH), "ffn_up_shexp": (E, FSH), "ffn_down_shexp": (FSH, E)}
ffn_more = {"ffn_gate_inp_shexp": (E, 1)}   # only with --only (drawn after the others, so they keep their numbers)

rng = np.random.default_rng(a.seed)
dt = np.float16 if a.type == "f16" else np.float32
w = gguf.GGUFWriter(a.out, "qwen4exp")
w.add_string("general.type", "adapter")
w.add_string("adapter.type", "lora")
w.add_float32("adapter.lora.alpha", a.alpha)
n = 0
layers = range(40) if a.layers == "all" else [int(x) for x in a.layers.split(",")]
for l in layers:
    kinds = dict(att if (l + 1) % 4 == 0 else gdn)
    kinds.update(ffn)
    if "ffn_gate_inp_shexp" in only:
        kinds.update(ffn_more)
    for name, (n_in, n_out) in kinds.items():
        A = (rng.standard_normal((a.rank, n_in)) / np.sqrt(n_in)).astype(dt)          # ne [n_in, r]
        B = (rng.standard_normal((n_out, a.rank)) * a.b_std).astype(dt)               # ne [r, n_out]
        if only and name not in only and not any(p[0] in only for p in parts.get(name, [])):
            continue
        pieces = [(p, B[r0:r0 + nr]) for p, r0, nr in parts[name]] if a.split and name in parts else [(name, B)]
        for pn, pb in pieces:
            if only and name not in only and pn not in only:
                continue
            w.add_tensor("blk.%d.%s.weight.lora_a" % (l, pn), A)
            w.add_tensor("blk.%d.%s.weight.lora_b" % (l, pn), np.ascontiguousarray(pb))
            n += 1
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print("%s: %d weights, rank %d, alpha %g, %s" % (a.out, n, a.rank, a.alpha, a.type))
