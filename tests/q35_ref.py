#!/usr/bin/env python3
# A float32 numpy reference of the dense Qwen3.5 models (GGUF architecture qwen35), written from their formulas
# (src/q35_layer.cuh has them in short), to check the engine's logits:
#   autumn-engine run MODEL --ids-file PROMPT.ids --force "ID ID ..." --logits ENGINE.f32
#   python3 q35_ref.py MODEL PROMPT.ids "ID ID ..." --engine ENGINE.f32 [--spans P0,NX,NY[;...] --rows ROWS.f32]
# The logits of the prompt's last position and of every forced token but the last, against the engine's: the largest
# difference, the KL divergence of the distributions, the likeliest token.  --spans, --rows: the pictures' cells and
# their input rows, one after the other (vit_ref.py --out writes a picture's).
import argparse, math, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_np import read_gguf

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("prompt")
ap.add_argument("forced")
ap.add_argument("--engine", action="append", default=[])
ap.add_argument("--spans", default="")
ap.add_argument("--rows", default="")
ap.add_argument("--out", default="")
args = ap.parse_args()

kv, T = read_gguf(args.model)
A = kv["general.architecture"] + "."
E, F, L = kv[A + "embedding_length"], kv[A + "feed_forward_length"], kv[A + "block_count"]
NH, NKV = kv[A + "attention.head_count"], kv[A + "attention.head_count_kv"]
NK, NV = kv.get(A + "ssm.group_count", 16), kv.get(A + "ssm.time_step_rank", 16)
eps, base = kv[A + "attention.layer_norm_rms_epsilon"], kv[A + "rope.freq_base"]
every = kv.get(A + "full_attention_interval", 4)
rec = kv.get(A + "attention.recurrent_layers") or [(i + 1) % every != 0 for i in range(L)]
ids = [int(x) for x in open(args.prompt).read().split()]
forced = [int(x) for x in args.forced.split()]
seq = ids + forced[:-1]
n = len(seq)

W = lambda name: T[name].astype(np.float32) if T[name].dtype != np.float32 else T[name]
x = np.array(T["token_embd.weight"][seq], np.float32)
# positions (t, h, w): a picture's cells at (t0, t0 + row, t0 + column), the text after it from t0 + max(nx, ny)
pos = np.zeros((n, 3))
at, p, rows = 0, 0, np.fromfile(args.rows, np.float32).reshape(-1, E) if args.rows else None
for s in [tuple(map(int, s.split(","))) for s in args.spans.split(";") if s]:
    p0, nx, ny = s
    pos[p:p0] = (np.arange(p, p0) + at)[:, None]
    t0 = p0 + at
    r, c = np.divmod(np.arange(nx * ny), nx)
    pos[p0:p0 + nx * ny] = np.stack([np.full(nx * ny, t0), t0 + r, t0 + c], 1)
    x[p0:p0 + nx * ny] = rows[:nx * ny]
    rows = rows[nx * ny:]
    p = p0 + nx * ny
    at += max(nx, ny) - nx * ny
pos[p:] = (np.arange(p, n) + at)[:, None]

rms = lambda v, w: v / np.sqrt((v * v).mean(-1, keepdims=True) + eps) * w
sigm = lambda v: 1 / (1 + np.exp(-v))
silu = lambda v: v * sigm(v)
inv = base ** (-np.arange(32) / 32.0)
th = pos[:, np.arange(32) % 3] * inv
cos, sin = np.cos(th).astype(np.float32), np.sin(th).astype(np.float32)
def turn(v):   # [n, heads, 256]
    a, b = v[..., :32].copy(), v[..., 32:64].copy()
    c, s = cos[:, None], sin[:, None]
    v = v.copy()
    v[..., :32], v[..., 32:64] = a * c - b * s, a * s + b * c
    return v
t_start = time.time()
for l in range(L):
    w = lambda nm: W("blk.%d.%s" % (l, nm))
    h = rms(x, w("attn_norm.weight"))
    if rec[l]:
        y, z = h @ w("attn_qkv.weight").T, h @ w("attn_gate.weight").T
        beta = sigm(h @ w("ssm_beta.weight").T)
        g = np.exp(np.logaddexp(0, h @ w("ssm_alpha.weight").T + w("ssm_dt.bias")) * w("ssm_a"))
        k = w("ssm_conv1d.weight").reshape(-1, 4)
        pad = np.concatenate([np.zeros((3, y.shape[1]), np.float32), y])
        c = silu(sum(pad[j:j + n] * k[:, j] for j in range(4)))
        unit = lambda v: v / np.sqrt((v * v).sum(-1, keepdims=True) + eps)
        q, ke = unit(c[:, :NK * 128].reshape(n, NK, 128)), unit(c[:, NK * 128:2 * NK * 128].reshape(n, NK, 128))
        v = c[:, 2 * NK * 128:].reshape(n, NV, 128)
        rep = np.arange(NV) % NK
        S, o = np.zeros((NV, 128, 128), np.float32), np.zeros((n, NV, 128), np.float32)   # S[head][key][value]
        for t in range(n):
            kt, qt, gt = ke[t][rep], q[t][rep], g[t][:, None]
            d = beta[t][:, None] * (v[t] - gt * np.einsum("hkv,hk->hv", S, kt))
            S = gt[..., None] * S + kt[:, :, None] * d[:, None, :]
            o[t] = np.einsum("hkv,hk->hv", S, qt) / math.sqrt(128)
        o = rms(o, w("ssm_norm.weight")).reshape(n, -1) * silu(z)
        x = x + o @ w("ssm_out.weight").T
    else:
        qg = (h @ w("attn_q.weight").T).reshape(n, NH, 512)
        ke, v = (h @ w("attn_k.weight").T).reshape(n, NKV, 256), (h @ w("attn_v.weight").T).reshape(n, NKV, 256)
        q, ke = turn(rms(qg[..., :256], w("attn_q_norm.weight"))), turn(rms(ke, w("attn_k_norm.weight")))
        mask = np.triu(np.full((n, n), -np.inf, np.float32), 1)
        o = np.zeros((n, NH, 256), np.float32)
        for hd in range(NH):
            kvh = hd // (NH // NKV)
            s = q[:, hd] @ ke[:, kvh].T / 16 + mask
            s = np.exp(s - s.max(-1, keepdims=True))
            o[:, hd] = s / s.sum(-1, keepdims=True) @ v[:, kvh]
        x = x + (o * sigm(qg[..., 256:])).reshape(n, -1) @ w("attn_output.weight").T
    h = rms(x, w("post_attention_norm.weight"))
    x = x + (silu(h @ w("ffn_gate.weight").T) * (h @ w("ffn_up.weight").T)) @ w("ffn_down.weight").T
last = rms(x[len(ids) - 1:], W("output_norm.weight"))
out = last @ W("output.weight" if "output.weight" in T else "token_embd.weight").T
print("reference: %d tokens in %.0f s" % (n, time.time() - t_start))
if args.out: out.astype(np.float32).tofile(args.out)
logp = lambda v: v - np.log(np.exp(v - v.max(-1, keepdims=True)).sum(-1, keepdims=True)) - v.max(-1, keepdims=True)
lr, ok = logp(out.astype(np.float64)), True
for f in args.engine:
    e = np.fromfile(f, np.float32).reshape(-1, out.shape[1])[:len(out)]
    le = logp(e.astype(np.float64))
    kl = (np.exp(lr) * (lr - le)).sum(-1)
    top = np.sort(lr, -1)[:, -8]
    near = np.abs(np.exp(lr) - np.exp(le)).max(-1)
    same = out.argmax(-1) == e.argmax(-1)
    print("%s: %d rows, logits off by at most %.4f (mean %.5f), KL mean %.2e max %.2e, a probability by at most %.5f, the likeliest token the same in %d"
          % (os.path.basename(f), len(e), np.abs(out - e).max(), np.abs(out - e).mean(), kl.mean(), kl.max(), near.max(), same.sum()))
    ok = ok and kl.max() < 2e-2
sys.exit(0 if ok else 1)
