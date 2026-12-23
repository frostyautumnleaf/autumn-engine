#!/usr/bin/env python3
# A float32 (float64 where it is cheap) numpy reference of the Qwen3-VL picture reader (mmproj, qwen3vl_merger), written
# from llama.cpp's mtmd graph (models/qwen3vl.cpp), to check the engine's tokens:
#   python3 vit_ref.py MMPROJ PICTURE [--engine EMB.f32] [--pixels PX.rgb] [--out REF.f32] [--min-tokens N] [--max-tokens N]
# The picture is resized with Pillow (bicubic, which llama.cpp's resize copies), --pixels compares the engine's resized
# picture byte for byte, --engine compares its tokens (cosine per token, relative error).
import argparse, math, struct, sys, time
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("mmproj")
ap.add_argument("picture")
ap.add_argument("--engine", default="")
ap.add_argument("--pixels", default="")
ap.add_argument("--out", default="")
ap.add_argument("--min-tokens", type=int, default=1024)
ap.add_argument("--max-tokens", type=int, default=4096)
args = ap.parse_args()

# ---- GGUF -------------------------------------------------------------------------------------------------------
def read_gguf(path):
    f = open(path, "rb")
    data = memoryview(open(path, "rb").read()) if False else None
    import mmap
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    off = 0
    def rd(fmt):
        nonlocal off
        v = struct.unpack_from("<" + fmt, mm, off)
        off += struct.calcsize("<" + fmt)
        return v[0] if len(v) == 1 else v
    def rstr():
        nonlocal off
        n = rd("Q")
        s = bytes(mm[off:off + n]).decode("utf-8", "replace")
        off += n
        return s
    def rval(t):
        if t == 0: return rd("B")
        if t == 1: return rd("b")
        if t == 2: return rd("H")
        if t == 3: return rd("h")
        if t == 4: return rd("I")
        if t == 5: return rd("i")
        if t == 6: return rd("f")
        if t == 7: return rd("B") != 0
        if t == 8: return rstr()
        if t == 9:
            et = rd("I"); n = rd("Q")
            return [rval(et) for _ in range(n)]
        if t == 10: return rd("Q")
        if t == 11: return rd("q")
        if t == 12: return rd("d")
        raise ValueError(t)
    assert bytes(mm[0:4]) == b"GGUF"
    off = 4
    ver = rd("I"); nt = rd("Q"); nkv = rd("Q")
    kv = {}
    for _ in range(nkv):
        k = rstr(); t = rd("I"); kv[k] = rval(t)
    infos = []
    for _ in range(nt):
        name = rstr(); nd = rd("I"); ne = [rd("Q") for _ in range(nd)]; t = rd("I"); o = rd("Q")
        infos.append((name, ne, t, o))
    align = kv.get("general.alignment", 32)
    base = (off + align - 1) // align * align
    tensors = {}
    for name, ne, t, o in infos:
        n = int(np.prod(ne))
        if t == 0: a = np.frombuffer(mm, dtype=np.float32, count=n, offset=base + o)
        elif t == 1: a = np.frombuffer(mm, dtype=np.float16, count=n, offset=base + o).astype(np.float32)
        elif t == 30: a = (np.frombuffer(mm, dtype=np.uint16, count=n, offset=base + o).astype(np.uint32) << 16).view(np.float32)
        else: raise ValueError("type %d" % t)
        tensors[name] = a.reshape(list(reversed(ne)))
    return kv, tensors

t0 = time.time()
kv, T = read_gguf(args.mmproj)
L = kv["clip.vision.block_count"]; E = kv["clip.vision.embedding_length"]; H = kv["clip.vision.attention.head_count"]
D = E // H; PS = kv["clip.vision.patch_size"]; eps = kv["clip.vision.attention.layer_norm_epsilon"]
mean = np.array(kv["clip.vision.image_mean"], np.float32); std = np.array(kv["clip.vision.image_std"], np.float32)

# ---- the picture ------------------------------------------------------------------------------------------------
im = Image.open(args.picture).convert("RGB")
w, h = im.size
f = PS * 2
mn, mx = args.min_tokens * f * f, args.max_tokens * f * f
h_bar = round(h / f) * f; w_bar = round(w / f) * f
if h_bar * w_bar > mx:
    beta = math.sqrt(h * w / mx); h_bar = math.floor(h / beta / f) * f; w_bar = math.floor(w / beta / f) * f
elif h_bar * w_bar < mn:
    beta = math.sqrt(mn / (h * w)); h_bar = math.ceil(h * beta / f) * f; w_bar = math.ceil(w * beta / f) * f
tw, th = max(f, w_bar), max(f, h_bar)
rim = im.resize((tw, th), Image.BICUBIC) if (tw, th) != (w, h) else im
px = np.asarray(rim, dtype=np.uint8)
if args.pixels:
    e = np.fromfile(args.pixels, dtype=np.uint8).reshape(th, tw, 3)
    d = np.abs(e.astype(int) - px.astype(int))
    print("resized pixels: %dx%d, %d of %d bytes differ, largest difference %d" % (tw, th, int((d > 0).sum()), d.size, int(d.max())))
npx, npy = tw // PS, th // PS
M = npx * npy
x = (px.astype(np.float32) / 255.0 - mean) / std            # th x tw x 3
# patches in raster order (py, px), values (c, ky, kx)
pat = x.reshape(npy, PS, npx, PS, 3).transpose(0, 2, 4, 1, 3).reshape(npy * npx, 3 * PS * PS)
# merger order: for ty, tx, dy, dx
order = []
for ty in range(npy // 2):
    for tx in range(npx // 2):
        for dy in range(2):
            for dx in range(2):
                order.append((2 * ty + dy) * npx + 2 * tx + dx)
order = np.array(order)
W0 = T["v.patch_embd.weight"].reshape(E, -1)
W1 = T["v.patch_embd.weight.1"].reshape(E, -1) if "v.patch_embd.weight.1" in T else 0
emb = pat @ W0.T + (pat @ W1.T if "v.patch_embd.weight.1" in T else 0) + T["v.patch_embd.bias"]
# position embedding: 48x48 grid, bilinear with aligned corners (ggml_interpolate), in float32 as ggml does
pe = T["v.position_embd.weight"]                              # (side*side, E): row = y*side + x
side = int(round(math.sqrt(pe.shape[0])))
pe = pe.reshape(side, side, E)
sf0 = np.float32((npx - 1) / (side - 1)) if npx > 1 else np.float32(npx / side)
sf1 = np.float32((npy - 1) / (side - 1)) if npy > 1 else np.float32(npy / side)
pos = np.zeros((npy, npx, E), np.float32)
for i1 in range(npy):
    y = np.float32(i1) / sf1
    y0 = int(math.floor(y)); y1 = min(y0 + 1, side - 1); y0 = min(max(y0, 0), side - 1)
    dy = np.float32(min(max(y - np.float32(y0), 0), 1))
    for i0 in range(npx):
        xx = np.float32(i0) / sf0
        x0 = int(math.floor(xx)); x1 = min(x0 + 1, side - 1); x0 = min(max(x0, 0), side - 1)
        dx = np.float32(min(max(xx - np.float32(x0), 0), 1))
        pos[i1, i0] = pe[y0, x0] * (1 - dx) * (1 - dy) + pe[y0, x1] * dx * (1 - dy) + pe[y1, x0] * (1 - dx) * dy + pe[y1, x1] * dx * dy
emb = emb + pos.reshape(M, E)
hcur = emb[order].astype(np.float32)
pys = order // npx; pxs = order % npx

# vision rope: pair i (dims i, i + D/2): theta = y * base^(-2i/(D/2)) for i < D/4, x * base^(-2(i - D/4)/(D/2)) after
nd = D // 2; sec = D // 4
ts = np.float32(10000.0) ** np.float32(-2.0 / nd)
ex = np.arange(nd) % sec
inv = np.array([np.float32(1.0) * np.prod([ts] * int(e), dtype=np.float32) for e in ex], np.float32)
p_of = np.where(np.arange(nd) < sec, 0, 1)
P2 = np.stack([pys, pxs], 1).astype(np.float32)               # M x 2
theta = P2[:, p_of] * inv[None, :]                             # M x nd
cs, sn = np.cos(theta).astype(np.float32), np.sin(theta).astype(np.float32)

def rope(q):   # q: M x H x D
    a, b = q[..., :nd], q[..., nd:]
    return np.concatenate([a * cs[:, None, :] - b * sn[:, None, :], a * sn[:, None, :] + b * cs[:, None, :]], -1)

def ln(v, w, b):
    m = v.mean(-1, keepdims=True); c = v - m
    return c / np.sqrt((c * c).mean(-1, keepdims=True) + eps) * w + b

def gelu(v):
    return 0.5 * v * (1.0 + np.tanh(np.float32(0.7978845608028654) * v * (1.0 + np.float32(0.044715) * v * v)))

# the products split by rows over threads (numpy lets go of the GIL inside BLAS; each row is the same sum as in one
# call, so the results are bit-identical), the attention's heads one a thread
from concurrent.futures import ThreadPoolExecutor
NT = int(__import__("os").environ.get("REF_THREADS", "40"))
pool = ThreadPoolExecutor(NT)
def mm(a, b):
    out = np.empty((a.shape[0], b.shape[1]), np.float32)
    bounds = np.linspace(0, a.shape[0], min(NT, a.shape[0]) + 1).astype(int)
    def f(i): out[bounds[i]:bounds[i + 1]] = a[bounds[i]:bounds[i + 1]] @ b
    list(pool.map(f, range(len(bounds) - 1)))
    return out

scale = np.float32(1.0 / math.sqrt(D))
for l in range(L):
    p = "v.blk.%d." % l
    cur = ln(hcur, T[p + "ln1.weight"], T[p + "ln1.bias"])
    qkv = mm(cur, T[p + "attn_qkv.weight"].T) + T[p + "attn_qkv.bias"]
    q = rope(qkv[:, :E].reshape(M, H, D)); k = rope(qkv[:, E:2 * E].reshape(M, H, D)); v = qkv[:, 2 * E:].reshape(M, H, D)
    out = np.empty((M, H, D), np.float32)
    qc, kc, vc = [np.ascontiguousarray(t.transpose(1, 0, 2)) for t in (q, k, v)]
    def head(hh):
        s = (qc[hh] @ kc[hh].T) * scale
        s -= s.max(1, keepdims=True)
        np.exp(s, out=s)
        s /= s.sum(1, keepdims=True)
        out[:, hh] = s @ vc[hh]
    list(pool.map(head, range(H)))
    hcur = hcur + (mm(out.reshape(M, E), T[p + "attn_out.weight"].T) + T[p + "attn_out.bias"])
    cur = ln(hcur, T[p + "ln2.weight"], T[p + "ln2.bias"])
    cur = gelu(mm(cur, T[p + "ffn_up.weight"].T) + T[p + "ffn_up.bias"])
    hcur = hcur + (mm(cur, T[p + "ffn_down.weight"].T) + T[p + "ffn_down.bias"])
    print("block %d done (%.0f s)" % (l, time.time() - t0), file=sys.stderr, flush=True)
hcur = ln(hcur, T["v.post_ln.weight"], T["v.post_ln.bias"])
m4 = hcur.reshape(M // 4, 4 * E)
ref = mm(gelu(mm(m4, T["mm.0.weight"].T) + T["mm.0.bias"]), T["mm.2.weight"].T) + T["mm.2.bias"]
ref = ref.astype(np.float32)
print("reference: %d tokens x %d in %.0f s" % (ref.shape[0], ref.shape[1], time.time() - t0))
if args.out:
    ref.tofile(args.out)
if args.engine:
    e = np.fromfile(args.engine, dtype=np.float32).reshape(ref.shape)
    num = (e * ref).sum(1); den = np.linalg.norm(e, axis=1) * np.linalg.norm(ref, axis=1)
    cos = num / den
    rel = np.linalg.norm(e - ref, axis=1) / np.linalg.norm(ref, axis=1)
    print("engine vs reference: cosine min %.6f mean %.6f; relative error per token mean %.2e max %.2e; max |diff| %.3e (values up to %.1f)" %
          (cos.min(), cos.mean(), rel.mean(), rel.max(), np.abs(e - ref).max(), np.abs(ref).max()))
