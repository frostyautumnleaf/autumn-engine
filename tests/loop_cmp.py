#!/usr/bin/env python3
"""The Loop adapter against Strata's: the same tokens, the two next-token distributions step by step.

  loop_cmp.py strata --port 35999 --model M.gguf --out S.json [--tokens 600]
      For each question: Strata's prompt (its chat template, through /apply-template and /tokenize), then its greedy
      answer (temperature 0, thinking on as the server's default, the Loop as the server runs it) with the top 8
      log-probabilities of every step. The answer's tokens are put back to ids by their bytes, from the model's own
      vocabulary.
  loop_cmp.py engine --bin autumn-engine --model M.gguf --strata S.json --out E.json [--loop FILE] [--passes 2]
      The engine on each of those token sequences (the prompt, then Strata's answer forced), dumping its top 8
      probabilities of every step; then the comparison: how often the engine's first choice is Strata's, the mean
      |difference| of the chosen token's log-probability, and a KL of Strata's top 8 against the engine's, split into
      the steps before and after the first </think>.
"""
import argparse, json, math, mmap, os, struct, subprocess, sys, tempfile, urllib.request

THINK_END = 248069
QUESTIONS = [
    "What is 17 * 23? Answer with the number and one sentence of explanation.",
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a short docstring.",
    "Name three causes of the French Revolution, one line each.",
]


def gguf_vocab(path):
    f = open(path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    off = 4
    def rd(fmt):
        nonlocal off
        v = struct.unpack_from("<" + fmt, mm, off)
        off += struct.calcsize("<" + fmt)
        return v[0]
    def rstr(raw=False):
        nonlocal off
        n = rd("Q")
        s = bytes(mm[off:off + n])
        off += n
        return s if raw else s.decode("utf-8", "replace")
    def rval(t):
        if t in (0, 1, 7): return rd("B")
        if t in (2, 3): return rd("H")
        if t in (4, 5, 6): return rd("I")
        if t == 8: return rstr(True)
        if t == 9:
            et = rd("I"); n = rd("Q")
            return [rval(et) for _ in range(n)]
        if t in (10, 11, 12): return rd("Q")
        raise ValueError(t)
    rd("I"); rd("Q"); nkv = rd("Q")
    toks = types = None
    for _ in range(nkv):
        k = rstr(); t = rd("I"); v = rval(t)
        if k == "tokenizer.ggml.tokens": toks = v
        if k == "tokenizer.ggml.token_type": types = v
        if toks is not None and types is not None: break
    # the byte-level BPE's characters back to bytes (GPT-2's table)
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    dec = {chr(c): b for b, c in zip(bs, cs)}
    by_bytes = {}
    for i, t in enumerate(toks):
        s = t.decode("utf-8", "replace")
        if types and types[i] in (3, 4):   # control / user-defined: the text itself
            b = t
        else:
            try: b = bytes(dec[ch] for ch in s)
            except KeyError: b = t
        by_bytes.setdefault(b, i)
    return toks, by_bytes


def post(port, path, body, timeout=1800):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=timeout).read())


def cmd_strata(a):
    _, by_bytes = gguf_vocab(a.model)
    out = []
    for q in QUESTIONS:
        msgs = [{"role": "user", "content": q}]
        prompt = post(a.port, "/apply-template", {"messages": msgs})["prompt"]
        pids = post(a.port, "/tokenize", {"content": prompt, "parse_special": True})["tokens"]
        body = {"messages": msgs, "temperature": 0.0, "top_k": 1, "max_tokens": a.tokens, "logprobs": True, "top_logprobs": 8, "stream": False}
        if a.passes: body["loop_passes"] = a.passes
        r = post(a.port, "/v1/chat/completions", body)
        ch = r["choices"][0]
        L = ch.get("logprobs") or {}
        # the reasoning's tokens, the </think> the parser took (no entry), the answer's tokens
        gen, lp, top, miss = [], [], [], 0
        for part in ("reasoning_content", "content"):
            if part == "content" and L.get("reasoning_content"):
                gen.append(THINK_END); lp.append(None); top.append([])
            for e in L.get(part) or []:
                i = by_bytes.get(bytes(e["bytes"]))
                if i is None: miss += 1; break
                gen.append(i); lp.append(e["logprob"])
                top.append([[by_bytes.get(bytes(t["bytes"]), -1), t["logprob"]] for t in e["top_logprobs"]])
        msg = ch.get("message") or {}
        print(f"{q[:40]!r}: prompt {len(pids)} tokens, answer {len(gen)} tokens ({miss} not mapped), finish {ch.get('finish_reason')}, "
              f"reasoning {len(msg.get('reasoning_content') or '')} chars, content {len(msg.get('content') or '')} chars", flush=True)
        out.append({"q": q, "prompt": prompt, "prompt_ids": pids, "gen": gen, "lp": lp, "top": top,
                    "reasoning": msg.get("reasoning_content"), "content": msg.get("content")})
    json.dump(out, open(a.out, "w"))


def cmd_engine(a):
    S = json.load(open(a.strata))
    think_end = 248069
    res = []
    for s in S:
        ids, gen = s["prompt_ids"], s["gen"]
        if not gen: continue
        with tempfile.NamedTemporaryFile("r", suffix=".jsonl", delete=False) as dump:
            pass
        cmd = [a.bin, "run", a.model, "--ids", ",".join(map(str, ids)), "--force", ",".join(map(str, gen)), "--dump", dump.name, "-c", "16384"]
        if a.loop:
            cmd += ["--loop-adapter", a.loop, "--loop-passes", str(a.passes)]
        env = dict(os.environ, AE_LP="0")
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, text=True)
        if p.returncode:
            print(p.stderr[-2000:]); sys.exit(1)
        rows = [json.loads(l) for l in open(dump.name)]
        os.unlink(dump.name)
        row_te = None
        closed_at = next((i for i, t in enumerate(ids) if t == think_end), None)
        if closed_at is None:
            closed_at = next((len(ids) + i for i, t in enumerate(gen) if t == think_end), 10 ** 9)
        parts = {"open": [0, 0, 0.0, 0.0], "closed": [0, 0, 0.0, 0.0]}   # steps, top-1 agree, sum |dlp|, sum KL
        for k, r in enumerate(rows[:len(gen)]):
            if s["lp"][k] is None:   # the </think> Strata's parser took: no log-probabilities, the engine's top-1 shown
                row_te = {"engine_top": r["top"][:3]}
                continue
            eng = {i: p for i, p in r["top"]}
            pos = len(ids) + k   # the position of the token this step chooses
            part = parts["closed" if pos > closed_at else "open"]
            part[0] += 1
            part[1] += r["top"][0][0] == gen[k]
            pe = eng.get(gen[k])
            part[2] += abs(math.log(pe) - s["lp"][k]) if pe else 5.0
            # KL(Strata || engine) over Strata's top 8 (the engine's missing ones at 1e-6)
            kl = 0.0
            for i, l in s["top"][k]:
                ps = math.exp(l)
                kl += ps * (l - math.log(max(eng.get(i, 1e-6), 1e-6)))
            part[3] += kl
        row = {"q": s["q"][:40], "steps": len(rows), "rows": [r["top"] for r in rows[:len(gen)]]}
        if row_te: row["at_think_end"] = row_te
        for nm, (n, agree, dlp, kl) in parts.items():
            if n: row[nm] = {"steps": n, "top1": agree / n, "dlp": dlp / n, "kl": kl / n}
        print(json.dumps({k: v for k, v in row.items() if k != "rows"}), flush=True)
        res.append(row)
    json.dump(res, open(a.out, "w"), indent=1)


def cmd_delta(a):
    """The Loop's own effect, the same tokens: the engine's (Loop minus one pass) against Strata's (Strata's Loop minus
    the engine's one pass, or Strata's one pass where --strata1 holds it on the same tokens)."""
    S = json.load(open(a.strata)); EL = json.load(open(a.loop_rows)); E1 = json.load(open(a.one_rows))
    de, ds, kl_eff = [], [], []
    for s, el, e1 in zip(S, EL, E1):
        for k, t in enumerate(s["gen"]):
            if s["lp"][k] is None or k >= len(el["rows"]) or k >= len(e1["rows"]): continue
            pl = dict((i, p) for i, p in el["rows"][k]); p1 = dict((i, p) for i, p in e1["rows"][k])
            if t not in pl or t not in p1: continue
            de.append(math.log(pl[t]) - math.log(p1[t])); ds.append(s["lp"][k] - math.log(p1[t]))
            kl_eff.append(sum(p * (math.log(p) - math.log(max(pl.get(i, 1e-6), 1e-6))) for i, p in e1["rows"][k]))
    n = len(de)
    me, ms = sum(de) / n, sum(ds) / n
    cov = sum((x - me) * (y - ms) for x, y in zip(de, ds)) / n
    sd_e = math.sqrt(sum((x - me) ** 2 for x in de) / n); sd_s = math.sqrt(sum((y - ms) ** 2 for y in ds) / n)
    print(json.dumps({"steps": n, "engine_effect_mean_abs": sum(map(abs, de)) / n, "strata_effect_mean_abs": sum(map(abs, ds)) / n,
                      "corr": cov / (sd_e * sd_s) if sd_e and sd_s else None, "mean_abs_diff": sum(abs(x - y) for x, y in zip(de, ds)) / n,
                      "engine_effect_kl": sum(kl_eff) / n}))


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
s1 = sub.add_parser("strata"); s1.add_argument("--port", type=int, default=35999); s1.add_argument("--model", required=True)
s1.add_argument("--out", required=True); s1.add_argument("--tokens", type=int, default=600); s1.add_argument("--passes", type=int, default=0)
s2 = sub.add_parser("engine"); s2.add_argument("--bin", required=True); s2.add_argument("--model", required=True); s2.add_argument("--strata", required=True)
s2.add_argument("--out", required=True); s2.add_argument("--loop"); s2.add_argument("--passes", type=int, default=2)
s3 = sub.add_parser("delta"); s3.add_argument("--strata", required=True); s3.add_argument("--loop-rows", required=True); s3.add_argument("--one-rows", required=True)
a = ap.parse_args()
{"strata": cmd_strata, "engine": cmd_engine, "delta": cmd_delta}[a.cmd](a)
