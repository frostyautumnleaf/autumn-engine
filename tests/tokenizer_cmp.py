#!/usr/bin/env python3
# The engine's tokenizer against llama.cpp's (a llama-server with the same model): random mixes of all kinds of text.
#   python3 tokenizer_cmp.py DIR/tokenizer_cmp MODEL.gguf LLAMA_SERVER_PORT [FILE ...]
import json, random, subprocess, sys, urllib.request
binary, model, port, files = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
bits = ["Hello", " world", "don't", " I'm", "1", "12", "1234567", " 42", "3.14", "日本語", "中文字符", "ひらがなカタカナ", "한국어", "é", "über", "Ελλάδα", "नमस्ते", "العربية", "😀", "👩‍👩‍👧", " ", "  ", "   ", "\t", "\n",
        "\n\n", "\r\n", " \n", "\n  ", "!", "...", " -", "->", "==", "(", ")", "{", "}", ".foo", "_bar", "$x", "#include", "<think>", "</think>", "<|EOT|>", "｜DSML｜", "`", "~", "«", "»", "—", "€", "²", "½",
        "Ⅷ", "\u200b", "\u00a0", "\u3000", "\x07", "\x7f", "́", "a\u0301", "𝒳", "١٢٣", "ß", "ＡＢＣ", "、", "。", "「", "\ufffd", "ｶﾅ", "゛", "ー", "々", "〇", "鿿", "㐀"]
rng = random.Random(5)
texts = ["".join(rng.choice(bits) for _ in range(rng.randint(1, 24))) for _ in range(3000)]
for f in files:
    s = open(f, encoding="utf-8", errors="replace").read()
    texts += [s[i:i + 4000] for i in range(0, min(len(s), 400000), 4000)]
r = subprocess.run([binary, model], input="".join(json.dumps(t) + "\n" for t in texts).encode(), capture_output=True)
mine = [[int(x) for x in l.split()] for l in r.stdout.decode().split("\n")[:len(texts)]]
bad = 0
for t, a in zip(texts, mine):
    q = urllib.request.Request(f"http://127.0.0.1:{port}/tokenize", json.dumps({"content": t, "add_special": False, "parse_special": True}).encode(), {"Content-Type": "application/json"})
    b = json.load(urllib.request.urlopen(q))["tokens"]
    if a != b:
        bad += 1
        if bad <= 8: print("differs:", repr(t[:200]), "\n  engine   ", a[:40], "\n  llama.cpp", b[:40])
print(f"{len(texts)} texts, {bad} differ")
sys.exit(bad > 0)
