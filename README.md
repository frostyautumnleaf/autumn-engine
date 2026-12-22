# autumn-engine

A custom C++/CUDA inference engine for the Qwen4 family (`qwen4exp` GGUF models), built for one PC only: three
RTX 3060 12 GB cards (sm_86, 360 GB/s each, no P2P between GeForce cards), 2 x 16-core Xeon E5-2697A v4, 184 GB RAM.
It runs Swift-Qwen4-35B-A3B Q8 and Qwen3.8-Flash-Next Q6 end to end: tokenizer, every layer, sampling.

## Status

| Part | State |
|---|---|
| GGUF v3 reader (every shard of a split model, mmap, no ggml) | done |
| Tokenizer (byte-level BPE with Qwen's pre-split and `ignore_merges`), chat formats of both models | done; identical to Hugging Face `tokenizers` on 12 test strings and 4 whole files (up to 34,876 tokens) |
| Layer math: 4 hyper-connection streams, gated DeltaNet, compressed-KV attention with the lightning indexer and its top-2048 sparse selection, per-layer n-gram embeddings, router + shared expert, output head | done; checked against llama.cpp (below) |
| fp16 KV cache, split over the three cards by blocks of positions | done; run at 262,144 positions |
| Routed experts that do not fit on the cards, on the CPU (AVX2 Q8_0 / Q6_K), the CPU a fourth member of each layer's FFN all-reduce | done |
| Expert placement by a routing profile (counted while running, saved per model) | done |
| Greedy and temperature / top-k / top-p sampling | done |
| Prefill | **token by token** (75 to 80 tok/s on Swift): a batched prefill is not written |
| MTP head / speculative decoding | not written |
| Server (HTTP / OpenAI API) | not written: `run` is a command-line generator |

## Speed

End to end on the remote PC (prompt in, text out, sampling on the host included), Swift-Qwen4-35B-A3B Q8,
fresh prompts, 200 tokens, temperature 0:

| context allocated | position | decode | routed experts from the CPU | vs Strata's 38 tok/s |
|---|---|---|---|---|
| 4,096 | short prompt | **73.9, 75.7, 77.2, 77.2 tok/s** | 1.1 to 3.6% | **1.9x to 2.0x** |
| 262,144 | short prompt | 66.5 tok/s | 7.0% | 1.75x |
| 262,144 | 250,000 (timing only: an empty cache placed at that position) | 59.9 tok/s | 5.9% | 1.6x |

Prefill (token by token): 81.8 tok/s on a 34-token prompt, 75.9 tok/s on 15,782 tokens. Loading: 15 to 23 s when the
file is in the page cache, about 105 s from the SSD at its usual 400 MB/s.

The reference is Strata (strata-autumn-edition) with Natter's own run file for Swift Q8
(`~/.config/autumn_natter/engines/strata/data/q4_lite/Swift-Qwen4-35B-A3B-Q8_K_XL/run.json`: Loop adapter on, thinking
on, fp16 KV, `--spec 2`, GPUs 2,1,0): three 500-token answers at temperature 0 gave 35.5, 40.2 and 39.6 tok/s
(mean about 38). Strata's figure includes its speculative decoding; this engine's is plain decoding, one token a step.

With every expert on the cards (timing only, `AE_SKIP_CPU=1`) a Swift token takes 12.3 ms (81.1 tok/s): that is the
cards' own floor at this point. The CPU member adds about 120 us an expert when the router picks one that lives in RAM.

**Qwen3.8-Flash-Next Q6** (173 GB of weights, 102 GiB of them experts: most of them must live in RAM): decode 22.9 tok/s on a code prompt (48% of the routed
experts from the CPU), 15.1 on a Chinese one (62%: the routing profile was mostly built on English), 27.5 after a
9,894-token prompt (70%), all with a 12,288 context; prefill 27.1 tok/s on those 9,894 tokens. The cards hold 6,052 of
its 24,576 routed experts; the other 76.7 GiB are copied into RAM, half of every expert's rows on each socket.
Loading reads the 173 GB file from the SSD every time (5.5 to 6.5 minutes): it does not fit in the page cache beside
the copies.
That model is bound by the RAM bandwidth of the two sockets (the CPU reads an expert in about 137 us). No Strata
figure was measured for it.

## Quality: checked against llama.cpp

Teacher-forced comparison: llama.cpp (`llama-server`, `/completion` with `n_probs` 8 at temperature 0) generates a
continuation; the engine is fed the same prompt ids and forced through the same tokens, and at every step its top 8
probabilities are compared with llama.cpp's. `max|dp|` is the largest probability difference among the tokens in
either top 8.

**Swift** (llama.cpp on the GPUs):

| prompt | steps | top-1 agrees | mean max\|dp\| | worst |
|---|---|---|---|---|
| p1_sky (chat, English) | 64 | 62 | 0.039 | 0.48 |
| p2_raw (no template) | 64 | 63 | 0.013 | 0.16 |
| p3_code | 64 | 64 | 0.011 | 0.15 |
| p4_zh (Chinese) | 64 | 60 | 0.040 | 0.36 |
| p5_long (15,782-token prompt: the sparse top-2048 attention path), 262,144 context | 64 | 63 | 0.025 | 0.10 |

To tell how much of that is llama.cpp's own noise, the same prompts were run in llama.cpp on the CPU only
(`-ngl 0`, so its GPU kernels play no part) and all three compared over the steps where the contexts agree:

| p1_sky, 59 steps | top-1 agrees | mean max\|dp\| | worst |
|---|---|---|---|
| llama.cpp GPU vs llama.cpp CPU | 58 | 0.035 | 0.46 |
| engine vs llama.cpp GPU | 58 | 0.037 | 0.48 |
| engine vs llama.cpp CPU | 57 | 0.024 | 0.29 |

The engine is as close to llama.cpp's CPU path as llama.cpp's GPU path is (closer, on these steps): the differences
are rounding at near-ties, not a wrong layer. (On p4_zh, 4 shared steps: llama GPU vs CPU worst 0.34, engine vs CPU
0.036.)

**Qwen3.8-Flash-Next** (llama.cpp with `--cpu-moe`):

| prompt | steps | top-1 agrees | mean max\|dp\| | worst |
|---|---|---|---|---|
| q1_sky (chat, English) | 50 | 49 | 0.014 | 0.063 |
| q2_raw (no template) | 64 | 62 | 0.017 | 0.064 |
| q3_code | 64 | 64 | 0.007 | 0.129 |
| q4_zh (Chinese) | 64 | 62 | 0.017 | 0.127 |
| q5_long (9,894-token prompt: the sparse attention path) | 64 | 64 | 0.016 | 0.074 |

(q1 and q2 were run before the last kernel changes, which move the router's weights by rounding only; q3 to q5 and
every Swift row are from the final build.)

## 256K context

`-c 262144` allocates fp16 KV for 262,144 positions on every attention layer, split over the three cards by blocks of
4 positions, with the indexer's keys: the cards then have room for 6,888 of Swift's 10,240 routed experts (8,645 at
4,096), the rest run on the CPU. Checked at that size: the 15,782-token p5_long prompt agrees with llama.cpp as above,
and decoding at position 250,000 runs at 59.9 tok/s (timing only: `AE_START_POS=250000` places the prompt there over an
empty cache, so the attention and indexer read 250,000 positions' worth of cache). A real 256K prompt was not prefilled:
with the token-by-token prefill that would take about 55 minutes.

## RAM and the SSD

The engine shares the PC with other services, so it pins (mlock) RAM only within a budget: all of the RAM but
`AE_RAM_RESERVE_GIB` (default 56 GiB). First the CPU's copies of its experts (5 GiB for Swift at a 4K context, 10 GiB
at 256K; Qwen3.8 much more), then the tables read every token (the token embedding and the PLE hash table: read from
the SSD instead, a token's PLE rows cost milliseconds). Every other weight is let go of once it is on a card or copied.
When the file and the CPU's copies together would not fit in the budget (Qwen3.8: 173 GB on disk), the engine also
drops the file's pages from the page cache as it reads them ("lean"), so loading does not push other programs into
swap; Swift's file stays in the cache, so the next start reads it from RAM. During the Qwen3.8 checks (76.7 GiB of
expert copies and the 51 GiB of lookup tables pinned) the RAM available to everything else never fell below 34 GB and swap use
moved by 0.14 GB.

The SSD (a SATA drive, 94% full) normally reads about 400 MB/s; once during this work it read at 35 MB/s for about half
an hour (a cold Swift load took 20 minutes), then recovered.

## Build and run (on the remote PC)

    make                                   # nvcc from /usr/local/cuda-13.5, sm_86 only
    ./autumn-engine run <model.gguf> -p "Why is the sky blue?"           # chat format of the model, greedy
    ./autumn-engine run <model.gguf> -f prompt.txt -n 500 -c 262144 --effort high --temp 0.7 --top-k 40 --top-p 0.95
    ./autumn-engine tokenize <model.gguf> "some text"                   # or -f FILE

`run` options: `-p TEXT` / `-f FILE` the user turn; `--raw` the text as it is, no chat format; `-n N` tokens to
generate; `-c N` context to allocate; `--effort off|low|medium|high` (Swift: the system turn's reasoning effort, `off`
closes the think block; Qwen3.8: `off` an empty think block, anything else thinking on); `--temp`, `--top-k`,
`--top-p`, `--seed`; `--top N` print the top N candidates each step; `--ids "1 2 3"` give the prompt as token ids;
`--force "4 5 6"` feed these tokens instead of sampling; `--dump FILE` each step's top 8 as JSON lines; `--profile
FILE` start from a Strata routing profile (STRP) when the engine has none of its own yet.

The routing profile (how often each expert was picked) is kept in `~/.cache/autumn-engine/<model>.experts` and
updated at every exit; the next start puts the most-used experts on the cards. Give the first shard of a split model;
the others are found by name.

Switches for measuring: `AE_SKIP_CPU=1` (the CPU's experts left out: timing only, the output is wrong),
`AE_START_POS=n` (timing only, as above), `AE_VRAM_MARGIN_MIB` (VRAM each card keeps free, default 600),
`AE_CARD_WEIGHTS=a,b,c` (relative speed of the cards for the expert placement), `AE_RAM_RESERVE_GIB`, `AE_LEAN=1`,
`AE_CPU_THREADS`.

The earlier benchmark commands are still there: `inspect`, `plan <ctx>`, `check` (every kernel against a CPU
reference on the model's own weights), `attn <ctx>`, `prof`, `bench <ctx>`, `hybrid`, and `arbench` (all-reduce
latency).

## How a token runs over the three cards

One CUDA graph per card per token; the host launches the three graphs and waits. Cards talk only through pinned host
memory mapped into every card (no P2P on GeForce cards): an all-reduce is one kernel that writes the card's part into
its slot, raises a flag and spins on the other cards' flags.

- **Residual streams and hyper-connections** (4 streams of the model width): kept whole on every card. The mixes are
  small matrices, computed on every card (no all-reduce); the pending "combine" of a block's output into the streams
  is fused into the next mix's RMS norm.
- **Gated DeltaNet layers**: the projections, the convolution, the recurrent state and the output gate are split by
  groups of key heads, so each card keeps a third of the state and needs no exchange until the output projection,
  which is split by rows and summed by one all-reduce.
- **Attention layers**: the projections are split by rows and gathered by one all-reduce; the KV cache is split by
  blocks of 4 positions (block b on card b mod 3). The lightning indexer runs on every card over the pooled keys and
  picks the top 2048 blocks; each card attends over its own share of them and the partial softmax results are
  combined across the cards inside the graph.
- **MoE**: the router runs on every card (same bits everywhere); each expert lives on one card or in RAM, placed by
  the routing profile so that the most-used experts are on the cards and each card's share of the use is even. A
  card computes its picked experts, the CPU its own (card 0 publishes the FFN input; the CPU joins the all-reduce only
  when a token picked one of its experts), and one all-reduce sums them. The shared expert is split by rows.
- **Output head**: split by rows; the logits are copied to the host, where the sampling runs.

Weights are re-laid into the form the kernels read fastest: Q8_0 as int8 quants plus fp16 scales (16 quants per
16-byte load), BF16 8 values a load, Q6_K as aligned arrays. Activations stay in float throughout, so there is no
activation quantisation.

An all-reduce in the low-latency form (each 8-byte word carries its own epoch, as NCCL's LL protocol, so a reader
polls the data and needs no flag) is in `kernels.cuh` and measured by `arbench`: 6.2 against 8.3 us for 2,048 floats,
but slower from about 10,000 floats; it is not used yet (about 0.1 ms a token to gain).

## Earlier measurements of the parts (before the layer math)

Each card alone reads 336 GB/s in a large BF16 GEMV and 330 GB/s in Q8_0 (93% of the 3060's 360 GB/s). One Swift
token's weights (4.74 GiB) read in 17.33 ms on one card and 8.04 ms split over the three (2.16x). All-reduce of 2048
floats: 9.1 us as one kernel (22 us as two). Plain attention over a 256,000-position fp16 cache: 7.7 ms a token for
Swift's 10 attention layers split over the cards (19.3 ms on one card). Qwen3.8: one token's weights 12.98 ms on three
cards (26.71 on one). The CPU side: one pool of 10 threads on socket 1 with the experts copied into socket 1's memory
was best (more threads were worse: every layer waits on a barrier of the whole pool); above 40% of a token's experts
on the CPU, each expert's rows are split over both sockets with a pool on each.
