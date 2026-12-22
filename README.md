# autumn-engine

A custom C++/CUDA decode engine core for the Qwen4 family (`qwen4exp` GGUF models), built for one PC only: three
RTX 3060 12 GB cards (sm_86, 360 GB/s each, no P2P between GeForce cards), 2 x 16-core Xeon E5-2697A v4, 184 GB RAM.

## Status: an engine core, not yet a text generator

Read this first. The engine does **not** generate text yet. What exists is the part that decides speed — loading,
placing and reading the weights across the three cards, the fp16 KV cache and attention, and the cross-card
reduction — each piece checked against a CPU reference on the models' own weights and timed on the remote PC.
The Qwen4 layer math itself is not written yet, so there is no end-to-end tokens-per-second figure and no quality
comparison. The numbers below are measured, but they are the weight-reading and attention parts of a token, not a
whole token.

| Part | State |
|---|---|
| GGUF v3 reader: every shard of a split model, mmap, no ggml | done, reads both test models (912 and 1224 tensors) |
| GEMV kernels: BF16, Q8_0 (re-laid as int8 + fp16 scales), Q6_K (re-laid into aligned arrays), F32 | done, agree with the CPU on real weights to ~1e-8 relative |
| Batched expert GEMV (one launch for a layer's chosen experts) | done, checked on real expert weights |
| fp16 KV cache, decode attention (GQA, head dim 256, split-K over chunks) | done, agrees with the CPU (worst error 4e-8) |
| Attention split over the three cards by position, partials combined in-graph | done, agrees with the CPU (worst error 2e-8) |
| All-reduce across the cards without P2P: mapped pinned host memory, one kernel inside CUDA graphs | done, 9.0 us (2048 floats) / 10.8 us (2560); every card gets the same bits |
| Split-over-columns GEMV for few-row, wide-input matrices, parts added in a fixed order | done, agrees with the CPU |
| One CUDA graph per card per token, no host thread between cards | done (bench) |
| Placement plan for 3 cards at a given context, fp16 KV | done |
| Qwen4 layer math (and so text generation): hyper-connections (4 streams), gated DeltaNet recurrence, compressed-KV attention with the lightning indexer, per-layer n-gram embeddings, router + shared-expert gate, MTP head | **not written** |
| Tokenizer, sampling, server | **not written** |
| Routed experts that do not fit on the cards, on the CPU: AVX2 Q8_0 kernel (float activations), pinned spinning thread pool, the CPU a 4th member of each layer's FFN all-reduce, at the same time as the cards | done and measured (bench), agrees with the reference; AVX2 Q8_0 and Q6_K kernels, each layer's own expert types |
| Choosing which experts live on the cards (by how often they are routed) | **not written** |

## Reference speed

Strata (strata-autumn-edition) on the same PC with Natter's own run file for Swift Q8
(`~/.config/autumn_natter/engines/strata/data/q4_lite/Swift-Qwen4-35B-A3B-Q8_K_XL/run.json`: Loop adapter on,
thinking on, fp16 KV, `--spec 2`, GPUs 2,1,0), three 500-token answers at temperature 0:

    35.5, 40.2, 39.6 tok/s   (mean about 38 tok/s)

## Measurements (remote PC, 2026-12-22)

`autumn-engine bench <model> 256000` and `autumn-engine attn <model> 256000`. "One card" reads every byte on one
card, which is the time a layer split takes (each card works in turn). "Three cards" splits every matrix by rows and
gives each card a third of each layer's experts, with two all-reduces per layer, as one CUDA graph per card. The routed
experts are chosen at random each layer; one layer's experts stand in for all layers' (the cards cannot hold every
layer's experts at once), so every expert is on a card in this test.

Each card alone reads 336 GB/s in a large BF16 GEMV and 330 GB/s in Q8_0 (93% of the 3060's 360 GB/s). Card 2's
100 W power limit (cards 0 and 1: 170 W) makes no difference to these memory-bound reads, so the cards get equal
shares.

**Swift-Qwen4-35B-A3B-Q8_K_XL** (40 layers, width 2048, 256 experts top 8):

| | one card | three cards |
|---|---|---|
| all-reduce of 2048 floats | | 9.1 us (one kernel; 22 us as two) |
| one token's weights (4.74 GiB: all dense matrices, 8 experts a layer, head) | 17.33 ms (294 GB/s) | 8.04 ms (634 GB/s), **2.16x** (7.89 ms in `hybrid`) |
| the same as a tokens-per-second ceiling | 57.7 tok/s | **124 to 127 tok/s** |
| attention of all 10 attention layers at 256,000 positions, fp16 KV | 19.33 ms (layers on their own cards, in turn) | **7.71 to 7.77 ms** (each card a third of the positions) |

**Qwen3.8-Flash-Next-UD-Q6_K_XL** (48 layers, width 2560, 512 experts top 10, Q6_K gate/up and Q8_0 down experts):

| | one card | three cards |
|---|---|---|
| all-reduce of 2560 floats | | 10.9 us |
| one token's weights (6.46 GiB) | 26.71 ms (260 GB/s) | 12.98 ms (535 GB/s), **2.06x** (12.93 ms in `hybrid`) |
| the same as a tokens-per-second ceiling | 37.4 tok/s | 77 tok/s |
| attention of all 12 attention layers at 256,000 positions, fp16 KV | 33.07 ms | **12.92 to 13.00 ms** |

(Final run of `bench` and `hybrid` on both models, 09:00, after every change below but the attention chunk size, which
was timed at 09:11 with `attn`; `check` passes on both.)

Kernel work that got here (each step checked against the CPU, and timed): more rows a warp (input loaded once per
block for up to 64 rows); a one-kernel all-reduce (22 to 9 us); a split-over-columns GEMV for matrices with few row
blocks or 4096+ columns, whose last block adds the parts in a fixed order (Swift's 8192-wide `hc_*_down_inject`
7.7 to 5.1 us, Qwen3.8's 10240-wide `hc_*_inject` 6.5 to 2.4 us; the token 8.66 to 8.17 ms and 15.5 to 13.3 ms);
Q6_K re-laid into aligned arrays and its 6-bit values converted four a word through the exact float bias of 2^23
(the experts 190 to 244 GB/s). Tried and dropped: one warp doing an expert's gate and up together (slower: half the
reads in flight); the float-bias conversion in Q8_0 (slightly slower); folding SiLU and the expert sum into other
kernels (no change; kept, as it is fewer kernels). Last: matrices that read the same input in the model (an expert's gate and up, the shared expert's gate and up, attention K and V) as one launch, the upper half of the grid taking the second matrix: Swift 8.22 to 7.99 ms, Qwen3.8 13.20 to 12.90 ms (`AE_NO_PAIR=1` turns it off). Blocks of 4 or 16 warps instead of 8 were slower on both models (Swift 8.17 / 8.05 against 8.00 ms; build with `-DGEMV_WARPS_N=n` to try others). What is left on the cards: the GEMVs alone take 6.65 ms of Swift's token (the bytes at 336 GB/s would be 5.05), the all-reduces alone 0.73 ms, and waiting for the slowest card at each all-reduce about 0.5 ms.

Attention kernel: the first version (one full warp reduction per head) read the 256K cache at 218 GB/s (8 heads per KV
head) and 119 GB/s (12); the lean one (two head groups, reduce-scatter of the scores) reads it at 259 and 174 GB/s,
and 268 and 187 GB/s once each warp loads the next key while working on the current one. Split over the cards, each
card's third (85,333 positions) is now cut into chunks of 1024 rather than 256 (the chunk grows until a card has at
most 256 blocks): Swift 8.46 to 7.71 ms, Qwen3.8 14.66 to 13.00 ms (chunks of 172 to 2048 tried). On one card the
same rule gives chunks of 2048 at 256K: one layer reads at 272 GB/s (Swift) and 197 GB/s (Qwen3.8).
Head groups of 2 or 8 (Swift) and 3 or 12 (Qwen3.8) were slower; `AE_ATT=1` and `AE_HG=n` select the others.

**Routed experts that do not fit on the cards** (Swift Q8). The plan leaves 10% of the experts in RAM at a short
context and 27% at 256,000 positions (the KV cache takes their room); Qwen3.8-Flash-Next's 102 GiB of experts fit only
27% even at a short context. These run on the CPU (2 x Xeon E5-2697A v4, AVX2) at the same time as the cards, the CPU
being a fourth member of each layer's FFN all-reduce. `autumn-engine hybrid <model>`, by default 10 threads on
socket 1 with every CPU expert copied into socket 1's memory (the copies give bit-identical results to reading the
file in place: `AE_CPU_VERIFY=1`, 0 of 176,128 outputs differ). Two runs each:

| routed experts a token on the CPU (of 320) | one token's weights, cards and CPU at once | vs Strata's 38 tok/s | before (12 threads on socket 0, file read in place) |
|---|---|---|---|
| 0 | 7.89 ms, 127 tok/s | 3.3x | 8.15 ms |
| 16 (5%) | 8.56 ms, 117 tok/s | 3.1x | 9.4 to 9.5 ms |
| 32 (10%, the short-context plan if every expert were equally likely) | 9.37 to 9.40 ms, 107 tok/s | 2.8x | 10.3 to 10.9 ms |
| 48 (15%) | 10.11 to 10.12 ms, 99 tok/s | 2.6x | 11.3 to 12.1 ms |
| 86 (27%, the 256K plan, same assumption) | 11.37 to 11.40 ms, 88 tok/s | 2.3x | 14.5 ms |

Qwen3.8-Flash-Next's experts do not fit: 79% of a token's 480 routed experts would come from RAM at 256K (1.7 GB
a token: Q6_K gate and up, Q8_0 down, the layer's own types, run by the AVX2 Q6_K and Q8_0 kernels). One socket is
not enough there; with each expert's rows split over both sockets' memory and a pool on each (20 threads, chosen
automatically above 40%) the whole token, cards and CPU together, takes **27.5 to 27.7 ms (36 tok/s)**. With 15% or
10% from RAM (one pool on socket 1, 10 threads) it is 16.4 to 16.5 or 15.7 to 16.1 ms (61 to 64 tok/s). On this PC
that model is bound by RAM bandwidth and the CPU's Q6_K unpacking whatever the engine. The first Q6_K kernel (8 values
a step) took 31.9 ms at 79%; putting the six-bit values together 32 at a time in byte lanes made it 27.4. No Strata
figure for this model was measured.

How the CPU side was tuned (the same runs, other settings): 14 to 32 threads were much worse (16 experts: 12.7 to 15
ms; 86: 15 to 31 ms, very noisy), because every layer waits on a barrier of all the pool's threads; 2 to 4 threads
were too few (86: 20 to 33 ms); alternating the two sockets was worse than socket 0 alone (16: 10.5 ms against 9.8);
backing off the cards' polling of the CPU's flag changed nothing. Timed apart (`AE_CPU_TRACE=1`), the CPU member's own
share of a token with 32 experts is 0.17 ms reading the cards' sum, 4.8 ms of experts and 0.15 ms publishing: the
experts run at about 22 GB/s layer by layer, against 55 to 60 GB/s for the same work in one batch over both sockets.
The pool on socket 1 instead of socket 0 did better (32 experts: 10.05 against 10.55 ms; 86: 12.27 against 14.72), so
where the file's pages sit matters; copying half of every expert's rows into each socket's memory and running a pool
on each (`AE_NUMA=1`) was worse at 5 to 15% (10.97 and 13.46 ms for 16 and 32 experts), the per-layer barriers
doubling, and better only at 27% (13.40 ms). One pool on socket 1 with whole copies of its experts in socket 1's memory (the default now) was best of all: one set of barriers, every read local. The CPU member is on the critical path: a layer's CPU experts can only
start once the layer's input exists, and they must finish before its FFN all-reduce. The CPU alone reads the experts
at 55 to 60 GB/s in one batch. `bench` and `hybrid` choose the CPU layout the same way: one pool on socket 1 with local copies up to 40% of
a token's experts, a pool on each socket above that.

What these say, and what they do not:

- **Against Strata's 38 tok/s.** The weight reads of a Swift Q8 token, cards and CPU together, take 8.6 to 11.4 ms
  depending on how many routed experts miss the cards (5% to 27%): 88 to 117 tok/s, 2.3 to 3.1 times Strata. At a
  short context, where the plan keeps 90% of the experts on the cards, it is about 107 tok/s (2.8x) even if every
  expert is equally likely to be chosen. These are ceilings for the weight reads alone: the layer math (not written)
  and sampling add time on top, while Strata's 38 tok/s is a whole token with its Loop adapter on. So no end-to-end
  2x can be claimed from this, only that the weight reads leave room for it.
- At 256,000 positions, plain full attention over the fp16 cache costs 7.7 ms a token (Swift) and 13.0 ms (Qwen3.8)
  split over the cards. The real model's full-attention layers keep a compressed cache (ratio 4) and attend only to
  the indexer's top 2048 positions, so its long-context cost is far lower than this test of plain attention; that
  path is not written. Added to the weight reads of the 256K plan (11.4 ms), plain attention would make a Swift token
  about 19 ms (52 tok/s, 1.4x); Strata's 38 tok/s was measured on short prompts, not at 256K.
- fp16 KV at 256,000 positions: 0.55 GiB a layer with the indexer keys (5.5 GiB for Swift's 10 attention layers,
  6.6 GiB for Qwen3.8's 12); split by position that is under 2.2 GiB a card, beside the dense weights.
- No quality loss is introduced by any kernel here (activations stay in float, attention accumulates in float over
  the fp16 cache, every kernel agrees with a double-precision CPU reference to about 1e-8 relative), but with no text
  generated, quality has not been compared end to end.

## Build and run (on the remote PC)

    make                                   # nvcc from /usr/local/cuda-13.5, sm_86 only
    ./autumn-engine inspect <model.gguf>   # what the model holds, by kind of weight
    ./autumn-engine plan    <model.gguf> 256000
    ./autumn-engine check   <model.gguf>   # every kernel against the CPU on the model's own weights
    ./autumn-engine attn    <model.gguf> 256000   # attention alone at that many positions
    ./autumn-engine prof    <model.gguf>          # every matrix of two layers at its one-third slice: us and GB/s
    ./autumn-engine bench   <model.gguf> 256000
    ./autumn-engine hybrid  <model.gguf>          # cards and CPU at once; AE_CPU_EXPERTS=86,48,16 AE_CPU_THREADS=n
                                                  # layout chosen by the CPU's share (one socket up to 40%, both above);
                                                  # AE_LOCAL=1 / AE_NUMA=1 / AE_IN_PLACE=1 force one; AE_CPU_TRACE=1,
                                                  # AE_CPU_VERIFY=1 (the copies against the file, bit for bit)

Give the first shard of a split model; the others are found by name.

## Design

- **No P2P.** GeForce cards cannot reach each other directly, so a reduction goes through pinned host memory mapped
  into every card. Each card writes its slot and raises a flag; the others spin on the flags inside a kernel. The
  whole token is then one CUDA graph per card and the host only launches it.
- **Weights in the form the kernels read fastest.** Q8_0 is split into int8 quants and fp16 scales so a lane reads 16
  quants in one 16-byte load; BF16 is read 8 values a load; Q6_K is split into aligned arrays (low bits, high bits,
  scales, fp16 block scales) so a lane reads its 8 values in two 8-byte loads. Activations stay in float, so there is
  no activation quantisation and no loss beyond the weights' own.
- **Rows split, not layers.** A layer split leaves two of the three cards idle at any moment; splitting every matrix
  by rows keeps all three reading at once.
