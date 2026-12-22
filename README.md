# autumn-engine

A custom C++/CUDA decode engine core for the Qwen4 family (`qwen4exp` GGUF models), built for one PC only: three
RTX 3060 12 GB cards (sm_86, 360 GB/s each, no P2P between GeForce cards), 64 cores, 184 GB RAM.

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
| GEMV kernels: BF16, Q8_0 (re-laid as int8 + fp16 scales), Q6_K (as stored), F32 | done, agree with the CPU on real weights to ~1e-8 relative |
| Batched expert GEMV (one launch for a layer's chosen experts) | done, checked on real expert weights |
| fp16 KV cache, decode attention (GQA, head dim 256, split-K over chunks) | done, agrees with the CPU (worst error 4e-8) |
| Attention split over the three cards by position, partials combined in-graph | done, agrees with the CPU (worst error 2e-8) |
| All-reduce across the cards without P2P: mapped pinned host memory, one kernel inside CUDA graphs | done, 8.9 us (2048 floats) / 11.9 us (2560); every card gets the same bits |
| One CUDA graph per card per token, no host thread between cards | done (bench) |
| Placement plan for 3 cards at a given context, fp16 KV | done |
| Qwen4 layer math: hyper-connections (4 streams), gated DeltaNet recurrence, compressed-KV attention with the lightning indexer, per-layer n-gram embeddings, router + shared-expert gate, MTP head | **not written** |
| Tokenizer, sampling, server | **not written** |
| Routed experts that do not fit on the cards (27% of Swift Q8, 79% of Qwen3.8-Flash-Next) | **not written** (plan only: hottest experts on the cards, the rest in RAM) |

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
| all-reduce of 2048 floats | | 8.9 us (one kernel; 22 us as two) |
| one token's weights (4.74 GiB: all dense matrices, 8 experts a layer, head) | 17.58 ms (290 GB/s) | 8.61 ms (591 GB/s), **2.04x** |
| the same as a tokens-per-second ceiling | 56.9 tok/s | **116.1 tok/s** |
| attention of all 10 attention layers at 256,000 positions, fp16 KV | 20.06 ms (layers on their own cards, in turn) | **8.61 ms** (each card a third of the positions) |

**Qwen3.8-Flash-Next-UD-Q6_K_XL** (48 layers, width 2560, 512 experts top 10, Q6_K experts):

| | one card | three cards |
|---|---|---|
| all-reduce of 2560 floats | | 11.9 us |
| one token's weights (6.46 GiB) | 28.22 ms (246 GB/s) | 15.18 ms (457 GB/s), 1.86x |
| the same as a tokens-per-second ceiling | 35.4 tok/s | 65.9 tok/s |
| attention of all 12 attention layers at 256,000 positions, fp16 KV | 35.63 ms | 15.22 ms |

Attention kernel: the first version (one full warp reduction per head) read the 256K cache at 218 GB/s (8 heads per KV
head) and 119 GB/s (12); the lean one (two head groups, reduce-scatter of the scores) reads it at 259 and 174 GB/s.
Head groups of 2 or 8 (Swift) and 3 or 12 (Qwen3.8) were slower; `AE_ATT=1` and `AE_HG=n` select the others.

What these say, and what they do not:

- The weights of a Swift Q8 token can be read in 8.6 ms across the three cards: a ceiling of 116 tok/s, about 3 times
  Strata's measured 38 tok/s, and 2.04 times the same reads on one card at a time. It is a ceiling, not a result:
  the layer math, the 27% of experts that would live in RAM, and sampling all add time that is not measured here.
- At 256,000 positions, plain full attention over the fp16 cache costs 8.6 ms a token (Swift) and 15.2 ms (Qwen3.8)
  split over the cards. The real model's full-attention layers keep a compressed cache (ratio 4) and attend only to
  the indexer's top 2048 positions, so its long-context cost is far lower than this test of plain attention; that
  path is not written.
- fp16 KV at 256,000 positions: 0.55 GiB a layer with the indexer keys (5.5 GiB for Swift's 10 attention layers,
  6.6 GiB for Qwen3.8's 12); split by position that is under 2.2 GiB a card, beside the dense weights.

## Build and run (on the remote PC)

    make                                   # nvcc from /usr/local/cuda-13.5, sm_86 only
    ./autumn-engine inspect <model.gguf>   # what the model holds, by kind of weight
    ./autumn-engine plan    <model.gguf> 256000
    ./autumn-engine check   <model.gguf>   # every kernel against the CPU on the model's own weights
    ./autumn-engine attn    <model.gguf> 256000   # attention alone at that many positions
    ./autumn-engine bench   <model.gguf> 256000

Give the first shard of a split model; the others are found by name.

## Design

- **No P2P.** GeForce cards cannot reach each other directly, so a reduction goes through pinned host memory mapped
  into every card. Each card writes its slot and raises a flag; the others spin on the flags inside a kernel. The
  whole token is then one CUDA graph per card and the host only launches it.
- **Weights in the form the kernels read fastest.** Q8_0 is split into int8 quants and fp16 scales so a lane reads 16
  quants in one 16-byte load; BF16 is read 8 values a load; Q6_K is read as stored (210-byte blocks are only 2-byte
  aligned). Activations stay in float, so there is no activation quantisation and no loss beyond the weights' own.
- **Rows split, not layers.** A layer split leaves two of the three cards idle at any moment; splitting every matrix
  by rows keeps all three reading at once.
