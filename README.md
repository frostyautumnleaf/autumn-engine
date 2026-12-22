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
| All-reduce across the cards without P2P: mapped pinned host memory, inside CUDA graphs | done, 24 us (2048 floats) / 30 us (2560) |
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

`autumn-engine bench <model> 256000`. "One card" reads every byte on one card, which is the time a layer split takes
(each card works in turn). "Three cards" splits every matrix by rows and each card holds a third of each layer's
experts, with two all-reduces per layer. The routed experts are chosen at random each layer; one layer's experts stand
in for all layers' (the cards cannot hold every layer's experts at once), so every expert is on a card in this test.

**Swift-Qwen4-35B-A3B-Q8_K_XL** (40 layers, width 2048, 256 experts top 8):

| | one card | three cards |
|---|---|---|
| one token's weights (4.74 GiB: all dense matrices, 8 experts a layer, head) | 18.30 ms (278 GB/s) | 10.64 ms (479 GB/s), 1.72x |
| the same as a tokens-per-second ceiling | 54.7 tok/s | 94.0 tok/s |
| attention of all 10 attention layers at 256,000 positions, fp16 KV | 22.70 ms (layers on their own cards, in turn) | 9.85 ms (each card a third of the positions) |

**Qwen3.8-Flash-Next-UD-Q6_K_XL** (48 layers, width 2560, 512 experts top 10, Q6_K experts), first version of the
bench (dense and experts timed apart):

| | one card | three cards |
|---|---|---|
| dense weights + head (4.48 GiB) | 22.99 ms (209 GB/s) | 13.36 ms, 1.72x |
| routed experts (1.98 GiB a token) | 9.37 ms | 6.44 ms, 1.46x |
| attention, 12 layers at 256,000 positions | 53.89 ms | (see below) |

What these say, and what they do not:

- The weights of a Swift Q8 token can be read in 10.6 ms across the three cards: a ceiling of 94 tok/s, 2.5 times
  Strata's 38 tok/s. It is a ceiling, not a result: the layer math, the experts that live in RAM, and sampling all add
  time that is not measured here.
- At 256,000 positions the fp16 KV cache of plain full attention costs 9.9 ms a token even split over the cards. The
  real model's full-attention layers keep a compressed cache (ratio 4) and attend only to the indexer's top 2048
  positions, so its long-context cost is far lower than this test of plain attention; that path is not written.
- fp16 KV at 256,000 positions: 0.55 GiB a layer with the indexer keys (5.5 GiB for Swift's 10 attention layers,
  6.6 GiB for Qwen3.8's 12) — it fits beside the dense weights on three 12 GB cards.

## Build and run (on the remote PC)

    make                                   # nvcc from /usr/local/cuda-13.5, sm_86 only
    ./autumn-engine inspect <model.gguf>   # what the model holds, by kind of weight
    ./autumn-engine plan    <model.gguf> 256000
    ./autumn-engine check   <model.gguf>   # every kernel against the CPU on the model's own weights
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
