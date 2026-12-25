# autumn-engine

A custom C++/CUDA inference engine for the Qwen4 family (`qwen4exp` GGUF models), built for one PC only: three
RTX 3060 12 GB cards (sm_86, 360 GB/s each, no P2P between GeForce cards), 2 x 16-core Xeon E5-2697A v4, 184 GB RAM.
It runs Swift-Qwen4-35B-A3B Q8 and Qwen3.8-Flash-Next Q6 end to end: tokenizer, every layer, sampling. The small dense
Qwen3.5 models (`qwen35`: 0.8B, 2B, 4B) run on one card of any kind, with pictures and video
([below](#qwen35-the-small-dense-models)).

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
| Prefill | **layer-split** (prompts of 1,536 tokens or more): whole layers per card on the tensor cores, chunks of 4,096 tokens passed from card to card, also for the new tokens of a conversation's next turn; **3,984 tok/s on a 44,775-token prompt, 3,471 tok/s on 245,819 tokens**, 2.2x to 7.7x the speed Strata measured on the same prompts (below). Shorter prompts: batches of 128 tokens through the decode's layout (`--no-batch`: token by token) |
| MTP head / speculative decoding | **done**: the model's own MTP block (`--mtp model`) or an MTP file (`--mtp FILE`), drafts verified in one batch over the cards; greedy output the same as plain decoding's (every verified row gets the one-token path's exact bits; see "Same input, same output"); **118 to 121 tok/s** on Swift (plain 74), Strata's own MTP 74 to 90 (below) |
| Pictures | **done**: the Qwen3-VL picture reader of the model's mmproj on all three cards, PNG and JPEG, `image_url` in the server; a 1920x1080 picture read in 0.28-0.29 s (one card: 0.69 s), its tokens within 1.2-2.2e-3 of a float32 reference; **time to the first token 2.65-2.70 s against Strata's 5.76-5.88 s (2.2x)** on a ~2,090-token prompt with one picture (below) |
| Adapters | **done**: the **Loop adapter** (Strata's `strata_dual_coda_loop_v1` file: layers 12-27 run a second time with a mixer and LoRAs) in decoding, MTP verification, the batched and the layer-split prefill; **LoRA adapters** in llama.cpp's GGUF format (`--lora`, `--lora-scaled`) on every weight but the routed experts, the indexer and the hyper-connections. Each kind of weight checked against llama.cpp with the same adapter (below) |
| Long context | `-c 524288` (Natter's `--max-context`): `serve` starts the KV at 65,536 positions and doubles it as a sequence needs (0.3 s a doubling), so the cards keep their experts until a conversation needs the room |
| Server (HTTP / OpenAI API) | **done** (`serve`): chat and text completions, streaming with the speed in every chunk, tool calls, reasoning, logprobs, a prompt cache with snapshots of the recurrent state, metrics; experts moved between the CPU and the cards as the requests' routing changes. Against Strata with its MTP drafter through the same client: time to the first token 1.4x to 7x shorter, decoding 1.3x to 1.6x faster on code and tool use, the same on prose (below) |

## The baseline: Strata as Autumn Natter starts it

Strata (strata-autumn-edition, its `q4_lite` engine) started with the arguments Autumn Natter sends it:

    --native Swift-Qwen4-35B-A3B-Q8_K_XL-00001-of-00002.gguf --expert-cache auto --prefill 4096 --max-context 524288
    --kv fp16 --spec 2 --vram-reserve-mib 597 --ple-io direct --prompt-cache 32 --conversation-cache-mib 8192
    --pool-workers 16   (pictures on, read on the card; --loop-adapter Qwen4-35B-A3B-Loop.safetensors, two passes)

and every request with Natter's fields: `temperature` 1.0, `top_p` 0.95, `top_k` 20, `min_p` 0, `repeat_penalty` 1,
`presence_penalty` 0, `reasoning_budget_tokens` 4096, thinking on (so the Loop runs). The engine:
`serve Swift-Qwen4-35B-A3B-Q8_K_XL-00001-of-00002.gguf -c 524288 --loop-adapter Qwen4-35B-A3B-Loop.safetensors` (MTP
from the model's block, the picture reader from the model's folder), the same requests from the same client
(`tests/bench_natter.py`: Natter's request body, streamed, each request opened with a fresh nonce so nothing comes
from a cache; tokens counted from the server's `timings`). Remote PC, 2026-12-23/24:

| request | Strata | engine | engine vs Strata |
|---|---|---|---|
| decode, CSV function (1,000 tokens) | 37.2, 40.3 tok/s | 70.6, 76.7 tok/s | 1.9x |
| decode, hash map in C | 38.4, 37.9 | 74.7, 58.8 | 1.75x |
| decode, a story | 39.7, 39.8 | 59.2, 64.0 | 1.55x |
| prompt of ~1,700 tokens: time to the first token | 9.06, 8.51 s | 3.77, 3.58 s | 2.4x |
| ~3,200 tokens | 13.76, 13.77 s | 5.05, 4.86 s | 2.8x |
| ~7,000 tokens | 26.53, 26.52 s | 6.39, 6.46 s | 4.1x |
| ~16,600 tokens | 59.54, 59.54 s | 10.09, 10.12 s | 5.9x |
| a 1920x1080 picture and a question (~2,090 tokens), 8 requests | 9.71-10.16 s, 8 answers right | 4.13-4.24 s, 8 right | 2.4x |

Decoding varies with the answer drawn (Natter samples at temperature 1, and each request is new): the hash map's
second answer kept 46% of its drafts against 67% for the first. An earlier run of the same drafting gave CSV 67.6,
69.7, 68.7, hash map 68.2, 71.7, 72.7, story 57.0, 58.3, 56.5 tok/s.

The story is where the engine is furthest from 2x. Natter samples at temperature 1, and prose at that temperature
spreads its probability, so fewer MTP drafts are kept (about half, against 66-74% on code). Each verify row costs
more with the Loop's second pass of layers 12-27, and the CPU still computes 2-11% of the expert picks there (the
server moves experts to the cards as an answer goes; Strata keeps all of them on the cards at 4 bits, the engine
keeps 6,957 of 10,240 at Q8). The Loop itself costs what its 16 extra layers should: the story decoded plainly (no
drafts, the same expert placement) at 55.9 tok/s with one pass and 40.7 with two, 6.7 ms a token where 16/40 of the
step is 7.2 ms. What is left is the decode's per-kernel latency (see "Speed"), which every row of every pass pays. Drafts drawn from the MTP head's distribution, 2 a round when sampling (below), gave the
story 57.3 against 54.9 tok/s with the earlier drafting (its most likely token, 3 a round, the same server and
requests, 3 each) and left code unchanged.

## Speed

End to end on the remote PC (prompt in, text out, sampling on the host included), Swift-Qwen4-35B-A3B Q8,
fresh prompts, temperature 0. Strata measured three ways on the same PC (2026-12-23, its `eval time` lines, 500-token
answers, four prompts):

| Strata setting | decode |
|---|---|
| Natter's run file (Loop adapter on, thinking on: layers 12-27 run twice a token) | 35.5, 40.2, 39.6 tok/s |
| single pass (thinking off, no drafting) | 63.6, 64.8, 64.2, 65.0 tok/s |
| single pass with its MTP drafter (`qwen4_mtp` pack, 3 drafts) | 89.5, 82.3, 73.5, 79.3 tok/s (88, 79, 60, 68% accepted) |

This engine with MTP drafting (`--mtp model --draft 3 --draft-min-p 0.3`, below): **121.3 tok/s** on the CSV prompt
(Strata with MTP: 89.5 on the same prompt, 1.36x; Strata single pass: 63.6, 1.9x; Natter's setting: 3x). Plain
decoding, one token a step:

| context allocated | position | decode | routed experts from the CPU | vs Strata's 38 tok/s (Loop on) |
|---|---|---|---|---|
| 4,096 | short prompt | **73.9, 75.7, 77.2, 77.2 tok/s** | 1.1 to 3.6% | **1.9x to 2.0x** |
| 262,144 | short prompt | 66.5 tok/s | 7.0% | 1.75x |
| 262,144 | 250,000 (timing only: an empty cache placed at that position) | 59.9 tok/s | 5.9% | 1.6x |

Prefill, Swift Q8, prompts cut from one long text (`--raw`, `-c 65536`; the 245K row `-c 262144`), against Strata
started by Natter's own run file (below) on the same PC, the same day, prompts of the same length:

| prompt tokens | engine (layer-split) | Strata, thinking off | Strata, thinking on (Natter's default: Loop adapter active) | engine vs Strata |
|---|---|---|---|---|
| 1,706 | 621 tok/s (2.7 s) | 285 | 171 | 2.2x / 3.6x |
| 3,347 | 1,032 | 409 | 221 | 2.5x / 4.7x |
| 7,312 | 1,844 | 480 | 254 | 3.8x / 7.3x |
| 11,053 | 2,812 | 494 | 266 | 5.7x / 10.6x |
| 15,782 | 3,253 (`-c 32768`) | 504 | 264 | 6.5x / 12.3x |
| 44,775 | **3,984** | 519 | 248 | 7.7x / 16x |
| 245,819 | **3,471** (70.8 s) | not run | not run | |

The user's own figure for Strata's prompt speed is about 3,500 tok/s; on this PC with Natter's run file Strata measured
171 to 519 tok/s (its `prompt eval` lines, prompts sent through its `/v1/chat/completions`). The engine passes 3,500
tok/s somewhere between 16,000 and 45,000 tokens. Below 1,536 tokens (`AE_LP_MIN`) a prompt takes the batched path: 240 to 320 tok/s
on prompts of 30 tokens. Loading: 15 to 23 s when the file is in the page cache (plus 17 s for the layer-split copy),
about 105 s from the SSD at its usual 400 MB/s.

The reference is Strata (strata-autumn-edition) with Natter's own run file for Swift Q8
(`~/.config/autumn_natter/engines/strata/data/q4_lite/Swift-Qwen4-35B-A3B-Q8_K_XL/run.json`: Loop adapter on, thinking
on, fp16 KV, `--spec 2`, `--prefill 4096`, GPUs 2,1,0): three 500-token answers at temperature 0 gave 35.5, 40.2 and
39.6 tok/s (mean about 38). Strata's figure includes its speculative decoding; this engine's is plain decoding, one
token a step.

With every expert on the cards (timing only, `AE_SKIP_CPU=1`) a Swift token takes 12.3 ms (81.1 tok/s): that is the
cards' own floor at this point. The CPU member adds about 120 us an expert when the router picks one that lives in RAM.

**Qwen3.8-Flash-Next Q6** (173 GB of weights, 102 GiB of them experts: most of them must live in RAM): decode 22.9 tok/s on a code prompt (48% of the routed
experts from the CPU), 15.1 on a Chinese one (62%: the routing profile was mostly built on English), 27.5 after a
9,894-token prompt (70%), all with a 12,288 context. Prefill on those 9,894 tokens: **87.8 tok/s batched** (27.1
token by token); the CPU's experts take most of it (94.6 of the 112.7 s), so for this model the batch is bound by the
RAM bandwidth too. The cards hold about 6,000 of its 24,576 routed experts (5,964 with the batch's buffers, 6,052
without); the other 77 GiB are copied into RAM, half of every expert's rows on each socket.
Loading reads the 173 GB file from the SSD every time (5.5 to 6.5 minutes): it does not fit in the page cache beside
the copies.
The CPU computes an expert of that model in 52 us (integer products, `src/cpu_dot.h`; 137 us with the float ones before
them): 86 of the 100 GB/s its threads can read from both sockets' RAM (`tests/cpu_rows_bench.cpp`). The threads (15 a
socket, `src/crew.h`) fetch runs of 32 to 128 rows as they become free, so another program on one of their cores does not
hold up a layer; runs of 16 rows took 1.4 times as long, since every start of a run loses the memory's read-ahead. With
eight chats at the same time that, a copy of the inputs for each thread and the sums made by all of them took a step from
179 to about 145 ms (the CPU's part from 125 to 78). A thread that keeps losing its core to another program steps aside
for a tenth of a second, then longer, up to three (at most 11 of 20 threads at a time; `AE_CPU_ASIDE` is how many may, 0:
none): with seven busy programs on the cores of the first socket, a round of small pieces took 121 instead of 210 us
(`tests/crew_test.cpp`).

## Qwen3.5: the small dense models

    ./autumn-engine serve Qwen3.5-2B-BF16.gguf --port 8080 -c 32768     # its mmproj*.gguf is found next to it
    ./autumn-engine run Qwen3.5-2B-BF16.gguf -p "Why is the sky blue?"

GGUF architecture `qwen35`: gated DeltaNet layers with a full-attention layer after every third, SwiGLU, interleaved
M-RoPE. A model runs on one card (`--card N`, the first by default) and nothing of it is on the CPU. BF16, F16 and F32
weights are computed as fp16; quantized ones are unpacked to it at load. The server is the one of the Qwen4 models
(`src/server.cuh` is a template over a kit: `src/kit_q35.cuh` here, `src/kit_qwen.cuh` there), so its endpoints and
options are the same, but for what is about experts, MTP and adapters. The template in the model's file is used as it is.

Files: `src/q35_layer.cuh` (the kernels, with the formulas), `src/q35.cuh` (the engine), `src/q35.cu` (the commands),
`src/dequant.h` (the weight formats).

**The prompt cache.** The DeltaNet state is of one position and cannot be taken back, so a prompt goes on only from a
place where the state was saved (19 MiB each for the 2B, `--snapshots 4` of them a chat). It is saved where the
prompt's last message begins to be answered, and where a client says: `"strata_anchors": ["system", "last_message"]` in a
request (or token positions) names the places the next prompts will go on from, the same field as Strata's. A client that
sends new pictures each step and keeps the text before them pays only for what is new.

**Pictures** go as `image_url` parts like above. **Video** goes in two ways, both read by the model as video (two frames
make one time step, with its time written before it), not as a row of pictures:

- `{"type": "video_frames", "fps": 2, "frames": ["data:image/jpeg;base64,...", ...]}`: the frames themselves, Strata's
  form, for a client that records a screen;
- `{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}` (also `input_video` and `video`): a video file,
  read with the `ffmpeg` and `ffprobe` of the system. 2 frames a second, 4 to 768 frames, at most 12,288 tokens for the
  clip (its frames get smaller to fit); `fps`, `max_frames` and `max_tokens` in the part, or in `video` beside `messages`,
  change that. Files of the server's machine only with `--allow-files`; nothing is fetched from the web.

`--image-min-tokens` is 64 and `--image-max-tokens` 16,384 for these models: a screen is read at its own size up to
5120x2880, and never enlarged. The reader keeps its weights on the card and sums in fp16 (`AE_VIS_ACC=32`: fp32).

**Measured** on an RTX 5070 Ti (`ARCH=sm_120`), Qwen3.5-2B as BF16, 2026-12-25:

| | this engine | Strata |
|---|---|---|
| one agent step of Autumn Air: six new frame pairs of 1920x1080 (12,240 picture tokens), 64 tokens written | **1.55 s** | 2.51 s |
| one 1920x1088 frame pair (2,040 tokens) read | **0.11 s** | 0.18 s |

Strata computes these models with 8-bit weights, this engine with the file's own. Plain writing is 6.6 ms a token (about
150 tokens a second), which is the card reading 3.8 GB of weights; `--ngram` drafts raise it where the text repeats.

**Checked** against numpy references written from the formulas:

    python3 tests/q35_ref.py MODEL PROMPT.ids "ID ID ..." --engine LOGITS.f32     # `run --logits` against the reference
    python3 tests/vit_ref.py MMPROJ PICTURE --second PICTURE2 ...                 # the reader, a frame pair
    python3 tests/q35_video_test.py MODEL MMPROJ http://127.0.0.1:8080            # a video and a picture question, the whole way

In a chat with a frame pair and a picture the probabilities differ from the reference's by at most 0.019, and the
likeliest token is the same at 16 of 16 positions; for text alone they differ by at most 0.0006 (0.8B) and 0.0022 (4B,
whose file is Q8). Over 853 steps of Autumn Air tasks that a click model of the 2B was not trained on, it gets 485
right here and 485 with Strata. `tests/server_test.py` has one check these models do not pass: it wants an earlier
*answer* from the cache, and their template writes earlier answers without the empty think block they were given with.

## Speculative decoding with the MTP block

`--mtp model` uses the MTP (next-token) block stored in the model's own file (Swift: `blk.40`, BF16, its experts
turned into Q8_0 at load); `--mtp FILE` reads it from an MTP file (the Qwen4 `mtp-Qwen4-35B-A3B-Q8_0.gguf`, whose
output head and embedding are byte-identical to Swift's; Qwen3.8's `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`, which
shares the model's). `--draft D` (default 3) drafts a round at most, `--draft-min-p P` stops a round's drafts at the
first one the head gives less than P (default 0.3, the best measured). `--ngram N` (default 3, 0 off): when the last
three tokens occurred earlier in the prompt or the answer and what followed them starts with the MTP's own first
draft, that continuation is drafted instead of the MTP's chain (on the 4,433-token code prompt 45 of 101 rounds took
it, 87% of those drafts kept: 104-106 against 97-102 tok/s; on the CSV prompt it changes about nothing).

A draft that is lost costs its row, and what a row costs depends on where the experts are: next to nothing with all of them
on the cards, much with many on the CPU, most with some on the SSD. So the engine learns from its own rounds what a row
takes (`src/round_cost.h`) and sends a draft only when its chance to be kept is worth more than that time
(`AE_DRAFT_WORTH=0`: always as many as `--draft` and `--draft-min-p` allow).

How a round runs:

1. **Verify.** The token and its D drafts go through the model in one graph a card (`verify`): the token path's
   kernels over D+1 rows, the multi-token GEMVs giving every row the one-token GEMV's exact bits (swizzled shared
   memory, R weight rows a warp), the attention's 32 chunks, the head on every row. One graph is captured for every row
   count, so a short round does not pay for the longest. Before each row the DeltaNet states, conv rings, indexer ring
   and PLE ring are snapshotted, so rejected rows are rolled back on the cards (`accept`).
2. **Accept.** Greedy: a draft stays while it is the model's own top token. Sampling (`--temp`, a request's
   `temperature` above 0) with `top_k` from 1 to 32: each MTP run also returns its head's 32 likeliest tokens (a
   top-k in one block a card), the host shapes them as the request shapes the model's (top k, temperature, top p, min
   p) into q and draws the draft d from q; d stays with probability min(1, p(d) / q(d)), else the token is drawn from
   max(0, p - q) (speculative sampling). Otherwise (no top k, or a prompt-lookup draft) d is a single token: it stays
   with probability p(d), else the token is drawn from p without d. A request with a `seed` (`run --seed`) is drawn
   another way: the answer's k-th token is the most likely of log p + Gumbel noise hashed from (seed, k, token), and a
   draft (the most likely of log q + the same noise) stays when it is that token. That keeps 5-10% fewer drafts than
   min(1, p/q), but the answer no longer depends on the drafts: the same seed gives the same text from a cached
   prompt or not, and with MTP or without but for a near-tie the verify's rounding settles otherwise (a story at
   temperature 1: the same first 106 tokens, then two tokens 0.002 apart). With min(1, p/q) the draft head's state,
   which a cached prompt changes, changes which tokens are drawn. Every way, the tokens come out distributed as without drafting: `autumn-engine
   spectest x` checks each rule on the host, a million rounds against random distributions (every token's
   frequency within 3.6 standard errors of p, and the seeded token always the one drawn without a draft). When sampling, rounds take at most 2
   drafts (`--draft-sampling`) and stop below 0.1 (`--draft-min-p-sampling`); greedy, 3 and 0.3.
3. **Draft.** The MTP block catches up on the kept tokens and drafts the first new token in one run of n_acc+1 rows
   (each row: the token's embedding and the trunk's final streams of the position before, `eh_proj`, a hyper-connected
   attention + MoE layer, its own head mixer), then chains D-1 one-row runs on its own output streams. The block is
   split over the cards like a trunk layer (query heads, output columns, shared-expert rows and routed experts a third
   each, two all-reduces a run); its attention is dense over a ring of the last 2,048 positions (`AE_MTP_WINDOW`); its
   head is the model's head over the first 65,536 token ids (`AE_MTP_VOCAB`, a third on each card), which drafted
   exactly the same tokens as the full head on the test prompt at 0.81 instead of 1.22 ms a run.
4. **Prompt catch-up.** After a prefill the block runs over the prompt's last 256 positions (`AE_MTP_CATCHUP`), from
   the trunk's final streams the prefill leaves in a ring: 11 ms after a 43-token prompt, 64 ms after 4,433 tokens.

Measured on the remote PC (Swift Q8, 160 or 300 tokens, temperature 0; every run's text byte-identical to plain
decoding):

| prompt | plain | MTP, `--draft 3 --draft-min-p 0.3` | drafts accepted | tokens a round |
|---|---|---|---|---|
| CSV function (43 tokens) | 74.0 tok/s | **121.3 tok/s** (model's block) | 81.2% | 3.38 |
| CSV function, the external Qwen4 MTP file | | 106.5 tok/s (before the catch-up) | 76.1% | 3.12 |
| 4,433-token code prompt (comment a function) | 70.1 tok/s | **104.8 tok/s** (58.4% and 92.8 tok/s without the catch-up); 104 to 106 with `--ngram 3` | 65.3% (69.5%) | 2.85 (2.96) |

Speeds move by about 10% from run to run as the cards warm up (three identical CSV runs: 122.0, 115.0, 111.3 tok/s;
a 4-row verify 24.3, 25.7, 26.4 ms), so compare interleaved runs.

Drafts a round (no gate): D=1 100.0, D=2 106.2, D=3 111.7, D=4 103.4, D=5 98.4 tok/s; with the gate D=3 p=0.3 is best.
A verify of n rows costs 14.1 / 19.4 / 22.0 / 24.5 / 31.3 / 34.4 / 44.1 ms for n = 1..7 (one token step: 13.5 ms), a
draft run 0.8 ms. Qwen3.8 Q6 with its MTP file: 24.6 tok/s against 20.6 plain (82.5% accepted, text identical); its
verify is bound by the CPU's experts (73% of the picks; a 4-row verify takes 136 ms), and the block's 2.8 GiB on the
cards leaves 830 fewer trunk experts there.

Why more rows cost what they cost: each exchange segment's card work grows from about 123 us (1 row) to 213 us (4
rows) while waiting at the exchanges grows only from about 17 to 34 us (`AE_STAMP=1` timestamps every exchange on
every card; `cmp/stpos.py` breaks it down by position). The decode is bound by per-kernel latency (about 1,000
kernels and 101 exchanges a token; each card does 12.3 to 13.4 ms of kernel work a token where reading the weights
needs about 3.3 ms), not by the weights' bytes: fusing kernels is what would speed up both plain decoding and
verification.

## Server (OpenAI API)

    ./autumn-engine serve <model.gguf> --port 8080 -c 65536            # MTP on when the model has its block

One model; `--parallel N` chats are answered at the same time (default 1, below), the other requests wait in arrival
order (`--max-queue N`, default 64, then 503). The socket is open from the start; `/health` says `loading` (503) until the model is ready.

| endpoint | what |
|---|---|
| `POST /v1/chat/completions` (`/chat/completions`) | the model's chat format (Qwen4 for Swift, Qwen3.8's own), pictures as `image_url` parts (next section), `tools` and `tool_choice` (`auto`, `none`, `required`, a named function), reasoning in `reasoning_content` (`reasoning_effort` / `chat_template_kwargs.enable_thinking`, `reasoning_format: none` leaves the `<think>` text in the content), `stop`, `logprobs` / `top_logprobs` (up to 20), `seed`, `temperature` / `top_p` / `top_k` / `min_p`, presence / frequency / repetition penalties, `logit_bias`, `max_tokens` / `max_completion_tokens`, `reasoning_budget_tokens` (also `thinking_token_budget`, `thinking_budget`, `thinking_budget_tokens`), `loop_passes` (with a Loop adapter), `return_progress` (below) |
| `POST /v1/completions` (`/completion`) | raw text or token ids, no chat format |
| `GET /v1/models`, `/props`, `/health` | the model, its context, MTP, sampling defaults, snapshot size |
| `GET /slots` | the chats: `id`, `is_processing`, `n_ctx`, `n_past` (tokens it holds), the prompt's progress, tokens written |
| `GET /metrics` | Prometheus text: requests, prompt and generated tokens, cached prompt tokens, drafts kept, time in prefill and decode |
| `POST /tokenize`, `/detokenize`, `/apply-template` | the tokenizer and the chat format alone |

Options: `--host`, `--port`, `-c N`, `--parallel N` / `-np N` (below), `--alias NAME` (the model's name in responses), `--api-key KEY` (or
`AE_API_KEY`: `Authorization: Bearer` required), `--mtp auto|model|off|FILE`, `--draft D`, `--draft-min-p P`,
`--draft-sampling D` and `--draft-min-p-sampling P` (the same for sampled requests, 2 and 0.1), `--ngram
N`, `--effort E` (the default reasoning effort, `high`), `--temp` / `--top-p` / `--top-k` / `--min-p` (defaults: Qwen's
recommendation for the mode), `--seed N` (below), `--snapshots N` (4), `--rebalance 1|0` / `--no-rebalance` (below), `--profile FILE`,
`--offload-ngram-table` and `--load-mode MODE` / `--ram-budget GIB` (below), `--loop-adapter FILE` / `--loop-passes N` / `--loop-coda NAME` (next section), `--reasoning-budget N` (the default
thinking budget, 0: none), `--lora FILE` / `--lora-scaled FILE SCALE` (LoRA adapters, below), `--kv-initial N` (the
KV's first size, default 65,536: it grows with the sequence, below).

**A chat template of your own.** `--chat-template TEXT` or `--chat-template-file FILE` (serve, run and `chat-template`;
the last one given counts) puts a Jinja template in place of the model's. Without it the engine uses its own written-out
form of the model's template, which makes the same prompts faster. `src/jinja.h` runs templates by Jinja2's rules with
the settings Hugging Face renders chat templates with (`trim_blocks`, `lstrip_blocks`, loop controls, `generation`,
`tojson`, `raise_exception`, `strftime_now`); there are no includes and no inheritance.

- A template that cannot be read stops the start and names the line; one that refuses a request (`raise_exception`)
  answers it with status 400 and its own words.
- It gets `messages`, `tools`, `add_generation_prompt`, `bos_token`, `eos_token`, everything in the request's
  `chat_template_kwargs`, and `enable_thinking` and `reasoning_effort` when the request or `--effort` say something
  (`thinking` too, when the template has that name). A call's `arguments` are given as an object, or as text to a
  template that wants text; system messages of the role `developer` as `system`, unless it knows them.
- Control tokens count only in the template's own words. A message that contains `<|im_start|>` stays text.
- Thinking, tool calls (in `<tool_call>` tags, as `<function=...>` or JSON) and `tool_choice` are read off what the
  template writes. A picture's part becomes the model's picture tokens, also with a template that knows only text.
- What it writes the same way in front of every first question (the system message, the tools) is kept in the prompt
  cache, as with the model's own.
- System messages in the middle of a chat: the engine's own form writes each as a turn where it stands, for Qwen4 as the
  model's template does. Qwen3.8's template refuses them ("System message must be at the beginning."), so there the
  engine's own form takes more than the template; that template given as a file still refuses them.

`autumn-engine chat-template MODEL.gguf REQUEST.json [--tokens] [--chat-template-file FILE]` prints the prompt of a
request without loading the weights. `tests/template_test.py` compares the model's own template, given as a file, with
the written-out form token for token, and other templates with the real Jinja2; `tests/jinja_test.py` does so for the
language itself.

**The n-gram table on the SSD.** Qwen4 and Qwen3.8 look up 16 rows of a large table for every token (Swift: 20.3 GiB,
160 million rows of 136 bytes; by a hash of the last three tokens, so nothing about their places can be foreseen).
Without a flag the engine holds it in RAM when there is room. `--offload-ngram-table` (serve and run) leaves it on the
SSD and reads the rows as they are needed, past the page cache (`src/rowfile.h`: O_DIRECT and the kernel's asynchronous
I/O, so that a token's rows are read all at once; llama.cpp's `-lzm on`, Strata's `--ple-io direct`):

- The rows of a token that was drawn, and of each draft, are read while the draft layer works on the next one; a
  prompt's are read ahead by a thread of its own. 256 MiB of rows read lately stay in RAM (`AE_TABLE_CACHE_MIB`).
- The answers are the same word for word (`tests/table_test.py`; both starts with `--no-rebalance` and the same routing
  profile), for the rows are the same bytes (`tests/rowfile_test.cpp`).
- Measured with Swift on a SATA SSD (about 60,000 such rows a second; a download was writing to the same disk):

| | table in RAM | on the SSD |
|---|---|---|
| RAM of the process | 92.1 GiB | 72.1 GiB |
| eight new questions, 350 tokens each | 68.0 tok/s | 66.5 tok/s |
| prompt of 4,541 tokens | 1,302 tok/s | 1,204 tok/s |
| prompt of 32,839 tokens | 3,698 tok/s | 3,476 tok/s |

Qwen3.8-Flash-Next's table (50.7 GiB) does not fit in RAM next to its experts and is left to the page cache without the
flag. Five answers of 400 tokens were written at 14.1 to 20.9 tok/s that way and at 10.2 to 22.3 tok/s with the flag; the
slow ones of both fell together with the download's writes, for which an answer's rows then waited up to 3 s in all.

The log line of an answer says how many rows were read and how long the writing waited for them. A file system that
cannot read past the page cache is read through it, with a note at the start.

**While an answer is on its way.** With `"stream": true`:

- A tool call is sent as it is written: its first part has the `index`, the `id` and the function's `name`, every
  further one more text of the `arguments` (JSON; the parts of a call put together are the whole). A call that the
  token limit cuts off stays unfinished, and the answer's `finish_reason` is `length`.
- With `"return_progress": true` the stream begins as soon as the prompt is taken up, and has a chunk about every
  70 ms while it is read, as llama-server does: `prompt_progress` with `total`, `cache` (tokens kept from before),
  `processed` (those included) and `time_ms` (reading text, without the pictures). For a prompt with pictures it also
  has `images`, how many, `image`, the one being read (from 1; 0 once the text is), and `image_part`, 0 to 1. The cards
  record an event after each layer and a thread of its own looks which have passed, so it costs the prompt nothing. An
  error after this point comes as an `error` event in the stream, not as a status.
- `timings` come with every chunk (`"timings_per_token": false`: only with the last): `prompt_n`, `cache_n`,
  `prompt_per_second`, `predicted_n`, `predicted_per_second` (since the first token) and `recent_per_second` (the last
  two seconds). Tokens that show nothing yet, like the start of a tag, still send the numbers ten times a second.

**Seeds.** `--seed N` is the seed of every request that names none, and a request's own `"seed"` goes before it. The
same seed gives the same answer to the same request. Where neither gives one, or the one given is negative, every
answer is drawn from fresh random numbers of the system, so no two are alike. A seed is a whole number up to 2^64 - 1;
anything else is refused (`--seed` at the start, a request with status 400).

**Several chats at once** (`--parallel N`, at most 32). The server has N slots, 0 to N-1, each with a sequence of its
own: its KV cache region, DeltaNet states, conv rings, MTP window and prompt-cache snapshots, and a context of `-c`
tokens (the size is each chat's, not shared; `--kv-initial` is shared by the slots at the start, and each slot's
region grows by itself when its chat needs more). `"id_slot": k` asks for slot k and waits for it; without it (or with
-1) a request takes the idle slot whose conversation begins the same for the longest, then the one unused for the
longest. A beginning that another slot has read (the same system prompt and tools) is copied from there: KV, indexer
keys and a snapshot.

The slots that are answering share the verify batches: every round has a row for each chat's last token, and the
rows left (8 a batch) go to the MTP and n-gram drafts most likely to be kept, of any chat, while a larger batch brings
more tokens a second. With more than eight chats the eight that have waited longest make up the next batch, so every
batch is full; chats in different Loop modes are never in one batch. A row's result does not depend on the other rows, so a chat's answer is token for token the one
it gets alone (`--no-rebalance`: experts that move between the cards and the CPU change last bits). While others are
answering, a prompt is read in pieces (8,192 tokens and up in the layer-split prefill), with rounds in between. A
client that goes away frees its slot; the others do not notice. `tests/parallel_test.py` checks all of this.

**Thinking budget.** `reasoning_budget_tokens: N` (Natter sends 4096) ends the thinking after N tokens the way Strata
does: at the first clean point after them (a whole character, no part of `</think>` held back) the sampler writes
Strata's wrap-up, "I have thought about this long enough; time to give my answer.", then `</think>`, and the model
answers. The wrap-up tokens are forced like a required tool call's opening, so MTP drafts are checked against them and
a required call still follows. 0 or less: no budget; anything but a whole number: 400.

**The Loop adapter** (`--loop-adapter Qwen4-35B-A3B-Loop.safetensors`, Strata's `strata_dual_coda_loop_v1` file, two
passes by default): the core layers (12-27) run a second time, each with its own DeltaNet state and KV cache, with a
mixer before each layer and the pass's LoRAs on the token mixer and the MoE output; the coda (28-39) runs once with its
LoRAs, scaled by the file's `cd_omega` from the first `</think>` on. As in Strata, a turn with thinking runs the passes
and a turn without runs the model alone; a request's `"loop_passes": 1` or `2` decides otherwise. A sequence is
computed in one mode, so a request in the other mode starts its prompt afresh. `timings.loop_passes` says which ran.
`tests/loop_unit.cu` checks the kernels against the file's formulas in double precision; `tests/loop_budget_test.py`
checks the server (passes by turn, the budget streamed and not, its aliases and errors). With the Loop's second pass
the decode costs about a third more (34-token prompt, no MTP: 59 tok/s one pass, 44.7 with the Loop; with MTP 82-88
tok/s at `-c 65536`).

In the layer-split prefill the second pass is more groups of the wavefront: the plan cuts the 56 layer-passes (0-27,
12'-27', 28-39) into groups by the same costs (`0-3:card0 4-9:card1 10-13:card2 14-17:card0 18-22:card1 23-26:card2
27:card0 12'-13':card2 14'-17':card0 18'-22':card1 23'-26':card2 27',28-31:card0 32-35:card1 36-39:card2`), each pass
of a core layer with its own DeltaNet state and KV in the card's buffers, the anchor and the first pass's streams
passed with the residual streams between the cards. On a 6,316-token prompt with the Loop: 6.5 s (973 tok/s) against
16.3 s batched, and the 200 following steps (forced to the same tokens) agree with the batched path's 197 times (KL
0.0074), as close as the two paths are without the Loop (193, KL 0.0067). A conversation's next turn continued in it
gives the same first-token logprobs as the whole prompt computed afresh (KL 0.00000, `tests/conv_lp_test.py`).

**Tool calls** are parsed from the model's own format (`<tool_call>` blocks, Qwen's `<function=...>` /
`<parameter=...>` form or JSON) into `tool_calls` with the arguments as JSON typed by the tool's schema; streamed, a
call goes out whole as soon as its block closes. `tool_choice: "required"` or a named function: once the reasoning is
over (from the first token when thinking is off), the sampler forces the call's opening, `<tool_call>\n<function=` and
the name; for `required` with several tools each token of the name is the likeliest that keeps it on one of the
request's tool names. MTP drafts are checked against the forced tokens like any other, so forcing costs nothing.

**Streaming.** A chunk goes out as soon as a round's tokens are decoded and their text is whole (a character cut
between two tokens waits for its second half; a stop string is held back only while it could still be starting), so
an MTP round of four tokens arrives as one chunk. Every chunk carries `timings`: tokens so far, the decode rate since
the first token and over the last 32 tokens (`recent_per_second`), drafts made and kept so far. The last chunk carries
the full timings and, with `stream_options.include_usage`, the usage. `"return_tokens": true` adds each chunk's token
ids; `"timings_per_token": false` leaves the per-chunk timings out.

**Timings** (every response, streamed or not): `queue_ms`, `ttft_ms` (from the request's arrival), `cache_n` /
`prompt_n` (prompt tokens taken from the cache / computed), `prompt_ms`, `prompt_per_second`, `prompt_path` (`cache`,
`batched`, `layer-split`, or two parts with `+`), `predicted_n`, `predicted_per_second` (after the first token),
`draft_n`, `draft_n_accepted`, `draft_acceptance`, `rounds`, `tokens_per_round`, `ngram_rounds`, `restore_ms`,
`snapshot_ms`, `mtp_catchup_ms`, `images_n` / `image_tokens` / `image_ms` (the pictures read for this request),
`cpu_experts_prefill_ms`, `cpu_experts_share` (the share of the decode's expert picks
the CPU computed), `experts_moved`, `total_ms`. The server's log has one line a request with the same figures.

**The prompt cache.** The DeltaNet layers' state cannot be rolled back to an earlier position, so the server keeps
snapshots of the cards' recurrent state (DeltaNet states and conv rings, the indexer's open block, the PLE ring: 63.7
MiB for Swift) in pinned RAM; the KV cache is indexed by position and needs no copy. A snapshot is taken at the end of
every prompt (with its logits) and, when the system part and tools of a prompt are 512 tokens or more past where the
prompt starts computing, at their end. A request then starts from the longest of: the live sequence, when the new
prompt continues it (a conversation's next turn); the latest snapshot inside the part of the prompt that matches (a
second conversation with the same system prompt). `"cache_prompt": false` computes the whole prompt.

Measured against Strata with its MTP drafter (`strata-mtp.json`: Natter's run file for Swift with Loop off, thinking
off, its `qwen4_mtp` pack drafting 3), both through `tests/bench_api.py`: the same requests streamed and timed on the
client, temperature 0, thinking off, each request opened with a random nonce so that neither server can take it from a
cache (except the follow-up, which measures the cache on purpose). Swift Q8, `-c 65536`, 2026-12-23:

| request | prompt tokens | time to first token: Strata / engine | decode: Strata / engine (tok/s) |
|---|---|---|---|
| CSV function (500 tokens) | 53 | 0.919 / **0.131 s** (7.0x) | 87.4 / **114.1** (1.31x) |
| hash map in C (500) | 50 | 0.589 / **0.135 s** (4.4x) | 82.5 / **113.4** (1.37x) |
| a story (500) | 48 | 0.630 / **0.128 s** (4.9x) | 72.5 / 71.3 (0.98x) |
| French Revolution essay (500) | 44 | 0.570 / **0.132 s** (4.3x) | 82.9 / 81.3 (0.98x) |
| tool call (two tools defined) | 229 | 1.697 / **0.527 s** (3.2x) | 73.7 / **115.2** (1.56x) |
| a 990-token system prompt of 40 rules | 999 | 2.456 / **1.755 s** (1.4x) | 69.4 / **107.2** (1.54x) |
| its follow-up turn (cached) | 1,063 | 0.225 / **0.091 s** (2.5x) | 82.4 / **106.7** (1.29x) |
| a 4,433-token code prompt | 4,442 | 8.452 / **4.037 s** (2.1x) | 89.4 / **122.2** (1.37x) |
| 26,508-token prompt | 26,508 | 42.4 / **7.876 s** (5.4x, 3,366 tok/s) | 73.0 / **84.3** (1.15x) |

Strata's own figure without drafting is 64 tok/s, and Natter's setting (Loop on) 38 tok/s, against which the prose
rows are 1.9x and 2.1x. Strata keeps every expert on the cards in a 4-bit pack (`q4_lite`); this engine runs the Q8
experts and has about a fifth of them in RAM, so prose that picks experts the cards lack pays for the CPU's share (next
section). `tests/server_test.py` checks the server's answers against `run`'s, streaming against non-streaming, the
cache and snapshots against fresh prompts, tool calls, stop strings, logprobs, errors and cancellation (a client that
goes away stops its request). `tests/stream_test.py` checks what a client sees meanwhile (the progress, the speeds,
tool calls in parts), and `tests/tool_stream_test.cpp` the reader of the tool calls alone, on random calls cut into
random pieces.

## Pictures

    ./autumn-engine serve <model.gguf> --port 8080 -c 65536        # finds mmproj*.gguf next to the model
    ./autumn-engine vision <mmproj.gguf> a.png b.jpg --reps 3       # the reader alone: its timings, --dump FILE its tokens

A chat message's content may hold `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}` parts
(PNG or JPEG; `--allow-files` also takes `file://` URLs and absolute paths on the server's machine). Options:
`--mmproj FILE` (default: the first `mmproj*.gguf` in the model's folder), `--no-mmproj`, `--vision-cards 0,1,2`
(default all three), `--image-min-tokens N` / `--image-max-tokens N` (1,024 and 4,096, llama.cpp's and Strata's
settings: a picture is resized to a multiple of 32 pixels a side with its token count in that range, so 1920x1080
becomes 1920x1088, 60x34 = 2,040 tokens). `/props` lists the reader under `vision`. The prompt cache keys picture
tokens by a hash of the picture's bytes: a conversation's next turn takes an earlier picture from the cache with the
rest of the prompt, and only pictures the cache does not hold are read.

**Picture prefill experiment, 2026-12-24.** For a picture prompt that fits one layer-split chunk, the
engine can run its first half on the next card while the previous card works on the second half. Both halves
use the same weights, held until the second half finishes. The plan needs space for the largest group on
each card, up to six layers. If the group will not fit, the engine uses one chunk with as much read-ahead as
fits. `AE_VIS_SINGLE=1` disables splitting and `AE_VIS_PREFETCH=2` limits staging to two slots.
The Loop adapter's batch kernels share inputs across four tokens and four rows, preserving the decode's sum order.

| Swift Q8, 1920x1080 synthetic pictures, 2,040 image tokens | First streamed token | End of response |
|---|---|---|
| Strata with Natter's arguments, eight fresh requests, full answers, 8/8 right | median 10.96 s | median 13.29 s |
| Experimental engine, two invoice prompts with the Loop, six generated tokens each | 3.75, 3.50 s | 3.94, 3.67 s at the six-token cutoff |

These runs have different sampling and stopping conditions. No full-answer speed ratio was measured.
Strata used `tests/bench_natter.py --only picture --reps 1 --full --seed 2412` with Natter's sampling settings.
The engine check used temperature 0, a 524288 context, a frozen initial expert profile, `AE_VIS_SPLIT=35,35,30`,
`AE_LP_SPEED=0.98,1,0.84`, and tracing and expert checksums enabled. All three cards restored their experts.
The original and experimental binaries returned identical top-five logprob JSON on the two Loop requests and
one single-pass request. The full regression suite and matched speed comparison remain outstanding.

**The reader** (`src/vision.cuh`, `src/image.cuh`), for the mmproj of the Qwen3.5 / 3.6 / 4 models (`qwen3vl_merger`:
27 ViT blocks of width 1152, 16 heads, 16x16 patches, 2-D rope, then a 2x2 merger to the language model's width):

- **Reading the file**: PNG with libpng, JPEG with libjpeg-turbo (its default decoding, so the pixels are Pillow's,
  which the model's own processor uses; `AE_JPEG=gpu`: nvJPEG on the card, 5-15 ms faster, but it enlarges the
  colour planes by repeating samples, which moves pixels at colour edges by up to 91 levels).
- **Resize, normalise, patches** on the first card: bicubic in Pillow's fixed-point form, as llama.cpp's reader does
  (byte for byte the same pixels as Pillow on every test picture), the patches cut in the merger's order. 2 ms.
- **The blocks on all three cards**: each card takes a share of the patches (rows), measured at load from a matrix
  product on each card (34 / 35 / 31% here; card 2 is held to 100 W), and runs every block on them. In each block the
  cards trade their keys and values through pinned RAM (no P2P between the cards): each card's go out in two pieces,
  and a card's attention runs over its own keys first, then over each piece of the others' as it lands (the softmax
  state carried between the passes). The weights (824 MB as fp16) wait in pinned RAM and stream into three slots on
  each card, behind the keys and values on the same copy engine. Pictures under 1,536 patches stay on the first card.
- **Kernels**: tensor-core matrix products with fp32 sums, the rope applied to the products' float results, flash
  attention in one kernel with the softmax in float. `AE_VIS_ACC=16` sums in fp16 within each tile instead: 43 ms
  faster on 1920x1080 (216 against 259 ms), the tokens' error 2.0e-3 instead of 1.2e-3, the answers the same on the 12
  test requests; not the default here (it is for the Qwen3.5 models).
- **Two frames of a video** are one picture of two time steps to the reader: each patch takes the sum of both frames'
  projections (`vision --pairs`: the pictures two by two). `src/vision.cuh` also takes the smaller readers of the Qwen3.5
  models (1024 wide, 64 a head).

1920x1080 (2,040 tokens), `autumn-engine vision`, three cards:

| picture | read | resize, patches | tower | in all |
|---|---|---|---|---|
| ui / chart / scene PNG | 17-19 ms | 2.0 ms | 265-268 ms | 287-290 ms |
| ui / chart / scene JPEG | 5.6-6.3 ms | 2.0 ms | 268-270 ms | 278-280 ms |
| noise PNG / JPEG (random texture) | 22 / 21 ms | 2.0 ms | 266-267 ms | 292-293 ms |
| ui PNG on one card | 19 ms | 3.3 ms | 673 ms | 695 ms |

Against a float32 numpy reference written from llama.cpp's graph (`tests/vit_ref.py`, picture resized by Pillow),
every picture at 1,024 tokens or more:

| picture | tokens | cosine, lowest token | relative error, mean |
|---|---|---|---|
| crop640 (640x480, scaled up) | 1,036 | 0.999901 | 1.23e-3 |
| scene333 (333x250, scaled up) | 1,036 | 0.999647 | 2.19e-3 |
| ui (1920x1080) | 2,040 | 0.999779 | 1.23e-3 |
| noise (1920x1080) | 2,040 | 0.999791 | 1.43e-3 |

**In the language model** a picture's tokens take the reader's rows in place of token embeddings, at M-RoPE
positions (t, t + row, t + column; sections 11/11/10 of each head's rope pairs), the positions after the picture
moving on by its larger side; the per-layer n-gram embeddings hash the picture token id at picture cells, as llama.cpp
does. Text without pictures is unchanged (the CSV run's output byte for byte the same, the server tests pass).

**End to end** (`tests/bench_pictures.py`): one synthetic 1920x1080 picture (`tests/make_pictures.py`: an invoice,
a bar chart, a drawn scene, a word over noise) and a question whose answer is known, ~2,090 prompt tokens, each request
with a fresh nonce and one changed pixel so nothing comes from a cache, streamed, temperature 0, thinking off. Swift
Q8, `-c 65536`, 2026-12-23, 16 requests each:

| | time to the first token | answers right |
|---|---|---|
| Strata (`strata-mtp-vision.json`: Natter's run file, Loop off, its MTP drafter, its reader on) | 5.76-5.88 s (5.99-6.30 with a 170 W card listed first) | 16 of 16 |
| this engine | **2.65-2.70 s** (2.2x) | 16 of 16 |

The engine's 2.66 s: the picture 0.29-0.31 s (reading, the tower, the tokens to RAM), the prompt 2.36 s through the
layer-split prefill, then the first token. A picture in a conversation's next turn costs the same: the layer-split
prefill continues the cached sequence (2.36 s for the turn's 2,064 tokens, where the batched path took 3.32 s).
**The second token** comes about 0.33 s after the first: the layer-split prefill borrows the VRAM of some of the
decode's experts and puts them back once the first token is out, and the decode waits for them.

**Quality against llama.cpp** (stock, CPU, the same mmproj and token range, `tests/pic_quality.py` and
`pic_quality_cmp.py`): 12 requests (the four pictures as PNG and JPEG, a two-sentence description, the invoice's line
items, 32 tokens each). The eight short answers are the same token for token (logprobs within 0.11). The longer
answers part at near-ties (" with" -1.28 against " featuring" -1.47), except one: the scene JPEG's description starts
"This" in the engine and "A" in llama.cpp. That first word is a knife-edge for the model: in the engine, re-saving
the picture as a quality-95 JPEG makes it "A" (-0.07), and changing one pixel moves "A" from -3.60 to -1.31.

## A Loop adapter for Qwen3.8-Flash-Next

    ./autumn-engine serve Qwen3.8-Flash-Next-UD-Q6_K_XL-00001-of-00006.gguf --offload-ngram-table \
        --loop-adapter adapters/Qwen3.8-Flash-Next-Loop.safetensors

Layers 20-27 of the model's 48 run a second time while it thinks, as with Swift's adapter (`adapters/`, 28 MB, the
same file format). It is made to think less for the same or a better answer. 144 questions the training never saw,
each answered once by the plain model and once with the adapter (temperature 1, top-p 0.95, top-k 20, at most 6,000
tokens an answer; the code answers were run against their tests):

| questions | right: plain | with the adapter | thinking tokens: plain | with | all tokens: plain | with |
|---|---|---|---|---|---|---|
| Python functions, HumanEval (41) | 82.9% | 90.2% | 1,033 | 877 | 1,195 | 1,064 |
| Python functions, MBPP (25) | 76.0% | 92.0% | 1,764 | 1,049 | 1,817 | 1,109 |
| competition maths (30) | 76.7% | 76.7% | 1,414 | 984 | 1,561 | 1,158 |
| school maths, GSM8K (16) | 93.8% | 93.8% | 486 | 172 | 571 | 264 |
| programming contests, LiveCodeBench (32) | 34.4% | 43.8% | 3,628 | 3,913 | 3,675 | 3,975 |
| **all (144)** | **70.8%** | **77.8%** | **1,755** | **1,526** | **1,861** | **1,650** |

16 questions were right only with the adapter, 6 only without it: +6.9 points (95% interval +0.7 to +13.2), with 0.89
times the tokens (0.77 to 1.01). On all but the contest problems it needs 0.73 times the tokens; on those, the
hardest, it thinks no less than the plain model (18 of 32 answers reached the 6,000-token limit, 14 without it), and
solves three more. One of the 144 differs from a training question only in the kind of bracket it asks about.

The second pass takes 8 more layers of 48: with eight chats at once a step took 170-185 ms with it and about 145 ms
without. RAM: as without the adapter (28 MB more on each card), 83 GiB for the experts beside the cards at `-c 8192
--parallel 8`; the 50.7 GiB n-gram table stays on the SSD with `--offload-ngram-table`.

How it was made: the model itself answered 389 other questions (school maths, competition maths, Python functions)
with a system prompt that asks for efficient thinking; the 330 right answers with at most 1,900 tokens became the
training texts, *without* that prompt, so the adapter has to bring the short thinking along by itself. 130 steps of
about 5,000 tokens (learning rate 2e-4 falling to 0, rank 32) on this PC's three cards, with the n-gram table left on
the SSD in every run. The trainer and this engine give the finished adapter the same loss on the same texts (0.1842
and 0.1839). It was not measured how much of the gain comes from the second pass and how much from the trained weights
alone; it was trained on questions in English with one answer, not on long chats or tool use.

## LoRA adapters

    ./autumn-engine serve <model.gguf> --lora my-adapter.gguf          # several: --lora again; --lora-scaled FILE SCALE
    ./autumn-engine run <model.gguf> -p "..." --lora my-adapter.gguf

The file is the GGUF llama.cpp reads (what its `convert_lora_to_gguf.py` writes: `general.type` `adapter`,
`adapter.type` `lora`, `adapter.lora.alpha`, and for a weight `W` the pair `W.lora_a` [n_in, r], `W.lora_b` [r,
n_out]). `W x` becomes `W x + s B (A x)`, `s = scale * alpha / r` (the scale alone when alpha is 0); several adapters
add up. A LoRA may change:

- in a DeltaNet layer `attn_qkv_gate` (or `attn_qkv` and `attn_gate`, as a model with them apart names them),
  `ssm_beta_alpha` (or `ssm_beta` and `ssm_alpha`) and `ssm_out`;
- in an attention layer `attn_q`, `attn_k`, `attn_v` and `attn_output`;
- in every layer the router `ffn_gate_inp`, the shared expert's gate `ffn_gate_inp_shexp`, and the shared expert
  `ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp`.

A file with a LoRA on anything else (the routed experts, the indexer, the hyper-connections, the embeddings, the head)
is refused at load, naming the weight; LoRAs on the MTP block (`blk.40`) are left out, so the drafts come from the
model's own block (drafts are verified, so this changes the speed only). With the Loop adapter a LoRA applies to both
passes of the core layers. `/props` lists the adapters under `lora`.

How it runs: the adapters stay in float on the cards, split the way their weight is. A weight split by its outputs
(the DeltaNet and attention projections, the shared expert's gate and up; the router is whole on every card) keeps all
of A and the card's rows of B, in the card's order; one split by its inputs (`ssm_out`, `attn_output`, the shared
expert's down) keeps the card's columns of A and all of B and adds into the card's partial sum before the all-reduce.
Two small kernels a weight: t = A x, then y += B t (a warp an output up to 8 tokens, tiles of 64 x 64 above). The
layer-split prefill keeps each adapter whole on the card that runs its layer.

Checked against llama.cpp with the same adapter (stock `llama-server --lora`, the scale switched with
`/lora-adapters`), teacher-forced as in the quality section (`tests/lora_cmp.sh`, `tests/lora_targets.sh`), on
synthetic adapters from `tests/make_lora.py` (there is no Qwen4 LoRA to test with). Each kind of weight alone, in
every layer that has it, rank 8, strong enough that llama.cpp's own greedy text changes early; p3_code, 32 steps:

| adapter | llama.cpp's text changes at token | engine vs llama.cpp: top-1 agrees | mean max\|dp\| | worst |
|---|---|---|---|---|
| none (the noise level, 48 steps) | | 47 of 48 | 0.014 | 0.15 |
| all kinds, 6 layers, rank 16 (48 steps) | 12 | 48 of 48 | 0.015 | 0.081 |
| `attn_qkv_gate` | 13 | 31 | 0.023 | 0.13 |
| `ssm_beta_alpha` (B 7x stronger) | 0 | 31 | 0.020 | 0.21 |
| `ssm_out` | 12 | 31 | 0.018 | 0.095 |
| `attn_q` | 12 | 32 | 0.011 | 0.062 |
| `attn_k` (B 7x stronger) | 14 | 31 | 0.028 | 0.11 |
| `attn_v` | 4 | 31 | 0.016 | 0.081 |
| `attn_output` | 4 | 32 | 0.008 | 0.044 |
| `ffn_gate_inp` (router) | 18 | 32 | 0.025 | 0.088 |
| `ffn_gate_inp_shexp` | 4 | 32 | 0.010 | 0.041 |
| `ffn_gate_shexp` | 12 | 30 | 0.016 | 0.11 |
| `ffn_up_shexp` | 4 | 32 | 0.015 | 0.063 |
| `ffn_down_shexp` | 4 | 31 | 0.023 | 0.12 |

The misses are near-ties (the engine 0.42 against 0.36 where llama.cpp has 0.47 against 0.32). Also checked with
the 6-layer adapter: p1_sky 45 of 48 (the three misses near-ties; 47 without the adapter) and p5_256 9 of 9; the
layer-split prefill against the batched one on 6,316 tokens, 119 of 120 following steps and KL 0.0034 (without the
adapter 193 of 200, 0.0067); MTP drafting gives plain decoding's 200 tokens. The split names against the merged ones,
the same numbers: the same 64 tokens, probabilities within 4e-5 (the split form's doubled rank took the room of 14
experts, so the placement differs).

Cost: decoding 70.8 and 71.6 tok/s without an adapter, 69.6 and 68.6 with the 6-layer one (45 weights), 63.3 and 62.1
with rank 16 on all 290 weights of the model; the layer-split prefill 1,765 tok/s with the 6-layer adapter (1,757
without).

## A 512K context: the KV grows with the sequence

Natter starts Strata with `--max-context 524288`. A KV for all of it (fp16, the 10 attention layers and the Loop's 4
more) takes 4.5 GiB of each card, which left them 2,594 of Swift's 10,240 experts, and then prompts and decoding wait
on the CPU's experts (a 1,700-token prompt took 14 s). So `serve` allocates the KV for 65,536 positions
(`--kv-initial N`; `run` allocates the whole context unless given `--kv-initial`) and doubles it when a sequence needs
more, up to `-c`:

1. each card hands its least-picked experts to the CPU to make room (never a layer's experts on the card the
   layer-split prefill runs that layer on: that prefill reads them in place);
2. the experts a card keeps move down in its expert allocation, an address range reserved at load and mapped in
   32 MiB chunks (CUDA's virtual memory API), and the chunks at the end are given back;
3. the KV and the indexer's pooled keys move to larger allocations; the CPU's copy of the experts (an address range
   for all of them, touched only where used) gets the new ones appended, read from the file by 4 threads a socket;
4. every graph is captured again.

A doubling takes 0.27 to 0.36 s. At `-c 524288` with the Loop the cards hold 6,956 experts, as many as at `-c 65536`.
Checked: a 6,316-token prompt with the KV grown from 4,096 positions gives the 231 following steps as the whole KV
does, within another placement's noise (229 of 231 top-1 agreements and KL 0.0028, against 228 and 0.0022); an
answer whose KV grows at its 132nd token (a 3,964-token prompt, 500 tokens) gives the same 500 tokens, the
probabilities after the growth within 9e-5 (another placement: 8e-5).

## Moving experts while serving

Code and prose pick largely different experts. At `-c 65536` with MTP the cards hold 7,635 of Swift's 10,240 routed
experts, placed at the start by the routing profile of earlier runs; with a profile built mostly on code, a story takes
22 to 30% of its expert picks from the CPU, against 0.3% with a profile built on prose (its MTP decode: 70 against 90
tok/s). So the engine keeps a second count of each expert's picks that forgets quickly (a pick counts half after 64
tokens), and an expert beside the cards takes a card's place when it was picked at least three times as often lately as
the card's least picked one of the same layer (on the card with the least recent load; a layer the layer-split prefill
runs on a card keeps that card's experts). There are two ways:

**While an answer is written** (`src/follow.cuh`). Everything that takes time runs next to the rounds, on two threads and on
copy streams of its own: the incoming expert is turned into the cards' form (int8 + fp16 scales) and goes up to a stage
on the card; the outgoing one comes down and is written to a spare place in RAM in the file's form. Between two rounds
only the stage is copied into the slot (on the card, about 30 us) and the layer's placement table is renewed on every
card. Up to four experts a card are under way (`AE_FOLLOW_ITEMS`). A round pays less than a
millisecond for it.

**Between requests**, while none is waiting, `rebalance` moves experts in bulk for up to 3 s (about 0.55 ms each).

`--rebalance 0` leaves only the second way, `--no-rebalance` neither: then an answer can be repeated bit for bit (an
expert's sums on a card and on the CPU differ in their last bits).

Qwen3.8-Flash-Next Q6 (4,744 of 24,576 experts on the cards, MTP, greedy, 400 tokens each), eight questions on eight
subjects in a row, the whole row twice, moves during the answers in turns with none:

| | mean speed | picks the CPU computes, by answer |
|---|---|---|
| `--rebalance 0` | 40.5 tok/s (34.3 to 46.8) | 27 to 70% |
| default | **43.6 tok/s** (40.5 to 46.4) | 22 to 41% |

It evens out the slow answers more than it speeds up the fast ones: a layer waits for the CPU once however few of its
picks are there. Moving more does not pay: up to eight a card brought the CPU's share down to 20 to 35% and the speed to
42.8, since the moves use the RAM's and the busses' bandwidth too. `tests/place_sim.cpp` tries such rules on a log of real picks
(`AE_ALL_PICKS=FILE`).
Checked: after moves every expert's bytes on its card and in RAM are the file's (`AE_CHECK_PLACES=1`, in the modes with a
RAM budget and with mapped files too).

## Same input, same output

With the same expert placement, two runs give bit-identical logits at every step (an FNV hash of each step's logits,
`--dump`, matched over 3 plain runs and over 2 MTP runs). The placement changes between runs (the routing profile is
updated at every exit) and between plain and MTP runs (the MTP block takes 1.1 GiB of the cards), and an expert
computed on the CPU sums in a different order than on a card, so across placements the logits differ by rounding
(about 1e-9 at the first step). Rarely that flips a near-tie and the text takes another word from there: of the runs
compared, a 500-token story once at token 127 and plain against MTP once at token 241 ("location" against
"constellation"). Moving experts while serving is a change of placement of the same kind.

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
every Swift row above are from the token-by-token build.)

**With the batched prefill** (the final build), the same comparison:

| prompt | steps | top-1 agrees | mean max\|dp\| | worst |
|---|---|---|---|---|
| p1_sky | 64 | 62 | 0.039 | 0.48 |
| p2_raw | 64 | 63 | 0.013 | 0.16 |
| p3_code | 64 | 64 | 0.011 | 0.15 |
| p4_zh | 64 | 60 | 0.040 | 0.36 |
| p5_long (15,782 tokens, 16,384 context) | 64 | 63 | 0.023 | 0.092 |
| Qwen3.8 q5_long (9,894 tokens, 12,288 context) | 64 | 63 | 0.017 | 0.079 |

And batched against token by token, the same build and the same expert placement (so the only difference is the
prefill):

| prompt | top-1 agrees | max\|dp\| at the first step | mean max\|dp\| | worst |
|---|---|---|---|---|
| p1_sky (34 tokens) | 64 / 64 | 0.0000 | 0.0005 | 0.016 |
| p4_zh (29 tokens) | 64 / 64 | 0.0000 | 0.0000 | 0.0001 |
| p5_long (15,782 tokens) | 63 / 64 | 0.040 | 0.018 | 0.10 |

On the long prompt the two orders of summation drift apart over 15,782 recurrent steps; against llama.cpp the
token-by-token run gives 64/64 (worst 0.105) and the batched run 63/64 (worst 0.092).

## 256K context

`-c 262144` allocates fp16 KV for 262,144 positions on every attention layer, split over the three cards by blocks of
4 positions, with the indexer's keys: the cards then have room for 6,888 of Swift's 10,240 routed experts (8,645 at
4,096), the rest run on the CPU. Checked at that size: the 15,782-token p5_long prompt agrees with llama.cpp as above,
and decoding at position 250,000 runs at 59.9 tok/s (timing only: `AE_START_POS=250000` places the prompt there over an
empty cache, so the attention and indexer read 250,000 positions' worth of cache).

**A real 245,819-token prompt** (a one-line note with a made-up password, then 19 source files, then the question
"what is the password in the note at the very beginning?"), Swift, `-c 262144`: the layer-split prefill took **70.8 s
(3,471 tok/s)**; the reply was the password, exactly, generated at 43 tok/s at that position. The batched path took
1,340 s (183 tok/s) on the same prompt: at this context the cards hold 6,775 experts and the other 3,465 (34%) run on
the CPU, which the layer-split path never uses (it streams every expert a card lacks from its copy in RAM). RAM
available to the rest of the PC stayed above 99 GB, swap did not move.

## RAM and the SSD: `--load-mode`

The cards take as many routed experts as fit; where the rest are kept is `--load-mode MODE` (or `-lm`; serve and run).
The names are llama.cpp's where they mean the same:

| mode | the experts beside the cards |
|---|---|
| `auto` (default) | as `mlock` when they fit in the free RAM next to a reserve for other programs, else as `dio` |
| `mlock` | in RAM, locked there (never swapped); refused, with the numbers, when they do not fit |
| `none` | in RAM, not locked |
| `dio` | the most used ones in RAM, as many as fit or as `--ram-budget GIB` allows, the others read from the SSD when a token picks them |
| `mmap` | read through the mapped files: the page cache holds what the system lets it hold |
| `mmap+mlock` | the same, with the pages locked |

The start prints which one was taken and why. The reserve is a tenth of the RAM, 4 to 16 GiB (`AE_RAM_RESERVE_GIB`).
`--offload-ngram-table` is a separate choice and goes with every mode.

How `dio` differs from mapping the files (`src/shelf.h`):

- What the cards hold is never in RAM as well, and the files are read past the page cache, so the RAM an expert takes is
  its own size and nothing else.
- The places in RAM go to the experts used most: at the start by the routing profile, later by what the last tokens
  picked (a use counts half after 1,024 tokens). An expert that is read from the SSD takes the place of the least used one.
- **It answers before everything is read** (`auto`, `mlock`, `none` and `dio`): once the cards are loaded the server is ready, and
  the experts that go to RAM are read while it answers, the most used first. One that a token picks before it is there is
  read before all others. The start prints `the RAM is filled` when the last one has come; `AE_LOAD_ALL=1` reads
  them all before the first answer (for measurements).
- Experts that are missing are asked for together, in pieces, by eight threads with direct reads, and computed as they
  arrive while the ones in RAM are computed. A page fault would read 4 KB at a time in one thread's order.
- With `auto` and `dio` the engine watches the free RAM: when other programs need it, it gives the least used experts
  back and reads them again when they are picked; when RAM is free again it takes it, a GiB at a time.
- Where an expert is kept changes nothing in the answer: with Qwen3.8-Flash-Next `auto`, `dio` with 40 GiB and `mmap` gave the
  same six answers word for word (`tests/table_test.py`; every start with `--no-rebalance` and the same routing profile).

**Qwen3.8-Flash-Next Q6** (102 GiB of experts, 82 GiB of them beside the cards; `-c 16384`, MTP, greedy, fp16 KV; the remote PC, a
SATA SSD of 0.5 GB/s; only the model's own files put out of the page cache before each start). Strata is
strata-autumn-edition with the same three cards, its resident experts or its `--mmap-experts`. The table's times are from
the moment on when the RAM is filled:

| | ready after | code / prose / code | the same code again | first word of a 90 / 650 / 1,900-token prompt | RAM |
|---|---|---|---|---|---|
| `auto` (chose `mlock`) | **73 s** | **40.4 / 44.2 / 45.0 tok/s** | **47.0** | **0.95 / 2.9 / 5.8 s** | **88 GiB** |
| Strata, experts resident | 252 s | 40.1 / 35.9 / 39.2 | 40.4 | 3.0 / 5.8 / 10.2 s | 110 GiB |
| `dio --ram-budget 50` (both engines held to 60 GiB) | **72 s** | **11.6 / 7.6 / 7.2** | **6.3** | **14 / 40 / 63 s** | 55 GiB |
| Strata, `--resident-budget-gib 40`, 60 GiB | 240 s | 2.5 / 1.7 / 2.9 | 2.3 | 27 / 61 / 109 s | 55 GiB |
| `mmap` | **92 s** | **6.9 / 11.5 / 21.5** | **33.5** | **56 / 16 / 18 s** | page cache |
| Strata, `--mmap-experts` | 116 s | 4.2 / 8.3 / 12.7 | 21.2 | 58 / 18 / 32 s | page cache |
| `none` | 73 s | 46.9 / 43.9 / 45.8 | 49.5 | 1.1 / 2.9 / 5.8 s | 87 GiB |
| `mmap+mlock` | 416 s | 38.1 / 37.3 / 39.3 | 40.3 | 1.7 / 3.3 / 6.3 s | 102 GiB |

(The mapped files start with nothing in RAM, so their first answers are the slowest and every one is faster than the one before;
`mmap+mlock` reads everything first. The two lines without a counterpart have none in Strata.) `mlock` or `none` is the
fastest way to run a model that fits; `mmap` needs no reading before the first answer but stays behind them, since the page
cache holds what the cards hold as well and an expert's rows lie on one socket.

`auto` answers while the RAM is still being filled (done 263 s after the start): a first question right at the start had its
first word after 59 s and 5.7 tok/s, a 579-token prompt after it 28 s. With a RAM budget the SSD is the limit: what a new
text picks and RAM does not hold is read at 0.5 GB/s, 17 experts a token here, so an NVMe drive would gain much.

**Qwen4-35B-A3B Swift Q8** (its Loop adapter on, `-c 65536`; nearly all of its experts fit on the cards, 9 GiB are beside them).
Only this engine's modes were measured here, not Strata's:

| | ready after | code / prose / code | the same code again | first word of a 60 / 640 / 9,000-token prompt | RAM |
|---|---|---|---|---|---|
| `auto` (chose `mlock`) | 112 s | 68.5 / 68.5 / 75.5 tok/s | 71.5 | 0.2 / 1.9 / 6.2 s | 76 GiB |
| `mmap` | 94 s | 60.8 / 59.8 / 66.7 | 70.9 | 0.5 / 2.1 / 18 s | 27 GiB and page cache |
| `dio --ram-budget 5` | 73 s | 32.0 / 25.3 / 16.6 | 25.1 | 2.4 / 15 / 65 s | **7.6 GiB** |

(`auto` also holds the experts that long prompts stream to the cards, which is most of its RAM.)

Every other weight is let go of once it is on a card. When the file and the experts in RAM together would not fit
(Qwen3.8-Flash-Next: 173 GB on disk) the file is read past the page cache, so that loading does not push other programs
into swap; Swift's file stays in the cache, and the next start reads it from RAM.

The SSD (a SATA drive, 87% full) reads about 470 MB/s; while something else writes to it, it can fall below 50.

## Build and run (on the remote PC)

    make                                   # nvcc from /usr/local/cuda-13.5, for sm_86
    make NVCC=/opt/cuda/bin/nvcc ARCH=sm_120 OUT=/elsewhere/autumn-engine   # another toolkit, card or place
                                           # (needs the headers of libpng; ffmpeg only for video files)
    ./autumn-engine run <model.gguf> -p "Why is the sky blue?"           # chat format of the model, greedy
    ./autumn-engine run <model.gguf> -f prompt.txt -n 500 -c 262144 --effort high --temp 0.7 --top-k 40 --top-p 0.95
    ./autumn-engine run <model.gguf> -p "..." --mtp model --draft 3 --draft-min-p 0.3   # MTP drafting (or --mtp mtp-file.gguf)
    ./autumn-engine tokenize <model.gguf> "some text"                   # or -f FILE

The kernels are tuned for the 3060 only; `ARCH` builds them for another card as they are. Autumn Natter builds the
engine this way from a clone you name when it is started with `--autumnengine` (see its README). Autumn Air clones and
builds it by itself: `autumn-air --server --autumnengine`.

`run` options: `-p TEXT` / `-f FILE` the user turn; `--raw` the text as it is, no chat format; `-n N` tokens to
generate; `-c N` context to allocate; `--effort off|low|medium|high` (Swift: the system turn's reasoning effort, `off`
closes the think block; Qwen3.8: `off` an empty think block, anything else thinking on); `--temp`, `--top-k`,
`--top-p`, `--seed N` (none, or a negative one: a random seed each run); `--top N` print the top N candidates each step; `--ids "1 2 3"` give the prompt as token ids;
`--force "4 5 6"` feed these tokens instead of sampling; `--dump FILE` each step's top 8 as JSON lines; `--profile
FILE` start from a Strata routing profile (STRP) when the engine has none of its own yet; `--no-batch` (or
`AE_NO_BATCH=1`) prefill token by token instead of in batches; `--mtp model|FILE`, `--draft D`, `--draft-min-p P`
speculative decoding with the MTP block (above), `--ngram N` prompt-lookup drafts; `--loop-adapter FILE`
(`--loop-passes 1`: loaded, not run), `--lora FILE`, `--lora-scaled FILE SCALE`, `--kv-initial N` (default: the
whole context); `--spec D --oracle FILE` (testing) verify D drafts a round taken from a
file of token ids (a plain run's output), `--oracle-err p` corrupting a share p of them.

The routing profile (how often each expert was picked) is kept in `~/.cache/autumn-engine/<model>.experts` and
updated at every exit; the next start puts the most-used experts on the cards. Give the first shard of a split model;
the others are found by name.

Switches for measuring: `AE_SKIP_CPU=1` (the CPU's experts left out: timing only, the output is wrong),
`AE_START_POS=n` (timing only, as above), `AE_VRAM_MARGIN_MIB` (VRAM each card keeps free, default 600),
`AE_CARD_WEIGHTS=a,b,c` (relative speed of the cards for the expert placement), `AE_RAM_RESERVE_GIB`, `AE_LEAN=1`,
`AE_CPU_THREADS` (threads a socket for the CPU's experts, default 15), `AE_CORES0` and `AE_CORES1` (their cores on either
socket, as `1-7,33-39`), `AE_BATCH` (prefill batch, default 128, 1 to 512), `AE_GG_NT` (tokens a pass in the batch's expert
kernel: 4, 8 or 16; default 4). Speculative decoding: `AE_MTP_WINDOW` (the MTP attention's positions, default 2,048),
`AE_MTP_VOCAB` (the draft head's ids, default 65,536; 0 all), `AE_MTP_CATCHUP` (prompt positions, default 256),
`AE_SPEC_D` (drafts a round, forced: timing), `AE_DRAFT_SAMPLE=0` (sampled requests draft the head's most likely
token, kept with p, as before drafts were drawn), `AE_DRAFT_GATE=1` (the gate compares the drawn token's probability
under q, and the drafts are verified with q cut to the tokens above it), `AE_V_EXPERTS=pt` (the verify's experts one block row a pick),
`AE_MT_R` (weight rows a warp in the multi-token GEMV: 1, 2, 4), `AE_STAMP=1` (every exchange timestamped on every card,
a report at the end; `AE_STAMP_DUMP=FILE` the raw stamps). Commands `xbench <model>` (the verify's exchanges) and
`mtbench <model> [layer]` (one-token vs multi-token GEMVs on a layer's real weights, checked bit for bit).

The layer-split prefill: `AE_LP=0` (off: every prompt batched), `AE_LP_MIN` (shortest prompt it takes, default 1,536),
`AE_LP_CHUNK` (tokens a chunk, default 4,096), `AE_LP_SUB` (tokens a pass inside a chunk, default 4,096), `AE_LP_V`
(groups of layers a card, default 3), `AE_LP_SPLIT=13,27` (the cuts by hand), `AE_LP_CARDS`, `AE_LP_PLAN_TOKENS`
(the prompt length the groups are planned for, default 32,768), `AE_LP_COST_ATTN`, `AE_LP_BORROW=0/1` (keep the
borrowed experts for the whole prompt: never / always; default from 3 chunks), `AE_LP_KV_BORROW=0` (do not borrow the
decode's empty KV), `AE_LP_ATTN=old` and `AE_LP_IDX=old` (the CUDA-core attention and indexer kernels),
`AE_LP_VERBOSE=1` (the plan and each prompt's VRAM), `AE_LP_TRACE=1` (each card's waits and each layer's time a chunk),
`AE_LP_CHECK=1` (the decode's experts checksummed before and after a prompt), `AE_LP_ATTN_CHECK=1` with `AE_DBG` (the
attention and indexer kernels against double precision on the host).

The picture reader: `AE_VIS_ACC=16` or `32` (fp16 or fp32 sums, above), `AE_VIS_SPLIT=a,b,c` (each card's share of the rows, by
hand), `AE_VIS_PIECES` (the pieces each card's keys and values go out in, default 2), `AE_VIS_MIN_SPLIT` (patches
below which the first card works alone, default 1,536), `AE_JPEG=gpu` (nvJPEG). `vision` options: `--cards 0,1,2`,
`--reps N`, `--min-tokens N`, `--max-tokens N`, `--dump FILE` (the tokens as float32), `--dump-pixels FILE` (the
resized picture as RGB bytes, for `tests/vit_ref.py --pixels`). `AE_LP_OFFSET=0`: the layer-split prefill only from
position 0 (a cached turn's new tokens batched).

The earlier benchmark commands are still there: `inspect`, `plan <ctx>`, `check` (every kernel against a CPU
reference on the model's own weights), `attn <ctx>`, `prof`, `bench <ctx>`, `hybrid`, `arbench` (all-reduce
latency) and `gemmbench <model> [layer] [experts]` (the batch's expert and projection GEMMs on one layer's real weights,
card 0 alone).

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

## How a prompt runs (layer-split prefill)

The decode's layout (every layer split over the three cards) costs a prompt about 2.8 MB of PCIe traffic per token per
card, which alone caps it near 2,900 tok/s. For prompts of 1,536 tokens or more (`src/lp.cuh`) each layer instead
runs whole on one card:

- **The plan**, made once at load: the 40 layers in 9 groups of consecutive layers, 3 per card in turn (card 0 runs
  layers 0-3, 14-17, 27-31; card 1 4-9, 18-22, 32-35; card 2 the rest). The groups are balanced by a cost per layer
  (an attention layer 1.6 DeltaNet layers at 32K tokens, the PLE layer and layer 0 a little more) and by each card's
  measured speed (card 2 is held to 100 W: 0.83 of the others).
- **A copy of the weights in RAM** (28 GiB for Swift, pinned, made at load in 17 s): every matrix in the form the
  tensor-core kernels read (Q8_0 as int8 + fp16 scales, BF16 as fp16), one record per layer. A card streams the
  records of the layers it runs into two slots of VRAM, one layer ahead of the one it computes.
- **VRAM**: a card keeps the decode's experts of its own layers where they are and borrows the VRAM of the decode's
  experts of the layers other cards run, and the decode's KV (empty at the start of a prompt). In it go the chunk's
  buffers, the KV of its attention layers for the whole prompt, the two slots and as many of its layers' other
  experts as fit (filled once a prompt); after each layer's last chunk, the decode's experts in that layer's borrowed
  VRAM are put back from the copy. At 256K one KV allocation per card (1.8 GB) makes room for a 245K prompt's KV.
- **Wavefront**: the prompt goes in chunks of 4,096 tokens; chunk k of group g runs as soon as chunk k of group g-1
  and chunk k-1 of group g are done, so the three cards work on different chunks at once. The residual streams pass
  from card to card through pinned RAM (4 slots a group boundary, separate copy streams in and out).
- **Kernels**: every projection and expert GEMM on the tensor cores (fp16 inputs, float sums; int8 weights decoded to
  fp16 in shared memory); the sparse attention on the tensor cores (q and the probabilities each split into two fp16
  halves so the products keep float precision; each 16-key step summed into a fresh accumulator and then added in
  float, which keeps the error at the CUDA-core kernel's level: 1.9e-7 against double precision); the indexer's scores
  the same way (0 differences in the 1,536 picks a layer checked against double precision).
- **A conversation's next turn**: when the prompt continues the sequence, the decode's state of the earlier positions
  comes first into the layers' buffers through pinned RAM (KV blocks from every card, the DeltaNet states and conv
  histories gathered by head: 58 ms after 2,207 tokens); the indexer's keys and the PLE history are the decode's own
  buffers on the layer's card already. The answers then match a run of the whole prompt as closely as the batched
  path's did (the chosen tokens' logprobs 0.05 apart on average on a 4,493-token code prompt, against 0.06).
- **The hand-over**: at the end each card's state goes to the decode's layout through pinned RAM (KV by blocks of 4
  positions, the indexer's pooled keys on every card, each DeltaNet layer's state and conv history by key heads, the
  PLE history), the last token's streams go through the output head, and the rest of the decode's experts are put
  back. 0.4 s on 16K tokens, 3.4 s on 245K.

Where the time goes (card 0, 44,775 tokens, 9.1 s busy): GEMMs 5.1 s at about 7.4 TFLOP/s (the 3060's tensor cores
peak near 25), sparse attention 1.4 s, the DeltaNet recurrence 0.6 s, norms and mixes 1.1 s, the indexer 0.4 s. A
chunk takes about 50 ms a DeltaNet layer and 82 ms an attention layer (card 2: 60 and 95). Short prompts are slower
because every chunk streams 4 to 7 GiB of weights per card and a single chunk leaves two cards idle.

Checked: the five prompts above give 62, 63, 64, 60 and 64 of 64 top-1 agreements with llama.cpp (313 of 320; the
batched path gives 312, and changing the rounding of one prefill kernel alone moves the total between 310 and 312, so
these are near-tie flips, not errors); p5_long's mean max|dp| 0.027.

## How a short prompt runs (batched prefill)

Prompts shorter than 1,536 tokens go through in batches of 128 tokens (`AE_BATCH`, 1 to 512): each card has a second CUDA graph for a whole
batch, which reads the batch's size on the card, so one graph serves every batch. Every part is split over the cards
as for a token; what changes is that each step works on all of the batch's rows at once.

- **Projections** are GEMMs: tiles of 64 rows by 64 tokens, the weights decoded to float in shared memory. A GEMM with
  few tiles is also split over its columns, the pieces added in a fixed order (the result never depends on timing).
- **Routed experts**: each card lists, per expert, the batch's tokens that picked it (in token order, so the result is
  deterministic), and a few-token kernel reads each picked expert once for 4 tokens at a time. Card 0 publishes the
  batch's FFN input to the CPU once a layer; the CPU reads each of its picked experts once for all the tokens that
  picked it, and joins the all-reduce with its slot of 128 rows.
- **Gated DeltaNet**: the convolution and the recurrence walk the batch's tokens in order, one kernel each (the state
  stays in registers through the batch).
- **Attention**: the indexer pools the batch's keys as it goes, so each token sees exactly the positions before it.
  Each card attends over its share of the selected blocks for every token; the cards swap their partial softmax
  results, and each combines only its own query heads, which go through its columns of the output projection (the
  token path does the same since this change).
- **Exchanges**: through the mapped host memory as for a token, with a slot of up to 128 rows for each member. The
  attention projections are gathered rather than summed: a card publishes only the rows it computed (and only the
  query rows other cards need, not the gates) and copies in the rows it lacks.
- The last batch ends with the output head on its last token. Prompts of 32,768 tokens or more print a progress line
  every 16,384 tokens.

Checked: on short prompts the logits are those of the token-by-token path (largest probability difference 0.0001 over
64 steps, see the quality section); on the 15,782-token prompt they differ by summation order and agree with
llama.cpp as well as the token-by-token path does.

Where a batch's time goes (Swift, card 0): the expert GEMMs about a quarter, the other GEMMs about a quarter, the
exchanges about a quarter (PCIe 3.0: each card reads or writes host memory at about 8 GB/s when all three do so at
once), the rest (norms, mixes, the recurrence, attention) the last quarter. The GEMMs run on the CUDA cores in float
at 1.6 to 4.5 TFLOP/s; larger batches do not help (64, 128, 256 and 512 tokens all run within 10% of each other).
This layout (every layer split over the three cards, which is what makes decoding fast) costs a prefill about 2.8 MB of
PCIe traffic per token per card, which alone caps it near 2,900 tok/s at 8 GB/s, so beating Strata's 3,500 tok/s
takes more than faster GEMMs: see the plan in the last section.

Weights are re-laid into the form the kernels read fastest: Q8_0 as int8 quants plus fp16 scales (16 quants per
16-byte load), BF16 8 values a load, Q6_K as aligned arrays. Activations stay in float throughout, so there is no
activation quantisation.

An all-reduce in the low-latency form (each 8-byte word carries its own epoch, as NCCL's LL protocol, so a reader
polls the data and needs no flag) is in `kernels.cuh` and measured by `arbench`: 6.2 against 8.3 us for 2,048 floats,
but slower from about 10,000 floats; it is not used yet (about 0.1 ms a token to gain).

## How a long prompt runs when the experts do not fit (streamed prefill)

The layer-split prefill needs a second copy of all the experts in RAM and Q8_0 experts. For a model without room for that
(Qwen3.8-Flash-Next), or with 6-bit experts, or with a RAM budget, prompts of 48 tokens or more (`AE_STREAM_MIN`) go
through `src/stream.cuh`:

- 4,096 tokens (`AE_STREAM_CHUNK`) go through a layer before the next layer starts, so an expert is fetched once for all
  the tokens that picked it, not once for every 128.
- Attention, DeltaNet and the router run as in the batched path, 128 tokens at a time, over the three cards.
- An expert on a card is that card's work. The ones beside the cards are copied into a small pinned ring and streamed over
  the three busses, eight at a time, while the group before is computed (tensor-core GEMMs; Q6_K is unpacked to
  integers with fp16 scales on the card). Those that only a few tokens picked are not worth the trip: the CPU computes
  them meanwhile. The split is made from the counts alone, so it, and with it the result, is the same in every load mode.
- It takes 0.57 GiB of each card and 0.5 GiB of pinned RAM. `AE_STREAM=0` turns it off, `AE_STREAM_VERBOSE=1` prints
  where the time went. `run --compare 140,1000,1000+3000` reads a prompt's first tokens by both paths and prints how far
  the logits are apart (`~1000`: how far the batched path is from itself when its inputs are rounded to fp16).
  `run --score FILE` prints how likely texts are (two lines of token ids each, the beginning and the end): with a trainer's
  adapter and texts that is the trainer's loss.
  `run --rows-check --spec 3 --force IDS` checks that a token's logits are the same bits whether 1, 2, 3 or 4 tokens are
  verified together, on the cards and beside them: only then is a drafted answer the plain one, word for word.

Qwen3.8-Flash-Next Q6 with 82 GiB of experts beside the cards, tokens a second for the whole prompt, batched and streamed: 140
tokens 65-79 and 111-114; 600 tokens 98 and 210; 1,164 tokens 92-99 and 262; 4,528 tokens 104 and 342; 3,000 tokens after 1,000
others 101 and 343. The most likely next token was the same in all 13 comparisons.

## Earlier measurements of the parts (before the layer math)

Each card alone reads 336 GB/s in a large BF16 GEMV and 330 GB/s in Q8_0 (93% of the 3060's 360 GB/s). One Swift
token's weights (4.74 GiB) read in 17.33 ms on one card and 8.04 ms split over the three (2.16x). All-reduce of 2048
floats: 9.1 us as one kernel (22 us as two). Plain attention over a 256,000-position fp16 cache: 7.7 ms a token for
Swift's 10 attention layers split over the cards (19.3 ms on one card). Qwen3.8: one token's weights 12.98 ms on three
cards (26.71 on one). The CPU side: one pool of 10 threads on socket 1 with the experts copied into socket 1's memory
was best (more threads were worse: every layer waits on a barrier of the whole pool); above 40% of a token's experts
on the CPU, each expert's rows are split over both sockets with a pool on each.

## What would make the prefill faster still

The GEMMs run at a third of the tensor cores' peak (int8 decoded to fp16 in shared memory each tile; an int8 x int8
path would halve that work but quantise the activations, which Strata does and this engine does not). Prompts under
10,000 tokens are bound by the weights each chunk streams; splitting a short prompt's chunk over the cards by experts
rather than by layers would use all three cards at once.
