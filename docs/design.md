# Engine design — Mistral 5 Nano on one or two GB10 (TP = 1 or 2)

The model's math is [model.md](model.md). This page is how the engine computes it.

## Precision: Mistral's serving path

The served weights are the original checkpoint, `mistralai/NemoChonk-Nano-95B-A7B-Preview` @ `734979ee`
([README](../README.md#weights)), in Mistral's layout (`params.json`, `tekken.json`, four `consolidated-*` shards). The
reference precision is that of Mistral's own serving code, its vLLM fork `Mistral5-NemoChonk-Preview` @ `16916ca8`:
the engine computes every tensor as that code does, and nothing below it. There is no lossy setting.

| tensors | stored | how they run |
|---|---|---|
| routed experts (512 a layer, w1 / w2 in a 768 latent, clamped ReLU² between, non-gated) | MXFP4: e2m1 codes and E8M0 scales per 32 | `kernels/moe` with the common `kernels/expert` latent W4A8 library: the latent input z and the hidden h quantized to MXFP8 by the fork's expert-kernel rule, the MXFP4 tiles decoded in registers, fp32 accumulate; the clamped-ReLU² epilogue as that kernel computes it (fp32, then MXFP8); each rank's half of the hidden, the slots weighted in fp32; w2 stored a neuron at a time (64-byte units) and, in decode, a neuron whose h is 0 for every row of that expert is not read (P2728, the same bits) |
| DSA wq / wk / wv / wo, indexer wq_b, dense w1 / w2, shared w1 / w2, `mtp_linear` | BF16 + F32 `qscale_weight` [N, K/32] (powers of two) | rounded once at load `e4m3_rne(clamp(W / s, ±448))`, the fork's load: **MXFP8 W8A8** — `kernels/gemm`, the activations MXFP8 per 32 values by the fork's scale rule (fused into the wide residual's read where it feeds them) |
| DeltaProduct projections (q / k / v / output gate, β, decay, wo), the MoE latent down / up, the indexer's key and head weights | BF16 | `kernels/linear` bf16, fp32 accumulate; decode reads them from P4680's lossless 12-bit copy (the same bf16 operands, a quarter fewer bytes) |
| DeltaProduct recurrence (state S [64][128]) | fp32 state | decode and verify rows: the fork's fp32 recurrence, three Householder updates a token. Prefill: cuDNN Frost's chunked form as the fork's Blackwell server path runs it (P2966): 64-update chunks and 64-token blocks from the sequence's position 0, bf16 q̂ / k̂ / M / T⁻¹ / Tβ / A / S / Y / U operands on mma.sync with fp32 sums and fp32 state (`kernels/delta/delta_pfc.cuh`) |
| router `gate`, `router_biases` | BF16, F32 | bf16 MMA with fp32 accumulate = the fork's fp32 GEMM (bf16 products are exact in fp32); σ + bias for the choice only, top-10 with ties to the lower expert, the weights σ / Σσ × the routed scale in fp32 |
| `output` (head), `tok_embeddings` | BF16 | vocabulary halves; the head's logits fp32 (`head_dtype float32`) |
| norms, the wide residual's read / write / retention logits, A_log, dt_bias | BF16 | fp32 math in a fixed order (the residual's logits and A_log / dt_bias held fp32 — exact) |
| DSA KV, index keys | — | FP8, the model's own cache formats: a 528-byte [K \| V] row and a 132-byte key a token and layer |
| vision tower (Pixtral-style, 30 layers × 2048) | BF16 | `kernels/vision` with the common vit attention at head dim 128, bf16 linears |
| MTP drafter | as above | its decode linears at 4 bits (P3320, NVFP4 W4A16 through `kernels/linear`); drafts only, the target checks every token |
| DFlash-2 drafter (`tlwu/NemoChonk-Nano-95B-A7B-DFlash2`, not part of the official serving) | BF16 | its linears at 4 bits (NVFP4 W4A16, made at load by `kernels/linear`'s rule; the convs, selector and norms BF16 as stored), its ring K / V BF16; drafts only, the target checks every token |

Every kernel is deterministic and batch-invariant: a row's result is the same chain of operations whatever M is or
whatever else is in the step. Decode, verify rows, copy rounds and cache reuse therefore give the same bits for the
same token. Prefill kernels sum in their own fixed order — the same rounding points, deterministic, but not decode's
last bits; they are held to the reference gate instead (below).

## TP = 2

- **DeltaProduct mixers** (32): heads 0–11 on rank 0, 12–23 on rank 1, the checkpoint's row order. Each rank's states
  ([12][64][128] fp32 a layer), convolution rows and verify records stay on that rank. The input projection is split
  by heads, the output projection by its input columns: one bf16 all-reduce a layer.
- **DSA mixers** (8): one K and one V head serve 16 query heads, so every head runs on both ranks; the cache is split
  instead — each rank keeps the KV rows and index keys of half the positions. The indexer runs on both ranks over its
  own half, the ranks agree on each row's top-2048 threshold (P2971), and the attention partials of the two halves
  are merged. `wo` runs on both; no all-reduce.
- **MoE** (28): the routing path (router, latent down, norm, up) on both ranks — they route alike; every routed expert
  and the shared expert by halves of their 4,096 hidden (w1 by rows, w2 by input columns, whole 32-blocks): the latent
  partial and the shared partial share one all-reduce (P4670).
- **Dense FFN** (4): w1 by rows, w2 by input columns, one all-reduce. **Embedding and head**: vocabulary halves; a
  rank's tokens outside its half are 0 rows, so the embedding's all-reduce gives the exact rows.
- **Vision tower**: rank 0 only. Rank 1 writes zero rows at the image positions, and the embedding's all-reduce adds
  them — no collective inside the tower.
- **MTP**: `mtp_linear` as the fork splits it (rank 0 the embedding half of its input, rank 1 the hidden half); its
  DSA, indexer, router and latent replicated, its experts as the trunk's.
- Every all-reduce sums the ranks' partials in rank order.

## TP = 1

`cluster.world = 1` runs the whole model on one GB10 — the same build, the world read from the settings at start.
Every tensor is whole on the one GPU: the 24 DeltaProduct heads (their states [24][64][128] fp32 a layer), the DSA
KV rows and index keys of every position (the indexer picks a row's top 2048 over one list, so there is no threshold
agreement and no merge of partials), the routed and shared experts and the dense FFNs with their whole hidden, the
embedding and the head over the whole vocabulary, the vision tower, and the MTP's `mtp_linear` in one GEMM (K 6,144).
The step program carries no collectives: the communication layer passes through, with no NCCL, no cable and no
transport. Prefill lanes (P260) still split a step; the sequence-parallel projections (P261) need two ranks and are
off. The sums a TP2 rank splits in two partials run whole here, so TP1 is its own engine to the last bits —
deterministic and batch-invariant like TP2, held to the same reference gate (the reference's greedy tokens on both
prompts, greedy draft rounds equal to plain greedy decoding) and to its own stage hashes (`golden/golden-tp1.json`).
The engine takes about 66 GiB of the node (weights 54.5 GiB on the GPU and its buffers, DFlash-2 0.8 GiB); TP1 serves
8 slots and a 31 GiB pool, ≈ 17 GiB left at ready (`serve.model.toml` `[world.1.server]`). Both drafters' verify
lengths, and the round chooser, use round-cost tables measured at world 1.

## The wide residual and the MoE shortcut

The residual is three bf16 streams. Every sublayer reads them with static sigmoid weights, then RMSNorm; writes back
with static weights and retention. A sublayer's write, the next read, its norm and the MXFP8 quantization of the next
linear's input are one kernel (`kernels/wres`), as the fork fuses them. The routed MoE path reads the streams from
before its block's mixer (the shortcut); the shared expert reads after the mixer; routed and shared are added in fp32
and rounded once in the write.

## The two ranks and the server

- **Ranks.** `./start.sh` runs `server/main.py` in the same image on both nodes: rank 0 (the head) serves HTTP and
  runs the scheduler, rank 1 replays rank 0's engine calls over a command link on the cable. At start the ranks compare
  a digest of settings, engine switches (`M5N_PATCHES`, …) and sources and refuse to run if they differ. If either goes
  away, both go down. At world 1 rank 0 is alone: one container, no command link, no worker steps in `./start.sh`
  (its check says "world 1: skip" for ssh and the link).
- **HTTP front** (`server/app.py`): vLLM-shaped API and errors; requests are queued to the scheduler thread, the only
  thread that calls the engine.
- **Chat side** (`server/chat_model.py`, `server/m5n_proto/`): the checkpoint ships no Jinja template. `mistral_common`
  2.0.0rc1's v15 path is ported: the OpenAI request conversion, the normalizer (merged turns, tool results ordered by
  their calls), the validator and the instruct encoder — tool definitions and the model settings before the first
  `[INST]`, images first in their message, each piece tokenized on its own. The tokenizer is built in memory from the
  checkpoint's `tekken.json` (its 1,000 special ids, the tiktoken merges); client text is encoded without special
  tokens, so text spelling one stays text. The ids equal the official encoder's on every tested conversation (tools
  and their results, efforts, images, continuations). A raw prompt (`/v1/completions`, `/tokenize`) gets `<s>` before
  it, as vLLM's Mistral tokenizer does.
- **Reply parser**: the fork's Mistral parser on token ids, streaming and not — the reply opens its own `[THINK]` block,
  reasoning until `[/THINK]`, then content; `[TOOL_CALLS] name [ARGS] {…}` a call, its arguments the first JSON value,
  typed by the tool's schema; `</s>` ends the reply.
- **Efforts**: the encoder has low / high / max, default high, and no off. `none` (or `enable_thinking: false`) is the
  high prompt with an empty, closed `[THINK][/THINK]` after the last `[/INST]` — the ids the official encoder writes
  when it continues such a turn; `minimal` / `low` → low, `medium` / `high` / not sent → high, `xhigh` / `max` → max. The
  settings block sits before the first `[INST]`, so changing low / high / max between turns reads the prompt again from
  there; off and high share all but the last two tokens.
- **Images**: `mistral_common`'s preprocessing ported (`server/media.py`, `cv2.resize` INTER_AREA written again in numpy:
  the same pixels bit for bit), 28-pixel tokens, `[IMG_BREAK]` a row, `[IMG_END]` last; in user messages and tool
  results. The tower runs on rank 0 before the prompt chunk that holds the image.
- **Model hooks** (`server/model.py`): what the server needs from the model (the world, limits, the memory estimate,
  the drafter, the verify rows and the round-cost table) — the rest of the server is model-independent.

## Scheduler (`server/scheduler.py`)

- Slots (`server.slots`, 16; TP1 8): each running request holds one; prompts are read in 8,192-row prefill chunks, prompts
  that need several chunks taking turns one chunk each; while others decode, one decode round runs after each prompt
  call.
- Decode is a speculative round over every decoding sequence: the drafts for each are verified in one target step, the
  accepted tokens plus the target's own next one are emitted, the caches roll back to the accepted length, and the next
  drafts are made. Greedy requests get plain decoding's tokens, sampled ones the same distribution (P016 block
  verification for T > 0).
- Verify lengths: a sequence's drafts a round from their own confidence (P684; P809 for greedy sequences) and the
  round's cost from a table measured on this engine at 1, 4 and 16 sequences (P3006 for the MTP, `model/dfl_len.h` for
  DFlash-2 — each drafter its own table, a table for each world) — one rule at every temperature, no fixed count;
  every rule keeps the output distribution.
- Forced tokens: the thinking budget and loop guard (counted inside the reply's `[THINK]` block only) and
  `tool_choice` forcing — a forced call opens right after a closed thinking block, or at the reply's first token when
  the reply does not think.
- Tool-call grammar (P808, xgrammar 0.2.9 in the image): a call is drawn under its grammar — `[TOOL_CALLS]` name
  `[ARGS]` JSON, the two markers their token ids; `required` / named from the forced opening on (the tool's schema),
  `auto` from the `[TOOL_CALLS]` the model writes to the reply's end (a declared tool, any JSON object unless the tool
  says `strict: true`). The server's matcher sends a mask for each verify row along the drafts; the drafts stay on.
- `/metrics` speculative counters (vLLM's names) count the scheduler's rounds; the warm-up is not in them.

## Caches and the KV pool

- The growing caches — the 8 DSA layers' and the MTP layer's [K | V] rows and index keys, half the positions a rank —
  are counted by P125 `kv_pool` in 2 MiB chunks: ≈ 2,970 B a token on each node, so 56 GiB (`server.kv_pool_gib`) ≈
  20M tokens shared by the 16 slots (uncapped, the room left gives about 23M). A request is placed when the pool holds
  its prompt and its output reservation; a 1M-token request takes ≈ 3 GB a node. At TP1 the one GPU holds every
  position, ≈ 5,940 B a token: 31 GiB ≈ 5.55M tokens shared by 8 slots. DFlash-2's ring is a fixed 2,176 rows a slot
  (5 layers' BF16 K / V, its window plus a block: 5.6 MB a slot a node, 11 MB at TP1), outside the pool.
- What only moves forward is the DeltaProduct state: fixed in size, ≈ 35 MiB a slot a rank (the 32 layers' states and
  convolution rows, and records of 16 rows so a verify can roll back); ≈ 71 MiB a slot at TP1 (all 24 heads).
- **Prefix checkpoints** (P146): a slot copies its DeltaProduct state at the prompt's end and at points inside it
  into buffers all slots share (least recently used first); a prompt that leaves the history part-way (an agent that
  drops the last reasoning, an edited message, the turn after a thinking-off reply) restores the longest one at or
  below the common prefix and reads only the rest. A thinking-off prompt keeps its end checkpoint before the empty
  `[THINK][/THINK]`, so the next turn reuses all of it. The point 1,024 tokens before a prompt's end is saved inside
  the prefill step that reads past it (`server.checkpoint_inside`, the engine call `fill_ckpt`, at a multiple of 64 —
  the index keys' 64-token rows): each DeltaProduct core call splits at that row and its state is copied between the
  pieces; every other cache is one row a position. The step is not cut in two, so a cold prompt reads one step fewer
  (first token 8K 1.35 → 1.25 s, 16K 2.46 → 2.33 s); a restore there plus the rest gives the cold read's logits.
  A lone prompt's last piece is one LAST step that saves every point it holds inside it (the engine call
  `last_ckpts`: P146's len − 1,024 point and the prompt-end point), not a fill to the prompt-end point and a step of
  the 1 … 64 rows past it (that short step read most of the routed experts: 51–66 ms TP2, 87–91 ms TP1).
- Rollback after a verify: the DSA rows are addressed by absolute position, and the DeltaProduct layers commit the
  accepted rows from their records. Nothing is recomputed.
- **Memory**: the step CUDA graphs up to 128 (least recently used out), reserved at start; new requests wait while a
  node has under 3 GiB available and get HTTP 503 under 2 GiB; the start checks each rank after the pool with the
  graphs, the HTTP process and a dip reserved.

## Speculative decoding (`engine/src/model/mtp.cc`, `kernels/mtp`; `model/dflash.cc`, `model/dfl_pick.cc`)

- **Drafters**: two, one a round for the whole round (P3341).
  - The checkpoint's MTP layer — embedding and hidden normed and joined by `mtp_linear`, a DSA layer with its own
    indexer, a latent MoE with its shared expert, the target's head — applied up to three times a round (the card's
    `num_speculative_tokens` 3). Each pass writes its own KV row and index key at its position and picks its own top
    2048 (no index sharing). Its norms and adds keep the fork's bf16 rounding points.
  - tlwu's DFlash-2 (P3301; `./start.sh download` fetches it beside the checkpoint, `server/model.py` EXTRA_FILES; a
    node without it runs the MTP alone): 5 Qwen3-style layers with grouped dynamic convs over a block of 16 rows (the
    last token and 15 mask rows, causal inside the block, every layer a 2,048-position window), a low-rank selector
    walking the target head's top 32 a row — up to 15 drafts in one forward. Its context is the target's own
    normalized mixer inputs of sublayers 5, 21, 39 and 57 and the final readout (5 row copies a step, its K / V rows
    written in every step: a decode step's rows, a prompt chunk's last 2,176 a sequence), on the common drafter
    library (`core/drafter.h`, `kernels/dsk`) at SpecForge's rounding points; the target's embedding and the MTP's
    4-bit head copy.
- **The round's drafter** (P3341, `model/dfl_pick.cc`): per sequence, decayed windows of each drafter's rounds (tokens,
  their spread, verify rows); a reply starts on the MTP, DFlash-2 is probed for a few rounds after 8 and then every
  32 … 128, and the round moves to the other drafter only right after its probe and when its expected tokens per ms of
  the whole round (the verify by rows from the round-cost tables, plus that drafter's forward) lead by 2 % plus 1.5
  standard errors (back to the MTP: 0.5). Both drafters stay current whichever drafts: the MTP takes a DFlash-2 round's
  kept rows at the next step.
- **Draws**: a sampling sequence's drafts are drawn from their drafter's own distribution (the MTP's logits; DFlash-2's
  walk over its 32 candidates), seeded by the sequence's seed and position; a round accepts them by standard
  speculative sampling with those q rows (P016 block verification) — the target's distribution at every temperature,
  plain decoding's tokens when greedy (checked: the same greedy tokens with the MTP, DFlash-2 and the chooser).
- **The draft head's shortlist** (P3306 MTP, P3307 DFlash-2's head hook; `kernels/mtp` lr_topsel / lr_rerank /
  lr_unpack, `tools/draft_lowrank.py`): with a rank-256 factor of the 4-bit head copy beside the tensor table
  (`draft_lr/`, or `M5N_DRAFT_LR`), a draft pass scores the vocabulary by the factor (A · bf16(B · g)), keeps the best
  of each slice of ids and takes their logits from the copy's own rows; every other logit is −inf. The drafts are drawn
  from those rows and the accept reads the same rows as their q, so the reply is plain decoding's; only the drafts'
  quality and the drafting time change. The factor is derived data — a reduced-rank fit of the head to real
  draft-head inputs (the model's own answers plus ~30 % general text). The first start takes it from the engine's cache
  (`/work/cache/lr/<key>`), else fetches the published one (`server/model.py` LR_RELEASE, `nano-lr256/`, sha256
  checked; `./start.sh download` puts it beside the checkpoint), else builds it itself (`server/lrbuild.py`: calibration
  replies with the draft-head inputs dumped, then `tools/draft_lowrank.py`; progress on `./start.sh`'s output). Without
  it nothing changes.
- **Copy drafts** (P168, `server/copy_draft.py`): a request decoding alone whose reply repeats text of its history, or
  of the request's `prediction`, verifies the up to 15 tokens that followed it there in place of the drafter's; a wrong
  copy only costs rows.

Engine-level decode (one load, no HTTP; 8K context, thinking on, served sampling, 96 rounds; tok/s = tokens a round ÷
round time × sequences):

| Decode, engine-level | round ms | tokens a round, a sequence | tok/s total |
|---|---:|---:|---:|
| 1 sequence, prose / code | 24.74 / 25.58 | 1.85 / 2.38 | 74.8 / 93.0 |
| 4 sequences, prose / code | 38.38 / 39.62 | 2.10 / 2.39 | 218.9 / 241.3 |
| 16 sequences, prose / code | 66.25 / 69.29 | 1.95 / 2.25 | **470.9 / 519.6** |

| TP1 · 1 sequence, prose / code | 42.14 / 42.27 | 2.09 / 2.20 | 49.7 / 52.0 |
| TP1 · 4 sequences, prose / code | 65.91 / 67.86 | 2.08 / 2.28 | 126.3 / 134.2 |

(TP1 rows: one GB10, the same form — the run that measured the TP1 round-cost table, its verify lengths still by
TP2's table.)

A copy-friendly reply (a file written again with one name changed, thinking off, one sequence) goes from 111.6 to
281.0 tok/s with copy rounds (engine-level).

## Kernels (`engine/src/kernels/<family>`)

| family | what |
|---|---|
| `gdp` | the DeltaProduct core on the rank's 12 heads: convolution, L2-normed keys, three Householder updates a token, decay, the mamba2 output gate; decode and verify rows with their records and commit; the prefill in Frost's chunked form, a head on four CTAs (P2966, the common `kernels/delta`; P2960 is its earlier recurrence form) |
| `dsa` | the indexer (key rows, query, scores, the top-2048 select: dense, sampled bound P2110 / P2113 / P2972, prefix; the 4-head score P2973 in the common `kernels/idxsel`), the threshold agreement between ranks (P2971), the sparse MQA over FP8 [K \| V] rows (decode and the prefill core P2970, the common `kernels/latent`), the partials' merge |
| `moe` | router and top-10, the latent down / norm / up, the routed experts' W4A8 (decode, and the prefill tile P2980 in the common `kernels/expert`), the experts' and the shared expert's partials in one all-reduce (P4670) |
| `gemm` | the MXFP8 W8A8 linears (decode and prefill tiles, activations quantized in the CTA where they fit) |
| `wres` | the wide residual's fused write + read + norm + MXFP8 quantization |
| `mtp` | the drafter's own norms and adds (vLLM's non-fused rms_norm, bf16 adds) |
| `vision` | the tower's ops: patch embedding, 2D rotary, the 2×2 merger and adapter; attention in the common `kernels/vision` |
| `glue` | the vocabulary-half embedding |
| common `linear`, `sample`, `comm`, `misc` | bf16 / 12-bit / NVFP4 linears, sampling and `spec_accept` (P016), the RDMA collectives, decode PDL and small glue |

## Patches (`engine/src/model/patches.def`)

One line per patch: number, name, default, what it changes and what was measured. The base implementation always
stays; a patch adds a variant and has an off switch: `[patches] name = false` in `serve.local.toml`, or
`M5N_PATCHES="+name,-name"`. A patch that changes arithmetic must give the base's bits — each kernel patch held against
its base kernel bit for bit in its unit test, and the whole default set against recorded stage hashes
([patch_check.py](../engine/tests/patch_check.py), `golden/`). Patches that change only the drafts or how many are
verified keep the output distribution. Patch numbers are one list across the plus engines (common 1–999, formats
1000s, blocks 2000s, drafters 3000s, model-only 4000s); this engine's own are its blocks' (P2960, P2966, P2970–P2973, P2975, P2980, P2981, P2992),
the drafters' P3006, P3320, P3301, P3341 and P3342, and the model-only P4670, P4671 and P4680 (P751, P3108–P3110 and
P3340: the common drafter library's switches, with Muse Glimmer's numbers).

## Communication

The code: `engine/src/core/comm.*`, `engine/src/kernels/comm/`. TP1 has none of this: no cable, no collectives.

- **The cable.** At every start the route to `cluster.worker_addr` gives the interface, this node's address, the RDMA
  device and its RoCE v2 GID; the other half of the same ConnectX-7 port is found on both nodes and used as a second
  rail.
- **Transport** (P001): one-sided RDMA WRITEs on both rails with a CPU proxy, no SMs; all-gathers too (P076). Small
  calls go as a planned low-latency path (P118–P120), large ones through copy-engine staging (P131).
- Prefill collectives run on a high-priority comm stream under the other lanes' compute (P075, P260); in lanes the
  replicated per-row projections run sequence-parallel on each rank's half of the rows (P261).
- With `cluster.weights_on = "head"` the worker reads its half of the weights from the head over the same cable while
  loading (`cluster.weights_port`).

## Numerics against the reference

The reference is Mistral's vLLM fork @ `16916ca8` (`vllm/models/mistral/mistral_large5/nvidia/`), with `mistral_common`
2.0.0rc1 for the chat and the image preprocessing. The fork does not run on GB10 (its expert backend needs capability
10.0 / 10.3, its attention backend 9 or 10), so its arithmetic is written out in plain PyTorch on the original weights
([tools/ref/m5n_ref.py](../tools/ref/m5n_ref.py), [tools/ref/m5n_vision_ref.py](../tools/ref/m5n_vision_ref.py)),
the fork's DSA Triton kernels copied verbatim as the op reference of the DSA unit test. The rounding points follow it
([model.md](model.md)): the bf16 streams with the fused read / write, the MXFP8 activation rule, the bf16 P of the
sparse attention, the experts' fp32 epilogue, the fp32 router and logits, the MTP's non-fused norms and bf16 adds.
Where the engine differs, on purpose:

- the sparse attention's softmax is online over key tiles (the reference takes a row's max at once) — the same
  function, its last bits its own;
- every all-reduce is a rank-order sum of the partials (the fork's collectives have their own order);
- where the fork leaves a choice open (ties, sum orders), the engine fixes one rule.

The gate ([engine/tests/gate.py](../engine/tests/gate.py)) runs both ranks (at TP1 the one) on a short prompt (65
tokens) and a 4,293-token document: layer by layer and by the final logits, the whole prompt in one step and in 1,000-row chunks,
the cached decode path, a drafter round, and greedy draft rounds against plain greedy decoding. Greedy decoding gives
the reference's 17 tokens on both prompts, with drafts on and off (decode logits: top-1 1.000), at TP2 and at TP1. Along the prompt the
layer differences grow with depth: MXFP8 requantization flips a code now and then and top-10-of-512 routing flips near
ties, over 40 blocks. Two of the engine's own kernel paths on the same rows (prefill against decode kernels) differ
from each other as much as from the reference — the model's sensitivity to sum order, not a wrong path; the whole
prompt in one step and in chunks give the same bits.

## Phases

1. **Runs and answers correctly** — every kernel in its format, plain collectives. The gate: the engine against the
   reference forward layer by layer on both ranks, then greedy decoding and draft rounds.
2. **Speed** — measured with the common step profile on the pair, then patches that keep the bits.
