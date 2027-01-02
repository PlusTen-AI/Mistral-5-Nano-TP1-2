# Changelog

One line per change. The newest heading is the engine's version (shown on the server's banner and at `/version`).

## 1.2.30 — 2027-01-02
- common: README: prefill tables from the SparkModelBench P6 prefill lane
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.29 — 2027-01-02
- speed: first token: a cold prompt's last piece is one step that saves its checkpoints inside it (the engine's last_ckpts, Flash's form) — not a fill and a step of the last 1 … 64 rows: served cold 8K TP2 0.887 → 0.834 s, TP1 1.438 → 1.360 s, 32K −49 / −74 ms — the same bits
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.28 — 2027-01-02
- speed: prefill: the experts' prompt kernel runs warp-specialized — a producer warpgroup feeds the math warps through mbarriers, no block-wide barrier a stage (P2914 moe_pf_fw, −10 % TP2 / −13 % a call TP1) — and prompt attention loads each key row with one bulk copy (P2979 dsa_pfr_bulk); an 8K chunk TP2 825 → 781 ms, TP1 1,382 → 1,320 ms, the same bits
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.27 — 2027-01-01
- fix: a follow-up to a request that stopped on its first token is read from the slot's checkpoint on the 64-token grid instead of in place (CONTINUE_ALIGN 64) — the same bits as a fresh read of the same text
- common: server: `CONTINUE_ALIGN` (server/model.py, default 1: no change) — a slot whose history ends at its last prompt's end off a multiple of it is restored from its checkpoint instead of continued in place
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.26 — 2027-01-01
- speed: P4887 gdp_owo on again (TP2), now chosen by row kind: every prompt step takes the whole-wo form, generated rows the halves — the same reply cold or warm; an 8,192-token chunk −21 / −20 ms at 0 / 122,880, 151 MB a rank more weights
- speed: P840 cert_head at TP2 for every verify size: a rank whose part has no tile to compute no longer computes its whole head part — verify −0.3 … −0.8 ms, the same tokens
- common: server: `response_format` together with `tools` is no longer refused (400): with `tool_choice` required or a named tool the call is forced and the schema set aside; with `auto` on engines that guide calls the reply is either a call or the schema's JSON
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.25 — 2027-01-01
- fix: a prompt read again from the prefix cache now gives the same reply as the first, cold read — P4887 gdp_owo off by default (the same cause as Mistral 5 Flash 1.0.33; TP2 only); prefill ≈ +2 % (+21 / +20 ms an 8,192-token chunk at 0 / 122,880), 151 MB a rank less weights
- common: server: a re-sent request with logprobs or logit_bias reuses the prompt's saved end state, so it gets the same reply as the first send (it recomputed the last prompt token in another step form)
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.24 — 2026-12-31
- common: link: the worker's awake child process removed — no second CPU core kept spinning while serving (only engines with server.link_spin_ms on had it)
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.23 — 2026-12-31
- fix: with `server.chunk` set above 8,192 (serve.local), a prompt holding an image ran a prompt step of more than 8,192 rows, which stops the engine (a linear's 8,192-row limit). A step holding image rows is now cut at 8,192 rows (`MEDIA_STEP_ROWS`, as Mistral 5 Flash 1.0.30); rows keep their bits whatever step they fall in. Nothing changes at the default chunk of 8,192.

## 1.2.22 — 2026-12-31
- fix: a short prompt step on a warm slot (under 1,024 new tokens: a continued conversation or a cached prefix) below position 131,072 read stale attention rows of the other rank for the positions it had not seen in a prompt step — the reply's own tokens, or every row after a cache restore or another request on another slot. The error was silent (finite logits, worse predictions). Such a step now fetches the missing rows first, as long prompt steps always did (Mistral 5 Flash 1.0.29's fix). Long prompt steps and decoding are unchanged (same bits).

## 1.2.21 — 2026-12-31
- common: stall watch: every line of a later stall block printed too
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.20 — 2026-12-31
- common: idle: memory reads every 30 s while nothing runs (a request reads at once), so an idle TP2 server stops waking the transport proxies every 5 s
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.19 — 2026-12-31
- common: an idle server keeps no CPU core spinning: memory and disk checks no longer wake rank 1's link spinner (TP2)
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.18 — 2026-12-31
- README: the speed tables re-measured on 1.2.17 (prompts at exact sizes, replies up to 8,192 tokens); no engine change.

## 1.2.17 — 2026-12-31
- common: fix: TP1 starts again (a one-rank gather buffer was 2 floats short; TP2 unchanged)
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.16 — 2026-12-31
- common: less memory: EXL3 library loaded on first use, NCCL set up lazily (off by default), engine built uncompressed
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.15 — 2026-12-30
- first start: the draft factor downloads again (1.2.14 looked for it in the wrong folder and built it instead, about 5 min).
- numerics: computed as Mistral's serving code computes them — the routed experts' outputs in bf16 with FlashInfer's finalize order (P4873), the attention's 1/l as FlashMLA's fast-math build (P4874), the DeltaProduct decode gates as FlashInfer Cake's kernels (P4876) and the prefill gate as cuDNN Frost's (P4877); the prefill gate passed, golden regenerated (TP2 and TP1).
- prompts: query-parallel sparse attention with every index key on both ranks (P4882, P4885: −70 ms an 8,192-token chunk at position 0, −56 at 122,880) and each rank's own rows through the whole DeltaProduct output (P4887: −21 / −20 ms): about −8 % a chunk.
- common: the server's start objects are frozen out of Python's garbage collector (`gc.freeze`, as vLLM and SGLang do): no ~35 ms collector pauses between prompt chunks or inside a round.
- common: `serve.local.toml` `[patches]` now reach the engine (they were read but not passed on; `XX_PATCHES` was the only way).
- common: `bench_lite` sizes each prompt to the exact token count (an "8K" prompt was about 10.6K before).

## 1.2.14 — 2026-12-30
- decode: routed experts beside the mixer (P4816/P4817), draft-head factor (P3306/P3307: drafting TP2 3.01 → 2.36 ms a round), certified INT8 screen of the verify head (P840: TP1, TP2 at ≥ 9 rows; draws bitwise); bitwise.
- prompts: fused prefill experts (P2913): an 8K chunk 928.8 → 915.2 ms; vision tower split across both ranks (P4818): a 1540² image 1,095 → 821 ms, bitwise.
- first token: resend restore and small-prompt packing: x1 / x2 / x4 93 / 397 / 222 → 61 / 151 / 148 ms.
- first start: the draft factor downloads from Plus-Ten/draft-head-factors (13 s), else builds with progress lines (about 5 min, TP2).
- TP2: the ranks agree on each round's verify rows and drafts (common P816 spec_agree, on): a round where the two ranks' draft lengths differed could stop both ranks; replies unchanged when they agree.
- common: the server clears a request's per-slot settings (logit_bias, log-probs, masks) before the client sees its end.

## 1.2.13 — 2026-12-30
- common: Flash: experts beside the mixer, round-3 decode work, short-prompt first-token fixes, P3241 draft factor fetched from the drafter repo; common: A8 decode family and persistent workers (off by default)
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.12 — 2026-12-29
- common: /v1/messages (Anthropic Messages API); decode/prefill speed patches (all bit-identical); bench_lite --std cap 8192
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.11 — 2026-12-28
- API: `logit_bias` and the reply's log-probabilities (chat `logprobs` / `top_logprobs`, `/v1/completions` `logprobs`, with `echo` and `max_tokens` > 1 too; `/v1/responses` `include: ["message.output_text.logprobs"]` + `top_logprobs`) are served instead of a 400 — the engine calls `logit_bias` / `tok_lp` / `tok_lp_out` on the common pass (`kernels/lp/tok_lp.h`): each step's logit rows of an asking request get its bias before the penalties (plain draws, the first token, the rounds' verify rows and copy rounds alike; the drafter's rows untouched, so the acceptance keeps the biased distribution) and keep its raw rows, whose log-softmax (the machines' vocabulary halves merged exactly) gives each emitted token's record. A request without these fields runs the same calls and gets the same tokens as before
- API: `/v1/responses` (OpenAI's Responses API on the chat path, `server/responses.py`; idea and test scenarios from oneES1's PR #2) — what Codex CLI and the OpenAI Agents SDK send: `input` items and `instructions`, function / namespace (shown to the model as `<namespace>__<name>`, the calls split back) / custom (freeform) tools and their results, hosted tools (`web_search`, `mcp`, `code_interpreter` …) dropped as vLLM drops them (this server runs no tool), hosted calls in a history kept when they hold their result, `reasoning.effort` (ultra / persistent → max), `text.format` → `response_format`; named SSE events, with `: ping` after 25 s without a line. `store` (default true), `GET /v1/responses/{id}` and `previous_response_id` from a store taken at start before the KV pool (`server.responses_store_mib` 64, `server.responses_store_seconds` 3600), apart for each API key (`server.api_key`: several keys apart by commas); `background: true` (answered at once as `queued`, `GET` polls, `POST /v1/responses/{id}/cancel` stops it; `store` false or `stream` a 400; 64 at once, 16 an API key, 429 beyond); `truncation: "auto"` a 400, as TensorFold. A turn is the chat endpoint's own (the same template, efforts, thinking budget, loop guard, grammar, parser and scheduler): a Responses request and the chat request it converts to make the same engine calls
- tool calls: streamed live as the model writes them (Mia's DeepSeek-V4.1 0048, TensorFold's tool streamer; common `proto/stream.py` LiveCalls): a call's header (index, id, type, name, arguments `""`) once its name is whole, then its arguments in pieces as they decode (a key with its opening, a string value as JSON-escaped pieces, a typed value when it closes; nothing the parse could still change), the rest and the call under the same id at its parse; a call whose parse differs or never comes gets no more pieces and a warning. On for a streamed reply with tools offered when more than one call is allowed (`parallel_tool_calls` false or a named call: whole at its parse, as before). `/v1/responses`: a call's item opens at its header, each piece a `function_call_arguments.delta` (a custom tool's `input` decoded into `custom_tool_call_input.delta`). Mistral 5 Flash / Nano: as the fork's parser streams them (`parser_engine.py` `_handle_arg_chunk`, `_emit_name_delta`): the header with the first argument text, then the arguments as written in pieces (a closing brace that brings the depth to 0 held until another character or the call's end), the call with its typed arguments at the reply's end under the header's id (the fork's Mistral config has no `arg_converter`: its stream sends the text as written), the call id in the model's own form (9 characters); a reply left without calls: no more pieces and a warning
- API: `response_format` `json_object` / `json_schema` (and `/v1/responses` `text.format`): the answer under the schema's grammar (xgrammar, vLLM's structured-output backend) — with thinking on, the thinking stays free and the grammar starts after `[/THINK]` (TensorFold's `after`, vLLM's reasoning-end gate), with thinking off from the first token; beside `tools`, `tool_choice` `auto` puts the schema's grammar in the place of the calls (TensorFold's rule), `required` or a named function with it is a 400
- API: vLLM's `stop_token_ids` (each ends the reply as an end token: not in the text, finish `stop`) and `min_tokens` (the end tokens and `stop_token_ids` masked until the reply has that many tokens)
- `[prefix]` on (common `server/diskcache.py`, `core/disk_io.h`; `serve.toml` default off, on in this engine's `serve.model.toml`): an idle conversation's reusable prefix (its KV and its prompt-end checkpoint, P146) is saved to each node's own disk (folders `0700`, files `0600`; 64 GiB a node at most, least recently used out) after 10 s idle or before its slot's memory goes to another request, and a later request that starts with it restores it instead of prefilling when reading it is faster — kept in the KV pool while there is room (`prefix.resident_gib`), then in the OS page cache, then on disk, and across restarts; a node's missing, damaged or other-version part (weights, engine, patches, KV layout) sends every node to a normal prefill; prompts with images or video are not saved. Fixed cost: 16 MiB of pinned host memory a node, out of the KV pool's budget and counted by the start's memory check. `./start.sh check` has a `prefix` line (free disk against `disk_gib` + 20 GiB; below it the start turns saving off). TP2 check (`engine/tests/disk_check.py`): a 131,071-token point, the bytes below the point = the source's = a cold read's on both ranks, the same greedy tokens after it, a damaged part on one rank → both ranks read from 0, four slots each saved and restored the same; saved in 0.23 s (0.40 GB a rank), restored in 0.08 s against a 15.9 s prefill (measured with the earlier 16 × 8 MiB buffers; the 8 × 2 MiB ones measured within 0.1 s on DSV4.1 / Flash); three decoding beside a restore 29.7 → 30.1 ms a round
- prompt speed, TP2: the sparse-attention (DSA) layers' prompt rows in a row split (P4820 `dsa_rsplit`, on) — each rank takes its rows over the whole key list in one pass and writes its output directly, so no fp32 partials are exchanged and none merged (the peer's step rows from per-layer stages, the earlier rows gathered once a chunk). It changes the TP2 prompt rows' summation order (decode / verify / drafts unchanged; TP1 has no P4820, its golden unchanged): gate `--pf` passed, the row-split lanes equal the eager form and the gathered stage the continuous stage bitwise, golden remade (prompt logits and sampled tokens differ, draft / copy tokens do not). An 8,192-row chunk at position 0 on one pair 939.1 → 918.4 ms. `server/model.py` `ENGINE_GIB` counts its per-rank stage (+264 MiB) for the start's memory check
- common: P812 `dist_sample` (the verify round's accept from each rank's vocabulary part, tokens bitwise the full-row accept's; off by default, in this engine's list) and P813 `spec_tree` (tree verification: side branches beside each sequence's drafts in one target step, exact at every temperature; in the library, taken by Muse Glimmer only) — outputs unchanged
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.10 — 2026-12-28
- decode: copy drafts in rounds of several requests too (`decode.copy_shared`, on; the engine call `spec_round_copy`): each request whose reply repeats its history verifies its copied tokens (at most 15) in the shared round in place of its drafts, accepted by the same rule (greedy replies keep plain decoding's tokens, sampled ones its distribution); the MTP's verify lengths take a copy whole and count its rows in the round (`model/mtp_len.h`), a copy's round is no drafter's in the chooser's books, and a round past a decode-kind step's 128 rows is cut longest first. Before, copies ran only while one request decoded
- common: copy drafts in shared rounds (the engine call `spec_round_copy`); 12-bit prefill linear split forms (P779 / P780, Hy4.1 only) and a FITQ A8 prompt GEMM with the clamped squared ReLU in its store (`fitq_linear_relu2c`, Mistral 5 Flash only) — off by default, outputs unchanged
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.9 — 2026-12-28
- common: `./start.sh download`: a variant from its own repository into the folder named after the default weights' repository stops; bench_lite's decode items use a fixed prompt a task; FITQ unit tests at Mistral 5 Flash's shapes — outputs unchanged
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.8 — 2026-12-28
- common: common FITQ: fused SwiGLU prompt GEMM (fitq_glu_n) and FitqModel::pf_res — off by default
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.7 — 2026-12-28
- common: FITQ dense library: codes fq2p5 … fq5p5, any input width, A16 decode and A8 prompt-chunk forms, FitqModel::a8_xr — all off by default, outputs unchanged
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.6 — 2026-12-27
- common: server.slots default 4 → 8 (engines that set their own keep it)
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.5 — 2026-12-26
- common: scheduler: an engine's last_ckpt reads the last prompt piece and its planned checkpoint as one step (DeepSeek-V4.1 only; other engines unchanged)
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.4 — 2026-12-26
- common: test_exl3d compares against the EXL3 dense library of the previous common tag (no dependency on a stopped engine); outputs unchanged
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.3 — 2026-12-26
- common: library additions for the Hy4.1 engine (INT4 W4A8 experts, e8 re-round FP8 GEMM, 12-bit linear prefill/glu/bias/f32, vit head_dim 72), all default off; chat template path read at call time
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.2 — 2026-12-25
- TP1: DFlash-2's own round-cost table at world 1 (`server/model.py` `DFL_VERIFY_MS_W` / `DFL_REST_MS_W`; one GB10 alone, DFlash-2 every round with all 15 drafts verified: the verify step 29.73 → 48.98 ms at 1 … 16 rows for one sequence, 36.80 → 81.26 ms at 1 … 16 rows a sequence for four, the rest of a round 4.32 / 7.29 ms) in place of TP2's — DFlash-2's verify lengths and the round chooser at TP1 now weigh its own costs. Against the MTP alone on the same replies (one GB10, the round profiler at 8K, the served sampling, 288 / 144 rounds an arm; 1 / 4 at once): prose −2.5 % / +1.9 %, code +9.1 % / +16.0 %, Korean prose +6.0 % / −2.6 % — every cell within one standard error of the MTP or above it (the MTP against itself −4 … +6 %), so DFlash-2 and the chooser stay on at TP1
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.1 — 2026-12-25
- common: public text: no references to the project owner in comments and docs; check_public rejects them
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.0 — 2026-12-25
- drafting, a second drafter (P3301 `dflash2`, default on): tlwu's DFlash-2 for this model (`tlwu/NemoChonk-Nano-95B-A7B-DFlash2` @ `9ab9d4aa`, BF16 1.1 GB; 5 Qwen3-style layers with grouped dynamic convs, a block of 16 rows — the last token and 15 mask rows, causal inside the block, a 2,048-position window — and a low-rank selector walking the target head's top 32: up to 15 drafts in one forward) beside the MTP, on the common drafter library at SpecForge's rounding points (`model/dflash.{h,cc}`; reference `tools/ref/dfl2_ref.py`); its context the target's normalized mixer inputs of sublayers 5 / 21 / 39 / 57 and the final readout, its K / V rows written in every step; its linears at 4 bits made at load by `kernels/linear`'s NVFP4 rule (W4A16, drafts only); its own round-cost table (`model/dfl_len.h`; verify steps measured at TP2 at 1, 4 and 16 sequences — at TP1 the chooser weighs both drafters on TP2's tables, one basis). Checked at world 1 (`engine/tests/test_dfl2.py`): the 4-bit bytes equal the reference rule's, the final rows within 7.4–8.7e-3 of the reference forward, the drafts the reference's walk; greedy replies the same tokens with the MTP, with DFlash-2 and with the chooser
- the round's drafter (P3341 `dfl_pick`, default on; `model/dfl_pick.cc`): per sequence, decayed windows (31/32) of each drafter's rounds — tokens, their spread, verify rows; a reply starts on the MTP, DFlash-2 is probed after 8 rounds and then every 32 … 128, and the round's sequences move to the other drafter only right after its probe, when its expected tokens per ms of the whole round (the verify by its rows from the round-cost tables, plus that drafter's forward) lead by 2 % plus 1.5 standard errors (back to the MTP: 0.5); the MTP takes a DFlash-2 round's kept rows at the next step, so both stay current. Against the MTP alone on the same replies (TP2, round profiler, 8 turns; 1 / 4 at once): 8K prose −1.0 % / +3.3 %, code +9.5 % / −1.2 %, Korean prose +23.5 % / +16.1 %; 128K prose −3.4 % / +9.5 %, code +20.8 % / +47.6 % (each within one standard error of the MTP or above it; the same arm against itself moves −13 … +9 %)
- P3342 `dfl_conf32` (default on): a greedy sequence's draft probabilities (the length rule's input) from the walk row's softmax over its 32 candidates in one warp instead of the full 262,144-entry row — the same value, greedy DFlash-2 replies 92.4 → 96.0 and 104.8 → 109.0 tok/s
- the MTP's round-cost table measured again after P2728 (TP2 and TP1, 1 and 4 sequences): its verify lengths follow the faster verify step
- server: the drafter's two files are `server/model.py` `EXTRA_FILES` — fetched by `./start.sh download` beside the checkpoint (`../NemoChonk-Nano-95B-A7B-DFlash2-tlwu/`, sha256 checked, on every node), `paths.dflash2` / `paths.dflash2_config` to put them elsewhere, mounted read-only at `/dflash2`; a node without them: `./start.sh check` says `[check] drafter · … missing on <node> → the MTP alone` and the server starts with patch `dflash2` off (`3 drafts a round`); `[serve]` says `15 drafts a round` with it
- memory: DFlash-2 0.7 GiB a node at TP2 (weights 0.40, buffers 0.31) and 0.8 at TP1, its ring a fixed 2,176 rows a slot (5.6 MB a slot a node, 11 MB at TP1) outside the pool; TP2 56 GiB ≈ 19.96M tokens, 18.4 GiB left on the head at ready; TP1 31 GiB ≈ 5.55M tokens, 17.2 GiB left
- speed (`server/bench_lite.py --std`, one pair (C–D) and one Spark (C) alone, 2026-12-25): decode at 8K, effort max, 1 agent / 4 at once (total) — TP2 code 95.5 / 265.6, JSON 84.9 / 267.5, prose 77.8 / 219.1 tok/s (1.1.7: 93.8 / 260.3, 89.1 / 250.9, 73.9 / 214.9); TP1 code 55.7 / 160.3, JSON 61.5 / 164.4, prose 57.1 / 141.4 (59.5 / 163.0, 53.5 / 153.4, 46.8 / 133.8) — one sampled reply each, not an A/B; prefill unchanged (TP2 16K 7,666 tok/s (median of 3), 32K 7,962, 64K 8,000, 128K 7,667; TP1 5,057 / 5,232 / 5,210 / 5,055)
- serving checked (TP2 on C–D): `checks/server_check.py` smoke, tools, thinking — every line but the thinking-off answer check (the model's own sample at the check's seed, as in 1.0.0); TP1 smoke, and TP1 smoke with the drafter's files missing (the MTP alone)
- common: the drafter library (`core/drafter`, `kernels/dsk`) takes a 32-candidate selector and attention parts of up to 128 rows a KV head, and `Switches::conf32` (default off); `tools/lib_check.py` family `dsk` (96 of 96 cases the same bits as common-1.6.35, both patch states), `tools/common_check.sh` runs it; the other engines unchanged (Muse Glimmer's stage hashes at world 1 identical to `golden-tp1.json`, its drafts included)
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.8 — 2026-12-25
- common: DSV4.1: prompt-end checkpoints saved inside the prefill step (8K cold first token 2.72 → 2.52 s, SMB C4 37.4 → 34.1 s; same bits)
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.7 — 2026-12-25
- decode, the routed experts' down projection (P2728 `moe_w2_skip`, default on): w2 stored a neuron at a time (64-byte units, the same bytes, one copy) and a neuron whose ReLU² output is 0 for every row the expert takes in the step is not read — 79–87 % of them in real decode; the same bits (prefill reads the new layout with the base's sums, not slower); a verify step at TP2 22.88 → 20.87 ms (one agent) and 36.26 → 30.40 ms (four at once), at TP1 38.45 → 34.78 and 58.70 → 49.03 ms
- speed (`server/bench_lite.py --std`, one pair and one Spark alone, 2026-12-25): decode code at TP2 93.8 tok/s one agent · 260.3 four at once (1.1.5: 90.0 · 233.6), at TP1 59.5 · 163.0 (50.9 · 140.5); prefill unchanged (TP2 64K 8,007 tok/s, TP1 5,210)
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.6 — 2026-12-25
- common: 12-25 prefill work: fp32 reduce-scatter, the mHC library's fp32 input, the EXL3 prefill rule at more shapes, grouped prompt calls — all off by default, outputs unchanged; with common 1.6.31–1.6.32 (FITQ library, vision split, ablit hooks — unused unless the engine names them)
- image `m5n-plus:24dbfe0c` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.5 — 2026-12-24
- prefill, the DeltaProduct core in the official arithmetic (P2966 `gdp_pf_chunk`, default on): cuDNN Frost's chunked form, the fork's Blackwell server prefill (64-update chunks and 64-token blocks, bf16 q̂ / k̂ / M / T⁻¹ / A / S / Y / U operands with fp32 sums and state; the common `kernels/delta/delta_pfc.cuh` on mma.sync, a head on four CTAs) in place of the fp32 recurrence form — the prefill logits change (decode, verify and drafts keep the fp32 recurrence), the reference forward follows it (`--gdp-pf frost`); the chunk grid starts at the sequence's position 0, so prefill cuts and prefix checkpoints sit on a 64-token grid (`CKPT_ALIGN` 64; a restored prefix runs the chunks a fresh read runs); the stage hashes in `golden/golden.json` and `golden-tp1.json` are made again with it, the correctness gate judges prefill by the KL against its own last verified gate
- prefill speed, the same bits: P2981 `moe_pf_dn` (the routed experts' down tile sums the rows in its epilogue), P2975 `idx_pf_csel2` (the indexer's top-2048 select over a sampled bound, `kernels/idxsel`), P2992 `dsa_pf_xchg` (the DSA attention's partials as a row exchange, half the bytes on the link); at TP2 the 8,192-row prefill chunk at a prompt's start 964 → 934 ms (with P2966), the chunk at position 131,072 1,052 ms
- speed (`server/bench_lite.py --std`, one pair and one Spark alone, 2026-12-24): prefill of a cold prompt at TP2 16K 7,608 tok/s (median of 3), 32K 7,929, 64K 8,070, 128K 7,932 (16.4 s; measured again the same day: the first sample had a ~2.4 s stall mid-fill); at TP1 5,100 / 5,203 / 5,234 / 5,084 (128K 25.6 s) — 1.1.4's (1.1.0's) TP2 6,921 / 6,807 / 7,075 / 6,934 and TP1 4,597 / 4,662 / 4,560 / 4,521; decode at 8K, effort max, 1 agent / 4 at once (total): TP2 code 90.0 / 233.6, JSON 84.0 / 208.4, prose 70.2 / 188.4 tok/s; TP1 code 50.9 / 140.5, JSON 49.5 / 126.3, prose 46.6 / 115.9 (decode is not changed by this version: the figures move with the drafts' acceptance)
- image `m5n-plus:24dbfe0c` (the same image as 1.1.4)

## 1.1.4 — 2026-12-23
- tool calls under a grammar (P808 `tool_grammar`, xgrammar 0.2.9 as vLLM): the calls in the encoder's own spelling — `[TOOL_CALLS]` name `[ARGS]` JSON, then `</s>`, `[TOOL_CALLS]` and `[ARGS]` the token ids — `tool_choice` required / named from the forced opening on (the tool's parameters schema: its properties in order, the required ones present, types, `enum`, `pattern`, `$defs`), `auto` from the `[TOOL_CALLS]` the model writes to the reply's end (a declared tool, the arguments any JSON object; the schema too when the tool says `strict: true`); drafts stay on (the masks go on the verify rows); a reply cut by `max_tokens` inside a call and streamed calls as in 1.1.3
- tool-call edges (12-23: the fork's rule first, a common rule only where the fork would run a broken call or fail the request): a reply whose end token comes inside a call (a string, an object or an array of its arguments still open) gives no calls and the text before them, finish `stop`, as a cut by `max_tokens` (was: the cut text as the call's arguments); a call whose arguments are not one JSON object (text that is no JSON, a list, a number, `NaN`) gives no calls — the calls' text as written (`[TOOL_CALLS]name[ARGS]…`) goes to content, finish `stop` (was: the text as the arguments, which a client could not parse); undeclared and empty tool names stay as the fork returns them; a history call whose arguments are not a JSON object is rendered as before (mistral_common's form) with a warning; P808: a tool schema with loose type names (`int`, `bool`, …) takes vLLM's aliases, and one the grammar cannot compile leaves that tool unconstrained with a warning instead of a 400 (`chat.tool_std`)
- image `m5n-plus:24dbfe0c` (xgrammar 0.2.9 + transformers 5.17.0, as DeepSeek-V4.1's and Ergo's images; the engine is compiled again at the first start)

## 1.1.3 — 2026-12-23
- common: use cases — the model's known real-use breakages of the reply parser / renderer as data (`server/usecases.json`, run by `server/usecases.py` without a GPU before a release) and `checks/server_check.py --only usecase` (the same by generation); the tool-call grammar's `chat.call_trigger` hook (absent here: unchanged)
- tool calls cut by `max_tokens`: a reply that ends (finish `length`) inside a call — its arguments not yet a whole JSON value, none yet, or a bare `[TOOL_CALLS]` — gives no calls (the calls before it dropped too) and only the text before them, finish staying `length`, as Meta's muse-inference does (was: the fork's rule, the cut call returned with its raw text as arguments); streamed, each call now comes whole in one delta at the reply's end, so no piece of a call that is then cut is ever sent
- image `m5n-plus:4a5ef7fc` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.2 — 2026-12-19
- API: `/v1/completions` prompt log-probabilities in vLLM's two forms, not streamed — `echo` + `logprobs: N` (the prompt's tokens and the reply's first token; `max_tokens` must be 1) and `prompt_logprobs: N` (N ≤ 20) — from the model's own head (lm_head bf16, fp32 logits) over the prompt's rows, TP1 and TP2; requests that do not ask are served as before (the outputs unchanged)

## 1.1.1 — 2026-12-19
- weights: the checkpoint is read by `consolidated.safetensors.index.json` as Mistral's and Hugging Face's loaders do — a sidecar shard the index points keys to replaces them (was: the start stopped on a tensor in two files); the tables of the original checkpoint are unchanged byte for byte, so are the outputs
- the uncensored variant (README, Weights): `tools/ablit.py` makes `<checkpoint>-Uncensored` beside the checkpoint — hard links of its files, OpenUncensored's edited tensors (@ `541ca7db`, 99) as the sidecar `Plus-Ten/Mistral-5-Nano-Uncensored-Sidecar`, the index re-pointed; the original only read
- `./start.sh --ablit` / `./start-tp1.sh --ablit`: the uncensored variant from the command line (a llama-swap entry without its own settings file) — `paths.weights` + `-Uncensored` (README Settings); `--set` still wins; the start stops with the `tools/ablit.py` command when the folder is missing, `./start.sh check` and the start say an `[ablit]` line; without the flag nothing changes

## 1.1.0 — 2026-12-19
- engine: one GB10 (TP1, `cluster.world = 1`) beside two (TP2) — the same build, the world read at start. Every tensor whole on the one GPU: the 24 DeltaProduct heads; the DSA KV rows and index keys of every position (one top-2048 list a row: no threshold agreement, no merge of partials); the routed and shared experts and the dense FFNs with their whole hidden; embedding and head over the whole vocabulary; the vision tower; `mtp_linear` in one GEMM (K 6,144). No collectives and no cable; prefill lanes as at TP2, the sequence-parallel projections (P261) off
- correctness at TP1: the gate against the reference forward (`tools/ref/m5n_ref.py --tp 1`; the short prompt and the 4,293-token document) — the reference's 17 greedy tokens on both, decode logits top-1 1.000, greedy draft rounds equal to plain greedy decoding; the default patch set against its base at world 1, every stage bitwise but the copy round's tokens (the base has no copy rounds: the same greedy stream, split otherwise); its own stage hashes in `golden/golden-tp1.json` (TP1 sums whole what TP2 sums in two partials: its own last bits)
- drafting at TP1: the same rule on a round-cost table measured at world 1 (1, 4 and 16 sequences)
- memory at TP1: the engine ≈ 62.5 GiB of the node (weights 54.5 GiB on the GPU); 8 slots (≈ 71 MiB of DeltaProduct state each) and a KV pool of 31 GiB ≈ 5.57M tokens (5,940 B a token, every position on the one GPU) — `serve.model.toml` `[world.1.server]` — leave 20.9 GiB available at ready; the floors and the start's post-load check as at TP2. An agent-like load (24 conversations, 144 turns, 6.9M prompt tokens, up to 135K a prompt): MemAvailable flat (19.25–19.35 GiB over its last 8 min), 20.1 GiB a minute after it (the idle reclaim gave back 0.82 GiB)
- serving at TP1: `./start-tp1.sh` (= `./start.sh` at world 1; container `m5n-tp1-plus`, logs `.work/results/serve-tp1/`; one `./stop.sh` stops whichever runs) with no worker steps (one container, no link probe, no copies, no RDMA device); `./start.sh check`'s ssh and link lines say "world 1: skip"; worker settings left in `serve.local.toml` are not read; `checks/server_check.py` smoke, api, tools, thinking, media, exact and reuse: every line; needle at 998,936 tokens, the facts at 10 / 50 / 90 % found (305 s); `./stop.sh` leaves nothing
- speed at TP1 (`server/bench_lite.py --std`, one GB10): decode at 8K, effort max, 1 stream / 4 at once (total) — code 55.0 / 136.1, JSON 48.9 / 123.8, prose 43.2 / 113.8 tok/s; prefill of a cold prompt 16K 4,597 tok/s (median of 3), 32K 4,662, 64K 4,560, 128K 4,521 (28.8 s)
- TP2: output unchanged (the default patch set's stage hashes equal `golden/golden.json`, every stage); prefill measured again (`bench_lite --only prefill`, one pair alone, A–B): 16K as 1.0.0's 6,921 tok/s (this run's client median 6,378 swung 18 % on the Mac side while the server's first token was 2.69–2.70 s each time, as in 1.0.0), 32K 6,807, 64K 7,075, 128K 6,934 (18.8 s) — the server's first tokens the same as 1.0.0's
- common: `cluster.world = 1` (one node: no worker, no link, no copies, one container; the worker settings not read) — a new path, world 2 and the other engines unchanged; `serve.model.toml` `[world.<N>.<section>]` for a world's own defaults (none here); model hooks `token_bytes(S)` / `slot_bytes(S)`; the step and concurrency profiles' memory lines for any rank count
- image `m5n-plus:4a5ef7fc` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.1 — 2026-12-19
- common: Server: the start wait no longer takes one lost or hung ssh to the worker for a stopped rank (looks again; a missing container must be seen twice).
- image `m5n-plus:4a5ef7fc` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.0 — 2026-12-19
- engine: Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview` @ 734979ee, 95B, 7B active; the original checkpoint) on two GB10, TP2 — 32 gated DeltaProduct and 8 sparse-attention (DSA) mixers, 28 latent MoE layers (512 routed experts, top 10, and a shared expert) and 4 dense FFNs over a three-stream wide residual, the MTP layer, the vision tower. The DeltaProduct heads 12 a rank; the DSA heads on both ranks with the KV rows and index keys split by position (the ranks agree on each row's top-2048 threshold and merge their attention partials); the routed and shared experts and the dense FFNs by halves of their hidden, router and latent projections on both; embedding and head by vocabulary halves; the vision tower on rank 0
- precision: Mistral's serving path (its vLLM fork `Mistral5-NemoChonk-Preview` @ 16916ca8) — routed experts MXFP4 on MXFP8 activations (W4A8); the DSA, indexer-query, dense, shared-expert and MTP linears MXFP8 W8A8, their BF16 weights rounded once at load by their `qscale_weight` as the fork's load does; the DeltaProduct and latent projections, indexer keys, embedding and vision tower BF16; router and logits fp32; DSA KV and index keys FP8 (528 B / 132 B a token and layer); decode reads the BF16 linears from a lossless 12-bit copy (P4680); no lossy setting
- drafting: the checkpoint's MTP layer applied up to three times a round, each pass with its own KV rows and top-2048 pick, its decode weights at 4 bits (P3320; drafts only); a sequence's drafts verified by their confidence and the round's measured cost at 1, 4 and 16 sequences (P684 / P809 / P3006), one rule at every temperature; block verification; copy drafts of up to 15 tokens (the DeltaProduct records 16 rows) and OpenAI predicted outputs
- memory: 16 slots, KV pool 56 GiB a node ≈ 20M tokens (uncapped ≈ 23M), 1,048,576 tokens a request; the DeltaProduct state fixed at ≈ 35 MiB a slot a rank; step graphs up to 128; floors 3 GiB (new requests wait) and 2 GiB (HTTP 503), checked at start after the pool
- speed, every patch bitwise its base: an 8,192-row prefill chunk at position 0 1,610 → 1,047 ms (among them the DeltaProduct prefill on clusters P2960, the DSA prefill attention P2970, the indexer's threshold agreement P2971, the experts' prefill tile P2980, sequence-parallel lanes P261); at position 122,880 1,580 → 1,216 ms (the indexer's sampled top-2048 bound P2110 / P2113, its stride for 2,048 picks P2972, the 4-head score P2973); a 1-sequence decode round 29.15 → 24.62 ms, 4 sequences 43.43 → 38.65 ms (prose, 8K)
- prompts: the checkpoint 1,024 tokens before a prompt's end is saved inside the prefill step that reads past it (`server.checkpoint_inside` on; the engine call `fill_ckpt`, at a multiple of 64: each DeltaProduct core call split at that row, its state copied between the pieces) instead of ending the step there — a cold prompt's first token (server) 8K 1.35 → 1.25 s, 16K 2.46 → 2.33 s; restored there + the rest: the same first-token logits (sha256) and reply as a cold read, with and without the setting
- chat: `mistral_common` 2.0.0rc1's v15 request conversion, normalizer, validator and encoder ported — the official encoder's ids on every tested conversation (tools, efforts, images, text spelling a control token), the tokenizer from `tekken.json` the same ids on 799K tokens of mixed text; the fork's reasoning and tool-call parser on token ids; efforts none → off (an empty closed `[THINK][/THINK]`, a form the official encoder writes), minimal / low → low, medium / high → high (also when not sent), xhigh / max → max; image pixels as `mistral_common`'s, bit for bit; images in user messages and tool results
- the common layer: a model hook for the chat's own settings (this model's sampling defaults), a prompt-end checkpoint offset for turns that end in an empty thinking block, `tool_choice` forcing for replies that open their own thinking block, this model's shapes in the delta, expert, latent, index-select, vision and wide-residual libraries — the other engines' kernels unchanged (their machine code compared), the new paths off or unused there
- correctness gate: the engine against a reference forward of the fork's arithmetic (`tools/ref/m5n_ref.py`; the fork does not run on GB10) on a short prompt and a 4,293-token document — the same 17 greedy tokens on both, drafts on and off; along the prompt the layer differences grow with depth (MXFP8 requantization and top-10-of-512 routing flip near ties): two of the engine's own kernel paths on the same rows differ from each other as much as from the reference
- golden: the default patch set's stage hashes and its greedy / draft / copy / sampled tokens, with the image, inputs and patch list, in `golden/`; greedy with drafts the same tokens as plain decoding alone, 4 and 16 at once (16 of 16 prompts)
- serving (`./start.sh`, two nodes): `checks/server_check.py` smoke, api, tools, thinking, media, exact (the same tokens alone, at once and again) and reuse, every line but the thinking-off answer check (the model's own sample at the check's seed: greedy and 79 of 80 seeds answer it right); needle at 998,936 tokens, the facts at 10 / 50 / 90 % found (333 s); `./stop.sh` leaves nothing on either node
- image `m5n-plus:4a5ef7fc`
