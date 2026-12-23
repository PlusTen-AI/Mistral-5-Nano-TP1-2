"""MODEL: the model's part of the server process (server/main.py and engine/tests read it; the rest of server/ is
model-independent). A new engine fills in every MODEL: item from its docs/model.md and its engine binding. Import has
no side effects, stdlib only."""

# the banner's engine name
NAME = "Mistral-5-Nano"

# MODEL: the model's positions (config.json max_position_embeddings); server.context must be within it.
MAX_CONTEXT = 1048576

# MODEL: ranks (cluster.world) the engine builds for — init(cfg) fails for any other world (docs/iface.md §3). The
# model's own code (head / vocabulary halves, position owners) is written for these: 2 = the pair (the default), 1 = one
# GB10 with every tensor whole (cluster.world = 1; its own gate and golden — TP1 sums in another order than TP2).
WORLDS = (1, 2)

# MODEL: drafts a round of the model's drafter (its block − 1; vLLM's num_speculative_tokens). 0 = no drafter: the
# server decodes plainly whatever decode.draft says. Every slot verifies up to DRAFTS + 1 rows a round, so the engine
# keeps logits for slots × (DRAFTS + 1) rows. With a drafter the binding has draft_init(kind, args) (after INIT_CALLS).
# A drafter that ends its own chain (a stopping rule): DRAFTS is the chain's most. Optional DRAFTS_RANGE = (lo, hi):
# the count is a setting (serve.model.toml [decode] drafts, default DRAFTS; draft_args(S) reads it from S) within it.
DRAFTS = 3   # the MTP layer applied three times (the card's num_speculative_tokens 3; engine model.h kMtpDrafts)

# MODEL: which drafter (e.g. the checkpoint's MTP layer or a separate block drafter): init's cfg.draft.kind and
# draft_init's kind (server/main.py). "" = the binding's one.
DRAFTER = "mtp"

# MODEL: rows of one sequence in one verify step at most (the engine's per-sequence verify rows, e.g. a recurrent
# layer's verify records): decode.copy_rows must stay within it (at most 64).
VERIFY_ROWS = 16  # the GDP verify records: the last token + 3 drafts, or a P168 copy round's 15 copied tokens (engine
                  # kernels/gdp kGdpRecRows, model.h kMaxSeqRows — Qwen3.8's 16)

# MODEL: the drafter draws its drafts from its own distribution when a sequence samples (T > 0): the engine verifies
# such drafts whole (a verify length chosen from their content would bias them) and a round's cap cuts only the
# emitted tokens (core/spec round).
PROB_DRAFTS = True   # the MTP draws its drafts from its own logits when a sequence samples (GLM-5.3-Flash's frame)

# MODEL: the scheduler cuts prompts (chunk ends, decode_chunk pieces, planned checkpoints, P146's prompt-end
# checkpoint) at multiples of it — the GDP prefill's chunk grid (engine P2966: 64 tokens = 3 chunks of 64 updates on a
# grid from position 0; a cut elsewhere starts a chunk there and changes its bits), so a restored prefix and a fresh
# read run the same chunks.
CKPT_ALIGN = 64

# MODEL: engine binding methods (no arguments) called after eng.init, in this order, before draft_init and the KV pool
# — through the command link on rank 0 (the other ranks replay them); e.g. host-resident tables, a second weight set.
INIT_CALLS = ()


# MODEL: tests (engine/tests: ext.prompts): a file with "prompt_ids" that stands for the test texts when tools/ref's
# prompts.json is missing (e.g. the reference dump's meta.json). "" = none (prompts.json required).
PROMPTS_FALLBACK = ""
# MODEL: tests (engine/tests/conc_prof.py): the stage names (chk points) of the drafter's forward start with one of
# these, and the profile request's thinking decision (the template's top level when on)
DRAFT_PREFIXES = ("mtp.",)  # (model/mtp.cc MTP_CHK: mtp.embed … mtp.c_caches)
CHAT_THINKING = True
# MODEL: tests (engine/tests/patch_screen.py): patches it does not flip in-process — name → why (init: read at the
# engine's start; load: the copy chosen at load is the only one; server: the scheduler's; state: a slot's state) — the
# common ones below, then the model's own. Optional SCREEN_DRAFTS = (d1, d4): drafts a sequence in its c 1 / c 4
# verify steps under the engine's rule (default DRAFTS both).
PATCH_FIXED = {
    "rdma_ar": "init (core/comm: the transport chosen at start)",
    "ar_staging": "init (core/comm: the RDMA staging sized at start)",
    "rdma_ce": "init in effect (kernels/comm/rdma_ar ce_ok: off for the process once a stream is captured)",
    "kv_pool": "init (the pool made at start)",
    "lin12_prefill": "load (the prefill linears' bf16 copy is not uploaded)",
    "copy_draft": "server (scheduler: copy drafts)",
    "tool_grammar": "server (P808: the HTTP front's call grammar, server/grammar.py)",
}


# The drafter rule (12-13; engine model/mtp_len.h, model/mtp.cc): a round's verify rows chosen together, one at a time
# while each raises the round's expected tokens per ms — ms(B sequences, R verify rows) from this round-cost table, a
# draft's value Π q-probabilities of the drafts before it × the measured conditional rate of its index; rounds of one
# sequence draft by P684 / P809's stopping rule with DRAFT_TH (one rule for every temperature: greedy the same values),
# larger rounds draw the whole chain and the table picks its rows. Only the drafts a round verifies change: the tokens
# are plain decoding's (greedy) or the same distribution (sampled).
# The verify step's wall by rows ([width], prose) at B 1, B 4 and B 16 (the served slots) and the rest of a round
# (draft + accept + commit, the mean of prose and code at the serving sampling: B 1 P684's chains, B 4 / B 16 the chains
# P3006 draws) — measured fin-r1 12-18 (C–D, m5n-fin 530cb97 defaults; step_prof --seqs 1,4,16 --ctx 8192 --turns 8,
# thinking on; one load for every B). Before: B 1 / B 4 from int-r05 (18.45 / 20.01 / 21.44 / 22.94 · 24.31 / 28.97 /
# 32.41 / 35.80, rest 3.26 · 5.60) and no B 16 — B > 4 ran on B 4's points extended along their last segment (B 16 R 16
# 35.8 ms, R 64 76.5 ms; measured 40.7 / 68.8). Earlier still (S5a 12-18, 91e3843): verify B 1 22.69 / 24.47 / 25.87 /
# 27.31, B 4 28.59 / 33.10 / 36.26 / 39.99, rest B 1 3.2, B 4 6.26 — int-r06, one load in turns: int's table vs S5a's
# the same rows a round, ms a token within the arms' noise. Rates and thresholds still S5a's (s5a-r1.log, the
# MXFP8 drafter): r_j = a_j / a_{j−1} from the emitted-length histogram of whole chains at B 4 (f3, prose + code:
# 243/210/146/169); th_j = θ / r_j, θ = λ · ΔT = 0.0713 tok/ms (c 1 at the built thresholds) × (1.54 ms a verify row +
# ~1.4 ms a chain step) = 0.21 (core/spec.h).
ROUND_VERIFY_MS = {1: ((1, 18.48), (2, 20.10), (3, 21.22), (4, 22.75)),
                   4: ((4, 23.95), (8, 28.74), (12, 31.58), (16, 34.60)),
                   16: ((16, 40.73), (32, 51.56), (48, 60.08), (64, 68.77))}
ROUND_REST_MS = ((1, 3.13), (4, 5.54), (16, 10.18))
# A world's own round-cost table, the same form ({world: …}; a world without one takes TP2's above and the start line
# says so — verify_note). World 1 (one GB10): measured 12-19 on B (tp1 node stage, step_prof --seqs 1,4,16 --ctx 8192
# --reps 96 --turns 8, prose + code at the serving sampling, the defaults; results/runs/2026-12-19-engine19/tp1-node/
# eng.log): the verify walls ([width], prose) and the rest of a round (draft + accept + commit, the mean of prose and code)
ROUND_VERIFY_MS_W = {1: {1: ((1, 30.82), (2, 32.97), (3, 35.79), (4, 38.21)),
                         4: ((4, 41.52), (8, 49.52), (12, 56.40), (16, 62.21)),
                         16: ((16, 69.00), (32, 87.98), (48, 101.57), (64, 113.18))}}
ROUND_REST_MS_W = {1: ((1, 5.10), (4, 8.48), (16, 14.26))}
DRAFT_RATES = (0.684, 0.600, 0.537)   # r_1 … r_3
DRAFT_TH = (0.35, 0.39)               # P684 / P809 th[2], th[3]


def _world(S):
    """the served world: S's cluster.world; S None (tests): the run's (XX_WORLD, else 2 — engine/tests/ext.py run_world)"""
    if S is not None:
        return int(S["cluster"]["world"])
    import os
    import names  # (server/names.py, stdlib only: the environment prefix)
    return int(os.environ.get(names.env("WORLD")) or 2)


def draft_args(S):
    """MODEL: draft_init's args (docs/iface.md §1.2; engine/tests/bind/engine.cpp): round_cost (ms by B = 1 … slots and
    R = 0 … rmax verify rows, flattened — server/dspark_cost.py over the tables above: the world's own when it has one,
    ROUND_VERIFY_MS_W), rmax, rate (r_1 …), th (drafts 2 …). S None (tests): the serving defaults' slots (serve.toml <
    serve.model.toml) — the tests run the served rule."""
    import dspark_cost  # (common server/, stdlib only)
    w = _world(S)
    if S is None:  # (the run's world's defaults: serve.model.toml [world.<N>] tables when it has them)
        import settings  # (server/settings.py, stdlib only)
        S = settings.defaults(world=w)[0]
    slots = int(S["server"]["slots"])
    rmax = dspark_cost.rmax_of(slots, DRAFTS)
    vm, rm = ROUND_VERIFY_MS_W.get(w, ROUND_VERIFY_MS), ROUND_REST_MS_W.get(w, ROUND_REST_MS)
    return {"round_cost": dspark_cost.round_cost(slots, rmax, vm, rm), "rmax": rmax,
            "rate": list(DRAFT_RATES), "th": list(DRAFT_TH)}


def verify_note(S):
    """the start line's words for how a round's drafts are verified"""
    w = _world(S)
    own = w == 2 or w in ROUND_VERIFY_MS_W
    return "verify lengths by the round-cost table (drafter rule 12-13" + ("" if own else
                                                                          f"; world {w}: TP2's table, its own not measured") + ")"


def init_extra(S):
    """init's cfg.extra: serve.model.toml [model] graph_cap (step graphs kept, the bound on graph memory after start) and
    idx_ws_mib (the indexer's select workspace). S None (tests): serve.model.toml's defaults."""
    if S is None:
        import settings  # (server/settings.py, stdlib only)
        S = settings.defaults()[0]
    m = S.get("model", {})
    return {"graph_cap": int(m.get("graph_cap", 128)), "idx_ws_mib": int(m.get("idx_ws_mib", 512))}


# MODEL: memory per rank (the start check in main.py; tests/mem_report.py groups the weights by MEM_GROUPS).
ENGINE_GIB = 34.1    # rank 0 at a 4096-row chunk, 1M context: the S3 gate's MemAvailable drop at start (12-18: rank 0
                     # 115.09 → 79.71 = 35.38 GiB, rank 1 32.82 — chunk 8192, 512 logit rows, 2 slots, MTP on, pool
                     # 0.10 GiB) less the 512 logit rows' 0.73 GiB and the pool, 4 slots' GDP state, the 8192-row
                     # buffers' half (−1.12), the vision call buffers not in donors (+0.28), the 1M indexer workspace
                     # (+0.35); rank 1 2.9 less (no tower)
CHUNK_GIB = 1.1      # per 4096 chunk rows above 4096: step buffers 0.92 (measured 1.83 GiB at 8192 rows without the
                     # logit rows) + MoE scratch 0.2
# growing caches a token on one rank: 8 DSA layers + the MTP layer × (528 B KV row + 132 B indexer key), split by
# position (world 2: each rank half; world 1: every position on the one rank) — {world: bytes} (settings.per_world)
TOKEN_BYTES = {2: 9 * (528 + 132) / 2, 1: 9 * (528 + 132)}
# a slot's GDP state on one rank (32 layers): S + conv 443,904 B and the verify records 16 × 44,592 B a layer at 12 heads
# a rank — made at start for every slot (kernels/gdp gdp_state_bytes / gdp_rec_bytes; 35.3 MiB a slot); world 1 holds
# all 24 heads: twice (70.6 MiB a slot)
SLOT_BYTES = {2: 32 * (443904 + 16 * 44592), 1: 2 * 32 * (443904 + 16 * 44592)}
MEM_GROUPS = []     # [(label, (tensor_table block names, ...)), ...]


# MODEL: ./start.sh download <variant> --set paths.weights=<its own folder>: other weight sets — name → (what, pinned
# commit, GiB fetched[, repository]), e.g. quantization branches of paths.weights_repo, or (4th field) another
# repository built on the same checkpoint. Empty = only paths.weights_repo @ weights_revision. (server/control.py)
VARIANTS = {}
# MODEL: files that are the same (LFS oid) in the checkpoint and every variant — name → (bytes, sha256), a name may be
# in a subfolder (sub/x.safetensors); hardlinked from a sibling checkpoint folder whose copy has that sha256 instead of
# downloaded again.
SHARED = {}
# MODEL: MemAvailable (GiB) a node needs before a start (./start.sh check): the rank's weights + a working KV pool.
# 0 = not checked.
NEED_MEM_GIB = 0
# MODEL: the checkpoint's weight files, shell globs in its folder (./start.sh: the checkpoint's fingerprint — a shard in
# a subfolder adds its glob, e.g. "tensors/*.safetensors").
WEIGHT_GLOBS = ("*.safetensors",)
# MODEL (optional): the file that marks a checkpoint in its folder and its shard index (./start.sh start / check /
# download, tools/preflight.sh; default Hugging Face's config.json / model.safetensors.index.json) — Mistral's own layout
CKPT_MARKER = "params.json"
CKPT_INDEX = "consolidated.safetensors.index.json"

# ./start.sh --ablit (server/control.py): the uncensored variant — paths.weights = <checkpoint>-Uncensored, the folder
# tools/ablit.py makes beside the checkpoint (README "Weights"); a paths.weights already ending in it stays. → (settings,
# what to do when that folder is missing)
ABLIT_SUFFIX = "-Uncensored"


def ablit_sets(S):
    w = str(S["paths"]["weights"] or "").rstrip("/")
    if not w:
        raise ValueError("--ablit: set paths.weights (the original checkpoint's folder) first")
    src = w[:-len(ABLIT_SUFFIX)] if w.endswith(ABLIT_SUFFIX) else w
    return ([f"paths.weights={src + ABLIT_SUFFIX}"],
            f"make it with `python3 tools/ablit.py {src}` on each node with the checkpoint (README \"Weights\")")


# MODEL (optional): rank 0's server process growth after start beyond rank 1's (GiB) — the post-load check's "rank 0
# server" take (server/main.py; the common default 0.2 is DeepSeek-V4.1's). Measured on C–D 12-18 (results mem.md): the
# rank difference of MemAvailable over its value at ready, at most 0.98 in mem's gate (a 1.05M-token prompt's tokenizing
# high-water — rank 0's peak RSS 0.73 GiB over the moment before it — on top of the first images' and probes' 0.24),
# 0.82 in fin's session; the rank 0 tower's own buffers are in the start's numbers already
RANK0_GIB = 1.0


# world 1 (one GB10), measured 12-19 on B (tp1 node stage, the server at world 1: chunk 8192, 64 logit rows, 16 slots,
# 1M context): MemAvailable 117.46 → 51.63 GiB at ready = 65.83, less the start's pool (592 chunks, 1.16 GiB), the 16
# slots' GDP state (1.10 GiB) and CHUNK_GIB for the rows past 4096 (1.1) = 62.5 (the engine's own sizes gave 61.8:
# weights 54.54 with P4680's copies, MTP 2.11, vision 3.11, buffers)
ENGINE_GIB_W1 = 62.5


def engine_gib(chunk, rank=0, world=2):
    """GiB one rank takes before its caches at a prefill chunk of `chunk` rows (world 2: rank 1 holds no vision tower;
    world 1: the one rank holds every tensor — ENGINE_GIB_W1)."""
    base = ENGINE_GIB_W1 if world == 1 else ENGINE_GIB - (2.9 if rank else 0.0)
    return base + max(0, chunk - 4096) * CHUNK_GIB / 4096


# MODEL: checks/server_check.py — the media the model reads ("image", "video"; () = text only) and the prompt rows of
# its 448×224 test image (0 = not checked); the chat template's own ways to turn thinking off as (case name, request
# fields); the rows of the first turn's prompt a next turn may read again (1: the template renders the earlier reply
# otherwise than generated, e.g. with an empty think block; 0: it keeps the reply as generated)
MEDIA = ("image",)  # stills (Pixtral tower; server/media.py)
IMAGE_ROWS = 136   # 448×224 → 16 × 8 tokens of 28 px: ([IMG] × 16 + [IMG_BREAK]) × 8, the last [IMG_END]
# MODEL (optional, a model with media): MAX_MEDIA_TOKENS = n — the default of server.max_media_tokens, a request's image
# / video tokens at most (the decoded media the server holds until they are fed); none = no cap (vLLM has none)
THINK_OFF = ()     # the encoder has no off form of its own (efforts low / high / max; the server's off: chat_model.py)
REUSE_SHORT = 0    # no generation prompt: the first prompt ends at [/INST] and a next turn holds all of it
# the tokens a plain answer generates beside its text and its end token, hidden by the parser (usage counts them, as
# vLLM): 0 when the generation prompt opens the answer
ANSWER_FRAME = 0
