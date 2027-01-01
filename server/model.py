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


def _patch_on(name, default):
    """a patch's state in this process's XX_PATCHES (its patches.def default unless named there)"""
    import os
    try:
        import names  # (server/names.py, stdlib only)
        key = names.env("PATCHES")
    except Exception:  # noqa: BLE001 (a test that imports this file alone)
        key = "M5N_PATCHES"
    on = default
    for x in os.environ.get(key, "").replace(" ", "").split(","):
        if x in ("+" + name, name):
            on = True
        elif x == "-" + name:
            on = False
    return on


def _dflash2_on():
    """patch 3301 dflash2 (ON by default, 12-25) in this process's XX_PATCHES — the second drafter (engine model/dflash.h:
    tlwu's DFlash-2, a 16-row block = 15 drafts a round) beside the MTP; the launcher sets XX_PATCHES from [patches] and
    adds -dflash2 when the drafter's files are missing on a node (EXTRA_FILES below)"""
    import os
    try:
        import names  # (server/names.py, stdlib only)
        key = names.env("PATCHES")
    except Exception:  # noqa: BLE001 (a test that imports this file alone)
        key = "M5N_PATCHES"
    on = True
    for x in os.environ.get(key, "").replace(" ", "").split(","):
        if x in ("+dflash2", "dflash2"):
            on = True
        elif x == "-dflash2":
            on = False
    return on


if _dflash2_on():
    DRAFTS = 15  # (P3301: the DFlash-2 block's 15 drafts a round — the most any drafter here makes; the MTP keeps 3)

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

# MODEL: a slot whose history ends at its last prompt's end (a request that stopped on its first token: no decode row
# read) is continued in place only at multiples of it; else the slot's checkpoint below restores and the rows from there
# are read again — so the rows run a cold read's chunks: a prompt step that starts inside a GDP chunk (P2966) has the
# same arithmetic but other bits than one read of the same tokens (the chunk's earlier positions neutral). Flash's hook
CONTINUE_ALIGN = CKPT_ALIGN

# MODEL: server.prefill_pack takes only prompts of at most this many tokens into a shared call (0 = no limit): at TP2 a
# one-sequence prompt step attends its DSA rows by the row split (P4820 dsa_rsplit: the official single pass), a step of
# several sequences by the position split (pages of 256 positions a rank: kernels/dsa kDsaPage, two partials folded) —
# the same bits only while every key lies on rank 0 (P4820's gate: prompts ≤ 256 tokens on = off bitwise;
# engine/tests/pack_check.py: 43 / 50 / 256-row prompts packed = alone, 700 / 4,800 printed). World 1 the same limit
# (one constant). The short prompts a burst brings (sparkDash's decode prompts, a chat's first turn) share one step;
# longer ones are read alone
PACK_MAX_POS = 256

# MODEL: a prompt step holding image rows has at most this many rows (the scheduler cuts it at CKPT_ALIGN): such a step
# runs without prefill lanes (engine model.cc: lanes need no image rows — nv_), so every linear takes the whole step and
# lin_forward stops above linear.h kMaxRows 8,192 (the GDP projections, the router) — a serve.local server.chunk above
# 8,192 with an image prompt reached it (Flash #6's case; the engine has no start-time check of the chunk). Nothing
# changes at the default chunk 8,192. Rows keep their bits whatever step they fall in (the GDP chunk grid, P2966)
MEDIA_STEP_ROWS = 8192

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
# 12-25 (m5n-df2): B 1 / B 4 refreshed to the verify step after P2728 moe_w2_skip (1.1.7: the step 2 … 6 ms faster) —
# results/runs/2026-12-25-m5n-w2skip/ms-r1.log, its P2728 arm (A–B, the defaults, step_prof --seqs 1,4 --ctx 8192,
# prose); B 16 still fin-r1's (no measurement after P2728: the table's B 4 … 16 rows interpolate towards it). Before:
# B 1 18.48 / 20.10 / 21.22 / 22.75, B 4 23.95 / 28.74 / 31.58 / 34.60 (fin-r1)
ROUND_VERIFY_MS = {1: ((1, 17.84), (2, 18.83), (3, 20.00), (4, 20.87)),
                   4: ((4, 21.54), (8, 25.09), (12, 27.54), (16, 30.40)),
                   16: ((16, 40.73), (32, 51.56), (48, 60.08), (64, 68.77))}
ROUND_REST_MS = ((1, 3.13), (4, 5.54), (16, 10.18))
# A world's own round-cost table, the same form ({world: …}; a world without one takes TP2's above and the start line
# says so — verify_note). World 1 (one GB10): measured 12-19 on B (tp1 node stage, step_prof --seqs 1,4,16 --ctx 8192
# --reps 96 --turns 8, prose + code at the serving sampling, the defaults; results/runs/2026-12-19-engine19/tp1-node/
# eng.log): the verify walls ([width], prose) and the rest of a round (draft + accept + commit, the mean of prose and code)
# (12-25: B 1 / B 4 after P2728 — ms-r1.log's tp1 P2728 arm, B alone; before 30.82 / 32.97 / 35.79 / 38.21 and 41.52 /
# 49.52 / 56.40 / 62.21; B 16 as before)
ROUND_VERIFY_MS_W = {1: {1: ((1, 29.83), (2, 31.35), (3, 32.85), (4, 34.78)),
                         4: ((4, 35.81), (8, 40.77), (12, 45.04), (16, 49.03)),
                         16: ((16, 69.00), (32, 87.98), (48, 101.57), (64, 113.18))}}
ROUND_REST_MS_W = {1: ((1, 5.10), (4, 8.48), (16, 14.26))}
DRAFT_RATES = (0.684, 0.600, 0.537)   # r_1 … r_3
DRAFT_TH = (0.35, 0.39)               # P684 / P809 th[2], th[3]

# P3301 (the second drafter, off by default): DFlash-2's round-cost table and rates (engine model/dfl_len.h) and the
# chooser's MTP table on the same verify points (P3341, model/dfl_pick.cc). The verify step's wall by rows a sequence
# ([width], prose at 8K, 1 … 16 rows) at B 1 and B 4 — measured r1 12-25 (C–D TP2, the defaults + dflash2; conc_prof
# --seqs 1,4 --ctx 8192: results/runs/2026-12-25-m5n-df2/r1.log); B 16: fin-r1's MTP widths (12-18, before P2728 —
# [estimate] for the rows past them: the table's last segment). The rest of a DFlash-2 round (the block forward + accept
# + commit; the mean of prose / code / Korean prose) at B 1 / B 4 (r1.log: 2.93 / 4.84 ms; past B 4 along that segment
# [estimate]). The rates r_j = a_j / a_{j−1} of the block with all 15 drafts verified (prose + code + Korean prose pooled,
# B 1 + B 4, the serving sampling: r1b.log). The chooser's MTP rounds: these verify points + ROUND_REST_MS (fin-r1).
DFL_VERIFY_MS = {1: ((1, 17.93), (2, 19.26), (3, 20.33), (4, 21.46), (5, 22.60), (6, 23.55), (7, 24.58), (8, 25.47),
                     (9, 26.47), (10, 27.27), (11, 27.99), (12, 28.66), (13, 29.39), (14, 30.13), (15, 30.80), (16, 31.48)),
                 4: ((4, 21.62), (8, 25.23), (12, 28.39), (16, 30.75), (20, 33.46), (24, 35.55), (28, 37.20), (32, 38.77),
                     (36, 42.16), (40, 43.44), (44, 44.80), (48, 46.44), (52, 48.80), (56, 50.08), (60, 51.23), (64, 52.40)),
                 16: ((16, 40.73), (32, 51.56), (48, 60.08), (64, 68.77))}
DFL_REST_MS = ((1, 2.93), (4, 4.84))
# World 1 (one GB10): measured 12-25 on C alone (results/runs/2026-12-25-m5n-tp1/cal.log: r1's form at world 1 — conc_prof
# --seqs 1,4 --ctx 8192 --reps 48, DFlash-2 every round with all 15 drafts verified, the serving sampling): the verify walls
# ([width], prose, 1 … 16 rows a sequence) and the rest of a round (the mean of prose / code / Korean prose: B 1 4.30 / 4.38 /
# 4.29, B 4 7.25 / 7.35 / 7.27); B 16: the MTP's world-1 widths (ROUND_VERIFY_MS_W[1][16], 12-19 — [estimate] past them).
# The chooser's MTP rounds at world 1: these verify points + ROUND_REST_MS_W[1]. The rates stay DFL_RATES (the same
# drafter: this run's pooled 720 sequence-rounds 2.54 tokens a round against r1b's 2.52).
DFL_VERIFY_MS_W = {1: {1: ((1, 29.73), (2, 31.19), (3, 32.40), (4, 34.77), (5, 36.91), (6, 38.25), (7, 39.62), (8, 40.61),
                           (9, 42.24), (10, 43.20), (11, 44.38), (12, 45.38), (13, 46.44), (14, 47.53), (15, 48.17),
                           (16, 48.98)),
                       4: ((4, 36.80), (8, 43.12), (12, 47.55), (16, 51.64), (20, 55.04), (24, 58.03), (28, 60.96),
                           (32, 63.50), (36, 66.82), (40, 69.02), (44, 71.59), (48, 73.60), (52, 76.72), (56, 78.43),
                           (60, 79.85), (64, 81.26)),
                       16: ((16, 69.00), (32, 87.98), (48, 101.57), (64, 113.18))}}
DFL_REST_MS_W = {1: ((1, 4.32), (4, 7.29))}
# r1b (12-25, 720 sequence-rounds, all 15 verified): a_1 … a_8 .628 .357 .201 .122 .078 .050 .033 .025 (2.52 tokens a
# round); r_8 … r_15 pooled (the counts there are a few): 0.60
DFL_RATES = (0.628, 0.569, 0.564, 0.607, 0.636, 0.643, 0.667, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60)


def dfl_args(S, slots, w):
    """draft_init's DFlash-2 args (engine tests/bind/engine.cpp draft_init): dfl_round_cost / dfl_rmax / dfl_rate and the
    chooser's pick_mtp_cost — the verify of a decode-kind step holds at most min(slots × 16, 128) rows"""
    import dspark_cost  # (common server/, stdlib only)
    rmax = min(slots * 16, 128)
    own = w in DFL_VERIFY_MS_W  # (a world without its own DFlash-2 table: TP2's for both drafters — the same basis)
    vm = DFL_VERIFY_MS_W[w] if own else DFL_VERIFY_MS
    dr = DFL_REST_MS_W.get(w, DFL_REST_MS) if own else DFL_REST_MS
    mr = ROUND_REST_MS_W.get(w, ROUND_REST_MS) if own else ROUND_REST_MS
    return {"dfl_round_cost": dspark_cost.round_cost(slots, rmax, vm, dr), "dfl_rmax": rmax,
            "dfl_rate": list(DFL_RATES), "pick_mtp_cost": dspark_cost.round_cost(slots, rmax, vm, mr)}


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
    rmax = dspark_cost.rmax_of(slots, 3)  # (the MTP's own table: its 3 drafts — DRAFTS is 15 with P3301)
    vm, rm = ROUND_VERIFY_MS_W.get(w, ROUND_VERIFY_MS), ROUND_REST_MS_W.get(w, ROUND_REST_MS)
    out = {"round_cost": dspark_cost.round_cost(slots, rmax, vm, rm), "rmax": rmax,
           "rate": list(DRAFT_RATES), "th": list(DRAFT_TH)}
    if _dflash2_on():
        out.update(dfl_args(S, slots, w))
    return out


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


# The second drafter (P3301): tlwu/NemoChonk-Nano-95B-A7B-DFlash2 @ 9ab9d4aa (BF16, 1.12 GB; the engine makes its 4-bit
# form at load), beside the checkpoint folder (paths.dflash2 / paths.dflash2_config override the files). server/control.py:
# fetched with the checkpoint (./start.sh download), sha256-checked, mounted read-only at /dflash2/<file> and named in
# M5N_DFLASH2 / M5N_DFLASH2_CONFIG (engine model/dfl_pick.cc dfl_load); a node without them starts with patch dflash2 off
# (the MTP alone).
DFLASH2 = ("tlwu/NemoChonk-Nano-95B-A7B-DFlash2", "9ab9d4aa5aa89e631f4f2e8b640e96e03943abd6",
           "NemoChonk-Nano-95B-A7B-DFlash2-tlwu")
EXTRA_FILES = (
    {"what": "DFlash-2 drafter", "repo": DFLASH2[0], "rev": DFLASH2[1], "file": "model.safetensors",
     "bytes": 1119685744, "sha256": "928390b772c95b052c76b27d497ac7e5ba568f4556c11dc439517a38f58bcf53",
     "dir": DFLASH2[2], "path_key": "dflash2", "mount": "/dflash2", "env": "DFLASH2", "patch": "dflash2",
     "off": "the MTP alone", "tag": "draft", "check": "drafter",
     "note": "tlwu's DFlash-2 drafter weights, BF16 (4-bit at load)"},
    {"what": "DFlash-2 drafter config", "repo": DFLASH2[0], "rev": DFLASH2[1], "file": "config.json",
     "bytes": 1234, "sha256": "4503db6fc925dc2df52ffd43067e93304b526c1e0c46a9d72ca1ab7c77bba2d3",
     "dir": DFLASH2[2], "path_key": "dflash2_config", "mount": "/dflash2", "env": "DFLASH2_CONFIG", "patch": "dflash2",
     "off": "the MTP alone", "tag": "draft", "check": "drafter",
     "note": "tlwu's DFlash-2 drafter config.json"},
)


# MODEL: memory per rank (the start check in main.py; tests/mem_report.py groups the weights by MEM_GROUPS).
ENGINE_GIB = 34.1 + 0.258 + 0.129 + 0.153  # (+ P4820 dsa_rsplit's TP2 stage, 264 MiB a rank, 12-28 (P4886 off: its 264 MiB more not taken); + P4885 dsa_fk's key stages 132 MiB; + P4887 gdp_owo's whole wo 151 MB + OCX at 4096 rows — on again 2027-01-01, option B) rank 0 at a 4096-row chunk, 1M context: the S3 gate's MemAvailable drop at start (12-18: rank 0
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


# P3301 (the second drafter, on by default): what DFlash-2 adds to a rank [estimate from its load line, r1 – r10: weights
# 0.40 GiB a rank at world 2 (0.55 whole), buffers 0.09, the step's tap rows 30 KiB a row (0.12 GiB at 4096 rows), the
# round loop's q rows for 15 drafts instead of 3 and 128 logit rows: ~0.3] — and to a slot its rings (2176 rows × 512 B ×
# 5 layers a rank at world 2, × 1024 B at world 1)
DFL_GIB = {2: 0.9, 1: 1.1}
# P840 cert_head: the head's INT8 screen (kernels/cert: 1 B + a fp16 scale / 32 a weight + the bound's fp32 a row) —
# 262,144 × 3,072 at world 1 (0.80 GiB)
CERT_GIB = {2: 0.41, 1: 0.81}
CERT_DEFAULT = True  # (patches.def P840's default)
# P4818 vis_csplit (TP2, read at load: the vision tower split by columns over the ranks, model/vision.h): rank 0 holds
# 1.59 GiB of the tower's weights instead of 3.11 (tools/tensor_table.py's d0 halves), rank 1 the other 1.53 and the
# call buffers the donors do not hold (+0.28, as rank 0's) — the engine's own sizes (an estimate until a start measures
# it: the "vision" and "ready · MemAvailable" lines of each rank)
VIS_CSPLIT_GIB = {0: -1.52, 1: 1.53 + 0.28}
VIS_CSPLIT_DEFAULT = True  # (patches.def P4818's default)
DFL_SLOT_BYTES = {2: 5 * 2176 * 512, 1: 5 * 2176 * 1024}
if _dflash2_on():
    SLOT_BYTES = {w: SLOT_BYTES[w] + DFL_SLOT_BYTES[w] for w in SLOT_BYTES}


def engine_gib(chunk, rank=0, world=2):
    """GiB one rank takes before its caches at a prefill chunk of `chunk` rows (world 2: rank 1 holds no vision tower —
    with P4818 vis_csplit a column half on each rank, VIS_CSPLIT_GIB; world 1: the one rank holds every tensor —
    ENGINE_GIB_W1) — with P3301 DFlash-2's share (DFL_GIB)."""
    base = ENGINE_GIB_W1 if world == 1 else ENGINE_GIB - (2.9 if rank else 0.0)
    if world == 2 and _patch_on("vis_csplit", VIS_CSPLIT_DEFAULT):
        base += VIS_CSPLIT_GIB[1 if rank else 0]
    return (base + max(0, chunk - 4096) * CHUNK_GIB / 4096 + (DFL_GIB[1 if world == 1 else 2] if _dflash2_on() else 0.0)
            + (CERT_GIB[1 if world == 1 else 2] if _patch_on("cert_head", CERT_DEFAULT) else 0.0))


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

# [prefix] (server/diskcache.py): the prefill rate a restore from disk is weighed against before the server measured its
# own (a cold prompt's tok/s, TP2 128K, README)
PREFIX_PREFILL_TPS = 7667


# ---- P3306 mtp_lrhead / P3307 dfl_lrhead's draft factor (server/lrbuild.py, common) -----------------------------------
# A rank-256 factor of the MTP's NVFP4 draft head copy (tools/draft_lowrank.py: lr.json, lr_a.bin [262144][256],
# lr_b.bin [256][3072] bf16 — the rrr fit of real draft-head inputs, A bf16, shortlists 2,048 / 256 in 2 slices). The
# first start of a checkpoint: the engine cache (/work/cache/lr/<key>) → attach; else the published one (LR_RELEASE: in
# paths.weights/mistral-5-nano/lr256/ when ./start.sh download put it there, else fetched from the repo at its pinned commit),
# sha256 checked → attach; else made here (lrbuild: the calibration replies with the draft states dumped, then the tool);
# anything failing: one warning, the patches stay off, serving goes on. M5N_LR_NO_FETCH=1 skips the published one (the
# build measured); M5N_DRAFT_LR=<dir> (tests; "off": none) is read at load instead and none of this runs.
LR_PATCH, LR_TAG, LR_HIDDEN = "mtp_lrhead", "P3306", 3072
LR_FILES = ("lr_a.bin", "lr_b.bin")
# the checkpoint's head the published factor was made for (_head_ident of mistralai/NemoChonk-Nano-95B-A7B-Preview @
# 734979ee: its output.weight) — and the factor: (repo, revision, folder, file → (bytes, sha256), that ident); made
# 12-29 on C–D (tools/draft_lr_make.sh: 27,636 MTP + 19,728 hook rows, held-out MTP argmax in the shortlist 0.9993,
# min_p 0.005 mass held 0.9954)
LR_HEAD_IDENT = "b717164cba77897615d6023e4bf1ca6b0a4494acf88d435144474188406b15bc"
LR_RELEASE = ("Plus-Ten/draft-head-factors",
              "4750e4a7dbcf282153c5160cd546ce45b082bd8e", "mistral-5-nano/lr256",
              {"lr.json": (10762, "26f1596672a9d833ef1c478045b4cd8f4a5d4c1e1f803b8c99c7bbc16be7943c"),
               "lr_a.bin": (134217728, "b467733a4b3fa40766403f4d928f452aa2983d595d8ccefcf520921899bcf194"),
               "lr_b.bin": (1572864, "bc376d2edf577c0056972aac780aaf43479ee6b22634d7a79c95e71dc373af49")},
              LR_HEAD_IDENT)
# the self-build's time — the first [lr] line's "about N min" and step 2's ETA: TP2 measured (C–D 12-30 m5n-spd b5, empty
# cache + M5N_LR_NO_FETCH: 83 replies 232 s + the tool 28 s, ready in 269 s); TP1 an estimate (its c 4 rounds ~1.7× TP2's)
LR_BUILD_MIN = {2: 5, 1: 8}
LR_FACTOR_S = 60
_HEAD_ID = {}


def _head_ident(model_dir):
    """the draft head's identity: sha256 of the checkpoint's output.weight entry (dtype, shape, bytes) and its first and
    last 16 MiB — 32 MiB read, not the 1.6 GB (a checkpoint whose head differs differs there)"""
    import hashlib
    import json
    import os
    import struct
    if model_dir in _HEAD_ID:
        return _HEAD_ID[model_dir]
    idx = json.load(open(os.path.join(model_dir, CKPT_INDEX)))["weight_map"]
    fn = os.path.join(model_dir, idx["output.weight"])
    h = hashlib.sha256(b"m5n draft head v1\n")
    with open(fn, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        e = json.loads(f.read(n))["output.weight"]
        o0, o1 = e["data_offsets"]
        h.update(json.dumps([e["dtype"], e["shape"], o1 - o0]).encode())
        k = min(16 << 20, (o1 - o0) // 2)
        for at in (o0, o1 - k):
            f.seek(8 + n + at)
            h.update(f.read(k))
    _HEAD_ID[model_dir] = h.hexdigest()
    return _HEAD_ID[model_dir]


def lr_key(model_dir, rank, world, fmt):
    return f"m5n-lr format {fmt} · head {_head_ident(model_dir)} · rank {rank} world {world}"


def lr_release_ok(model_dir, ident):
    return _head_ident(model_dir) == ident


def lr_tool_args(states):
    """the self-build's tool arguments beside lrbuild's (--rank 256 --states <gd.r<rank>.bin> --holdout 8): the second
    drafter's hook rows dumped beside it, the published factor's method and A form (no search: the time), fewer probes"""
    import os
    b = os.path.basename(states)  # (gd.r<rank>.bin → gd.dfl.r<rank>.bin: model/mtp.cc mtp_gdump's second file)
    d = os.path.join(os.path.dirname(states), "gd.dfl." + b[3:]) if b.startswith("gd.r") else ""
    return (["--dstates", d] if d and os.path.isfile(d) else []) + ["--method", "rrr", "--a-fmt", "bf16",
                                                                    "--probe-rows", "2048"]


def download_extra(S):
    """./start.sh download (server/control.py download_hook): the draft factor (LR_RELEASE) into the checkpoint folder's
    mistral-5-nano/lr256/ → [(repo, revision, file, dest relative to the checkpoint folder, sha256)]"""
    repo, rev, sub, files, _ = LR_RELEASE
    return [(repo, rev, f"{sub}/{f}", f"{sub}/{f}", sha) for f, (_, sha) in files.items()]


class _Eng:
    """wrap's engine: every call forwarded, except draft_init — after it, P3306's factor attached or made
    (server/lrbuild.py), on every rank in step"""

    def __init__(self, eng, rank, S):
        self._eng, self._rank, self._S = eng, rank, S

    def __getattr__(self, name):
        v = getattr(self._eng, name)
        setattr(self, name, v)  # (the next lookup: a plain attribute)
        return v

    def draft_init(self, kind, args):
        import os
        import sys
        f = self._eng.draft_init(kind, args)
        import lrbuild
        main = sys.modules.get("__main__")
        md = getattr(getattr(main, "a", None), "model", None) or \
            "/models/" + os.path.basename(str(self._S["paths"]["weights"]).rstrip("/"))  # (server/main.py --model)
        lrbuild.run(self._eng, self._rank, self._S, md)
        return f


def wrap(eng, rank, S):
    """MODEL (server/main.py): the engine calls of every rank through _Eng (P3306's factor at draft_init)"""
    return _Eng(eng, rank, S)


# MODEL (control.py): rank 0's log lines ./start.sh shows while it waits — the first start's factor (server/lrbuild.py)
START_PROGRESS = r"^(.\[36m)?\[lr\]"
