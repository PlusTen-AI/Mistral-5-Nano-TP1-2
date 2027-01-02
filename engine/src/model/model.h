// model.h — Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) on this rank (TP2, one GB10 each), the target model on the
// frame (core/program + core/cache). Math: docs/model.md (Mistral's vLLM fork @16916ca8, the checkpoint's formats with
// native MMA). Load: tools/tensor_table.py + model/load.h. This file: the engine's API; layer.h: the step's buffers;
// layer.cc: the op table; model.cc: the step, caches, speculative target, memory.
//
// The forward (per step, rows m < M of B sequences; 40 blocks of a mixer — GDP (32) or DSA (8) — and at most one FFN —
// dense (4) or MoE (28), docs/model.md "Shapes"; the residual is three bf16 streams S):
//   pre    embed (vocab half + bf16 all-reduce: exact; image rows: the tower's rows on rank 0, zeros on rank 1) → S =
//          [e, e, e] and block 0's reads (kernels/wres wres_step: init + reads in one kernel)
//   GDP    [q k v z d β] = one bf16 GEMM (this rank's 12 heads) → kernels/gdp (conv, l2, gate, 3 Householder updates;
//          verify: recorded rows, commit later) → wo (bf16, input half) → all-reduce
//   DSA    q ‖ k ‖ v MXFP8 W8A8 (every head, replicated; the activation from the read's MXFP8 bytes) → the token's FP8 KV
//          row on its owner rank (256-token pages alternate) · indexer: LayerNorm₃₀₇₂ → wq_b MXFP8, [wk ‖ weights_proj]
//          bf16 → FP8 key on the owner rank, q8 + head weights → this rank's top-2048 of its own tokens → the lists
//          all-gathered → exact merge (identical on both ranks) → sparse MQA (16 heads) over the selected tokens this
//          rank owns → fp32 partials + lse all-gathered → the exact merge → wo MXFP8 (replicated: no all-reduce)
//   write  the mixer's output into S + the FFN's read (its MXFP8 activation) or the next block's reads (one wres_step)
//   dense  w1 MXFP8 (the rank's 6144 rows, clamped ReLU² epilogue) → w2 MXFP8 (its 6144 columns) → all-reduce
//   MoE    routing on the shortcut c (read from S before the mixer: the previous boundary's second read): router fp32
//          GEMM → σ + bias top-10 → down 768 → W4A8 experts (the rank's hidden half: a partial) → all-reduce 768 →
//          RMSNorm₇₆₈ → up 3072 (kernels/moe) · shared expert as dense (2048 a rank) → all-reduce · the write adds
//          routed + shared in fp32 (one rounding). P4670: the latent partial written beside the shared partial and the
//          two all-reduced in one call (the norm + up after it) — the same sums
//   head   the readout read + final norm (h, the drafter's hidden) → lm_head (bf16, vocab half, fp32 logits) of the
//          logit rows → all-gather → [R][262,144] fp32 on both ranks
// All-reduces bf16 (two ranks: order-free). Every kernel deterministic and batch-invariant; a step's kind (decode /
// verify vs prompt chunk) is the caller's flag, never inferred from M.
// World 1 (EngineCfg::world 1 — one GPU, tools/tensor_table.py --world 1: every tensor whole; the same build): the ops
// carry no collectives (a sum of one partial), GDP all 24 heads (gdp.h GdpShape), the experts' / shared / dense hidden
// whole (4096 / 4096 / 12288), embed and lm_head over the whole vocabulary (logits straight into [R][262,144]), DSA:
// every token on the rank — its top-2048 list is the selection (idx_merge of one list) and the attention writes o
// itself (dsa_attn nrank 1: no partials, no merge); the vision tower's rows are the embedding rows (no zeros to add).
#pragma once
#include <array>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/cache.h"
#include "core/comm.h"
#include "core/common.h"
#include "core/kv_pool.h"
#include "core/lanes.h"
#include "core/program.h"
#include "core/spec.h"
#include "core/step.h"
#include "core/weights.h"
#include "kernels/dsa/dsa.h"
#include "kernels/gdp/gdp.h"
#include "kernels/gemm/gemm.h"
#include "kernels/linear/linear.h"
#include "kernels/lp/lp.h"
#include "kernels/lp/tok_lp.h"
#include "kernels/moe/moe.h"
#include "model/load.h"
#include "model/vision.h"

#include "model/mtp.h"
// the drafter is in the build (model/mtp.{h,cc}); a plain switch, not __has_include — a build cache would keep objects
// compiled before the header existed (no dependency on a file that was missing)
#define M5N_MTP 1
// the second drafter (model/dflash.{h,cc}, model/dfl_pick.cc; patch 3301 dflash2, off by default)
#include "model/dfl_len.h"
#include "model/dflash.h"

namespace PLUS_NS {

// rows of one sequence in a verify step: the GDP records (the last token + 3 MTP drafts, or a copy round's 15 tokens)
constexpr int kMaxSeqRows = kGdpRecRows;
static_assert(kMaxSeqRows == 16, "server/model.py VERIFY_ROWS names this value");
constexpr int kMtpDrafts = 3;     // the official num_speculative_tokens (server/model.py DRAFTS)
// P813 spec_tree (model/tree.cc): side chains a tree step holds at most (each a GDP virtual sequence with its own verify
// records: kGdpLayers × kGdpRecRows rows — 21.8 MiB a chain a rank at TP2, 43.6 at world 1) and a tree sequence's rows
// at most (its spine ≤ kMaxSeqRows, side rows after; each chain a path of ≤ kMaxSeqRows rows)
constexpr int kTreeChains = 8;
constexpr int kTreeSeqRows = 32;
constexpr int kTreeSide = 48;  // side candidates a sequence the drafter ranks (core/drafter.h Switches::tree)
// a tree row's path entries at most (its depth + 1 ≤ kMaxSeqRows; kernels/dsa DsaTree path)
constexpr int kTreePath = kMaxSeqRows;
static_assert(kTreePath == kDsaTreePath, "kernels/dsa DsaTree's path entries");
constexpr int kDecMaxRows = 128;  // a decode-kind step's rows (kernels' dec limit)
constexpr int kMaxLanes = 16;
constexpr int kCiMax = 4;     // server.checkpoint_inside: saves inside one step at most (last_ckpts)
constexpr int kCiAlign = 64;  // server.checkpoint_inside: the saved point's multiple (an indexer-key row's tokens)

// one sequence's new rows for the drafter: positions pos0 … pos0 + n − 1, their hidden at rows row … (model/mtp.h's
// MtpRows when the drafter is in the build — GLM-5.3-Flash's form)
#if M5N_MTP
using MtpRowsT = MtpRows;
#else
struct MtpRowsT {
  int slot = 0, pos0 = 0, n = 0, row = 0;
  std::vector<int> next;
};
#endif

// P3341 dfl_pick: per sequence the windows of each drafter's rounds (GLM-5.3-Flash PickN's form, with an evidence rule;
// model/dfl_pick.cc) — d 0 the MTP, 1 DFlash2
struct PickN {
  // start: a reply's first drafter — the MTP (the verified baseline: a switch needs evidence); warm: rounds before the
  // first probe (8: the MTP's window has evidence first); probe / probe_max: a probe's rounds at least / at most (past `probe` only while the probed drafter looks
// ahead but not yet clearly);
  // period … period_max: rounds between probes (a probe not taken doubles it); z: the gap a switch needs in standard
  // errors of the two drafters' tokens-per-ms estimates (DFlash-2's tokens a round are heavy-tailed: 1 … 16), margin: a
  // relative gap on top; decay: a window's weight decay a round of its drafter
  int start = 0, warm = 8, probe = 4, probe_max = 16, period = 32, period_max = 128, up = 2;
  // z_to[d]: the standard errors a switch onto drafter d needs — onto DFlash-2 1.5, back onto the MTP 0.5 (the verified
  // baseline is the cheaper error); var0[d] / k0: a drafter's prior variance of tokens a round (12-25 r1 – r7: the MTP's
  // 1 … 4 tokens ~1.2, DFlash-2's 1 … 16 ~4) weighed as k0 rounds into a window's spread — a short window's spread
  // (2 rounds of 1 token: 0) says nothing
  double margin = 0.02, z_to[2] = {0.5, 1.5}, var0[2] = {1.2, 4.0}, k0 = 8.0, decay = 31.0 / 32.0;
  struct Slot {
    int cur = 0, probing = -1, left = 0, pr = 0, since = 0, per = 32, full_run = 0, last_early = 0;
    bool judge = false;  // a probe just ended — its outcome read at this decision
    bool first = true;   // no probe yet in this reply (the first after `warm` rounds)
    // decayed sums by drafter: rounds, tokens, tokens², verify rows
    double wn[2] = {0, 0}, wt[2] = {0, 0}, wq[2] = {0, 0}, wr[2] = {0, 0};
    long rounds[2] = {0, 0}, probes = 0, takeovers = 0;
  };
  std::vector<Slot> s;
  void init(int slots) { s.assign(size_t(slots), Slot{}); }
  void reset(int slot);
  // a round of the slot drafted by d: emitted tokens, verify rows, full = d's whole chain verified and accepted
  void round(int slot, int d, int emitted, int rows, bool full);
  void probe_start(Slot& q, int d);  // (the probed drafter's old window halved: kept, but the probe weighs)
};

struct EngineCfg {
  std::string model_dir, table;
  int world = 2;  // ranks: 2 the pair (TP2), 1 one GPU (every tensor whole: the table's --world 1)
  int rank = 0;
  std::string head_ip;
  int port = 29611;
  int slots = 4;          // sequences with resident caches
  long ctx = 32768;       // positions a slot holds at most
  int max_rows = 8192;    // rows a step (the prefill chunk)
  int logit_rows = 64;    // rows a step may return logits for (decode / verify)
  bool mtp = false;       // make the drafter (its caches are declared with the target's)
  int ndraft = kMtpDrafts;
  // step graphs kept with P531 graph_cache (least recently used out; serve.model.toml [model] graph_cap): the bound on
  // graph memory after start (a key per rows, sequences, logit rows, kind and 16K position bucket: model.cc pos_bucket)
  int graph_cap = 128;
  // the indexer's select workspace (MiB; a prefill chunk's score passes take what it allows, at least one row)
  size_t idx_ws_mib = 512;
  // the server's memory floors (cfg.extra, server/main.py): the hard floor (server.memory_hard_floor_gib; 0 = none) —
  // below it on any rank no new step graphs (mem_free: GraphCache::hold), and kv_pool_init's post-load check against it
  // with the rank 0 HTTP process's growth and a dip
  double mem_hard_gib = 0, mem_rank0_gib = 0, mem_dip_gib = 0;
};

class Engine {
 public:
  explicit Engine(const EngineCfg& c);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // One step. ids / pos [M] (positions consecutive per sequence, the first at the slot's history), slot [B],
  // seq_start [B + 1] (host). prefill: the step's kind (a prompt chunk) — false for decode-kind rows (decode, a draft
  // source, verify). verify (decode kind, ≤ kMaxSeqRows rows a sequence): the GDP states record the rows instead of
  // advancing (commit() keeps a prefix). Logit rows: every row (all_logits, M ≤ logit_rows), else `rows` (step rows,
  // any order) if not empty, else the last row of each sequence. Returns device fp32 [R][kVocab] on both ranks (valid
  // until the next step).
  // P813 spec_tree (model/tree.cc): tree — a verify step over tree rows (core/spec.h SpecTarget::tree_verify: pos[r]
  // the row's depth position, tr's parents / depths / ancestor bits), its commit tree_commit
  const float* step(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                    const std::vector<int>& seq_start, bool all_logits, const std::vector<int>& rows, bool prefill,
                    bool verify = false, const SpecTree* tree = nullptr);
  void tree_commit(const std::vector<SpecSeq*>& q, const std::vector<int>& keep,
                   const std::vector<std::vector<int>>& path);
  int logit_rows_last() const { return R_; }
  const float* step_logits() const { return LOG_; }
  void put_logits(const float* rows, int R);  // the binding's split step: its logit rows given whole
  // the last verify step: keep[b] of its rows of sequence b (≥ 1) — histories and the GDP records (core/cache.h)
  void commit(const std::vector<int>& slots, const std::vector<int>& keep);
  void reset(int slot);
  long history(int slot) const { return hist_.at(slot); }
  void set_history(int slot, long n);  // tests: rewind the positions (positional caches are rewritten)
  // the round loop's target (core/spec.h): reserve / verify / commit; draft = the drafter's (model/mtp) when attached
  SpecTarget target();
  // the first drafts after a prompt (spec_begin): from each slot's held last prompt row
  void draft_held(const std::vector<SpecSeq*>& q);
  // P146 prefix checkpoints (core/cache.h)
  bool ckpt_on() const { return cache_->ckpt_on(); }
  void ckpt_init(int n) { cache_->ckpt_init(n, s_); }
  bool ckpt_save(int slot, int id);
  long ckpt_restore(int slot, int id);
  long ckpt_share(int dst, int id);
  // [prefix] (tests/bind/disk_bind.h): a reset slot whose caches a disk load filled up to q — what ckpt_share sets
  // beyond the caches (the history, the drafter's held row and its rows' generation, the MTP's books)
  void disk_placed(int dst, long q);
  void ckpt_drop(int id) { last_.erase(id), cache_->ckpt_drop(id); }
  // server.checkpoint_resend (the binding's *opt* last_save / last_load; Mistral 5 Flash's form): right after a LAST
  // step that ended slot's prompt (its last row held for the drafter, no spec_begin yet), its state at the prompt's end
  // L — every cache and state as the step left them: the DSA KV and index keys, the GDP states (no records pending
  // after a prompt step), the MTP's KV and keys, P3301's DFlash-2 rings (Caches ring kind: the whole ring once L ≥ its
  // rows) — into buffer id, and the held row's final-norm hidden (the lm_head's input and the drafter's source, [3072]
  // bf16) on the host beside it → false: buffer id empty (no held row, no pool chunks). last_load: buffer id restored
  // into slot (ckpt_restore), the hidden put back as that LAST step left it — the drafter's held row at L − 1 and logit
  // row 0 from it by the step's head op (lin_forward_f32 on one row; TP2 the vocabulary halves gathered) and its
  // logit_bias / tok_lp tail — so spec_begin(slot, …, lrow 0) draws the first token and drafts (the MTP's from the held
  // row, DFlash-2's from its restored ring) as after the cold read's LAST step → L, or −1 (nothing changed)
  bool last_save(int slot, int id);
  long last_load(int slot, int id);
  long ckpt_pos(int id) const { return cache_->ckpt_pos(id); }
  int ckpt_slot(int id) const { return cache_->ckpt_slot(id); }
  size_t ckpt_need(long q) const { return cache_->ckpt_need(q); }
  size_t ckpt_chunks(int id) const { return cache_->ckpt_chunks(id); }
  // server.checkpoint_inside (the binding's fill_ckpt): the next step — a prompt piece of slot's sequence alone — also
  // saves the slot's state at d = `at` rounded down to kCiAlign into buffer id, when d lies in its rows' positions
  // [max(1, p0), end); ckpt_inside_done() after it: d, or −1 (buffer id empty). kCiAlign 64: the indexer keys — the
  // target's DSA layers' and the drafter's — are one row a 64-token block, and a checkpoint copies a block it ends
  // inside (core/cache.h's open row) when it is taken: at a multiple of 64 there is none to copy before the step wrote
  // it. ckpt_save at d before the step's kernels; then the step writes the state at d into the buffer itself: every GDP
  // layer's core call holding row d − p0 split there (a prompt's rows give the same bits however they are split over
  // calls — gdp.md: cut 100 | 37 | 163 and restored, P2960 too), the GDP state blob (S + conv) copied between the two
  // pieces. Every other cache is one row a position, written by its own row (DSA KV, the indexer keys' per-token
  // entries, the drafter's KV and keys — the drafter feeds each row with the token after it: row d − 1 gets the token
  // at d, as a fill ending at d with next [token at d]): the rows below d stay where they are — the bytes a fill ending
  // at d leaves, so a restore there reads on as the cold read.
  // ckpt_inside_n (the binding's last_ckpts — Mistral 5 Flash's form): the same at several points of one step
  // (ascending, at most kCiMax) — each GDP core call split at every saved row it holds, the state copied at each;
  // ckpt_inside_done_n: each one's d or −1. ckpt_inside(-1, …) clears a request a throw left.
  void ckpt_inside(int slot, long at, int id) {
    ci_req_.clear(), ci_done_.clear();
    if (slot >= 0) ci_req_.push_back(CiReq{slot, at, id});
  }
  void ckpt_inside_n(int slot, const std::vector<long>& at, const std::vector<int>& id);
  long ckpt_inside_done() const { return ci_done_.empty() ? -1 : ci_done_[0]; }
  std::vector<long> ckpt_inside_done_n(size_t n) const {
    std::vector<long> v = ci_done_;
    v.resize(n, -1);
    return v;
  }

  // ---- what the drafter (model/mtp, the mtp stream) reads from the target --------------------------------------------
  // hidden(): the step's final-norm rows [M][3072] bf16 (the readout read + norm: the lm_head input, every row of the
  // step); emb(): the step's input embedding rows [M][3072] bf16 after the all-reduce (image rows: the tower's) — the
  // MTP's e of row p is the embedding of the token at p + 1 (docs/model.md "MTP drafter": image rows take the image
  // embedding); embed / head: this rank's vocabulary half (rows rank · 131,072 …; MtpShared). The MTP layer's weights
  // are the drafter's own load (Mtp::upload). After a plain / prefill step the engine feeds the drafter the step's
  // rows (MtpRows: slot, pos0, n, row, next tokens — the last row's next is the caller's `next` or −1, held); after a
  // verify's commit the kept rows go to the next draft() call (GLM-5.3-Flash's frame).
  const bf16* hidden() const { return HN_; }
  const bf16* emb() const;
  const ModelW& model_w() const { return W_; }
#if M5N_MTP
  Mtp* mtp() { return mtp_; }
#endif
  // ---- the second drafter (patch 3301 dflash2; model/dfl_pick.cc) — nothing below acts while it is not loaded -----
  // both(): DFlash2 loaded beside the MTP. max_drafts(): the drafts a round at most (Spec's ndraft: the q rows' stride)
  bool both() const { return dfl_ != nullptr; }
  Dflash2* dflash() { return dfl_.get(); }
  int max_drafts() const { return dfl_ ? kDflDrafts : c_.ndraft; }
  // draft_init's DFlash2 tables (model/dfl_len.h): dfl — a DFlash2 round's ms (verify + the block) by B and R, and its
  // rates r_1 … r_15; mtp — an MTP round's ms on the same verify points (the chooser's: the MTP's own lengths keep
  // Mtp::set_cost's table)
  // all: (tests — the rates' measurement) every DFlash-2 draft verified (the table and the rule not used)
  void set_dfl_cost(const DflCost& dfl, const DflCost& mtp, bool all = false) {
    dcost_ = dfl, mcost_ = mtp, dall_ = all;
    tree_cost();  // (P813's table from it: model/tree.cc)
  }
  // tests (conc_prof dfl=): −1 the chooser (P3341; off: DFlash2), 0 every round on the MTP, 1 every round on DFlash2
  void dfl_force(int f);
  std::map<std::string, double> pick_stats(bool reset);  // the [pick] counters (binding spec_stats)
  void pick_begin(int slot);  // a new reply in the slot: its chooser windows start over
  void copy_round(int slot);  // a copy round's drafts are no drafter's (not counted)
  const bf16* dfl_taps() const;  // tests: the last step's tap rows [rows][5 · 3072] (null without the drafter)
  Spec* spec = nullptr;  // the round loop the drafter writes q rows into (the binding's)
  std::function<void(const std::vector<SpecSeq*>&)> draft;  // SpecTarget::draft without the drafter (tests)
  bool has_drafter() const;
  const std::vector<int>& last_ids() const { return ids_; }
  const std::vector<int>& last_seq_start() const { return ss_; }
  Comm& comm() { return *comm_; }
  int world() const { return c_.world; }
  PComm& pcomm() { return *pc_; }
  cudaStream_t stream() const { return s_; }
  Caches& caches() { return *cache_; }
  DsaKv dsa_kv(int dsa_layer) const;      // the layer's KV view (kernels/dsa; this rank's pages)
  DsaKeys dsa_keys(int dsa_layer) const;  // the layer's indexer key view
  int rank() const { return c_.rank; }
  const EngineCfg& cfg() const { return c_; }
  // the tokens after each sequence's last row of the next step (−1 / not given = not known yet: the drafter holds the
  // row) — consumed by step()
  std::vector<int> next_after;
  // vision (model/vision.h): this rank's part of the tower (the whole on rank 0, or with P4818 vis_csplit a column half
  // on each rank; null on a rank without one); set_input_embeds: the next step's rows whose input embedding is the
  // given one (prompt rows: image tokens), emb device bf16 [rows][3072] on the rank with the tower's output (rank 0:
  // the staging rows), null on the other (zeros: the all-reduce gives the rows exactly). The next step()
  // only (a prompt step: eager, no lanes, never the decode path's graph).
  Vision* vision() { return vis_.get(); }
  void set_input_embeds(const std::vector<int>& rows, const bf16* emb);

  // the optional iface call prompt_lp (docs/iface.md §1.2; model/lp.cc on kernels/lp): the log-probabilities of the
  // last step's rows row0 … row0 + len(targets) − 1 under the head — every row's final-norm row (HN) is there after
  // any step, so no prompt_lp_next (no prompt step skips rows' work)
  LpOut prompt_lp(int row0, const std::vector<int>& targets, int top);
  // *opt* logit_bias / tok_lp / tok_lp_out (docs/iface.md §1.2; kernels/lp/tok_lp.h, model/lp.cc): the slots' bias
  // entries and kept raw rows on every step's logit rows (step()'s end, after the head's gather — P812's verify parts
  // when it kept them), the drawn tokens' records over the kept rows of the last step (a collective)
  TokLp& tok_lp();
  LpOut tok_lp_rows(const std::vector<int>& rows, const std::vector<int>& targets, int top);

  // ---- tests ------------------------------------------------------------------------------------------------------
  // taps (eager steps only): rows of the step (empty: off) → after each step, per block b the reference's keys
  // (tools/ref/m5n_ref.py): b<b>.mix.in / .mix.out / .ffn.in / .ffn.out / .res, MoE .moe.c / .moe.ids / .moe.w /
  // .moe.lat / .moe.routed / .moe.shared, GDP .gdp.o / .gdp.y (both ranks' heads: a gather — a collective, both ranks
  // call taps()), DSA .dsa.o / .idx.nsel / .idx.topk, and embed / hidden
  void set_taps(const std::vector<int>& rows);
  // tests (step_prof --experts, the verify step's byte floor; Flash's / DSV4.1's form): while on, every main-layer MoE
  // call adds its used experts and their bytes on this rank (moe_count_used) to the block's counters and the step runs
  // without its graph (a captured step has no count launch; the same kernels otherwise). expert_take: per block the mean
  // distinct experts a step since the last take (then reset; a block without MoE: 0); expert_bytes: that take's mean
  // bytes a step per block (this rank's)
  void expert_count(bool on);
  std::vector<double> expert_take(long* steps);
  const std::vector<double>& expert_bytes() const { return ebytes_; }
  struct TapOut {
    std::string name;
    const void* d;
    std::vector<long> shape;  // [rows, …]
    int dtype;                // 0 bf16, 1 fp32, 2 int32
  };
  std::vector<TapOut> taps();  // (a collective when GDP blocks were tapped)
  std::string plan_info(bool full) const { return info_ + (full ? "\n" + desc_ : std::string()); }
  std::string table() const { return prog_.table(); }
  // P125: the pool after the warm-up (free memory less reserve_gib) — chunks; then the post-load check
  size_t kv_pool_init(double reserve_gib, double max_gib);
  void warm();  // the serving shapes' eager runs and graph captures, prompt_lp's tile (kv_pool_init's warm)
  // the warm-up's end (the binding's, after its serving rounds — prompts, first tokens, draft rounds): the step and
  // draft graphs held now are the kept set (an idle mem_reclaim keeps them); rounds_gib: MemAvailable the serving
  // rounds took, draft_made: the draft graphs they captured — rounds_gib ÷ draft_made bounds a draft graph's size from
  // above (the post-load check's draft-graph budget: (cap − kept) × that)
  void warm_end(double rounds_gib, long draft_made);
  std::vector<double> mem_free();    // MemAvailable GiB of every rank (a collective); below the hard floor: no new graphs
  // iface mem_reclaim: the step and draft graphs outside the warm-up set let go (the warm-up's replay on), then also
  // (the binding's: e.g. torch's cached blocks), then the heap's free pages back to the system (malloc_trim — rank 0:
  // the server's Python heap too)
  double mem_reclaim(const std::function<void()>& also = {});
  // P3306 / P3307 (server/lrbuild.py; binding draft_lr): the draft head's factor in dir (tools/draft_lowrank.py) checked
  // on every rank, then attached on every rank or on none → "" or why not ("no drafter", "no factor files", "rank R: no
  // factor files of its own", the MTP's lr_load reason); tag (lr_b.bin's sha256, 24 bits) compared across the ranks
  std::string draft_lr(const std::string& dir, long tag);
  // (binding draft_gdump / draft_gdump_rows: model/mtp.h mtp_gdump — the draft graphs dropped when it starts, so every
  // draft call runs the dump)
  void draft_gdump(const std::string& prefix, int cap);
  size_t kv_free() const { return cache_->free_chunks(); }
  size_t kv_total() const { return cache_->total_chunks(); }
  size_t kv_held(int slot) const { return cache_->held(slot); }
  size_t kv_need(long tokens) const { return cache_->need(tokens); }
  size_t kv_sole(int slot) const { return cache_->sole(slot); }
  size_t kv_shared(long q) const { return cache_->share_maps(q); }
  size_t kv_copies(long q) const { return cache_->share_copies(q); }
  size_t weight_bytes() const { return W_.bytes; }

  struct Bufs;  // layer.h

  // (layer.cc's op lambdas)
  // (ld: the source's row stride in bytes, 0 = row_bytes)
  void tap(const char* name, int block, const void* src, size_t row_bytes, std::vector<long> shape, int dtype,
           cudaStream_t s, size_t ld = 0);
  bool tapping(const PCtx& c) const { return !tap_rows_.empty() && c.lane < 0 && c.sid == 0; }

 private:
  EngineCfg c_;
  // this rank's slices of the split tensors (tools/tensor_table.py: world 2 halves, world 1 whole) — GDP heads, the
  // merged projection's row and the core's (gdp.h gdp_shape), dense / shared expert hidden, vocabulary rows
  int g_heads_ = kGdpH, g_n_ = kGdpN, g_core_ = kGdpCore;
  int ffn_dense_ = kDenseHidden / 2, ffn_shared_ = kSharedHidden / 2, vocab_r_ = kVocabHalf;
  std::unique_ptr<Weights> w_;
  int* agree_buf_ = nullptr;  // P816 (target().agree): [world + 1][n] ints — gathered, then this rank's
  size_t agree_cap_ = 0;
  std::unique_ptr<Comm> comm_;
  std::unique_ptr<PComm> pc_;
  cudaStream_t s_ = nullptr;
  ModelW W_;
  std::unique_ptr<Vision> vis_;
  std::unique_ptr<KvPool> pool_;
  std::unique_ptr<Caches> cache_;
  int k_kv_ = -1, k_keys_ = -1, k_gdp_ = -1, k_idxws_ = -1;
  Program prog_;
  GraphCache graphs_;
  StepInputs si_;
  Lanes lanes_;
  std::vector<DsaKv> kv_;     // per DSA layer (after Caches::ready)
  std::vector<DsaKeys> keys_;
  // workspaces
  GemmWs gws_;
  GemmWs gws_idx_;  // P4806 dsa_idx_side: dsa.iq's on side stream 2 (decode rows; a GEMM's state is its stream's)
  GemmWs gws_sh_;   // P4807 shared_side: sh.w1's on side stream 3 (decode rows)
  MoeScratch* msc_ = nullptr;
  // the expert-count probe (expert_count): [kBlocks][2] (experts, bytes) on the device, the steps counted, the last take
  bool ecount_ = false;
  unsigned long long* ecnt_ = nullptr;
  long esteps_ = 0;
  std::vector<double> ebytes_;
  void* dsa_ws_ = nullptr;
  void* idx_ws_ = nullptr;
  size_t idx_ws_bytes_ = 0;
  std::unique_ptr<Bufs> b_;
  size_t buf_bytes_ = 0;  // the step buffers' device bytes
  bf16* HN_ = nullptr;
  float* LOG_ = nullptr;
  std::unique_ptr<Lp> lp_;  // prompt_lp's pass (made in warm(), before the pool — else at its first call)
  std::unique_ptr<TokLp> tl_;  // logit_bias / tok_lp (made at the first call: nothing on the device until a slot asks)
  void tok_tail();             // step()'s end: tl_'s tail on the step's logit rows (nothing while no slot asks)
  // the drafter
#if M5N_MTP
  Mtp* mtp_ = nullptr;  // (owned)
#endif
  // the second drafter (model/dfl_pick.cc)
  std::unique_ptr<Dflash2> dfl_;
  int k_dfl_ = -1;
  DflCost dcost_, mcost_;
  bool dall_ = false;
  PickN pickn_;
  std::vector<int> dby_;     // per slot: the drafter of its drafts in hand (−1 none / not a drafter's: copy, forced)
  std::vector<char> dforced_;  // per slot: those drafts were forced (dfl_force), not the chooser's
  int dforce_ = -1;
  double dcnt_[6] = {0, 0, 0, 0, 0, 0};  // sequence-rounds, rows, tokens by drafter (MTP, DFlash2)
  StepInputs mi_;            // the step's context rows' metadata: [kDecMaxRows] then [max_rows] (made with dfl_)
  dsk::CtxRow* d_meta_ = nullptr;
  std::vector<dsk::CtxRow> meta_;
  struct Seg {  // the ctx op's pieces: taps rows [row, row + n) with meta rows [meta, meta + n)
    int row, meta, n;
  };
  std::vector<Seg> segs_;
  void dfl_load();
  dsk::Switches dsw() const;
  int pick_round(const std::vector<SpecSeq*>& q);  // the round's drafter (0 MTP, 1 DFlash2)
  int pick_first() const;                           // a reply's first drafts' drafter
  std::vector<int> dfl_len(const std::vector<SpecSeq*>& q) const;
  // ---- P813 spec_tree (model/tree.cc; nothing below runs while the patch is off: no side candidates, no tree step) --
  TreeCost tcost_;           // the tree rows' table (dcost_'s; tree_cost)
  void tree_cost();
  void tree_lengths(const std::vector<SpecSeq*>& q, const std::vector<int>& n) const;  // dfl_len's side / walk rows
  bool tree_ = false;        // this step is a tree verify
  int tbp_ = 0, tvcap_ = 0;  // its GDP virtual sequences (padded) and their rows' bound
  bool tree_made_ = false;
  void tree_alloc();
  void tree_plan(const std::vector<int>& slot, const std::vector<int>& ss, const SpecTree& tr);
  // a tree step's index positions (tree.cc): the first chain at p0 + j; a side row past its parent's index on the rank
  // that owns its depth position p0 + depth (so every token a row sees sits on the rank, and in the order, of the
  // chain of its path — TP2's position split: the attention's partials and their merge are the chain's)
  void tree_index(const std::vector<int>& pos, const std::vector<int>& ss, const SpecTree& tr, std::vector<int>& ipos) const;
  StepInputs ti_;            // the tree step's device arrays (tree_plan; one copy a step)
  int *d_tp0_ = nullptr, *d_tself_ = nullptr, *d_vrow_ = nullptr, *d_vown_ = nullptr, *d_vss_ = nullptr;
  int* d_tpath_ = nullptr;   // [kDecMaxRows][kTreePath] each row's path's index positions (−1 after)
  DsaSeq* d_tdseq_ = nullptr;  // [kDecMaxRows] a tree step's DSA view: each row a sequence of its own at its index
  int *d_vnp_ = nullptr, *d_vn_ = nullptr;
  GdpState** d_vst_ = nullptr;   // [kGdpLayers][tbp_]
  GdpRec** d_vrc_ = nullptr;
  GdpRec* d_trec_tbl_ = nullptr;  // [kGdpLayers][kTreeChains] the side chains' records (in trec_)
  void* trec_ = nullptr;
  uint8_t *tskv_ = nullptr, *tskeys_ = nullptr;  // the side rows of the DSA caches [kDsaLayers][kDecMaxRows]
  int* d_tzero_ = nullptr;   // [kDecMaxRows] zeros (the side rows' slot)
  DsaTree dtree_;            // this step's rows (device arrays) for kernels/dsa
  DsaKv tree_side_kv(int dsa_layer) const;      // the side rows (nrank 1 views: step row m at local m of slot 0)
  DsaKeys tree_side_keys(int dsa_layer) const;
  DsaTreeSide tside_;        // the commit's moves (kernels/dsa dsa_tree_move)
  StepInputs tc_;            // tree_commit's arrays: moves [kDecMaxRows][3], gather rows, the record spans
  // the last tree step: per step row its owner virtual sequence and that sequence's side chain (−1: the slot's own
  // records), the sequences' row starts
  std::vector<int> town_, tchain_, tss_;
  void dfl_commit(const std::vector<SpecSeq*>& q, const std::vector<int>& n, const std::vector<int>& keep);
  void dfl_segs(const std::vector<int>& pos, const std::vector<int>& slot, const std::vector<int>& ss, bool prefill);
  std::vector<MtpRowsT> mrows_;  // the last commit's kept rows (the next draft())
  bool mrows_open_ = false;
  bf16* hold_ = nullptr;         // per slot the held last row's hidden [slots][3072]
  std::vector<long> hold_pos_;   // its position (−1 none)
  // server.checkpoint_resend (last_save): buffer id → (its position L, the held row's hidden bytes) on the host; gone
  // when the buffer is saved over or dropped through this class (ckpt_save, ci_begin, ckpt_drop)
  std::map<int, std::pair<long, std::vector<bf16>>> last_;
  // the step's device inputs (StepInputs blocks)
  int *d_ids_ = nullptr, *d_pos_ = nullptr, *d_rslot_ = nullptr, *d_ss_ = nullptr, *d_lr_ = nullptr, *d_npend_ = nullptr;
  int* d_lss_ = nullptr;                // [kMaxLanes][2] lane seq_start {0, n} + [2][2] checkpoint_inside pieces
  DsaSeq *d_dseq_ = nullptr, *d_ldseq_ = nullptr;  // [slots] / [kMaxLanes]
  GdpState** d_gst_ = nullptr;          // [kGdpLayers][B]: the state of sequence b's slot
  GdpRec** d_grec_ = nullptr;
  GdpState* d_gst_tbl_ = nullptr;       // [kGdpLayers][slots] fixed
  GdpRec* d_grec_tbl_ = nullptr;
  GdpState** d_fst_ = nullptr;          // flush (gdp_commit of pending verify rows): [kGdpLayers · B]
  GdpRec** d_frec_ = nullptr;
  int* d_fn_ = nullptr;
  // the step (host)
  int M_ = 0, B_ = 0, R_ = 0, maxpos_ = 0;
  int* d_iota_ = nullptr;   // [max_rows]: 0, 1, … (layer.cc: the route's rows into / out of RWP by gather_rows)
  bool rwp_step_ = false;   // this step runs the lanes plan with P261 (SP): the route's rows go through RWP
  // this step's TP2 decode layout (run_step; layer.cc): P4940 dsa_wsplit's halves (lay_q_), P4804 moe_rsplit's halves
  // (lay_r_: U's all-reduce rows then carry the rx rows), and P4805's routing path on a side stream (side_step_: a
  // decode plan with sides — the route then runs in moe.pack, the join's plain kernel). Decode-kind steps only (never a
  // prompt step, a lane or a tapped step), so each holds for every call of the step
  bool lay_q_ = false, lay_r_ = false, side_step_ = false;
  // P4945 moe_rcand (with lay_r_): the halves carried as each rank's ten candidates (kernels/moe kRcW rx rows, 64-B
  // records in dsa.ux) instead of its 256 logits — then lay_r_ holds up to kRcandRows rows
  bool lay_c_ = false;
  // P4816 moe_lat_mix (run_step; layer.cc): this decode-kind step runs the routed experts right after the routing (on
  // side stream 1 beside the mixer with P4817) and their latent partial rides the mixer's collective (TP2: a GDP
  // block's U rows then the latent rows [M][768] in its all-reduce, a DSA block's RP slots in dsa.ux's gather; world 1:
  // RP, no collective) — the latent norm + the up's output halves before the FFN all-reduce (TP2). Decode-kind steps of
  // ≤ kLatRows rows only (TP2: P4940's, its gather the DSA blocks' carrier), no taps, P4670 on, P4805 off. lat_g_
  // (P4804 in such a step, ≤ its rows): the router / down halves gathered on main before the route (moe.rx: the mixer's
  // collective comes after the experts' fork) — lat_gc_ with P4945's candidate records
  bool lat_ = false, lat_g_ = false, lat_gc_ = false;
  bool lat_on() const;  // the patch state's part (plans: o.weights, coll.on)
  // P4946 ar_wres / P4947 ar_lnorm (layer.cc ar.mix / ar.ffn / ar.lat): the layer whose boundary step / latent norm the
  // fused all-reduce just ran (wr.attn / wr.ffn / moe.norm then skip their call; −1: none) — set and read while a plan
  // is issued (eager or captured), in table order
  int wf_mix_ = -1, wf_ffn_ = -1, wf_lat_ = -1;
  int wf_route_ = -1;  // P4948 ar_route: the layer whose route ar.mix's kernel just ran (moe.route.x skips)
  // the rows a step takes them at (C–D 12-29 lay p2 / p3, group_prof verify walls): P4940 faster at every width measured
  // (1 … 64 rows: −0.4 … −0.2 ms), P4804 at ≤ 16 rows (−0.1 … −0.2 ms; 32 rows +0.1, 64 rows +0.3: its rx rows grow U's
  // all-reduce with the rows while the weight bytes it saves do not)
  static constexpr int kWsplitRows = 64, kRsplitRows = 16, kRcandRows = 64;
  // P4820 dsa_rsplit (layer.cc; Mistral 5 Flash's form): this step's rows [0, rs_split_) take the DSA row split (a
  // one-sequence prompt step: its rows below kRsMaxPos) — slot rs_slot_ from position rs_p0_; the stages lack the
  // peer's rows from rs_from_ (rs_gather fetches rs_from_ … rs_p0_ − 1 a layer). The stages ([kDsaLayers][kRsStageRows]
  // rows of 528 B): the peer's rows of slot rs_have_slot_ below position rs_have_, valid while its kv_gen_ is rs_have_gen_
  bool rs_on_ = false;
  int rs_split_ = 0, rs_p0_ = 0, rs_slot_ = -1, rs_from_ = 0;
  uint8_t* rs_stage_ = nullptr;
  bool rs_tried_ = false, rs_ok_ = true;
  int rs_have_slot_ = -1;
  long rs_have_ = 0;
  uint64_t rs_have_gen_ = 0;
  std::vector<uint64_t> kv_gen_;  // per slot: bumped when rows below its history may change (reset, set_history, ckpt)
  bool rs_alloc();                // the stages (at init with the patch on, else at the first such step); false: none
  // P4886 dsa_rs_long: the stages' rows a layer (kRsStageRowsHi when made with the patch on, else kRsStageRows) and the
  // split's reach this step (model.cc rs_lim: kRsMaxPosHi with the patch on and the long stages, else kRsMaxPos)
  int rs_stage_rows_ = kRsStageRows;
  int rs_lim() const;
  uint8_t* rs_stage(int di) const { return rs_stage_ + size_t(di) * rs_stage_rows_ * kDsaRow; }
  int rs_gather(int di, bool async, cudaStream_t s);  // dsa.ctx's collective (a ticket, or −1)
  // P4885 dsa_fk (layer.cc dsa.kctx / kstore / sel / merge; Mistral 5 Flash's P1448): a P4882 lanes step (fk_on_)
  // selects each rank's attended rows (rs_rows' part) against every index key of the slot — both ranks' keys of
  // positions below kRsMaxPos in one stage a layer, in token order ([kDsaLayers][kRsMaxPos / 64] blocks of 8448 B: the
  // key cache's block form, one rank's view: token t at block t / 64; Nano 8 layers: 132 MiB) — the global top 2048
  // directly (no threshold exchange, no share records). The stage holds slot fk_have_slot_'s keys below fk_have_ while
  // its kv_gen_ is fk_have_gen_; dsa.kctx fetches fk_from_ … the step's start a layer (fk_gather); each step's rows are
  // written by dsa.kstore. d_fkseq_: the lanes' own-part views
  bool owo_loaded_ = false;  // P4887 gdp_owo: every GDP block's whole wo loaded (load_model with the patch on)
  bool fk_on_ = false, fk_tried_ = false;
  int fk_from_ = 0, fk_have_slot_ = -1;
  long fk_have_ = 0;
  uint64_t fk_have_gen_ = 0;
  uint8_t* fk_stage_ = nullptr;
  DsaSeq* d_fkseq_ = nullptr;
  std::vector<DsaSeq> fkseq_;
  static constexpr long kFkBlockBytes = 64L * kIdxKeyRow, kFkBlocks = kRsMaxPos / 64;
  bool fk_alloc();
  DsaKeys fk_keys(int di) const {
    DsaKeys k;
    k.keys = fk_stage_ + size_t(di) * kFkBlocks * kFkBlockBytes, k.slot_blocks = 0, k.rank = 0, k.nrank = 1;
    return k;
  }
  int fk_gather(int di, bool async, cudaStream_t s);  // dsa.kctx's collective (a ticket, or −1)
  int* d_vrows_ = nullptr;  // vision: the given rows (device [max_rows]), their count, the embeddings
  int nv_ = 0;
  const bf16* vemb_ = nullptr;
  std::vector<int> vrows_;
  bool prefill_ = false, verify_ = false;
  bool vpart_ = false;  // P812 dist_sample: this verify keeps its head rows' vocabulary half (no gather; graph key)
  // P840 cert_head: this verify's head is the certified screen (layer.cc head.screen / head.lm; graph key); cw_ the
  // rows' windows (Spec::cert_w → d_cw_, in si_), d_crm_ every rank's screen maxima [logit_rows][world][4]
  bool vcert_ = false;
  std::vector<float> cw_;
  float *d_cw_ = nullptr, *d_crm_ = nullptr;
  long cert_steps_ = 0, cert_fall_ = 0, cert_kept_ = 0, cert_tiles_ = 0, cert_rows_ = 0;  // M5N_CERT_STAT
  void cert_note();
  float cert_test_win_ = -1.f;  // M5N_CERT_TEST_WIN (tests: verify steps outside the round loop certified with it)
  bool cert_stat_ = false;  // M5N_CERT_STAT: the certified head's running totals, a line every 64 certified verifies
  std::vector<int> ids_, pos_, slot_, ss_, rslot_, lr_, npend_;
  std::vector<DsaSeq> dseq_, ldseq_;
  std::vector<int> lss_, lane_maxpos_;
  std::vector<long> hist_;
  std::vector<int> vslots_, vp0_, vn_;  // the last verify step's sequences (commit)
  // server.checkpoint_inside (ckpt_inside / ckpt_inside_n): the requests for the next step; this step's saves ci_pts_
  // (ascending rows; empty: none) of slot ci_slot_ — buffer id at step row row (> 0), inside the GDP core call of rows
  // [lo, hi) (a lane, else the step). Save i's pieces' seq_start at d_lss_ + 2 · kMaxLanes + 4 i: {0, rows from the
  // call's start or the previous save in it to row} (+ 2: {0, hi − row}, the call's rest after its last save)
  struct CiReq {
    int slot = -1;
    long at = 0;
    int id = -1;
  };
  struct CiPt {
    int id = -1, row = 0, lo = 0, hi = 0;
  };
  std::vector<CiReq> ci_req_;
  std::vector<long> ci_done_;
  std::vector<CiPt> ci_pts_;
  int ci_slot_ = -1;
  void ci_begin(const std::vector<CiReq>& q, const std::vector<int>& pos, const std::vector<int>& slot, bool prefill,
                bool verify);
  bool ci_at(const PCtx& c) const;      // this GDP core call holds a saved row
  void ci_copy(int gdp_layer, int i, cudaStream_t s);  // the slot's live GDP state blob → save i's buffer
  std::string info_, desc_;
  // memory (DeepSeek-V4.1's form): the warm-up's graphs and what they took, the captures logged
  size_t warm_graphs_ = 0;
  double warm_graph_gib_ = 0;
  size_t warm_draft_graphs_ = 0;  // warm_end: the draft graphs kept
  double draft_graph_gib_ = 0;    // … and one's size at most (GiB)
  bool warm_pinned_ = false;      // warm_end ran: mem_reclaim keeps the warm-up's graphs
  long graphs_said_ = 0;
  // taps
  std::vector<int> tap_rows_;
  int* d_tap_rows_ = nullptr;
  int tap_cap_ = 0;
  struct Tap {
    void* d = nullptr;
    size_t row = 0, cap = 0;
    std::vector<long> shape;
    int dtype = 0;
    bool fresh = false;
  };
  std::map<std::string, Tap> taps_;
  void* tap_gather_ = nullptr;  // taps(): the heads' gather [2][rows][1536] bf16 (TP2; world 1 holds every head)
  size_t tap_gather_cap_ = 0;

  void build_program();  // layer.cc
  void alloc_buffers();
  void flush_gdp(const std::vector<int>& slots);  // pending verify rows into the states (gdp_commit)
  void drop_mrows(int slot);
  void run_step();
  double graph_budget_gib() const;
  double draft_budget_gib() const;
  void mtp_after_step(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                      const std::vector<int>& ss, const std::vector<long>& end, bool prefill, bool img);
  void mtp_before_step(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                       const std::vector<int>& ss, bool verify);
};

}  // namespace PLUS_NS
