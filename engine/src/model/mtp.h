// mtp.h — the MTP drafter of Mistral 5 Nano on this rank (TP2): checkpoint `mtp_*` (docs/model.md "MTP drafter";
// Mistral's vLLM fork @16916ca8 vllm/models/mistral/mistral_large5/nvidia/mtp.py; the reference tools/ref/m5n_ref.py
// Ref.mtp). Its drafts only propose — the target verifies (core/spec) — so its formats are ours to pick; the math is
// the fork's. One layer (DSA + shortcut latent MoE), applied `ndraft` times (params.json mtp.depth 3, the card's
// num_speculative_tokens 3). Per row (its position p = the hidden's position), single residual stream, no rope:
//   e  = embed(x_{p+1})  (an image token: the vision tower's row)          the target's vocabulary-split table
//   u  = mtp_linear([rms(e; norm_e) ‖ rms(h_p; norm_h)])                   MXFP8 W8A8 → bf16
//   a  = rms(u; attention_norm)
//   att = DSA(a)   own FP8 KV rows (528 B) + own indexer keys (132 B), top 2048, every step writes its row
//   r  = bf16(att + u);  nf = rms(r; ffn_norm)                             (the fused add + norm: the sum rounded first)
//   c  = rms(u; shortcut_moe_pre_norm)                                     (the shortcut reads the layer's input u)
//   routed = MoE(c)  router fp32 → top 10 → down → experts W4A8 → [AR] → RMSNorm768 → up   (kernels/moe)
//   shared = w2 · relu2(w1 · nf)                                           MXFP8 W8A8
//   g  = rms(bf16(bf16(routed + shared) + r); mtp_norm)                    → the next step's h and the logits input
//   logits = head(g)    the target's lm_head (bf16, fp32 logits) or a draft-only NVFP4 copy (MtpCfg::head)
// rms = vLLM's non-fused rms_norm: bf16(bf16(x · rsqrt(mean x² + 1e-5)) · w) (s1.md 3; kernels/mtp/mtp_k.h).
// P3320 mtp_w4 (default on; the drafter at 4 bits): the MXFP8 / bf16 linears above (mtp_linear, wq, wk ‖ wv, wo, wq_b,
// shared w1 / w2, latent down / up) read NVFP4 W4A16 copies made at upload from the stored BF16 — in draft() and the
// decode-time feed; the prompt feed keeps the MXFP8 mtp_linear and wk ‖ wv (mtp.cc). Experts W4A8 MXFP4 as stored;
// indexer wk ‖ weights_proj, router, norms as stored.
// h_p is the target's lm_head input of row p: the readout read + final norm (model.md "Wide residual" final).
//
// Chain (the fork's sequential MTP, m5n_ref.py draft_round): step 0 runs over a sequence's new rows (prefill: the
// prompt rows; decode: the rows a round kept) at their target positions — every row writes the drafter's caches (KV
// row, index key); the last row (position q.pos − 1, next token q.last) gives draft 1. Step k ≥ 1 feeds (d_k, g of step
// k − 1) at position q.pos − 1 + k: it writes its own KV row and key there and selects / attends over positions ≤ its
// own (its own indexer query each step — no index sharing). No rollback: rows are addressed by position, and the next
// round's step 0 rewrites positions from q.pos on before any later row reads them. Only each sequence's last step-0
// row runs the rest of the layer (the other rows' outputs are never read; row-wise kernels: the same values).
//
// What the target gives (S3's binding):
//   · h: its final-norm rows of the step that produced them (prefill chunk / verify), bf16 [rows][ldh]: every row of
//     the step, not only the logit rows.
//   · per sequence the new rows (MtpRows): slot, first position, count, first row in h (rows consecutive), the next
//     tokens, and (rank 0) the image rows of next tokens that are image tokens. After a prefill chunk: feed() (caches
//     only; the prompt's last row, whose next token is the first sampled one, is held — its hidden copied — until the
//     sequence's first draft()). After a round (SpecTarget commit → draft): draft() with the kept rows of the verify
//     (pos0 = p0, n = keep, row = the sequence's first verify row, next = the verified tokens after each kept row but
//     the last: ids[row + 1 … row + keep − 1]; the last row's next token is q.last). n = 0: the held row (the first
//     draft after the prompt). A copy round's commit is the same.
//   · the shared pieces (MtpShared): this rank's tok_embeddings rows (vocabulary half), the target's lm_head half, the
//     PComm, the stream. Caches: declare() before Caches::ready, bind() after; reset(slot) when the slot starts over
//     (with Caches::reset), reset(slot, q) when it takes over another slot's checkpoint at q (Caches::ckpt_share),
//     rewind(slot, q) after a prefix-checkpoint restore. The target's Caches::reserve covers the rows: step 0 writes
//     positions < q.pos (reserved by the step that made them); the chain writes q.pos … q.pos + ndraft − 2, past the
//     verify's reservation — inside the Caches slack (≥ ndraft − 1 positions: Caches(…, slack, …); the constructor's
//     MtpCfg::slack is checked). A sequence whose chain would pass max_pos drafts none (its step-0 rows still written).
//   · core/spec's Spec built with ndraft ≥ MtpCfg::ndraft; SpecTarget::lengths = this drafter's lengths() (the round's
//     verify lengths: model/mtp_len.h).
// What it gives core/spec: q.drafts, q.qp (each draft's own q probability; greedy: its argmax's probability at
// temperature 1 — always, the length rule's input; q.conf empty); temp > 0: the drafts drawn from the draft logits with
// the sequence's temp / top_k / top_p / min_p (sample_rows, seed q.seed, counter = position | nonce << 32 — a per-slot
// draw count ≥ 1), spec.qd[slot] = {prob, t, tp, mp, tk}, spec.qs[slot] = those fp32 logit rows (full vocabulary).
// Draft counts (CLAUDE.md §4 drafter rule, 12-13): P684 spec_adapt (+ P809 spec_greedy: one rule for every temperature) —
// in calls of ≤ spec.rule.solo sequences the chain stops by SpecRule (core/spec.h); larger calls and a sequence's first
// drafts after its prompt draft the whole chain when a cost table is set (set_cost: the verify lengths then come from
// lengths(), the round's real row cost), else rule.fixed — with the table and P3006 mtp_len_cut (not a first draft after
// a prompt) step by step instead: chain step k only while lengths() could verify some sequence's draft k + 1 (the same
// lengths, the steps no round verifies not drawn). Every rank makes the same drafts (same logits rows after the
// gather, same host decisions).
//
// TP2 (tools/tensor_table.py): mtp_linear by input columns — rank 0 the e half, rank 1 the h half → bf16 partials
// all-reduced (the fork's RowParallel input_is_parallel); the embedding vocab half → all-reduce (exact); DSA weights,
// indexer, norms, router, latent down / up replicated; KV rows and keys split by position (kernels/dsa: 256-token pages,
// candidates all-gathered + idx_merge, the attention partials all-gathered + dsa_merge); experts by their hidden →
// the latent partial and the shared expert's partial (w1 rows / w2 columns) in ONE bf16 all-reduce of [768 ‖ 3072] a
// row (elementwise: the same sums as two); lm_head vocab half → the fp32 logit rows all-gathered.
// Collectives a step (both ranks in the same order): embed AR, u AR, [candidates AG], partials AG, MoE AR, logits AG
// ([…]: a row past 2048 positions). feed(): embed AR, u AR.
// tp 1 (one GPU, tools/tensor_table.py --world 1: every tensor whole): mtp_linear [3072, 6144] over [rms(e) ‖ rms(h)]
// at once, the experts' and the shared expert's whole hidden, every KV row / key here (the list is the selection,
// dsa_attn writes o — no partials), the whole vocabulary's embedding and head (logits straight into the rows); no
// gather issued, the all-reduces pass through (core/comm world 1).
#pragma once
#include <cuda_runtime.h>

#include <memory>
#include <string>
#include <vector>

#include "core/cache.h"
#include "core/program.h"  // PComm
#include "core/spec.h"
#include "core/weights.h"
#include "kernels/linear/linear.h"
#include "model/mtp_len.h"

namespace PLUS_NS {

constexpr int kMtpHidden = 3072;  // dim
constexpr int kMtpMaxDraft = 3;   // params.json mtp.depth (the chain it was trained to)
constexpr int kMtpMaxRows = 128;  // step-0 rows of one draft call at most (Σ kept rows: a round's ≤ 4 a sequence, a
                                  // copy round's ≤ 16 — the GDP records)

enum MtpHead : int {
  kMtpHeadTarget = 0,  // the target's lm_head half (bf16, fp32 logits — the official form)
  kMtpHeadNvfp4 = 1,   // a draft-only NVFP4 copy of it (kernels/linear lin_make_nvfp4; 0.21 GiB a rank, tp 1 0.42)
};

struct MtpCfg {
  int rank = 0, tp = 2;        // this rank of the pair (tp 1: one GPU — every tensor whole)
  int slots = 16;              // sequence slots (the target's); ≤ 64 (the NVFP4 head's decode kernel)
  long max_pos = 1 << 20;      // positions a slot holds (the target's context)
  long slack = 256;            // the target Caches' slack positions (≥ ndraft − 1: the chain's rows past q.pos − 1)
  int ndraft = kMtpMaxDraft;   // chain steps (≤ kMtpMaxDraft); Spec's ndraft ≥ it
  int max_rows = kMtpMaxRows;  // step-0 rows a draft() call at most
  int feed_rows = 1024;        // feed(): rows a pass (longer calls run in passes; rows are independent)
  int head = kMtpHeadNvfp4;    // draft logits
  bool t_all = false;          // tests: upload both heads (and P3320's NVFP4 layer copies)
  bool graphs = true;          // draft(): one CUDA graph per shape (GraphCache)
  size_t graph_cap = 64;       // graphs kept (least recently used out)
  // P3306 mtp_lrhead / P3307 dfl_lrhead: the draft head's rank-R factor (tools/draft_lowrank.py; empty: none) — a
  // folder of lr.json, lr_a.bin [vocab][R] and lr_b.bin [R][3072] (bf16); read at upload when given
  std::string lr_dir;           // (the test hook M5N_DRAFT_LR; the server attaches at run time: Mtp::lr_load)
  int lr_rows = 0;             // rows of a head_lr() call at most (the second drafter's 16 · slots)
};

// What the target lends (owned by the model; valid while the drafter lives).
struct MtpShared {
  const bf16* embed = nullptr;        // this rank's tok_embeddings rows [vocab_rows][3072] bf16
  int vocab_off = 0, vocab_rows = 0;  // first id of those rows, how many (131,072; tp 1: 0, 262,144)
  int vocab = 262144;                 // full vocabulary (logit rows after the gather)
  const Lin* head = nullptr;          // this rank's lm_head half (bf16 Lin, rows vocab_off …; lin_forward_f32)
  PComm* comm = nullptr;              // collectives (rank / world from MtpCfg; a one-GPU stand-in in tests)
  cudaStream_t s = nullptr;           // the stream every call runs on (the target's main stream)
};

// One sequence's new rows: positions pos0 … pos0 + n − 1, their hidden at h rows row … row + n − 1.
// next: the token after each row (host). feed(): n tokens, the last may be −1 (not known yet: that row is held);
// draft(): n − 1 tokens (the last row's is q.last), or n = 0 (the held row). e (rank 0, optional: empty = none): per
// row the device bf16 [3072] row that replaces the lookup of next[i] (an image token's vision row) or null.
struct MtpRows {
  int slot = 0, pos0 = 0, n = 0, row = 0;
  std::vector<int> next;
  std::vector<const bf16*> e;
};

class Mtp {
 public:
  Mtp(const MtpCfg& c, const MtpShared& sh);
  ~Mtp();
  Mtp(const Mtp&) = delete;
  Mtp& operator=(const Mtp&) = delete;

  // ---- load ------------------------------------------------------------------------------------------------------
  // the drafter's cache kinds (before Caches::ready): KV rows (528 B a token) and index keys (8448 B a 64-token block),
  // both split by position as the target's DSA layers; the selection and attention workspaces
  void declare(Caches& c);
  // `mtp_*` (+ the draft head copy from output.weight): everything the drafter reads, its own — the target's loader
  // need not read the MTP layer (load.h LoadOpts::mtp false); its routed experts through kernels/moe moe_upload
  void upload(const Weights& W);
  void bind(const Caches& c);  // after Caches::ready: the cache views
  size_t weight_bytes() const;  // device bytes of the drafter's own weights (+ head copy)
  size_t work_bytes() const;    // its activation / logit buffers (+ graphs: not counted)

  // ---- per step ------------------------------------------------------------------------------------------------
  // After a prefill chunk (same stream, before h is overwritten): the drafter's caches for these rows. prefill: the
  // target step's kind (true: a prompt chunk — the prefill GEMM kind).
  void feed(const bf16* h, long ldh, const std::vector<MtpRows>& rows, bool prefill = true);
  // The drafts of every sequence at its anchor (q.last at q.pos): step 0 over rows[b] (or its held row), then the
  // chain. Writes q.drafts, q.qp (q.conf cleared) and, temp > 0, spec.qd / spec.qs. seqs[b] ↔ rows[b] (same slot).
  // ke > 0: the whole chain to ke drafts for every sequence (a test's count).
  void draft(const std::vector<SpecSeq*>& seqs, const bf16* h, long ldh, const std::vector<MtpRows>& rows, Spec& spec,
             int ke = 0);
  // SpecTarget::lengths: the verify lengths of the round (model/mtp_len.h) from the sequences' drafts, q.qp, caps
  std::vector<int> lengths(const std::vector<SpecSeq*>& seqs) const;
  // the cost model of lengths() and of whole chains in calls of more than rule.solo sequences (MODEL: S5's table)
  void set_cost(const MtpCost& c);
  // the slot starts over (with Caches::reset): held row dropped, draw nonce back to 0, positions forgotten — or, q > 0,
  // takes over another slot's checkpoint at q (Caches::ckpt_share)
  void reset(int slot, long q = 0);
  // a prefix checkpoint restored the slot to history q: the drafter's rows ≥ q are gone (a held row is dropped)
  void rewind(int slot, long q);
  // server.checkpoint_resend (Engine::last_load): the slot's prompt row at pos held again with hidden h (device bf16
  // [3072]) — as feed() leaves a prompt's last row whose next token is not known yet
  void hold(int slot, long pos, const bf16* h);
  // the draft graphs (nothing in flight): keep_pinned false every one destroyed, true all but the warm-up's (pin_graphs)
  void drop_graphs(bool keep_pinned = false);
  void pin_graphs();            // the draft graphs held now: the warm-up set drop_graphs(true) keeps
  size_t graphs_held() const;   // draft graphs held
  // the draft-only NVFP4 copy of this rank's lm_head half (null: not made) — the second drafter's head hook (P3301)
  const Lin* head_nvfp4() const;
  // P3307 dfl_lrhead (the second drafter's head hook): out [M][vocab_rows] fp32 = this rank's part of the draft head's
  // shortlist logits — the factor's top lr.json k_dfl / tp of the part, their values from the NVFP4 copy's own rows,
  // every other −inf — on stream s; false (nothing run) when the factor is not loaded, the patch is off or M > lr_rows
  bool head_lr(const bf16* h, int M, float* out, cudaStream_t s);
  int lr_rank() const;          // the factor's rank R (0: none loaded)
  // P3306 / P3307: the factor in dir (tools/draft_lowrank.py's lr.json, lr_a.bin, lr_b.bin) — commit false: its lr.json
  // and file sizes checked; true: read (this rank's rows of A) and used from the next draft call (Engine::draft_lr,
  // server/lrbuild.py; the test hook MtpCfg::lr_dir at load) → "" or why not ("no NVFP4 draft head copy …", "a factor is
  // attached already", a file's problem)
  std::string lr_load(const std::string& dir, bool commit);
  size_t graph_cap() const;     // … at most (MtpCfg::graph_cap)

  // ---- tests -----------------------------------------------------------------------------------------------------
  // The last draft() call's device buffers, step k < ndraft: logits [B][vocab] fp32, and [B][3072] bf16 u, att (the
  // DSA output after wo), r, g
  const float* t_logits(int k) const;
  const bf16* t_u(int k) const;
  const bf16* t_att(int k) const;
  const bf16* t_r(int k) const;
  const bf16* t_g(int k) const;
  void t_eager(bool on);  // force eager draft() (no graph) — the pair test drives two ranks on one GPU
  void t_head(int head);  // switch the draft head (kMtpHeadNvfp4 needs the copy: MtpCfg::head or t_all at upload)
  double t_last_ms() const;

  struct Impl;

 private:
  std::unique_ptr<Impl> p_;
};

// P3306 / P3307's draft states for the factor (server/lrbuild.py at the first start; the test hook M5N_PROF_GDUMP):
// prefix non-empty — the MTP's head inputs and the second drafter's hook rows from now on into rings of cap rows (cap ≤
// 0: as before; the hook's every 4th), written to <prefix>.r<rank>.bin / <prefix>.dfl.r<rank>.bin; "" — off: the rows not
// yet written appended, the rings freed (draft graphs captured meanwhile hold the dump's kernel: drop them).
// mtp_gdump_rows: the rows in both rings (synchronizes the device)
void mtp_gdump(const std::string& prefix, int cap);
long mtp_gdump_rows();

}  // namespace PLUS_NS
