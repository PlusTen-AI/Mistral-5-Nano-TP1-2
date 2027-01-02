// dsa.h — Mistral 5 Nano's DSA mixer core (the 8 DSA sublayers — `*` of docs/model.md's pattern — and the MTP layer): the
// lightning indexer (key cache, query, top-2048 selection) and the sparse MQA over FP8 [K | V] rows, with the TP2
// position split. Reference (Mistral): Mistral5-NemoChonk-Preview @16916ca8 vllm/models/mistral/mistral_large5/nvidia/
// indexer.py (MistralLarge5Indexer and its two Triton kernels), sparse_mqa.py (MistralSparseMQAAttention,
// SparseMQAImpl), sparse_mqa_fp8_cache.py (the 528-byte row writer), sparse_mqa_triton.py (the FP8 decode kernel, the
// bf16 workspace path of prefills) — docs/model.md "DSA mixer". Not here: the MXFP8 linears (wq 4096, wk 256, wv 256,
// indexer wq_b 512, wo; the MXFP8 linear family), the indexer's bf16 linear [wk 128; weights_proj 4] (kernels/linear),
// the rank exchanges (the model's step: core/comm).
//
// One DSA layer, one step (rows = this step's tokens; a = the mixer input, bf16 [M][3072], the `normed` the fork's
// indexer reads):
//   q, k, v       MXFP8 W8A8 (wq, wk, wv)(a) → bf16 [M][4096] (16 heads × 256), [M][256], [M][256]   (not here)
//   dsa_kv_store  (k, v) → the token's 528-byte row [K e4m3 ×256 | V e4m3 ×256 | 4 fp32 pow2 scales] on its owner rank
//                 (latent/keyfmt.cuh Fp8x128f, floor 0: s = pow2_up(div_full(amax, 448)) a 128-value group)
//   dsa_qnorm     y = bf16(LayerNorm₃₀₇₂(a; q_input_norm w, b, eps 1e-6)) — torch F.layer_norm on bf16 (fp32 math; the
//                 order is ours: two passes, fixed trees), then wq_b(y) MXFP8 W8A8 → iq bf16 [M][512]           (not here)
//   kw            bf16 linear [wk; weights_proj](a) → bf16 [M][132]: ik raw (128) | head weights (4)      (not here)
//   idx_kstore    ik → bf16(LayerNorm₁₂₈(ik; k_norm w, b, 1e-6)) → e4m3 with one pow2 scale (132 B) at the token's
//                 local index on its owner rank (kernels/idxsel/kwrite.cuh: the fork's Triton order)
//   idx_query     iq [M][4][128] → q8 (e4m3, pow2 scale a head) and wq = (w_h · s_q,h) · (128^-½ · 4^-½) fp32 — the q
//                 scale folded into the head weight as the fork does
//   idx_select    this rank's top-2048 of its own tokens j ≤ t: L(t, j) = (T + 0) · s_k,j, T = the quad tree of
//                 w_h · relu(q8_h · k8_j) (kernels/idxsel/score.cuh, 4 heads: one n8 tile) → a list of 2048 candidates
//                 (okey(L), j) sorted by j, unused {0, INT_MAX}; rows with t + 1 ≤ 2048 score nothing (every token)
//   (exchange)    the lists all-gathered: [nrank][M][2048] in rank order (16 KiB a row and rank)
//   idx_merge     the global top min(2048, t + 1) by (okey desc, j asc) → idx [M][2048] tokens ascending, −1 after
//                 the count; cnt [M] — identical on both ranks
//   dsa_attn      per row: o = softmax(q · Kselᵀ / 16) · Vsel over the selected tokens this rank owns (kernels/latent
//                 dec.cuh / pf.cuh with MqaPol: 16 heads one group, QK over dims 0 … 255 of the expanded row, P·V over
//                 256 … 511) → the partial (o / l, lse = m + log2 l base 2) of all 16 heads; nrank 1: o itself
//   (exchange)    the partials (all heads, or the heads the other rank merges)
//   dsa_merge     o = Σ_r 2^(L_r − L) p_r / Σ_r 2^(L_r − L) (core/split.h, rank order, fp32) → bf16 wo input
// Rounding points as the fork: q, k, v, iq, kw bf16; FP8 rows / keys / q8 by the fork's Triton rules (div.full, pow2,
// cvt.rn.satfinite); scores fp32 (e4m3 MMAs, fp32 sums); the attention's scores fp32 in base 2 (· log2 e / 16 as one
// fp32), ex2.approx, bf16(p) · V with fp32 sums, o / l → bf16. Free (our fixed rules): summation orders, the online
// softmax's tiling and chunk fold, ties of the top-k (higher score, then the lower token — the fork leaves them open).
//
// Position split (nrank 2; nrank 1: every token on rank 0): token t lives on rank (t >> 8) % nrank at local index
// ((t >> 8) / nrank) << 8 | (t & 255) — 256-token pages (idxsel PosSplit with the rule's kPage) for both the KV rows and
// the index keys. The indexer weights are replicated (every rank computes q8 / wq for every row); the DSA heads are all
// computed on every rank over its own tokens; the step merges the two partials.
#pragma once
#include <climits>

#include "core/common.h"
#include "kernels/idxsel/idxsel.h"

namespace PLUS_NS {

// ---- shape constants (params.json: hidden 3072, n_heads 16, head_dim 256, n_kv_heads 1; dsa n_heads 4, head_dim
// 128, topk 2048, norm_eps 1e-6, fp8_indexer / fp8_kv_cache true) ----
constexpr int kDsaHid = 3072;       // hidden (the indexer norm's width)
constexpr int kDsaHeads = 16;       // query heads (MQA: one K and one V head)
constexpr int kDsaDim = 256;        // q / k / v head dim (NoPE)
constexpr int kDsaRow = 528;        // KV row bytes: K e4m3 256 | V e4m3 256 | 4 fp32 scales
constexpr int kDsaTop = 2048;       // index_topk (tokens)
constexpr int kDsaLd = 2048;        // idx row stride (int32)
constexpr int kDsaChunk = 128;      // decode: list entries a chunk (part of the bits)
constexpr int kDsaPage = 256;       // tokens a page of the position split (rank interleave unit)
constexpr int kIdxHeads = 4;        // indexer heads
constexpr int kIdxDim = 128;        // indexer head dim
constexpr int kIdxKeyRow = 132;     // e4m3 key + fp32 scale a token
constexpr int kKwLd = 136;  // the model's KW rows: [wk 128 ‖ weights_proj 4] + 4 zero outputs (16-B rows for P4882's gathers)
constexpr float kDsaEps = 1e-6f;    // indexer norm eps (both LayerNorms)

using DsaSeq = idxsel::Seq;  // one sequence's rows in the step: slot, pos0 (context before the step), row0, n
using DsaCand = idxsel::Cand;

// The selection rule (kernels/idxsel): the top 2048 single tokens, lists of 2048, 256-token pages, 4 score heads, no
// tail, rows with t + 1 ≤ 2048 dense (every token 0 … t, no scores), the count written.
struct DsaRule {
  static constexpr int kTop = kDsaTop, kPool = 1, kLd = kDsaLd, kList = kDsaTop, kPage = kDsaPage, kHeads = kIdxHeads;
  static constexpr bool kOwnTail = false, kCountLast = false, kDense = true, kCount = true;
};

// owner rank and local index of token t (both caches)
__host__ __device__ inline int dsa_owner(int t, int nrank) { return idxsel::owner<DsaRule>(t, nrank); }
__host__ __device__ inline int dsa_local(int t, int nrank) { return idxsel::local<DsaRule>(t, nrank); }

// This rank's KV rows of one DSA layer: local token u of slot s at row
//   table ? (table[s·ld_table + (u >> page_shift)] << page_shift) | (u & (2^page_shift − 1)) : s·slot_rows + u
struct DsaKv {
  uint8_t* kv = nullptr;  // rows of kDsaRow bytes (16-byte aligned)
  const int* table = nullptr;
  int ld_table = 0, page_shift = 0;
  long slot_rows = 0;
  int rank = 0, nrank = 2;
};
// This rank's index keys of one DSA layer: slot s's local block j (64 tokens: 64 × 128 e4m3 in MMA order, then 64 fp32
// scales — 8448 B) at keys + (s · slot_blocks + j) · 8448
struct DsaKeys {
  uint8_t* keys = nullptr;
  long slot_blocks = 0;
  int rank = 0, nrank = 2;
};
// The indexer's norm weights (bf16 as in the checkpoint)
struct IdxNorm {
  const bf16* w = nullptr;  // [width]
  const bf16* b = nullptr;  // [width]
};

// ---- one step (stream-ordered; graph-capturable: no host sync, device seqs / slot / pos) -----------------------------
// LayerNorm₃₀₇₂ of the indexer query input: x [M][ldx] → y [M][ldy] bf16 (ld multiples of 8)
void dsa_qnorm(const bf16* x, long ldx, IdxNorm n, int M, bf16* y, long ldy, cudaStream_t s);
// the step's KV rows: k [M][ldk], v [M][ldv] bf16 (256 each) → token pos[m] of slot slot[m] (this rank's tokens)
void dsa_kv_store(const bf16* k, long ldk, const bf16* v, long ldv, const int* slot, const int* pos, int M, DsaKv c,
                  cudaStream_t s);
// P4882 dsa_qp: rows [M][528] (dsa_kv_store's bytes, row m = token pos[m]) → this rank's tokens into c, the peer's into
// stage at their local index when stage (P4820's stage; null: only this rank's)
void dsa_kv_put(const uint8_t* rows, const int* slot, const int* pos, int M, DsaKv c, uint8_t* stage, cudaStream_t s);
// the step's index keys: ik [M][ldk] bf16 (128 raw dims: the bf16 linear's first 128 columns) → this rank's tokens
void idx_kstore(const bf16* ik, long ldk, IdxNorm kn, const int* slot, const int* pos, int M, DsaKeys c,
                cudaStream_t s);
// iq [M][ldq] bf16 (4 heads × 128), w [M][ldw] bf16 (4 head weights: the bf16 linear's last 4 columns) → q8 [M][4][128]
// e4m3 (MMA order), wq [M][4] fp32 (ld multiples of 4)
void idx_query(const bf16* iq, long ldq, const bf16* w, long ldw, int M, uint8_t* q8, float* wq, cudaStream_t s);
// workspace bytes idx_select uses (passes of rows by what it holds; at least one row): rows a call, the largest
// position, ranks, the step kind
size_t idx_ws_bytes(int rows, int max_pos, int nrank, bool prefill);
// P813 spec_tree (model.cc tree steps): per step row m — p0[m] its sequence's first position (−1: a chain row, nothing
// changes), self[m] its own index position (its KV row and index key there: model/tree.cc tree_index — unique, past
// p0 and past its parent's, on the rank that owns the row's depth position, so the tokens a row sees sit on the ranks
// and in the order of the chain of its path), path[m][0 …] the index positions of its path (root … itself, −1 after).
// The row sees the tokens < p0 and its path's. Its selection is the rule's over those tokens: idx_select scores it as
// a chain row at self (tokens 0 … self) with the others in [p0, self) at the lowest key (fp32 −inf / okey 0: below
// every real score), so the top 2048 holds every seen token the rule takes; idx_tree_filter then drops the unseen from
// the final list (all at its end: tokens ≥ p0) — the list of the rule over the seen tokens (count ≤ 2048: every one of
// them — the dense rule at the path's own count p0 + depth + 1), in the chain's token order.
constexpr int kDsaTreePath = 16;
struct DsaTree {
  const int* p0 = nullptr;
  const int* self = nullptr;
  const int* path = nullptr;  // [M][kDsaTreePath]
};
// this rank's lists cand [M][2048] (every row: dense rows get an empty list). max_pos ≥ every row's position. tree
// (P813, null: none): a tree step's rows (above; decode-kind steps only)
void idx_select(const uint8_t* q8, const float* wq, const DsaSeq* seqs, int B, int M, int max_pos, bool prefill,
                DsaKeys c, DsaCand* cand, void* ws, size_t ws_bytes, cudaStream_t s, const DsaTree* tree = nullptr);
// P813: the final lists of a tree step's rows (idx [M][2048] ascending, −1 after cnt) without the tokens a row does not
// see (above) — the same on every rank (the lists are)
void idx_tree_filter(int* idx, int* cnt, int M, DsaTree t, cudaStream_t s);
// P813 tree_commit's moves: a tree step's every row also stored with nrank 1 views at row m (dsa_kv_store /
// idx_kstore with slot 0, position m — the same bytes as the cache rows: the same writers) on every rank; then move
// i = (slot, step row m, position t) copies row m's KV row and index key from those side rows of each layer to token t
// of the slot in the layer's caches, on the rank that owns t (a cross-rank path row needs no exchange)
constexpr int kTreeLayers = 9;  // the DSA layers a step stores (8; the MTP's own are its feed's)
struct DsaTreeSide {
  DsaKv kv[kTreeLayers];
  DsaKeys keys[kTreeLayers];
  const uint8_t* skv = nullptr;    // [layers][rows][528]
  const uint8_t* skeys = nullptr;  // [layers][rows / 64][8448]
  int layers = 0, rows = 0;
};
void dsa_tree_move(const DsaTreeSide& d, const int* mv, int n, cudaStream_t s);
// cand [nrank][M][2048] (rank order) → idx [M][2048] (tokens ascending, then −1), cnt [M]
void idx_merge(const DsaCand* cand, int nrank, const DsaSeq* seqs, int B, int M, int* idx, int* cnt, cudaStream_t s);
// P4885 dsa_fk: cand [M][2048] — each row's list already its global top 2048 (one rank's view of every key) → idx, cnt
// as idx_merge(cand, 1, …) writes them
void dsa_fk_list(const DsaCand* cand, const DsaSeq* seqs, int M, int* idx, int* cnt, cudaStream_t s);

// dsa_attn's output: nrank 1 — o [M][ldo] bf16 (head h at cols 256h …); nrank 2 — the partial of this rank's tokens:
// part [M][ldp] (fp32, or bf16 when part_bf16; head h at 256h …) = o / l and lse [M][ldl] fp32 = m + log2 l (base 2;
// no tokens: part 0, lse −inf)
struct DsaOut {
  bf16* o = nullptr;
  long ldo = 0;
  void* part = nullptr;
  bool part_bf16 = false;
  long ldp = 0;
  float* lse = nullptr;
  long ldl = 0;
};
// workspace bytes of dsa_attn (decode pieces; one per concurrent stream)
size_t dsa_ws_bytes();
// q [M][ldq] bf16 (head h at cols 256h …), idx [M][2048] + cnt [M] (idx_merge), slot [M] → out. prefill: the step
// kind (prompt chunks: one pass a row, pf.cuh; decode / verify: chunks of 128 + fold, dec.cuh)
void dsa_attn(const bf16* q, long ldq, const int* idx, const int* cnt, const int* slot, int M, DsaKv c, DsaOut out,
              void* ws, bool prefill, cudaStream_t s);
// the exact merge of the two ranks' partials for heads h0 … h0 + nh − 1: p_r [M][ldp] (fp32 or bf16), l_r [M][ldl] →
// o [M][ldo] bf16, head h at cols 256 (h − h0) …
void dsa_merge(const void* p0, const float* l0, const void* p1, const float* l1, long ldp, long ldl, bool part_bf16,
               int M, int h0, int nh, bf16* o, long ldo, cudaStream_t s);

// ---- P2971 dsa_thr: the threshold exchange (TP2 prefill lanes) in place of the lists' exchange -------------------------
// The global top 2048 of a row is the union's top by key64 (idxsel.h: okey << 32 | ~token; unique), and each rank attends
// only its own tokens: rank 0 needs k0 = how many of its list are in it (rank 1: 2048 − k0). The ranks agree on k0 by two
// small exchanges instead of the lists (16 KiB a row and rank → 528 B + 512 B):
//   idx_thr_fence   this rank's list sorted by key64 (descending; A for rank 0, B for rank 1: kept as the permutation
//                   of its entries) and its record: the count n and the fences — the keys at sorted positions 32j − 1,
//                   j = 1 … 64 (0 past n)
//   (exchange)      the records → both ranks hold both (rank order)
//   idx_thr_window  both ranks bound k0 from the two records alike: L ≤ k0 ≤ U, U − L ≤ 63 (P(k) = "A[k − 1] is in the
//                   top 2048" ⇔ #{B > A[k − 1]} ≤ 2048 − k; a fence and the other side's fences bracket that count
//                   within 32 — at most one fence of each side is undecided); this rank's window of 64 keys: rank 0
//                   A[max(0, L − 1) …], rank 1 B[max(0, 2047 − U) …] (every key P(k), k ∈ (L, U], and either threshold
//                   reads)
//   (exchange)      the windows
//   idx_thr_pick    k0 = L + #{k ∈ (L, U] : P(k)} exactly (both keys of each comparison in the windows), this rank's
//                   share k_r, its threshold T = its k_r-th largest key, and its list's entries ≥ T in token order →
//                   idx [M][2048] (this rank's tokens of the row's top 2048, ascending), cnt = k_r; rows with
//                   t + 1 ≤ 2048: this rank's tokens of 0 … t
// The same set as idx_merge's list (its tokens this rank owns, in the same order — dsa_attn reads only those): the same
// attention bits. Bytes in each row of the CAND2 buffer (2 · 2048 Cand = 32 KiB a row; ld kThrRow):
constexpr int kThrRow = 2 * kDsaLd * 8;
constexpr int kThrSort = 0;                         // the permutation: uint16 [2048] (entry indices, sorted order)
constexpr int kThrRec = 528;                        // a record: int n, 12 B pad, uint64 fence[64]
constexpr int kThrFx2 = 16384;                      // both records (the first exchange's destination, rank order)
constexpr int kThrFx = kThrFx2 + 2 * kThrRec;       // this rank's record (its source)
constexpr int kThrWin = 512;                        // a window: uint64 [64]
constexpr int kThrWx2 = kThrFx + kThrRec;           // both windows (the second exchange's destination)
constexpr int kThrWx = kThrWx2 + 2 * kThrWin;       // this rank's window (its source)
constexpr int kThrLU = kThrWx + kThrWin;            // (L, U): int2 (this rank's, for the pick)
static_assert(kThrLU + 16 <= kThrRow && kThrFx % 16 == 0 && kThrWx2 % 16 == 0 && kThrWx % 16 == 0, "the CAND2 row");
// cand [M][2048] (idx_select's lists) → x [M][ldx] (the permutation, this rank's record)
void idx_thr_fence(const DsaCand* cand, int M, uint8_t* x, long ldx, cudaStream_t s);
// x's records (both), cand → x's window of this rank, (L, U)
void idx_thr_window(const DsaCand* cand, uint8_t* x, long ldx, int M, int rank, cudaStream_t s);
// x's windows (both), (L, U), cand → idx [M][2048] (this rank's tokens, ascending), cnt [M]
// rec (P4820 dsa_rsplit): also this rank's share as its record in each x row (kRsSrc — a row split's list exchange)
void idx_thr_pick(const DsaCand* cand, const uint8_t* x, long ldx, const DsaSeq* seqs, int B, int M, int rank,
                  int nrank, int* idx, int* cnt, cudaStream_t s, bool rec = false);

// ---- P4820 dsa_rsplit: TP2 prompt rows in a row split (each rank its rows' attention over every listed token) --------
// Mistral 5 Flash's P4820 (its dsa.h has the contract) at Nano's 16 heads: a prompt row at a position below kRsMaxPos,
// on the rank that attends it, over the row's whole list — its own tokens' rows from this rank's cache, the peer's from
// `stage` (the peer's local rows u at stage + u · 528: the rows before the step gathered from the peer, the step's own
// written here by dsa_kv_store with the peer's view) — in one pass → o (bf16, nrank 1's form); no partials, no merge.
// A prefill rule (gate --pf). The list: idx_merge's (P2971 off), else the two shares merged (dsa_rs_merge).
// P4886 dsa_rs_long (Mistral 5 Flash's P4872): the reach kRsMaxPosHi — the stages twice the rows (made with the patch
// on: 528 MiB, else 264), the records' local indices 17 bits (rsplit.cuh HI: the header's low count gives bit 16)
constexpr int kRsMaxPos = 131072;                // rows / tokens below this without P4886 (and P4885 dsa_fk's key stages)
constexpr int kRsMaxPosHi = 262144;              // with P4886 (rsplit.cuh kMaxPosHi)
constexpr int kRsStageRows = kRsMaxPos / 2;      // the peer's local rows a stage holds (a DSA layer) without P4886
constexpr int kRsStageRowsHi = kRsMaxPosHi / 2;  // with it
constexpr long kRsCacheRows = 1L << 30;      // a DSA layer's cache rows on this rank stay below this (the split's codes)
constexpr int kRsRec = 16 + 2 * kDsaTop;     // a record: int count, int low count, 8 B, uint16 local index × 2048 (rsplit.cuh HI)
constexpr int kRsDst = kThrLU + 16;          // both ranks' records in a CAND2 row (rank order: the exchange's slots)
constexpr int kRsSrc = kRsDst + 2 * kRsRec;  // this rank's record (the exchange's source)
static_assert(kRsDst % 16 == 0 && kRsRec % 16 == 0 && kRsSrc + kRsRec <= kThrRow, "the records in a CAND2 row");
inline DsaKv dsa_kv_peer(const DsaKv& own, uint8_t* stage) {  // the peer's view of a stage (its tokens' local index)
  DsaKv v;
  v.kv = stage, v.rank = 1 - own.rank, v.nrank = 2;
  return v;
}
// rows r0 … r0 + rows − 1 of a call (idx, cnt, x: the call's row 0; seqs: its view): this rank's share + the peer's
// record (x row + kRsDst + peer · kRsRec) → the row's list (tokens ascending, −1 after) and count
void dsa_rs_merge(int* idx, int* cnt, const uint8_t* x, long ldx, const DsaSeq* seqs, int B, int r0, int rows, int rank,
                  cudaStream_t s);
// q / idx / cnt / slot of M rows (dsa_attn's) → o [M][ldo] bf16: every listed token (dsa_attn's prefill forms)
void dsa_attn_rs(const bf16* q, long ldq, const int* idx, const int* cnt, const int* slot, int M, DsaKv c,
                 const uint8_t* stage, bf16* o, long ldo, cudaStream_t s);

// ---- parts (tests) ----------------------------------------------------------------------------------------------------
// tests: the prefill attention's form — −1 by P2970 dsa_pfm / P2979 dsa_pfr_bulk, 0 k_pf (P2034 as set), 1 k_pfr,
// 2 k_pfr with P2979's bulk-row loader
void dsa_pf_form(int form);
// tests (test_dsa.py --rcp): the output normalization of n values — MqaPol's o · rcp(l) (rcp: P4874) or IEEE o / l
void dsa_test_onorm(const float* o, const float* l, int n, bool rcp, float* y, cudaStream_t s);
// fp32 scores of rows r0 … r0 + rows − 1 at this rank's local index → L [rows][ldl] (entries ≥ the row's local count
// unset; dense rows: none)
void idx_score(const uint8_t* q8, const float* wq, const DsaSeq* seqs, int B, int r0, int rows, int max_pos,
               DsaKeys c, float* L, int ldl, cudaStream_t s);
int idx_score_ld(int max_pos, int rank, int nrank);
// tests: the select path — −1 by kind and size, 0 dense, 1 sampled bound, 2 prefix levels (k_dsel)
void idx_force_path(int path);

}  // namespace PLUS_NS
