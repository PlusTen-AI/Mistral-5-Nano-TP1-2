// mtp.cc — the MTP drafter (contract and math: mtp.h; docs/model.md "MTP drafter").
//
// One draft() call = one stream-ordered program, captured as one CUDA graph per shape (GraphCache: first sight eager,
// then captured, then replayed; the call's host inputs go up first as one pinned copy, StepInputs):
//   front  (M step-0 rows) embed (vocab half; image rows on rank 0) → AR → rank 0 rms(e; norm_e) | rank 1 rms(h; norm_h)
//          → mtp_linear (MXFP8, the rank's half of [e ‖ h]) → AR → u → rms(attention_norm) → a → [wk ‖ wv] (MXFP8 row
//          view of wq ‖ wk ‖ wv) → dsa_kv_store · indexer [wk ‖ weights_proj] (bf16) → idx_kstore
//   layer  (B rows: step 0's last rows / a chain step's) wq (row view) · dsa_qnorm → wq_b → idx_query →
//          [idx_select → candidates AG] → idx_merge → dsa_attn → partials AG → dsa_merge → wo → att · r = bf16(att + u),
//          nf = rms(r; ffn_norm) · c = rms(u; shortcut_moe_pre_norm) → router (fp32) → moe_route → down → experts W4A8
//          (latent partials [B][768]) ‖ shared w1 (relu2) → w2 (partials [B][3072] behind them) → ONE AR of the B·3840
//          values → latent norm → up → g = rms(bf16(bf16(routed + shared) + r); mtp_norm) → head (NVFP4 copy / the
//          target's) → logits AG → sample_rows (+ greedy_conf_rows)
//   chain  (B rows, k = 1 … ndraft − 1) embed(d_k) → AR → rank 0 rms(e) | rank 1 rms(g_{k−1}; norm_h) → mtp_linear → AR
//          → u → a → the row's KV / key at q.pos − 1 + k → layer
// feed() runs the front alone (the prefill GEMM kind for prompt chunks), in passes of MtpCfg::feed_rows rows.
// P3320 mtp_w4 (the drafter at 4 bits): the layer's linears read NVFP4 copies (kernels/linear lin_make_nvfp4 from the
// stored BF16, W4A16 decode kernel, 64-row passes) in draft() and the decode-time feed (prefill false) — mtp_linear,
// [wk ‖ wv], wq, wq_b, wo, shared w1 (+ mtp_relu2) / w2, latent down / up; the prompt feed keeps the MXFP8 mtp_linear
// and [wk ‖ wv] (the NVFP4 kernel has no prefill form). A position's rows come from one form: prompt rows MXFP8,
// decode-time rows NVFP4 (a patch flip: the graphs are keyed by patch::hash()).
// P684 spec_adapt (core/spec.h SpecRule, + P809 spec_greedy): step 0 and each chain step as their own pieces (graphs),
// each piece's drafts and q probabilities read back, the next chain step run only while some sequence's stopping rule
// continues; each sequence keeps the drafts its rule reached (the same draws, counters and kernels as the whole chain:
// a kept draft is bitwise the whole chain's). The pieces run in calls of ≤ rule.solo sequences that are not a first
// draft after a prompt; other calls draft the whole chain — to ndraft with a cost table (set_cost: the round's lengths
// are then lengths()'), else to rule.fixed.
// P3006 mtp_len_cut (with a cost table): those other calls (not a first draft after a prompt) in the same pieces, chain
// step k drawn only while lengths() could verify some sequence's draft k + 1 (model/mtp_len.h mtp_len_more, from the
// drafts' q probabilities so far): every verify length and draft as the whole chain's — a step no round verifies (c 4:
// the third draft in most rounds, ~1.9 ms) is not drawn; the cost a round, one read-back a drawn step.
// tp 1 (one GPU: every tensor whole — mtp.h): the front's X = [rms(e) ‖ rms(h)] [rows][6144] and mtp_linear once over
// K 6144 (no partials); the shared expert's 4096 and the experts' 4096 whole; the DSA of one rank (its list is the
// selection: idx_merge of one list; dsa_attn writes o itself — no partials, no merge); the head over the whole
// vocabulary straight into the logit rows. No gather is issued (the embed / u / MoE all-reduces pass through Comm).
// P3306 mtp_lrhead (with the factor files, MtpCfg::lr_dir — tools/draft_lowrank.py; after Mistral 5 Flash's P3241): the
// head step scores this rank's vocabulary part by a rank-R factor of the draft head (u = bf16(B · g), s = A · u: A
// [part][R], 64 MiB a rank at R 256 in bf16 or 18 MiB as NVFP4, instead of the NVFP4 copy's 227 MB), keeps the k_mtp /
// tp best of the part (kernels/mtp lr_topsel) and takes their logits from the NVFP4 copy's own rows (lr_rerank), every
// other −inf: tp 2 sends the (id, logit) records instead of the half rows (8 KiB a row, not 512 KiB) and rebuilds the full
// rows from both ranks' records (lr_unpack); tp 1 works in the logit rows themselves. The drafts and their q rows are
// that distribution (the draws and the accept read the same rows): the verify is unchanged, the reply plain decoding's.
// P3307 dfl_lrhead: the same for the second drafter's head hook (head_lr: the part's k_dfl / tp best, its −inf rows).
#include "model/mtp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "core/log.h"
#include "core/stage.h"
#include "core/step.h"
#include "kernels/dsa/dsa.h"
#include "kernels/dsk/dsk.h"
#include "kernels/gemm/gemm.h"
#include "kernels/misc/misc.h"
#include "kernels/moe/moe.h"
#include "kernels/mtp/mtp_k.h"
#include "kernels/sample/sample.h"
#include "model/patches.h"

namespace PLUS_NS {

namespace {

constexpr int kH = kMtpHidden;
constexpr int kQ = kDsaHeads * kDsaDim;              // 4096: q (16 heads × 256), the attention output
constexpr int kQkv = kQ + 2 * kDsaDim;               // 4608: wq ‖ wk ‖ wv
constexpr int kIq = kIdxHeads * kIdxDim;             // 512: indexer wq_b
constexpr int kKw = kIdxDim + kIdxHeads;             // 132: indexer [wk ‖ weights_proj]
constexpr int kMb = kMoeLatent + kH;                 // 3840: a row's values in the one MoE all-reduce (latent + shared)
constexpr float kEps = 1e-5f;                        // norm_eps
constexpr int kKeyBlock = 64 * kIdxKeyRow;           // 8448: 64 index keys (codes in MMA order, then 64 fp32 scales)
const std::string kP = "mtp_layers.0.";
#define MTP_CHK(s, what) chk_stage(s, what, 7168 + __LINE__)

template <typename T>
T* dmalloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  return p;
}
template <typename T>
T* up(const std::vector<T>& v) {
  T* d = dmalloc<T>(v.size());
  CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}
bf16* up_bf16(const Weights& W, const std::string& n, size_t len) {
  const auto& ti = W.info(n);
  auto b = W.slice(n);
  if (ti.dtype != "BF16" || b.size() != len * 2)
    qlog::fail("mtp", "%s: %s %zu B (bf16 × %zu expected)", n.c_str(), ti.dtype.c_str(), b.size(), len);
  return reinterpret_cast<bf16*>(up(b));
}
// rows r0 … r0 + n − 1 of an MXFP8 GemmLin (64-row aligned; the library's 16-row tile × 32-k block layout), same split
GemmLin view(const GemmLin& L, int r0, int n) {
  if (L.fmt != kGemmMxfp8A8 || r0 % 64 || n % 64 || r0 + n > L.n) qlog::fail("mtp", "GemmLin view %d + %d of %d", r0, n, L.n);
  GemmLin v = L;
  const size_t T0 = size_t(r0) / 16, KB = size_t(L.k) / 32;
  v.n = n, v.npad = n, v.w = L.w + T0 * KB * 512, v.s = L.s + T0 * KB * 16;
  return v;
}

// device inputs of a call (StepInputs block order)
enum { I_IDS, I_POS, I_RSLOT, I_HP, I_EP, I_SEQ, I_LROW, I_LSLOT, I_CPOS, I_TEMP, I_TOPK, I_TOPP, I_MINP, I_SEED, I_CTR, I_N };

}  // namespace

struct Mtp::Impl {
  MtpCfg c;
  MtpShared sh;
  int V = 0, VH = 0, S = 0, ND = 0, FR = 0, R = 0;
  int SH = 0, LK = 0;  // shared expert hidden a rank (4096 / tp), mtp_linear's K a rank (6144 / tp: [e ‖ h] or a half)

  // ---- weights (this rank; all owned) ----
  GemmLin lin, qkv, q_v, kv_v, wo, iq, sh1, sh2;  // MXFP8 W8A8 (q_v / kv_v: row views of qkv, not owned)
  Lin ikw, router, down, upl, lmq;                // bf16 (router: fp32 out); lmq: the NVFP4 head copy
  Lin l4, kv4, q4, iq4, wo4, s14, s24, dn4, up4;  // P3320: NVFP4 copies of lin, kv_v, q_v, iq, wo, sh1, sh2, down, upl
  bool w4 = false;                                 // the current call reads them (P3320 on and made)
  // P3306 / P3307: the head's rank-R factor (lr_dir): lrb [R][3072] bf16, lra this rank's part [VH][R] (bf16 or
  // NVFP4: lr.json a_fmt); shortlists of lrk (MTP) / lrkd (the hook) a part in lrs / lrsd slices
  Lin lra, lrb;
  int LR = 0, lrk = 0, lrkd = 0, lrs = 1, lrsd = 1, lr_rows = 0;
  int *LRI = nullptr, *DLRI = nullptr;   // [S][lrk], [lr_rows][lrkd]
  bf16* UB = nullptr;                    // [max(S, lr_rows)][R]
  int2 *PK = nullptr, *PK2 = nullptr;    // tp 2: [S][lrk] records, [S][2 · lrk] both ranks'
  void lr_head(const bf16* g, int M, float* out, bool fill, int K, int S, int* idx, int2* pk, cudaStream_t s);
  void lr_check(const bf16* g, int B, const float* lf, cudaStream_t s);  // (test-only, M5N_PROF_LRCHK)
  bf16 *norm_e = nullptr, *norm_h = nullptr, *norm = nullptr, *attn_norm = nullptr, *ffn_norm = nullptr;
  bf16 *iqn_w = nullptr, *iqn_b = nullptr, *ikn_w = nullptr, *ikn_b = nullptr, *lnorm = nullptr, *sc_norm = nullptr;
  float* rbias = nullptr;
  MoeExperts* ex = nullptr;
  int head = kMtpHeadTarget;
  size_t wbytes = 0;

  // ---- caches ----
  int k_kv = -1, k_keys = -1, w_idx = -1, w_dsa = -1;
  DsaKv kv;
  DsaKeys keys;
  void *idx_ws = nullptr, *dsa_ws = nullptr;
  size_t idx_wsb = 0;

  // ---- per slot ----
  struct Slot {
    long next = 0;      // first drafter position not written yet
    bool held = false;  // its row next − … (hidden in pend) waits for its token
    uint32_t nonce = 0;
  };
  std::vector<Slot> sl;
  bf16* pend = nullptr;  // [S][3072]

  // ---- work ----
  bf16 *E, *X, *U, *A, *KV, *KW;                                   // front rows [FR]
  bf16 *AL, *KWL, *Q, *Y, *IQ, *O, *NF, *C, *Z, *MB, *SH1, *LN, *RT;  // layer rows [S]
  bf16 *UC, *ATT, *RR, *G;                                         // [ND][S][3072]: u, att, r, g per step
  uint8_t* Q8;
  float *WQ, *PART, *LSE, *PX, *LX, *LG, *WT, *LH, *LF, *PRB;
  DsaCand *CAND, *C2;
  int *IDX, *CNT, *IDS, *TOK;
  int* htok = nullptr;    // pinned [ND][S]
  float* hprb = nullptr;  // pinned [ND][S]
  int k_end = 0;          // forward(): chain steps 1 … k_end − 1
  bool gconf = false;     // this call's greedy rows get their argmax's probability in PRB
  GemmWs ws;
  MoeScratch* msc = nullptr;
  StepInputs in;
  GraphCache graphs;
  cudaEvent_t ev0, ev1;
  bool eager = false;
  double last_ms = 0;
  size_t wkb = 0;
  MtpCost cost;

  // per call (host)
  std::vector<int> h_ids, h_pos, h_rslot, h_lrow, h_lslot, h_cpos, h_topk;
  std::vector<const bf16*> h_hp, h_ep;
  std::vector<DsaSeq> h_seq;
  std::vector<float> h_temp, h_topp, h_minp;
  std::vector<uint64_t> h_seed, h_ctr;

  template <typename T>
  T* at(int i) const { return reinterpret_cast<T*>(in.at(i)); }
  cudaStream_t st() const { return sh.s; }
  void ar(bf16* b, size_t n) { sh.comm->all_reduce(b, n, false, st(), false); }
  bf16* step(bf16* base, int k) const { return base + size_t(k) * S * kH; }
  void send();
  void front(int M, int kind);
  void lin4(const Lin& L, const bf16* x, bf16* y, int M);  // an NVFP4 Lin over M rows (64-row passes)
  void back(int B, bool sel, int bucket);
  void chain_step(int k, int B, bool sel, int bucket);
  void layer(int k, int B, bool sel, int bucket);
  void head_step(int k, int B);
  void forward(int M, int B, bool sel, int bucket);
  void get_step(int k, int B);
  void clear_host() {
    h_ids.clear(), h_pos.clear(), h_rslot.clear(), h_hp.clear(), h_ep.clear(), h_seq.clear(), h_lrow.clear();
    h_lslot.clear(), h_temp.clear(), h_topk.clear(), h_topp.clear(), h_minp.clear(), h_seed.clear();
    h_cpos.assign(size_t(ND) * S, 0), h_ctr.assign(size_t(ND) * S, 0);
    h_seq.assign(size_t(ND) * S, DsaSeq{0, 0, 0, 0});
  }
};

Mtp::Mtp(const MtpCfg& c, const MtpShared& sh) : p_(std::make_unique<Impl>()) {
  auto& P = *p_;
  P.c = c, P.sh = sh;
  if (c.ndraft < 1 || c.ndraft > kMtpMaxDraft || c.max_rows < 1 || c.max_rows > kMtpMaxRows || c.slots < 1 ||
      c.slots > 64 || (c.tp != 1 && c.tp != 2) || c.rank < 0 || c.rank >= c.tp || c.slack < c.ndraft - 1 || !sh.embed ||
      !sh.head || !sh.comm || !sh.s)
    qlog::fail("mtp", "config: ndraft %d (1…%d) · max_rows %d (1…%d) · slots %d (1…64) · tp %d (1 or 2) rank %d · slack "
               "%ld · shared pieces", c.ndraft, kMtpMaxDraft, c.max_rows, kMtpMaxRows, c.slots, c.tp, c.rank, c.slack);
  P.V = sh.vocab, P.VH = sh.vocab_rows, P.S = c.slots, P.ND = c.ndraft, P.R = c.rank;
  P.SH = kSharedHidden / c.tp, P.LK = 2 * kH / c.tp;  // (TP2: 2048, 3072)
  P.FR = std::max(c.max_rows, c.feed_rows);
  if (P.VH * c.tp != P.V || sh.head->n != P.VH || sh.head->k != kH || P.VH % 4)
    qlog::fail("mtp", "vocab %d · half %d · lm_head %d×%d", P.V, P.VH, sh.head->n, sh.head->k);
  P.head = c.head;
  P.sl.assign(P.S, Impl::Slot{});
  const size_t FR = P.FR, S = P.S, ND = P.ND;
  size_t b = 0;
  auto bf = [&](size_t n) { b += n * 2; return dmalloc<bf16>(n); };
  auto f32 = [&](size_t n) { b += n * 4; return dmalloc<float>(n); };
  auto i32 = [&](size_t n) { b += n * 4; return dmalloc<int>(n); };
  P.E = bf(FR * kH), P.X = bf(FR * P.LK), P.U = bf(FR * kH), P.A = bf(FR * kH), P.KV = bf(FR * 2 * kDsaDim);
  P.KW = bf(FR * kKw);
  P.AL = bf(S * kH), P.KWL = bf(S * kKw), P.Q = bf(S * kQ), P.Y = bf(S * kH), P.IQ = bf(S * kIq), P.O = bf(S * kQ);
  P.NF = bf(S * kH), P.C = bf(S * kH), P.Z = bf(S * kMoeLatent), P.MB = bf(S * kMb), P.SH1 = bf(S * P.SH);
  P.LN = bf(S * kMoeLatent), P.RT = bf(S * kH);
  P.UC = bf(ND * S * kH), P.ATT = bf(ND * S * kH), P.RR = bf(ND * S * kH), P.G = bf(ND * S * kH), P.pend = bf(S * kH);
  P.Q8 = dmalloc<uint8_t>(S * kIq), b += S * kIq;
  P.WQ = f32(S * kIdxHeads), P.PART = f32(S * kQ), P.LSE = f32(S * kDsaHeads), P.PX = f32(2 * S * kQ);
  // (LH: the head's vocabulary part before the gather — tp 1 writes the logit rows themselves)
  P.LX = f32(2 * S * kDsaHeads), P.LG = f32(S * kMoeExperts), P.WT = f32(S * kMoeTopK);
  P.LH = f32(c.tp > 1 ? S * P.VH : 1);
  P.LF = f32(ND * S * P.V), P.PRB = f32(ND * S);
  P.CAND = dmalloc<DsaCand>(S * kDsaTop), P.C2 = dmalloc<DsaCand>(2 * S * kDsaTop), b += 3 * S * kDsaTop * sizeof(DsaCand);
  P.IDX = i32(S * kDsaLd), P.CNT = i32(S), P.IDS = i32(S * kMoeTopK), P.TOK = i32(ND * S);
  CUDA_CHECK(cudaHostAlloc(&P.htok, ND * S * sizeof(int), cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&P.hprb, ND * S * sizeof(float), cudaHostAllocDefault));
  const size_t wk = size_t(std::max(kQ, P.LK));  // the widest bf16 activation k (TP2: wo's 4096; tp 1: mtp_linear's 6144)
  P.ws = gemm_ws_alloc(int(FR), int(wk), P.SH);
  b += FR * wk + FR * wk / 32 * 4 + size_t(kGemmMaxDecRows) * P.SH * 2;
  P.msc = moe_scratch(int(S), kMoeHidden / c.tp);
  b += moe_scratch_bytes(int(S), kMoeHidden / c.tp);
  P.in.init({FR * 4, FR * 4, FR * 4, FR * 8, FR * 8, ND * S * sizeof(DsaSeq), S * 4, S * 4, ND * S * 4, S * 4, S * 4,
             S * 4, S * 4, S * 8, ND * S * 8});
  CUDA_CHECK(cudaEventCreate(&P.ev0));
  CUDA_CHECK(cudaEventCreate(&P.ev1));
  P.wkb = b;
}

Mtp::~Mtp() {
  auto& P = *p_;
  cudaStreamSynchronize(P.sh.s);
  P.graphs.clear();
  for (void* x : {(void*)P.E, (void*)P.X, (void*)P.U, (void*)P.A, (void*)P.KV, (void*)P.KW, (void*)P.AL, (void*)P.KWL,
                  (void*)P.Q, (void*)P.Y, (void*)P.IQ, (void*)P.O, (void*)P.NF, (void*)P.C, (void*)P.Z, (void*)P.MB,
                  (void*)P.SH1, (void*)P.LN, (void*)P.RT, (void*)P.UC, (void*)P.ATT, (void*)P.RR, (void*)P.G,
                  (void*)P.pend, (void*)P.Q8, (void*)P.WQ, (void*)P.PART, (void*)P.LSE, (void*)P.PX, (void*)P.LX,
                  (void*)P.LG, (void*)P.WT, (void*)P.LH, (void*)P.LF, (void*)P.PRB, (void*)P.CAND, (void*)P.C2,
                  (void*)P.IDX, (void*)P.CNT, (void*)P.IDS, (void*)P.TOK, (void*)P.norm_e, (void*)P.norm_h,
                  (void*)P.norm, (void*)P.attn_norm, (void*)P.ffn_norm, (void*)P.iqn_w, (void*)P.iqn_b, (void*)P.ikn_w,
                  (void*)P.ikn_b, (void*)P.lnorm, (void*)P.sc_norm, (void*)P.rbias, (void*)P.LRI, (void*)P.DLRI,
                  (void*)P.UB, (void*)P.PK, (void*)P.PK2})
    if (x) cudaFree(x);
  if (P.htok) cudaFreeHost(P.htok);
  if (P.hprb) cudaFreeHost(P.hprb);
  for (GemmLin* L : {&P.lin, &P.qkv, &P.wo, &P.iq, &P.sh1, &P.sh2}) gemm_free(*L);
  for (Lin* L : {&P.ikw, &P.router, &P.down, &P.upl, &P.lmq, &P.l4, &P.kv4, &P.q4, &P.iq4, &P.wo4, &P.s14, &P.s24,
                 &P.dn4, &P.up4, &P.lra, &P.lrb})
    lin_free(*L);
  if (P.ex) moe_free(P.ex);
  if (P.msc) moe_scratch_free(P.msc);
  gemm_ws_free(P.ws);
  P.in.destroy();
  cudaEventDestroy(P.ev0), cudaEventDestroy(P.ev1);
}

// ---- load ------------------------------------------------------------------------------------------------------------
void Mtp::declare(Caches& c) {
  auto& P = *p_;
  // KV rows (528 B a token) and index keys (one 8448-byte row a 64-token block), 256-token pages round the ranks — the
  // target DSA layers' placement (kernels/dsa: dsa_owner / dsa_local)
  P.k_kv = c.pos_kind("mtp.kv", kDsaRow, 1, 1, kDsaPage, P.c.tp);
  P.k_keys = c.pos_kind("mtp.keys", kKeyBlock, 1, 64, kDsaPage / 64, P.c.tp);
  const int mp = int(std::min<long>(P.c.max_pos, INT32_MAX));
  P.idx_wsb = idx_ws_bytes(P.S, mp, P.c.tp, false);
  P.w_idx = c.workspace("mtp.idx_ws", P.idx_wsb, 1);
  P.w_dsa = c.workspace("mtp.dsa_ws", dsa_ws_bytes(), 1);
}

void Mtp::bind(const Caches& c) {
  auto& P = *p_;
  if (P.k_kv < 0) qlog::fail("mtp", "bind before declare");
  const long p0 = long(kDsaPage) * P.R;  // this rank's first position: its local row / block 0
  uint8_t* k0 = c.row_at(P.k_kv, 0, 0, p0);
  uint8_t* b0 = c.row_at(P.k_keys, 0, 0, p0);
  if (!k0 || !b0) qlog::fail("mtp", "cache rows of rank %d missing", P.R);
  const long tp = P.c.tp, local = (P.c.max_pos + tp * kDsaPage - 1) / (tp * kDsaPage) * kDsaPage;  // a slot's local rows
  long long sk = local * kDsaRow, sb = local / 64 * kKeyBlock;
  if (P.S > 1) sk = c.row_at(P.k_kv, 0, 1, p0) - k0, sb = c.row_at(P.k_keys, 0, 1, p0) - b0;
  if (sk <= 0 || sk % kDsaRow || sb <= 0 || sb % kKeyBlock)
    qlog::fail("mtp", "cache slot strides %lld / %lld not whole rows (%d / %d B)", sk, sb, kDsaRow, kKeyBlock);
  P.kv = DsaKv{};
  P.kv.kv = k0, P.kv.slot_rows = long(sk / kDsaRow), P.kv.rank = P.R, P.kv.nrank = P.c.tp;
  P.keys = DsaKeys{};
  P.keys.keys = b0, P.keys.slot_blocks = long(sb / kKeyBlock), P.keys.rank = P.R, P.keys.nrank = P.c.tp;
  P.idx_ws = c.ws(P.w_idx), P.dsa_ws = c.ws(P.w_dsa);
}

void Mtp::upload(const Weights& W) {
  auto& P = *p_;
  const std::string a = kP + "attention.", i = a + "indexer.";
  size_t b = 0;
  auto mx = [&](const std::vector<std::string>& n, int rows, int k) {
    GemmLin L = gemm_upload(W, n);
    if (L.fmt != kGemmMxfp8A8 || L.n != rows || L.k != k)
      qlog::fail("mtp", "%s: format %d %d×%d (MXFP8 %d×%d expected)", n[0].c_str(), L.fmt, L.n, L.k, rows, k);
    b += size_t(L.npad) * L.k * 33 / 32;
    return L;
  };
  auto lb = [&](const std::vector<std::string>& n, int rows, int k) {
    Lin L = lin_upload(W, n);
    if (L.fmt != WMat::BF16 || L.n != rows || L.k != k)
      qlog::fail("mtp", "%s: %d×%d (bf16 %d×%d expected)", n[0].c_str(), L.n, L.k, rows, k);
    b += size_t(L.npad) * L.k * 2;
    return L;
  };
  P.lin = mx({"mtp_linear.weight"}, kH, P.LK);  // this rank's half of [e ‖ h] (tensor table d1; tp 1: all 6144)
  P.qkv = mx({a + "wq.weight", a + "wk.weight", a + "wv.weight"}, kQkv, kH);
  P.q_v = view(P.qkv, 0, kQ), P.kv_v = view(P.qkv, kQ, 2 * kDsaDim);
  P.wo = mx({a + "wo.weight"}, kH, kQ);
  P.iq = mx({i + "wq_b.weight"}, kIq, kH);
  P.sh1 = mx({kP + "shared_experts.w1.weight"}, P.SH, kH);
  P.sh2 = mx({kP + "shared_experts.w2.weight"}, kH, P.SH);
  P.ikw = lb({i + "wk.weight", i + "weights_proj.weight"}, kKw, kH);
  P.router = lb({kP + "gate.weight"}, kMoeExperts, kH);
  P.down = lb({kP + "routed_expert_down_proj.weight"}, kMoeLatent, kH);
  P.upl = lb({kP + "routed_expert_up_proj.weight"}, kH, kMoeLatent);
  P.norm_e = up_bf16(W, "mtp_norm_e.weight", kH), P.norm_h = up_bf16(W, "mtp_norm_h.weight", kH);
  P.norm = up_bf16(W, "mtp_norm.weight", kH);
  P.attn_norm = up_bf16(W, kP + "attention_norm.weight", kH), P.ffn_norm = up_bf16(W, kP + "ffn_norm.weight", kH);
  P.iqn_w = up_bf16(W, i + "q_input_norm.weight", kH), P.iqn_b = up_bf16(W, i + "q_input_norm.bias", kH);
  P.ikn_w = up_bf16(W, i + "k_norm.weight", kIdxDim), P.ikn_b = up_bf16(W, i + "k_norm.bias", kIdxDim);
  P.lnorm = up_bf16(W, kP + "routed_expert_norm.weight", kMoeLatent);
  P.sc_norm = up_bf16(W, kP + "shortcut_moe_pre_norm.weight", kH);
  b += size_t(8 * kH + 2 * kIdxDim + kMoeLatent) * 2;
  {
    auto v = W.slice(kP + "router_biases");
    if (W.info(kP + "router_biases").dtype != "F32" || v.size() != size_t(kMoeExperts) * 4)
      qlog::fail("mtp", "router_biases: %zu B", v.size());
    P.rbias = reinterpret_cast<float*>(up(v)), b += v.size();
  }
  P.ex = moe_upload(W, kP), b += moe_expert_bytes(kMoeHidden / W.world());
  // P3320: the layer's linears also as NVFP4 copies (this rank's stored BF16 slices; one global scale a Lin — fused
  // parts quantized together; the K split from the shape)
  if (patch::on(patch::mtp_w4) || P.c.t_all) {
    auto nv = [&](const std::vector<std::string>& n, int rows, int k) {
      std::vector<uint8_t> all;
      long got = 0;
      for (const auto& x : n) {
        std::vector<int64_t> sh;
        auto v = W.slice(x, &sh);
        if (W.info(x).dtype != "BF16" || sh.size() != 2 || sh[1] != k || v.size() != size_t(sh[0]) * k * 2)
          qlog::fail("mtp", "%s: this rank's slice is not bf16 [·, %d]", x.c_str(), k);
        all.insert(all.end(), v.begin(), v.end()), got += sh[0];
      }
      if (got != rows) qlog::fail("mtp", "%s: %ld rows (%d expected)", n[0].c_str(), got, rows);
      Lin L = lin_make_nvfp4(rows, k, reinterpret_cast<const bf16*>(all.data()), 0);
      b += size_t(L.npad) * k / 2 + size_t(L.npad) * k / 16;
      return L;
    };
    P.l4 = nv({"mtp_linear.weight"}, kH, P.LK);
    P.kv4 = nv({a + "wk.weight", a + "wv.weight"}, 2 * kDsaDim, kH);
    P.q4 = nv({a + "wq.weight"}, kQ, kH);
    P.iq4 = nv({i + "wq_b.weight"}, kIq, kH);
    P.wo4 = nv({a + "wo.weight"}, kH, kQ);
    P.s14 = nv({kP + "shared_experts.w1.weight"}, P.SH, kH);
    P.s24 = nv({kP + "shared_experts.w2.weight"}, kH, P.SH);
    P.dn4 = nv({kP + "routed_expert_down_proj.weight"}, kMoeLatent, kH);
    P.up4 = nv({kP + "routed_expert_up_proj.weight"}, kH, kMoeLatent);
  }
  // the draft head copy: this rank's lm_head half (bf16) → NVFP4 (draft only)
  if (P.c.head == kMtpHeadNvfp4 || P.c.t_all) {
    std::vector<int64_t> s1;
    auto w = W.slice("output.weight", &s1);
    if (W.info("output.weight").dtype != "BF16" || s1.size() != 2 || s1[0] != P.VH || s1[1] != kH)
      qlog::fail("mtp", "output.weight: this rank's slice is not bf16 [%d, %d]", P.VH, kH);
    P.lmq = lin_make_nvfp4(P.VH, kH, reinterpret_cast<const bf16*>(w.data()));
    b += size_t(P.VH) * kH / 2 + size_t(P.VH) * kH / 16;
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  P.wbytes = b;
  // P3306 / P3307: the test hook's factor (MtpCfg::lr_dir: M5N_DRAFT_LR) read at load; the server attaches its own at
  // run time (lr_load from Engine::draft_lr, server/lrbuild.py)
  if (!P.c.lr_dir.empty()) {
    const std::string why = lr_load(P.c.lr_dir, true);
    if (!why.empty()) qlog::fail("mtp", "P3306: %s", why.c_str());
  }
}

// P3306 / P3307: the factor in dir (tools/draft_lowrank.py: lr.json, lr_a.bin [vocab][R], lr_b.bin [R][3072] bf16) — its
// lr.json and file sizes checked (commit false: nothing more), then read, this rank's rows of A, and made the head
// steps' and the hook's (commit) → "" or why not. Only beside the NVFP4 copy (its rows give the shortlist's values)
std::string Mtp::lr_load(const std::string& d, bool commit) {
  auto& P = *p_;
  if (!P.lmq.w) return "no NVFP4 draft head copy (MtpCfg::head)";
  if (P.lra.w) return "a factor is attached already";
  std::string js;
  if (FILE* fh = std::fopen((d + "/lr.json").c_str(), "rb")) {
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, fh)) > 0) js.append(buf, n);
    std::fclose(fh);
  }
  if (js.empty()) return d + "/lr.json: missing";
  auto num = [&](const char* key) -> long {  // "key": <integer> of lr.json (−1: missing)
    const size_t a = js.find(std::string("\"") + key + "\"");
    const size_t c = a == std::string::npos ? a : js.find(':', a);
    return c == std::string::npos ? -1 : std::strtol(js.c_str() + c + 1, nullptr, 10);
  };
  const long R = num("rank"), V = num("vocab"), H = num("hidden"), km = num("k_mtp"), kd = num("k_dfl"), sl = num("slices");
  const long sd = num("slices_dfl") > 0 ? num("slices_dfl") : sl;
  const bool a4 = js.find("\"a_fmt\": \"nvfp4\"") != std::string::npos;
  const int tp = P.c.tp;
  if (R <= 0 || R % 256 || V != P.V || H != kH || km < 32 * tp || km % tp || kd < 32 * tp || kd % tp || sl < tp ||
      sl % tp || sd < tp || sd % tp || (km / tp) % (sl / tp) || (kd / tp) % (sd / tp) || P.VH % (4 * (sl / tp)) ||
      P.VH % (4 * (sd / tp))) {
    char m[320];
    std::snprintf(m, sizeof m, "%s/lr.json: rank %ld vocab %ld hidden %ld k_mtp %ld k_dfl %ld slices %ld / %ld (vocab %d, "
                  "hidden %d, rank a multiple of 256, the k's ≥ 32 a rank, whole slices a rank)", d.c_str(), R, V, H, km,
                  kd, sl, sd, P.V, kH);
    return m;
  }
  auto size_of = [&](const std::string& f) {
    FILE* fh = std::fopen((d + "/" + f).c_str(), "rb");
    long n = -1;
    if (fh && !std::fseek(fh, 0, SEEK_END)) n = std::ftell(fh);
    if (fh) std::fclose(fh);
    return n;
  };
  const size_t rb = size_t(R) * 2;  // a row of A
  if (size_of("lr_b.bin") != long(R) * kH * 2) return d + "/lr_b.bin: not [" + std::to_string(R) + "][3072] bf16";
  if (size_of("lr_a.bin") != long(P.V) * long(rb)) return d + "/lr_a.bin: not [" + std::to_string(P.V) + "][" +
                                                           std::to_string(R) + "] bf16";
  if (!commit) return "";
  std::string bad;
  auto rd = [&](const std::string& f, size_t off, size_t len) {  // bytes [off, off + len) of f
    std::vector<uint8_t> v(len);
    FILE* fh = std::fopen((d + "/" + f).c_str(), "rb");
    if (!fh || std::fseek(fh, long(off), SEEK_SET) || std::fread(v.data(), 1, len, fh) != len) bad = d + "/" + f + ": not read";
    if (fh) std::fclose(fh);
    return v;
  };
  auto bv = rd("lr_b.bin", 0, size_t(R) * kH * 2);
  auto av = rd("lr_a.bin", size_t(P.R) * P.VH * rb, size_t(P.VH) * rb);  // this rank's rows
  if (!bad.empty()) return bad;
  P.lrb = lin_make(WMat::BF16, int(R), kH, bv.data(), nullptr);
  if (a4) P.lra = lin_make_nvfp4(P.VH, int(R), reinterpret_cast<const bf16*>(av.data()), 0);
  else P.lra = lin_make(WMat::BF16, P.VH, int(R), av.data(), nullptr);
  P.LR = int(R), P.lrk = int(km / tp), P.lrkd = int(kd / tp), P.lrs = int(sl / tp), P.lrsd = int(sd / tp);
  P.lr_rows = std::max(0, P.c.lr_rows);
  const size_t S = P.S, ur = std::max<size_t>(S, size_t(P.lr_rows));
  P.LRI = dmalloc<int>(S * P.lrk), P.UB = dmalloc<bf16>(ur * R);
  if (P.lr_rows) P.DLRI = dmalloc<int>(size_t(P.lr_rows) * P.lrkd);
  if (tp > 1) P.PK = dmalloc<int2>(S * P.lrk), P.PK2 = dmalloc<int2>(S * 2 * P.lrk);
  CUDA_CHECK(cudaDeviceSynchronize());
  P.wbytes += size_t(R) * kH * 2 + (a4 ? size_t(P.VH) * R * 9 / 16 : size_t(P.VH) * rb);
  P.wkb += S * P.lrk * 4 + ur * rb + size_t(P.lr_rows) * P.lrkd * 4 + (tp > 1 ? S * 24 * P.lrk : 0);
  qlog::info("mtp", "P3306 / P3307 draft head shortlist: rank-%ld factor (%s, A %s %.1f MiB), the best %d in %d slices (MTP) "
             "/ %d in %d (the second drafter's hook) of this rank's %d, their logits from the NVFP4 copy's rows", R,
             d.c_str(), a4 ? "NVFP4" : "bf16", (a4 ? double(P.VH) * R * 9 / 16 : double(P.VH) * rb) / 1048576.0, P.lrk,
             P.lrs, P.lrkd, P.lrsd, P.VH);
  return "";
}

size_t Mtp::weight_bytes() const { return p_->wbytes; }
size_t Mtp::work_bytes() const { return p_->wkb; }

// ---- the program -------------------------------------------------------------------------------------------------
void Mtp::Impl::send() {
  const size_t M = h_ids.size(), B = h_lrow.size();
  StepInputs::Up u[I_N] = {
      {at<int>(I_IDS), h_ids.data(), M * 4},
      {at<int>(I_POS), h_pos.data(), M * 4},
      {at<int>(I_RSLOT), h_rslot.data(), M * 4},
      {at<void*>(I_HP), h_hp.data(), h_hp.size() * 8},
      {at<void*>(I_EP), h_ep.data(), h_ep.size() * 8},
      {at<DsaSeq>(I_SEQ), h_seq.data(), h_seq.size() * sizeof(DsaSeq)},
      {at<int>(I_LROW), h_lrow.data(), B * 4},
      {at<int>(I_LSLOT), h_lslot.data(), B * 4},
      {at<int>(I_CPOS), h_cpos.data(), h_cpos.size() * 4},
      {at<float>(I_TEMP), h_temp.data(), h_temp.size() * 4},
      {at<int>(I_TOPK), h_topk.data(), h_topk.size() * 4},
      {at<float>(I_TOPP), h_topp.data(), h_topp.size() * 4},
      {at<float>(I_MINP), h_minp.data(), h_minp.size() * 4},
      {at<uint64_t>(I_SEED), h_seed.data(), h_seed.size() * 8},
      {at<uint64_t>(I_CTR), h_ctr.data(), h_ctr.size() * 8}};
  const size_t end = size_t(in.at(I_CTR) - in.base()) + size_t(ND) * S * 8;
  in.send_pinned(u, I_N, end, st());
}

void Mtp::Impl::lin4(const Lin& L, const bf16* x, bf16* y, int M) {
  for (int m0 = 0; m0 < M; m0 += kDecodeRows)
    lin_forward(L, x + size_t(m0) * L.k, y + size_t(m0) * L.n, std::min(kDecodeRows, M - m0), st());
}

// step-0 rows [0, M): u, a and the caches of every row
void Mtp::Impl::front(int M, int kind) {
  cudaStream_t s = st();
  mtp_embed(sh.embed, sh.vocab_off, sh.vocab_rows, at<int>(I_IDS), at<const bf16*>(I_EP), M, kH, E, s);
  ar(E, size_t(M) * kH);
  MTP_CHK(s, "mtp.embed");
  if (c.tp == 1) {  // X = [rms(e) ‖ rms(h)] [M][6144]: mtp_linear's whole input
    dsk::rms_rows(E, kH, M, kH, norm_e, kEps, X, 2 * kH, s);
    mtp_rms_ptr(at<const bf16*>(I_HP), M, kH, norm_h, kEps, X + kH, 2 * kH, s);
  } else if (R == 0) {
    dsk::rms_rows(E, kH, M, kH, norm_e, kEps, X, kH, s);
  } else {
    mtp_rms_ptr(at<const bf16*>(I_HP), M, kH, norm_h, kEps, X, kH, s);
  }
  if (w4) lin4(l4, X, U, M);
  else gemm(kind, GemmOut{&lin, U, kH}, GemmAct{X, LK}, M, ws, s);
  ar(U, size_t(M) * kH);
  MTP_CHK(s, "mtp.u");
  dsk::rms_rows(U, kH, M, kH, attn_norm, kEps, A, kH, s);
  if (w4) lin4(kv4, A, KV, M);
  else gemm(kind, GemmOut{&kv_v, KV, 2 * kDsaDim}, GemmAct{A, kH}, M, ws, s);
  dsa_kv_store(KV, 2 * kDsaDim, KV + kDsaDim, 2 * kDsaDim, at<int>(I_RSLOT), at<int>(I_POS), M, kv, s);
  lin_forward(ikw, A, KW, M, s);
  idx_kstore(KW, kKw, IdxNorm{ikn_w, ikn_b}, at<int>(I_RSLOT), at<int>(I_POS), M, keys, s);
  MTP_CHK(s, "mtp.caches");
}

// The draft head's inputs for P3306 / P3307's factor (tools/draft_lowrank.py --states / --dstates): device rings of
// gd_cap() rows — the MTP's g (head_step) and the second drafter's hook rows (head_lr: every M5N_PROF_GDUMP_DFL_EVERY-th,
// default 4) — written to <prefix>.r<rank>.bin / <prefix>.dfl.r<rank>.bin: the rows since the last write every 64
// draft() calls, at the hook's eager calls and when the dump stops. Set at run time by mtp_gdump (server/lrbuild.py: the
// first start's factor) or by the test hook M5N_PROF_GDUMP=<prefix> (cap M5N_PROF_GDUMP_CAP, default 65,536)
namespace {
struct GRing {
  bf16* ring = nullptr;
  unsigned* seen = nullptr;
  unsigned wr = 0;  // (rows already in the file)
};
GRing g_gd[2];  // 0 the MTP, 1 the hook
int g_gcap = -1, g_grank = 0;  // (-1: the environment not read yet; the rings' rank: their file names)
std::string g_gpath;
int gd_env(const char* name, int dflt) {
  const char* e = std::getenv(name);
  return e && *e ? std::max(1, std::atoi(e)) : dflt;
}
void gd_init() {
  if (g_gcap >= 0) return;
  g_gcap = gd_env(PLUS_ENV("PROF_GDUMP_CAP"), 65536);
  const char* p = std::getenv(PLUS_ENV("PROF_GDUMP"));
  g_gpath = p && *p ? p : "";
}
const char* gdump_path() {
  gd_init();
  return g_gpath.empty() ? nullptr : g_gpath.c_str();
}
int gd_cap() {
  gd_init();
  return g_gcap;
}
int gd_every(int which) {
  static const int every = gd_env(PLUS_ENV("PROF_GDUMP_DFL_EVERY"), 4);
  return which ? every : 1;
}
bool capturing(cudaStream_t s) {
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  CUDA_CHECK(cudaStreamIsCapturing(s, &cs));
  return cs != cudaStreamCaptureStatusNone;
}
void gd_rows(int which, const bf16* g, int B, int rank, cudaStream_t s) {
  GRing& r = g_gd[which];
  if (!r.ring) {  // (made at a call outside a capture: a shape's first call is eager)
    if (capturing(s)) return;
    CUDA_CHECK(cudaMalloc(&r.ring, size_t(gd_cap()) * kH * 2));
    CUDA_CHECK(cudaMalloc(&r.seen, 4));
    CUDA_CHECK(cudaMemset(r.seen, 0, 4));
    g_grank = rank;
  }
  gdump_rows(g, B, kH, r.ring, r.seen, gd_every(which), gd_cap(), s);
}
unsigned gd_kept(int which) {  // rows in ring `which` (synchronizes the device)
  GRing& r = g_gd[which];
  if (!r.seen) return 0;
  unsigned n = 0;
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(&n, r.seen, 4, cudaMemcpyDeviceToHost));
  const unsigned e = unsigned(gd_every(which));
  return std::min<unsigned>((n + e - 1) / e, unsigned(gd_cap()));
}
void gd_flush(int which) {  // (host: outside any capture) the ring's rows not yet in its file appended
  GRing& r = g_gd[which];
  if (!r.ring || g_gpath.empty()) return;
  const unsigned n = gd_kept(which);
  if (n <= r.wr) return;
  std::vector<bf16> h(size_t(n - r.wr) * kH);
  CUDA_CHECK(cudaMemcpy(h.data(), r.ring + size_t(r.wr) * kH, h.size() * 2, cudaMemcpyDeviceToHost));
  const std::string f = g_gpath + (which ? ".dfl.r" : ".r") + std::to_string(g_grank) + ".bin";
  if (FILE* fh = std::fopen(f.c_str(), r.wr ? "ab" : "wb")) std::fwrite(h.data(), 2, h.size(), fh), std::fclose(fh);
  r.wr = n;
}
}  // namespace

long mtp_gdump_rows() { return long(gd_kept(0)) + long(gd_kept(1)); }

void mtp_gdump(const std::string& prefix, int cap) {
  gd_init();
  CUDA_CHECK(cudaDeviceSynchronize());  // (no draft call in flight)
  for (int w = 0; w < 2; w++) {
    gd_flush(w);  // (off or a new prefix: the rows not yet written go to the old prefix's files first)
    GRing& r = g_gd[w];
    if (r.ring) CUDA_CHECK(cudaFree(r.ring));
    if (r.seen) CUDA_CHECK(cudaFree(r.seen));
    r = GRing{};
  }
  g_gpath = prefix;
  if (cap > 0) g_gcap = cap;
}

// P3306 / P3307: out [M][VH] = the factor's scores of this rank's part, its K best (S slices) in idx, their logits from
// the NVFP4 copy's rows: written into out (fill: every other −inf — out is then the part's logit rows) and / or as
// records pk ({id in the whole vocabulary, bits}) for the gather
void Mtp::Impl::lr_head(const bf16* g, int M, float* out, bool fill, int K, int S, int* idx, int2* pk, cudaStream_t s) {
  lin_forward(lrb, g, UB, M, s);
  lin_forward_f32(lra, UB, out, M, s);
  lr_topsel(out, M, VH, K, S, idx, fill, s);
  lr_rerank(lmq.w, lmq.s, lmq.gs, kH, g, kH, idx, K, M, fill ? out : nullptr, VH, pk, R * VH, s);
}

// (test-only, M5N_PROF_LRCHK in synchronized steps — the staged parts: eager) the draft head's full rows beside the
// shortlist rows lf [B][V]: the share of rows whose full argmax is in the shortlist, the full softmax mass (T 1) the
// shortlist holds, the share of rows whose min_p 0.005 set (T 1) lies inside it and that set's mass held, the largest
// logit difference on the shortlist over the row's largest |logit|; a [lrchk] line (rank 0) every 64 rows
void Mtp::Impl::lr_check(const bf16* g, int B, const float* lf, cudaStream_t s) {
  static float *tmp = nullptr, *tf = nullptr;
  if (!tmp) {
    CUDA_CHECK(cudaMalloc(&tmp, size_t(S) * VH * 4));
    CUDA_CHECK(cudaMalloc(&tf, size_t(S) * V * 4));
  }
  lin_forward_f32(lmq, g, c.tp > 1 ? tmp : tf, B, s);
  if (c.tp > 1) {
    const AgPiece pc{tmp, tf, (long long)VH * 4, (long long)V * 4, 0, (long long)VH * 4, VH * 4};
    sh.comm->gather_rows(&pc, 1, B, s, false);
  }
  std::vector<float> full(size_t(B) * V), mine(size_t(B) * V);
  CUDA_CHECK(cudaMemcpyAsync(full.data(), tf, full.size() * 4, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaMemcpyAsync(mine.data(), lf, mine.size() * 4, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  static double n_rows = 0, hit = 0, mass = 0, mp_in = 0, mp_mass = 0, dmax = 0;
  for (int bb = 0; bb < B; bb++) {
    const float* f = full.data() + size_t(bb) * V;
    const float* m = mine.data() + size_t(bb) * V;
    int am = 0;
    float mx = f[0], amx = 0.f;
    for (int i = 0; i < V; i++) {
      if (f[i] > mx) mx = f[i], am = i;
      amx = std::max(amx, std::fabs(f[i]));
    }
    const double cut = double(mx) + std::log(0.005);
    double z = 0, zin = 0, zp = 0, zpin = 0, d = 0;
    bool all = true;
    for (int i = 0; i < V; i++) {
      const double e = std::exp(double(f[i]) - mx);
      const bool in = std::isfinite(m[i]);
      z += e;
      if (in) zin += e, d = std::max(d, double(std::fabs(m[i] - f[i])) / std::max(1e-6f, amx));
      if (f[i] >= cut) zp += e, zpin += in ? e : 0.0, all = all && in;
    }
    n_rows++, hit += std::isfinite(m[am]), mass += zin / z, mp_in += all, mp_mass += zpin / zp, dmax = std::max(dmax, d);
  }
  if (R == 0 && long(n_rows) % 64 < B)
    qlog::info("lrchk", "%.0f rows · full argmax in the shortlist %.4f · softmax mass held %.4f · min_p 0.005 set inside "
               "%.4f, its mass held %.4f · max |Δ logit| / max |logit| %.2e", n_rows, hit / n_rows, mass / n_rows,
               mp_in / n_rows, mp_mass / n_rows, dmax);
}

void Mtp::Impl::head_step(int k, int B) {
  cudaStream_t s = st();
  const bf16* g = step(G, k);
  float* lf = LF + size_t(k) * S * V;
  float* lh = c.tp == 1 ? lf : LH;  // (tp 1: the whole vocabulary — the logit rows themselves)
  if (gdump_path()) gd_rows(0, g, B, R, s);
  const bool lr = head == kMtpHeadNvfp4 && lmq.w && LR && patch::on(patch::mtp_lrhead);
  if (lr) lr_head(g, B, lh, c.tp == 1, lrk, lrs, LRI, c.tp > 1 ? PK : nullptr, s);  // P3306
  else if (head == kMtpHeadNvfp4 && lmq.w) lin_forward_f32(lmq, g, lh, B, s);
  else lin_forward_f32(*sh.head, g, lh, B, s);
  MTP_CHK(s, "mtp.head");
  if (c.tp > 1 && lr) {  // P3306: both ranks' records → the full rows
    const AgPiece pc{PK, PK2, (long long)lrk * 8, (long long)lrk * 16, 0, (long long)lrk * 8, lrk * 8};
    sh.comm->gather_rows(&pc, 1, B, s, false);
    lr_unpack(PK2, 2 * lrk, B, lf, V, s);
    MTP_CHK(s, "mtp.logits_ag");
  } else if (c.tp > 1) {
    const AgPiece pc{LH, lf, (long long)VH * 4, (long long)V * 4, 0, (long long)VH * 4, VH * 4};
    sh.comm->gather_rows(&pc, 1, B, s, false);
    MTP_CHK(s, "mtp.logits_ag");
  }
  if (lr) {
    static const bool chk = std::getenv(PLUS_ENV("PROF_LRCHK")) != nullptr;
    if (chk && sync_mode()) lr_check(g, B, lf, s);
  }
  sample_rows(lf, B, V, at<float>(I_TEMP), at<int>(I_TOPK), at<float>(I_TOPP), at<float>(I_MINP), at<uint64_t>(I_SEED),
              at<uint64_t>(I_CTR) + size_t(k) * S, TOK + size_t(k) * S, PRB + size_t(k) * S, s);
  if (gconf) greedy_conf_rows(lf, B, V, at<float>(I_TEMP), TOK + size_t(k) * S, PRB + size_t(k) * S, s);
  MTP_CHK(s, "mtp.sample");
}

// the layer's rest for B rows: a in AL (step k's u in UC[k], its KV / key written), → G[k] and the step's drafts
void Mtp::Impl::layer(int k, int B, bool sel, int bucket) {
  cudaStream_t s = st();
  const bf16* u = step(UC, k);
  if (w4) lin_forward(q4, AL, Q, B, s);
  else gemm(kGemmDec, GemmOut{&q_v, Q, kQ}, GemmAct{AL, kH}, B, ws, s);
  dsa_qnorm(AL, kH, IdxNorm{iqn_w, iqn_b}, B, Y, kH, s);
  if (w4) lin_forward(iq4, Y, IQ, B, s);
  else gemm(kGemmDec, GemmOut{&iq, IQ, kIq}, GemmAct{Y, kH}, B, ws, s);
  idx_query(IQ, kIq, KWL + kIdxDim, kKw, B, Q8, WQ, s);
  MTP_CHK(s, "mtp.q");
  const DsaSeq* sq = at<DsaSeq>(I_SEQ) + size_t(k) * S;
  if (sel) {
    idx_select(Q8, WQ, sq, B, B, bucket, false, keys, CAND, idx_ws, idx_wsb, s);
    if (c.tp > 1) {
      const AgPiece pc{CAND, C2, (long long)kDsaTop * 8, (long long)kDsaTop * 8, 0, (long long)B * kDsaTop * 8,
                       kDsaTop * 8};
      sh.comm->gather_rows(&pc, 1, B, s, false);
    }
  }
  // (no selection: every row dense — the lists are not read; tp 1: the one list is CAND)
  idx_merge(c.tp == 1 ? CAND : C2, c.tp, sq, B, B, IDX, CNT, s);
  MTP_CHK(s, "mtp.select");
  if (c.tp == 1) {  // every token here: o itself (dsa_attn nrank 1)
    DsaOut out;
    out.o = O, out.ldo = kQ;
    dsa_attn(Q, kQ, IDX, CNT, at<int>(I_LSLOT), B, kv, out, dsa_ws, false, s);
  } else {
    DsaOut out;
    out.part = PART, out.part_bf16 = false, out.ldp = kQ, out.lse = LSE, out.ldl = kDsaHeads;
    dsa_attn(Q, kQ, IDX, CNT, at<int>(I_LSLOT), B, kv, out, dsa_ws, false, s);
    {  // the two ranks' partials (fp32, all 16 heads): rank r's at PX row + r · 4096, LX row + r · 16
      const AgPiece x[2] = {AgPiece{PART, PX, (long long)kQ * 4, (long long)kQ * 8, 0, (long long)kQ * 4, kQ * 4},
                            AgPiece{LSE, LX, kDsaHeads * 4, kDsaHeads * 8, 0, kDsaHeads * 4, kDsaHeads * 4}};
      sh.comm->gather_rows(x, 2, B, s, false);
    }
    dsa_merge(PX, LX, PX + kQ, LX + kDsaHeads, 2 * kQ, 2 * kDsaHeads, false, B, 0, kDsaHeads, O, kQ, s);
  }
  MTP_CHK(s, "mtp.attn");
  bf16* att = step(ATT, k);
  bf16* r = step(RR, k);
  if (w4) lin_forward(wo4, O, att, B, s);
  else gemm(kGemmDec, GemmOut{&wo, att, kH}, GemmAct{O, kQ}, B, ws, s);
  CUDA_CHECK(cudaMemcpyAsync(r, u, size_t(B) * kH * 2, cudaMemcpyDeviceToDevice, s));
  dsk::add_norm(r, att, ffn_norm, B, kH, kEps, NF, s);  // r = bf16(att + u), nf = rms(r)
  dsk::rms_rows(u, kH, B, kH, sc_norm, kEps, C, kH, s);  // the shortcut: the layer's input u
  MTP_CHK(s, "mtp.o");
  lin_forward_f32(router, C, LG, B, s);
  moe_route(LG, kMoeExperts, rbias, B, IDS, WT, s);
  lin_forward(w4 ? dn4 : down, C, Z, B, s);
  bf16* shp = MB + size_t(B) * kMoeLatent;  // the shared partials [B][3072] behind the latent partials [B][768]
  moe_experts(ex, msc, Z, kMoeLatent, IDS, WT, B, MB, kMoeLatent, s);
  if (w4) {
    lin_forward(s14, NF, SH1, B, s);
    mtp_relu2(SH1, long(B) * SH, gemm_model().relu2_c, s);
    lin_forward(s24, SH1, shp, B, s);
  } else {
    gemm(kGemmDec, GemmOut{&sh1, SH1, SH, kEpiRelu2}, GemmAct{NF, kH}, B, ws, s);
    gemm(kGemmDec, GemmOut{&sh2, shp, kH}, GemmAct{SH1, SH}, B, ws, s);
  }
  MTP_CHK(s, "mtp.moe");
  ar(MB, size_t(B) * kMb);  // (elementwise: one call over both parts)
  MTP_CHK(s, "mtp.moe_ar");
  moe_latent_norm(MB, kMoeLatent, lnorm, B, LN, kMoeLatent, s);
  lin_forward(w4 ? up4 : upl, LN, RT, B, s);
  mtp_out_norm(RT, kH, shp, kH, r, kH, B, kH, norm, kEps, step(G, k), kH, s);
  MTP_CHK(s, "mtp.g");
  head_step(k, B);
}

void Mtp::Impl::back(int B, bool sel, int bucket) {
  cudaStream_t s = st();
  const int* lrow = at<int>(I_LROW);
  gather_rows(A, long(kH) * 2, lrow, B, AL, long(kH) * 2, kH * 2, s);
  gather_rows(U, long(kH) * 2, lrow, B, UC, long(kH) * 2, kH * 2, s);
  gather_rows(KW, long(kKw) * 2, lrow, B, KWL, long(kKw) * 2, kKw * 2, s);
  layer(0, B, sel, bucket);
}

void Mtp::Impl::chain_step(int k, int B, bool sel, int bucket) {
  cudaStream_t s = st();
  mtp_embed(sh.embed, sh.vocab_off, sh.vocab_rows, TOK + size_t(k - 1) * S, nullptr, B, kH, E, s);
  ar(E, size_t(B) * kH);
  MTP_CHK(s, "mtp.c_embed");
  if (c.tp == 1) {  // X = [rms(e) ‖ rms(g_{k−1})] [B][6144]
    dsk::rms_rows(E, kH, B, kH, norm_e, kEps, X, 2 * kH, s);
    dsk::rms_rows(step(G, k - 1), kH, B, kH, norm_h, kEps, X + kH, 2 * kH, s);
  } else if (R == 0) {
    dsk::rms_rows(E, kH, B, kH, norm_e, kEps, X, kH, s);
  } else {
    dsk::rms_rows(step(G, k - 1), kH, B, kH, norm_h, kEps, X, kH, s);
  }
  bf16* u = step(UC, k);
  if (w4) lin_forward(l4, X, u, B, s);
  else gemm(kGemmDec, GemmOut{&lin, u, kH}, GemmAct{X, LK}, B, ws, s);
  ar(u, size_t(B) * kH);
  dsk::rms_rows(u, kH, B, kH, attn_norm, kEps, AL, kH, s);
  const int* cpos = at<int>(I_CPOS) + size_t(k) * S;
  if (w4) lin_forward(kv4, AL, KV, B, s);
  else gemm(kGemmDec, GemmOut{&kv_v, KV, 2 * kDsaDim}, GemmAct{AL, kH}, B, ws, s);
  dsa_kv_store(KV, 2 * kDsaDim, KV + kDsaDim, 2 * kDsaDim, at<int>(I_LSLOT), cpos, B, kv, s);
  lin_forward(ikw, AL, KWL, B, s);
  idx_kstore(KWL, kKw, IdxNorm{ikn_w, ikn_b}, at<int>(I_LSLOT), cpos, B, keys, s);
  MTP_CHK(s, "mtp.c_caches");
  layer(k, B, sel, bucket);
}

void Mtp::Impl::forward(int M, int B, bool sel, int bucket) {
  front(M, kGemmDec);
  back(B, sel, bucket);
  for (int k = 1; k < k_end; k++) chain_step(k, B, sel, bucket);
}

void Mtp::Impl::get_step(int k, int B) {
  cudaStream_t s = st();
  CUDA_CHECK(cudaMemcpyAsync(htok + size_t(k) * S, TOK + size_t(k) * S, size_t(B) * 4, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaMemcpyAsync(hprb + size_t(k) * S, PRB + size_t(k) * S, size_t(B) * 4, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
}

// ---- calls ---------------------------------------------------------------------------------------------------------
void Mtp::feed(const bf16* h, long ldh, const std::vector<MtpRows>& rows, bool prefill) {
  auto& P = *p_;
  cudaStream_t s = P.st();
  struct Seg {
    int slot, pos0, n;
    const bf16* h0;
    const int* next;
    const bf16* const* e;
  };
  std::vector<Seg> segs;
  for (const auto& r : rows) {
    if (r.slot < 0 || r.slot >= P.S || r.n < 0 || r.pos0 < 0 || int(r.next.size()) != r.n ||
        (!r.e.empty() && int(r.e.size()) != r.n) || r.pos0 + r.n > P.c.max_pos)
      qlog::fail("mtp", "feed: slot %d · positions %d + %d · %zu next tokens · %zu image rows", r.slot, r.pos0, r.n,
                 r.next.size(), r.e.size());
    if (!r.n) continue;
    auto& q = P.sl[r.slot];
    int n = r.n;
    if (r.next[n - 1] < 0) {  // the prompt's last row: held
      CUDA_CHECK(cudaMemcpyAsync(P.pend + size_t(r.slot) * kH, h + size_t(r.row + n - 1) * ldh, kH * 2,
                                 cudaMemcpyDeviceToDevice, s));
      n--;
      q.held = true;
    } else {
      q.held = false;
    }
    for (int i = 0; i < n; i++)
      if (r.next[i] < 0) qlog::fail("mtp", "feed: slot %d row %d has no next token", r.slot, i);
    if (r.pos0 > q.next) qlog::warn("mtp", "feed: slot %d rows from %d, drafter rows end at %ld (gap)", r.slot, r.pos0, q.next);
    q.next = r.pos0 + n;
    if (n) segs.push_back({r.slot, r.pos0, n, h + size_t(r.row) * ldh, r.next.data(), r.e.empty() ? nullptr : r.e.data()});
  }
  size_t si = 0;
  int off = 0;
  while (si < segs.size()) {
    P.clear_host();
    int M = 0;
    while (si < segs.size() && M < P.FR) {
      const Seg& g = segs[si];
      const int n = std::min(g.n - off, P.FR - M);
      for (int i = 0; i < n; i++) {
        P.h_ids.push_back(g.next[off + i]), P.h_pos.push_back(g.pos0 + off + i), P.h_rslot.push_back(g.slot);
        P.h_hp.push_back(g.h0 + size_t(off + i) * ldh), P.h_ep.push_back(g.e ? g.e[off + i] : nullptr);
      }
      M += n, off += n;
      if (off == g.n) si++, off = 0;
    }
    P.send();
    P.w4 = !prefill && P.l4.w && patch::on(patch::mtp_w4);  // (prompt rows: the MXFP8 form)
    P.front(M, prefill && M > kGemmMaxDecRows ? kGemmPrefill : kGemmDec);
  }
}

void Mtp::draft(const std::vector<SpecSeq*>& seqs, const bf16* h, long ldh, const std::vector<MtpRows>& rows,
                Spec& spec, int kov) {
  auto& P = *p_;
  cudaStream_t s = P.st();
  if (seqs.size() != rows.size()) qlog::fail("mtp", "draft: %zu sequences, %zu row sets", seqs.size(), rows.size());
  // sequences whose chain would pass the context: their rows into the caches only, no drafts
  std::vector<MtpRows> cache_only;
  for (size_t b = 0; b < seqs.size(); b++) {
    SpecSeq& q = *seqs[b];
    const MtpRows& r = rows[b];
    if (q.slot < 0 || q.slot >= P.S || r.slot != q.slot) qlog::fail("mtp", "draft: slot %d / rows of slot %d", q.slot, r.slot);
    if (long(q.pos) + P.ND - 1 <= P.c.max_pos) continue;
    if (r.n) {
      MtpRows f = r;
      f.next.push_back(q.last);
      cache_only.push_back(std::move(f));
    }
  }
  if (!cache_only.empty()) feed(h, ldh, cache_only, false);
  P.clear_host();
  std::vector<SpecSeq*> on;  // the sequences that draft (a source row exists)
  std::vector<int> on_ix;    // … their index in seqs
  int maxp = 0;
  bool held = false;  // some sequence drafts from its held prompt row (its first drafts)
  for (size_t b = 0; b < seqs.size(); b++) {
    SpecSeq& q = *seqs[b];
    const MtpRows& r = rows[b];
    q.drafts.clear(), q.conf.clear(), q.qp.clear();
    auto& z = P.sl[q.slot];
    if (long(q.pos) + P.ND - 1 > P.c.max_pos) {
      z.held = false, z.next = q.pos;
      spec.qd[q.slot].prob = false;
      continue;
    }
    const int M0 = int(P.h_ids.size());
    if (r.n == 0) {
      if (!z.held || z.next != q.pos - 1) {
        spec.qd[q.slot].prob = false;
        continue;  // no source row: no drafts this round
      }
      P.h_ids.push_back(q.last), P.h_pos.push_back(q.pos - 1), P.h_rslot.push_back(q.slot);
      P.h_hp.push_back(P.pend + size_t(q.slot) * kH), P.h_ep.push_back(nullptr);
      held = true;
      z.nonce = 0;  // a request's first drafts: its draft randomness counts from here
    } else {
      if (r.pos0 + r.n != q.pos || int(r.next.size()) != r.n - 1 || r.pos0 < 0 ||
          (!r.e.empty() && int(r.e.size()) != r.n))
        qlog::fail("mtp", "draft: slot %d rows %d + %d end ≠ q.pos − 1 = %d (or %zu next tokens, %zu image rows)",
                   q.slot, r.pos0, r.n, q.pos - 1, r.next.size(), r.e.size());
      if (r.pos0 > z.next) qlog::warn("mtp", "draft: slot %d rows from %d, drafter rows end at %ld (gap)", q.slot, r.pos0, z.next);
      for (int i = 0; i < r.n; i++) {
        P.h_ids.push_back(i + 1 < r.n ? r.next[i] : q.last), P.h_pos.push_back(r.pos0 + i), P.h_rslot.push_back(q.slot);
        P.h_hp.push_back(h + size_t(r.row + i) * ldh), P.h_ep.push_back(r.e.empty() ? nullptr : r.e[i]);
      }
    }
    z.held = false, z.next = q.pos;
    const int n = int(P.h_ids.size()) - M0, bi = int(on.size());
    for (int k = 0; k < P.ND; k++) {
      P.h_seq[size_t(k) * P.S + bi] = DsaSeq{q.slot, q.pos - 1 + k, bi, 1};
      P.h_cpos[size_t(k) * P.S + bi] = q.pos - 1 + k;
    }
    P.h_lrow.push_back(M0 + n - 1), P.h_lslot.push_back(q.slot);
    P.h_temp.push_back(q.temp), P.h_topk.push_back(q.top_k), P.h_topp.push_back(q.top_p), P.h_minp.push_back(q.min_p);
    P.h_seed.push_back(q.seed);
    const uint64_t nonce = ++z.nonce;
    for (int k = 0; k < P.ND; k++) P.h_ctr[size_t(k) * P.S + bi] = (uint64_t(uint32_t(q.pos + 1 + k))) | (nonce << 32);
    maxp = std::max(maxp, q.pos - 1);
    on.push_back(&q), on_ix.push_back(int(b));
  }
  const int B = int(on.size()), M = int(P.h_ids.size());
  if (!B) return;
  if (M > P.c.max_rows) qlog::fail("mtp", "draft: %d step-0 rows > %d", M, P.c.max_rows);
  // the selection runs when some row of the call sees more than 2048 positions (else every row is dense)
  const long last = long(maxp) + P.ND - 1;  // the call's largest row position
  const bool sel = last + 1 > kDsaTop;
  int bucket = 0;
  if (sel) {
    long bk = 4096;
    while (bk < last + 1) bk <<= 1;
    bucket = int(std::min<long>(bk, std::max<long>(P.c.max_pos, last + 1)));
  }
  bool anyq = false, anyg = false;
  for (int b = 0; b < B; b++) anyq |= on[b]->temp > 0.f, anyg |= !(on[b]->temp > 0.f);
  if (anyq) spec.qs_alloc();
  if (spec.ndraft() < P.ND) qlog::fail("mtp", "draft: the round loop holds %d drafts a round, the chain %d", spec.ndraft(), P.ND);
  const int qnd = spec.ndraft();
  CUDA_CHECK(cudaEventRecord(P.ev0, s));
  P.send();
  const bool gr = P.c.graphs && !P.eager && !sync_mode();
  const bool adapt = patch::on(patch::spec_adapt), grule = adapt && patch::on(patch::spec_greedy);
  const bool joint = P.cost.on();  // the round's lengths by the cost table (lengths())
  P.w4 = P.l4.w && patch::on(patch::mtp_w4);  // (keyed: patch::hash() in every graph key)
  // the whole chain: a given count; P684 off; with a cost table — the full chain (lengths() picks the verified rows);
  // else rule.fixed (core/spec.h)
  const int ke = kov > 0 ? std::min(P.ND, kov) : !adapt || joint ? P.ND : std::min(P.ND, std::max(1, spec.rule.fixed));
  std::vector<int> nk(B, ke);
  int steps = ke;
  // greedy rows' q probability = their argmax's (the rules' input: P809's stopping rule, lengths())
  P.gconf = anyg && (grule || joint);
  // P3006 mtp_len_cut: a round whose lengths come from the table (joint, not P684's call) draws the chain step by step,
  // chain step k only while lengths() could verify some sequence's draft k + 1 (model/mtp_len.h mtp_len_more: from the
  // drafts' qp so far — a stopping time; every verify length the whole chain's)
  const bool lcut = kov <= 0 && !held && joint && patch::on(patch::mtp_len_cut) && (!adapt || B > spec.rule.solo);
  if (!lcut && (kov > 0 || !adapt || B > spec.rule.solo || held)) {
    P.k_end = ke;
    auto fwd = [&] { P.forward(M, B, sel, bucket); };
    if (gr) {
      const std::vector<long> key{B, M, ke, sel, bucket, P.head, long(P.gconf), patch::hash()};
      P.graphs.run(key, 1, P.c.graph_cap, s, fwd, [&](int) { fwd(); });
    } else {
      fwd();
    }
    CUDA_CHECK(cudaMemcpyAsync(P.htok, P.TOK, size_t(P.ND) * P.S * 4, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(P.hprb, P.PRB, size_t(P.ND) * P.S * 4, cudaMemcpyDeviceToHost, s));
  } else {
    // P684 (core/spec.h SpecRule): step 0, then chain step k only while some sequence's rule continues — each piece its
    // own graph, its drafts and q probabilities read back before the next is decided (every rank the same values);
    // P3006: the same pieces, chain step k only while lengths() could verify a draft k + 1
    P.k_end = 1;
    auto f0 = [&] { P.forward(M, B, sel, bucket); };
    if (gr) {
      const std::vector<long> key{B, M, 1, sel, bucket, P.head, long(P.gconf), -1, patch::hash()};
      P.graphs.run(key, 1, P.c.graph_cap, s, f0, [&](int) { f0(); });
    } else {
      f0();
    }
    P.get_step(0, B);
    std::vector<char> go(B);
    std::vector<float> qp(P.ND);
    std::vector<MtpLenSeq> lq;  // P3006: the round as lengths() will see it (the drafting sequences' qp so far)
    std::vector<float> lqp;
    auto decide = [&](int n) {  // after n drafts: which sequences draft n + 1
      if (lcut) {
        lq.assign(seqs.size(), MtpLenSeq{});
        for (size_t i = 0; i < seqs.size(); i++) lq[i].cap = seqs[i]->cap, lq[i].prob = seqs[i]->temp > 0.f;
        lqp.assign(size_t(B) * (n + 1), 0.f);  // (qp[n]: draft n + 1's own, not drawn — never read for its own pick)
        for (int b = 0; b < B; b++) {
          float* x = lqp.data() + size_t(b) * (n + 1);
          for (int i = 0; i < n; i++) x[i] = P.hprb[size_t(i) * P.S + b];
          lq[on_ix[b]].qp = x, lq[on_ix[b]].drafts = n + 1;
        }
        const bool more = mtp_len_more(lq, P.cost, n);
        std::fill(go.begin(), go.end(), char(more));  // (a chain step draws every sequence's next draft)
        return more;
      }
      bool any = false;
      for (int b = 0; b < B; b++) {
        if (nk[b] < n) { go[b] = 0; continue; }  // (stopped earlier)
        const bool smp = on[b]->temp > 0.f;
        if (smp || grule) {
          for (int i = 0; i < n; i++) qp[i] = P.hprb[size_t(i) * P.S + b];
          go[b] = spec.rule.next(qp.data(), n, P.ND, !smp);
        } else {
          go[b] = n < std::min(P.ND, std::max(1, spec.rule.fixed));
        }
        any |= bool(go[b]);
      }
      return any;
    };
    std::fill(nk.begin(), nk.end(), 1);
    steps = 1;
    for (int k = 1; k < P.ND && decide(k); k++) {
      auto fk = [&] { P.chain_step(k, B, sel, bucket); };
      if (gr) {
        const std::vector<long> key{B, k, sel, bucket, P.head, long(P.gconf), -2, patch::hash()};
        P.graphs.run(key, 1, P.c.graph_cap, s, fk, [&](int) { fk(); });
      } else {
        fk();
      }
      P.get_step(k, B);
      for (int b = 0; b < B; b++) nk[b] += go[b];
      steps = k + 1;
    }
  }
  for (int b = 0; b < B; b++) {
    SpecSeq& q = *on[b];
    Spec::QDraw& w = spec.qd[q.slot];
    w.prob = q.temp > 0.f;
    if (!w.prob) continue;
    w.t = q.temp, w.tp = q.top_p, w.mp = q.min_p, w.tk = q.top_k, w.sparse = false;
    CUDA_CHECK(cudaMemcpy2DAsync(spec.qs + size_t(q.slot) * qnd * P.V, size_t(P.V) * 4, P.LF + size_t(b) * P.V,
                                 size_t(P.S) * P.V * 4, size_t(P.V) * 4, steps, cudaMemcpyDeviceToDevice, s));
  }
  if (gdump_path()) {  // (the dump: its rows to the files every 64 calls)
    static unsigned nd = 0;
    if (++nd % 64 == 0) gd_flush(0), gd_flush(1);
  }
  CUDA_CHECK(cudaEventRecord(P.ev1, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, P.ev0, P.ev1));
  P.last_ms = ms;
  for (int b = 0; b < B; b++) {
    const int n = nk[b];
    on[b]->drafts.resize(n), on[b]->qp.resize(n);
    for (int k = 0; k < n; k++) {
      on[b]->drafts[k] = P.htok[size_t(k) * P.S + b];
      on[b]->qp[k] = P.hprb[size_t(k) * P.S + b];
    }
  }
}

std::vector<int> Mtp::lengths(const std::vector<SpecSeq*>& seqs) const {
  std::vector<MtpLenSeq> q(seqs.size());
  for (size_t b = 0; b < seqs.size(); b++) {
    const SpecSeq& x = *seqs[b];
    q[b] = MtpLenSeq{x.qp.data(), int(std::min(x.drafts.size(), x.qp.size())), x.cap, x.temp > 0.f};
    if (x.qp.empty() && !x.drafts.empty())  // (spec_round_copy: copied tokens — the chain's drafts carry qp)
      q[b].copy = true, q[b].drafts = int(x.drafts.size());
  }
  return mtp_lengths(q, p_->cost);
}

void Mtp::set_cost(const MtpCost& c) {
  if (c.on() && c.ms.size() < size_t(c.rmax + 1)) qlog::fail("mtp", "set_cost: %zu ms for rmax %d", c.ms.size(), c.rmax);
  p_->cost = c;
}

void Mtp::reset(int slot, long q) {
  auto& P = *p_;
  if (slot < 0 || slot >= P.S || q < 0) qlog::fail("mtp", "reset: slot %d at %ld", slot, q);
  P.sl[slot] = Impl::Slot{};
  P.sl[slot].next = q;
}

void Mtp::rewind(int slot, long q) {
  auto& P = *p_;
  if (slot < 0 || slot >= P.S) qlog::fail("mtp", "rewind: slot %d", slot);
  auto& z = P.sl[slot];
  if (z.next > q || (z.held && z.next >= q)) z.next = q, z.held = false;
}

void Mtp::hold(int slot, long pos, const bf16* h) {
  auto& P = *p_;
  if (slot < 0 || slot >= P.S || pos < 0) qlog::fail("mtp", "hold: slot %d at %ld", slot, pos);
  CUDA_CHECK(cudaMemcpyAsync(P.pend + size_t(slot) * kH, h, kH * 2, cudaMemcpyDeviceToDevice, P.st()));
  auto& z = P.sl[slot];
  z.held = true, z.next = pos;
}

void Mtp::drop_graphs(bool keep_pinned) {
  if (keep_pinned) p_->graphs.drop_unpinned();
  else p_->graphs.clear();
}
void Mtp::pin_graphs() { p_->graphs.pin(); }
size_t Mtp::graphs_held() const { return p_->graphs.held(); }
size_t Mtp::graph_cap() const { return p_->c.graph_cap; }

// ---- tests -----------------------------------------------------------------------------------------------------------
const float* Mtp::t_logits(int k) const { return p_->LF + size_t(k) * p_->S * p_->V; }
const bf16* Mtp::t_u(int k) const { return p_->step(p_->UC, k); }
const bf16* Mtp::t_att(int k) const { return p_->step(p_->ATT, k); }
const bf16* Mtp::t_r(int k) const { return p_->step(p_->RR, k); }
const bf16* Mtp::t_g(int k) const { return p_->step(p_->G, k); }
void Mtp::t_eager(bool on) { p_->eager = on; }
const Lin* Mtp::head_nvfp4() const { return p_->lmq.w ? &p_->lmq : nullptr; }
int Mtp::lr_rank() const { return p_->LR; }

bool Mtp::head_lr(const bf16* h, int M, float* out, cudaStream_t s) {
  auto& P = *p_;
  if (gdump_path()) {
    gd_rows(1, h, M, P.R, s);
    if (!capturing(s)) gd_flush(1);
  }
  if (!P.LR || !P.lmq.w || !P.DLRI || M > P.lr_rows || !patch::on(patch::dfl_lrhead)) return false;
  P.lr_head(h, M, out, true, P.lrkd, P.lrsd, P.DLRI, nullptr, s);
  return true;
}

void Mtp::t_head(int h) {
  if (h == kMtpHeadNvfp4 && !p_->lmq.w) qlog::fail("mtp", "t_head: no NVFP4 copy (MtpCfg::head / t_all)");
  p_->head = h;
}
double Mtp::t_last_ms() const { return p_->last_ms; }

}  // namespace PLUS_NS
