// model.cc — the Mistral 5 Nano engine on this rank (contract: model.h): weights, buffers, caches (core/cache), the
// step's host inputs and scheduling (eager base; derived: the decode path's step graph with prefetches and parts,
// prefill lanes), the GDP verify records, the drafter hooks, the memory bounds (plan.md §7).
//
// Decided here (S3, 12-18):
//   · caches (KV FP8, split by position — dsa.md): a DSA layer's 528-byte KV rows and its indexer keys (64-token blocks
//     of 8448 B) live on the owner of their 256-token page (rank (t >> 8) & 1), each rank's pages contiguous a slot
//     (core/cache split kinds: the slot stride a whole number of pages); the GDP state blobs (S + conv, 443,904 B a
//     layer a slot) with record-mode verify rows (core/cache.h: commit stores keep, the next verify / step replays it).
//     A token: 8 × (528 + 132) / 2 = 2,640 B a rank; a slot's GDP state 13.55 MiB + records 5.44 MiB a rank, at start.
//   · DSA under the split: each rank attends all 16 heads over the selected tokens it owns → fp32 partial + lse, both
//     ranks' gathered (16 KiB + 64 B a row) and merged exactly on both → wo replicated (the reference's one GEMM, no
//     all-reduce). The lists: each rank's top-2048 of its own tokens gathered (16 KiB a row), the exact merge.
//   · lm_head logits fp32 (bf16 MMA, fp32 sums: the official head_dtype float32).
//   · memory (plan.md §7): step graphs at most graph_cap (LRU; none below the hard floor), the warm-up's graphs counted
//     and the rest reserved by the post-load check; every workspace and slot state made at start; taps (tests) only
//     beyond that.
// Decided here for world 1 (one GPU, tp1 12-19; the same build — EngineCfg::world from cluster.world):
//   · caches: the DSA KV rows and indexer keys unsplit (split 1: every 256-token page on the rank, contiguous a slot) —
//     8 × (528 + 132) = 5,280 B a token (+ the drafter's 660: 5,940); the GDP state blobs at 24 heads (887,808 B a layer
//     a slot: 27.1 MiB a slot) + records (89,184 B a row × 16: 43.6 MiB a slot), at start.
//   · DSA: the rank's top-2048 list is the selection (idx_merge of one list: tokens ascending + count) and dsa_attn
//     writes the 16 heads' o itself (nrank 1) — no partials, no lse, no merge; PART / PART2 / LSE / CAND2 not made.
//   · the ops carry no collectives (layer.cc: every all-reduce / gather a sum or copy of one part); lm_head over the
//     whole vocabulary straight into LOG (no LOGH, no gather); SP (P261) off — and with it the route's RWP copies.
//   · the vision tower's call buffers in Y / H1 / CAND / QKV / O / IDX (free between steps) instead of the DSA merge
//     buffers it borrows at TP2.
#include "model/model.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <malloc.h>
#include <type_traits>

#include "core/iface.h"
#include "core/log.h"
#include "core/mem.h"
#include "core/stage.h"
#include "kernels/misc/misc.h"
#include "model/layer.h"
#include "model/patches.h"

namespace PLUS_NS {

namespace {
constexpr long kSlack = 64;  // positions mapped past a reservation (core/cache.h)
// idx_select's max_pos of a step: rounded up so that a decode graph serves 16K positions (the lists are exact, the
// bound only sizes the grid / workspace and picks among paths that give the same list — dsa.md)
// P840 at TP2: verify steps of at least this many rows — every size since 2027-01-01 (nano-spd r1, step_prof at 8,225,
// window 5.3, off → on: 1 row 16.7 → 16.3 ms, 4 rows 19.9 → 19.1, 4 × 1 20.8 → 20.5, 4 × 4 31.0 → 30.7), after kernels/cert
// stopped a part with no kept tile from falling back to its whole head (b5's 1-row loss, 16.7 → 18.5: the peer waited for
// that full head at the logits' gather). Was 9 (12-30 b5 / b6)
constexpr int kCertMinRowsTp2 = 1;
int pos_bucket(int p, long cap) { return int(std::min<long>(((long(p) >> 14) + 1) << 14, cap)); }
template <class T>
T* dmalloc(size_t n) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
  return static_cast<T*>(p);
}
}  // namespace

Engine::Engine(const EngineCfg& c) : c_(c) {
  if (c_.slots < 1 || c_.ctx < 64 || c_.max_rows < 1 || c_.logit_rows < 1 || c_.ndraft < 1 || c_.ndraft > kMtpDrafts)
    qlog::fail("model", "config: %d slots, ctx %ld, %d rows, %d logit rows, %d drafts", c_.slots, c_.ctx, c_.max_rows,
               c_.logit_rows, c_.ndraft);
  if (c_.world != 1 && c_.world != 2) qlog::fail("model", "world %d (2: the pair, 1: one GPU)", c_.world);
  const int W = c_.world;
  {  // this rank's slices (TP2: kGdpH / kGdpN / kGdpCore, 6144, 2048, kVocabHalf — the members' defaults)
    const GdpShape g = gdp_shape(kGdpHeads / W);
    g_heads_ = g.h, g_n_ = g.n, g_core_ = g.core;
    ffn_dense_ = kDenseHidden / W, ffn_shared_ = kSharedHidden / W, vocab_r_ = kVocab / W;
  }
  c_.logit_rows = std::max(c_.logit_rows, c_.slots);
  const double mem0 = mem_available_gib(false);
  CUDA_CHECK(cudaSetDevice(0));
  CUDA_CHECK(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking));
  qlog::info("model", "rank %d · patches: %s", c_.rank, patch::active().c_str());
  w_ = std::make_unique<Weights>(c_.model_dir, c_.table, c_.rank, W);
  {  // (world 2: Comm(rank, head_ip, port)'s Topo — core/comm.cc topo2; world 1: no bootstrap, collectives pass through)
    Topo t;
    t.world = W, t.rank = c_.rank, t.head_ip = c_.head_ip, t.port = c_.port;
    comm_ = std::make_unique<Comm>(t);
  }
  pc_ = std::make_unique<CommP>(*comm_);
  W_ = load_model(*w_, LoadOpts{});  // (the MTP layer: the drafter's own upload below)
  {  // P4887 gdp_owo: the whole wo in every GDP block (else its plan form never runs)
    int ng = 0, nw = 0;
    for (const auto& B : W_.blocks)
      if (!B.dsa) ng++, nw += B.g.wof.w != nullptr;
    owo_loaded_ = ng && nw == ng;
    if (nw) qlog::info("model", "rank %d · P4887 gdp_owo: the whole gdp.wo in %d of %d GDP blocks", c_.rank, nw, ng);
  }
  cert_stat_ = std::getenv(PLUS_ENV("CERT_STAT")) != nullptr;  // (P840 tests)
  if (const char* e = std::getenv(PLUS_ENV("CERT_TEST_WIN"))) cert_test_win_ = float(std::atof(e));
  // P3301: the second drafter beside the MTP (model/dfl_pick.cc; off by default: nothing made) — its verify rounds take
  // up to 16 rows a sequence (the GDP records), within a decode-kind step's rows
  if (c_.mtp && patch::on(patch::dflash2)) dfl_load();
  if (dfl_) c_.logit_rows = std::max(c_.logit_rows, std::min(c_.slots * kMaxSeqRows, kDecMaxRows));

  // ---- workspaces (load time, whatever the patch state)
  const int MR = c_.max_rows;
  gws_ = gemm_ws_alloc(MR, ffn_dense_, ffn_dense_);  // (the widest activation k: the dense w2's hidden)
  gws_idx_ = gemm_ws_alloc(std::min(MR, kDecMaxRows), kHidden, kHidden);  // (P4806: dsa.iq's activation, decode rows)
  gws_sh_ = gemm_ws_alloc(std::min(MR, kDecMaxRows), kHidden, kHidden);   // (P4807: sh.w1's, decode rows)
  msc_ = moe_scratch(MR, kMoeHidden / W);
  dsa_ws_ = dmalloc<uint8_t>(dsa_ws_bytes());

  // ---- caches
  if (patch::on(patch::kv_pool)) pool_ = std::make_unique<KvPool>(1);
  cache_ = std::make_unique<Caches>(c_.slots, c_.ctx, kSlack, pool_.get(), c_.rank, W);
  // (split W: TP2 the pages alternate between the ranks; world 1 every page here)
  k_kv_ = cache_->pos_kind("dsa_kv", kDsaRow, kDsaLayers, 1, kDsaPage, W);
  // keys: one row = a 64-token block (64 × 128 e4m3 in MMA order + 64 fp32 scales), 4 rows a 256-token page
  k_keys_ = cache_->pos_kind("dsa_keys", size_t(64) * kIdxKeyRow, kDsaLayers, 64, kDsaPage / 64, W);
  k_gdp_ = cache_->state_kind("gdp", gdp_state_bytes(g_heads_), kGdpLayers, 0, gdp_rec_row_bytes(g_heads_),
                              kGdpRecRows);
  {  // the indexer's select workspace: at least one row at the context, else what idx_ws_mib allows (it runs passes)
    const size_t one = idx_ws_bytes(1, int(c_.ctx + kSlack), W, true);
    idx_ws_bytes_ = std::max(one, std::min(idx_ws_bytes(MR, int(c_.ctx + kSlack), W, true), c_.idx_ws_mib << 20));
    k_idxws_ = cache_->workspace("idx_select", idx_ws_bytes_, 1, 1);
  }
  if (dfl_) k_dfl_ = cache_->ring_kind("dfl.ring", dfl_->d.row_bytes(), kDflLayers, dfl_->d.ring_rows());
#if M5N_MTP
  if (c_.mtp) {  // the drafter: its caches with the target's (model/mtp.h, the mtp stream; GLM-5.3-Flash's frame)
    MtpCfg mc;
    mc.rank = c_.rank, mc.tp = W, mc.slots = c_.slots, mc.max_pos = c_.ctx, mc.slack = kSlack, mc.ndraft = c_.ndraft;
    // P3306 / P3307: the draft head's factor — the test hook M5N_DRAFT_LR (a folder, read at load; "off": none — the
    // server makes or attaches none either: server/lrbuild.py); the server's own attached at run time (draft_lr)
    {
      const char* e = std::getenv(PLUS_ENV("DRAFT_LR"));
      if (e && *e && std::string(e) != "off") mc.lr_dir = e;
      mc.lr_rows = dfl_ ? kDflBlock * c_.slots : 0;
    }
    MtpShared sh;
    sh.embed = W_.embed, sh.vocab_off = c_.rank * vocab_r_, sh.vocab_rows = vocab_r_, sh.vocab = kVocab;
    sh.head = &W_.head, sh.comm = pc_.get(), sh.s = s_;
    mtp_ = new Mtp(mc, sh);
    mtp_->declare(*cache_);
  }
#else
  if (c_.mtp) qlog::warn("mtp", "the drafter (model/mtp.cc) is not in this build: no drafts");
#endif
  if (pool_) {  // the slots' whole contexts when they fit (tests), else a warm-up's room — the same on both ranks;
                // kv_pool_init sizes it by the free memory (the server)
    const auto f = all_ranks(*comm_, float(mem_available_gib(false)), s_);  // (one value a rank)
    size_t want = cache_->need(c_.ctx) * c_.slots + 16;
    if (double(want) * 2 / 1024 > *std::min_element(f.begin(), f.end()) - 20.0)
      want = cache_->need(std::min<long>(c_.ctx, c_.max_rows + 2L * c_.logit_rows + 128)) * c_.slots + 16;
    if (!pool_->resize(want)) qlog::fail("kv pool", "%zu chunks", want);
  }
  cache_->ready(s_);
  idx_ws_ = cache_->ws(k_idxws_, 0);
  if (dfl_) {
    dsk::Cache v[kDflLayers];
    for (int l = 0; l < kDflLayers; l++) {
      const RingView r = cache_->ring(k_dfl_, l);
      v[l] = dsk::Cache{r.base, r.stride, int(r.rows)};
    }
    dfl_->d.caches(v);
    dby_.assign(c_.slots, -1), dforced_.assign(c_.slots, 0);
    pickn_.init(c_.slots);
  }
#if M5N_MTP
  if (mtp_) mtp_->bind(*cache_);
#endif
  kv_.resize(kDsaLayers), keys_.resize(kDsaLayers);
  for (int l = 0; l < kDsaLayers; l++) {
    // this rank's rows: local index u of slot s at base + s · stride + u · row (core/cache: a split kind's local pages
    // contiguous a slot, the slot stride a whole number of pages)
    const long p_own = long(kDsaPage) * c_.rank;
    DsaKv& v = kv_[l];
    v.kv = cache_->row_at(k_kv_, l, 0, p_own), v.rank = c_.rank, v.nrank = W;
    DsaKeys& k = keys_[l];
    k.keys = cache_->row_at(k_keys_, l, 0, p_own), k.rank = c_.rank, k.nrank = W;
    if (c_.slots > 1) {
      const long long st = cache_->row_at(k_kv_, l, 1, p_own) - v.kv;
      const long long sk = cache_->row_at(k_keys_, l, 1, p_own) - k.keys;
      if (st % kDsaRow || sk % (64L * kIdxKeyRow)) qlog::fail("model", "DSA cache strides %lld / %lld", st, sk);
      v.slot_rows = long(st / kDsaRow), k.slot_blocks = long(sk / (64L * kIdxKeyRow));
    } else {
      v.slot_rows = long((c_.ctx + kSlack) / W + 2 * kDsaPage), k.slot_blocks = v.slot_rows / 64;
    }
    // P4820: the row split codes a cache row below kRsCacheRows (dsa.cu rs_code); the pair's only
    if (W != 2 || long(c_.slots) * v.slot_rows >= kRsCacheRows || c_.max_rows > kRsMaxPos) rs_ok_ = false;
  }
  if (rs_ok_ && patch::on(patch::dsa_rsplit)) rs_alloc();  // (P4820: before the server's pool; else at its first step)
  if (rs_ok_ && patch::on(patch::dsa_rsplit) && patch::on(patch::dsa_fk)) fk_alloc();  // (P4885: likewise)
  hold_ = dmalloc<bf16>(size_t(c_.slots) * kHidden);
  d_vrows_ = dmalloc<int>(c_.max_rows);  // (vision: a prompt step's given rows)
  {
    std::vector<int> io(c_.max_rows);
    for (int i = 0; i < c_.max_rows; i++) io[i] = i;
    d_iota_ = dmalloc<int>(c_.max_rows);
    CUDA_CHECK(cudaMemcpy(d_iota_, io.data(), io.size() * 4, cudaMemcpyHostToDevice));
  }
  hold_pos_.assign(c_.slots, -1);
  kv_gen_.assign(c_.slots, 0);
  cache_->flush = [this](const std::vector<int>& sl, cudaStream_t) { flush_gdp(sl); };
  {  // the GDP state / record tables [layer][slot]
    const int S = c_.slots;
    std::vector<GdpState> st(size_t(kGdpLayers) * S);
    std::vector<GdpRec> rc(size_t(kGdpLayers) * S);
    for (int l = 0; l < kGdpLayers; l++) {
      const StateView v = cache_->state(k_gdp_, l);
      const RecView r = cache_->rec(k_gdp_, l);
      for (int s = 0; s < S; s++) {
        st[size_t(l) * S + s] = gdp_state_at(v.page(s, 0), g_heads_);
        rc[size_t(l) * S + s] = gdp_rec_at(r.at(s, 0), g_heads_);
      }
    }
    d_gst_tbl_ = dmalloc<GdpState>(st.size()), d_grec_tbl_ = dmalloc<GdpRec>(rc.size());
    CUDA_CHECK(cudaMemcpy(d_gst_tbl_, st.data(), st.size() * sizeof(GdpState), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_grec_tbl_, rc.data(), rc.size() * sizeof(GdpRec), cudaMemcpyHostToDevice));
    d_fst_ = dmalloc<GdpState*>(size_t(kGdpLayers) * S), d_frec_ = dmalloc<GdpRec*>(size_t(kGdpLayers) * S);
    d_fn_ = dmalloc<int>(S);
  }
  alloc_buffers();
  if (dfl_ && patch::on(patch::spec_tree)) tree_alloc();  // (P813 on at load: its arrays before the pool; else at its first step)
  // vision (model/vision.h): the tower's form of this load — P4818 vis_csplit on with the table's d0 rows: each rank a
  // column half of every layer (2 / 2), else the whole tower on rank 0 (1 / 0); both ranks must agree before the
  // tower's first gather (a 4-byte all-gather)
  const int vsplit = Vision::split_of(*w_);
  if (W == 2) {
    const auto v = all_ranks(*comm_, float(vsplit), s_);
    if (!((v[0] == 2 && v[1] == 2) || (v[0] == 1 && v[1] == 0) || (v[0] == 0 && v[1] == 0)))
      qlog::fail("vision", "the ranks' tower parts disagree (rank 0 %g, rank 1 %g: P4818 vis_csplit and the table must "
                           "be the same on both)", v[0], v[1]);
  }
  if (vsplit) {  // its call buffers in the step's DSA activations, free between steps
    Bufs& b = *b_;
    Vision::Init vi;
    vi.w = w_.get(), vi.s = s_, vi.stage_rows = MR;
    // the column split's gathers: the transport's row all-gather (copies: exact)
    vi.rank = c_.rank;
    vi.gather = [this](const AgPiece* p, int np, int M) { comm_->all_gather_rows(p, np, M, s_); };
    vi.gather_async = [this](const AgPiece* p, int np, int M) { return comm_->all_gather_rows_async(p, np, M, s_); };
    vi.join = [this](int t) { comm_->join(t, s_); };
    if (W == 2)
      vi.donors = {{b.PART2, size_t(MR) * 2 * 4096 * 4}, {b.CAND2, size_t(MR) * 2 * kDsaLd * sizeof(DsaCand)},
                   {b.PART, size_t(MR) * 4096 * 4}, {b.CAND, size_t(MR) * kDsaLd * sizeof(DsaCand)},
                   {b.IDX, size_t(MR) * kDsaLd * 4}};
    else  // world 1: no DSA merge buffers — other step activations, free between steps too (nothing reads them after
          // a step: the drafter reads HN / E)
      vi.donors = {{b.Y, size_t(MR) * g_n_ * 2}, {b.H1, size_t(MR) * ffn_dense_ * 2},
                   {b.CAND, size_t(MR) * kDsaLd * sizeof(DsaCand)}, {b.QKV, size_t(MR) * (4096 + 512) * 2},
                   {b.O, size_t(MR) * 4096 * 2}, {b.IDX, size_t(MR) * kDsaLd * 4}};
    vis_ = std::make_unique<Vision>(vi);
    if (vis_->has_out() != (c_.rank == 0))
      qlog::fail("vision", "rank %d: the tower's merger and adapter belong on rank 0 (the table: own:0)", c_.rank);
  }
#if M5N_MTP
  if (mtp_) mtp_->upload(*w_);
#endif
  weights_done(w_);  // (the shards' pages dropped: GB10's device memory comes out of the same pool)
  build_program();
  prog_.init(pc_.get(), s_, {16, 16, 8, 3, 230});
  cache_->streams({s_});
  hist_.assign(c_.slots, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const char* vpart = !vis_ ? "rank 0" : vis_->split() == 1 ? "here" : vis_->has_out() ? "column half + adapter (P4818)"
                                                                                       : "column half (P4818)";
  qlog::ok("model", "rank %d ready · weights %.2f GiB · %d slots × %ld positions · %d rows a step · %d logit rows · "
           "KV pool %zu chunks · vision %s · MTP %s%s · MemAvailable %.2f → %.2f GiB", c_.rank,
           W_.bytes / double(1 << 30), c_.slots, c_.ctx, MR, c_.logit_rows, cache_->total_chunks(), vpart,
           has_drafter() ? "on" : "off", dfl_ ? " + DFlash-2 (P3301)" : "", mem0, mem_available_gib(false));
}

Engine::~Engine() {
  cudaDeviceSynchronize();
  graphs_.clear();
  prog_.destroy();
#if M5N_MTP
  delete mtp_;
  mtp_ = nullptr;
#endif
  dfl_.reset();
  mi_.destroy();
  vis_.reset();
  lp_.reset();
  cache_.reset();
  pool_.reset();
  si_.destroy();
  free_model(W_);
  gemm_ws_free(gws_);
  gemm_ws_free(gws_idx_);
  gemm_ws_free(gws_sh_);
  if (msc_) moe_scratch_free(msc_);
  if (ecnt_) cudaFree(ecnt_);
  for (void* p : {(void*)hold_, dsa_ws_, (void*)rs_stage_, (void*)fk_stage_, (void*)d_fkseq_, (void*)d_gst_tbl_, (void*)d_grec_tbl_, (void*)d_fst_, (void*)d_frec_,
                  (void*)d_fn_, (void*)d_vrows_, (void*)d_iota_, (void*)d_tap_rows_, tap_gather_,
                  trec_, (void*)d_trec_tbl_, (void*)tskv_, (void*)tskeys_, (void*)d_tzero_})  // (P813's: model/tree.cc)
    if (p) cudaFree(p);
  if (tree_made_) ti_.destroy(), tc_.destroy();
  if (b_) {
    Bufs& b = *b_;
    for (void* p : {(void*)b.S, (void*)b.E, (void*)b.A, (void*)b.AQ, (void*)b.AQS, (void*)b.C, (void*)b.FQ,
                    (void*)b.FQS, (void*)b.U, (void*)b.Y, (void*)b.CORE, (void*)b.QKV, (void*)b.QN, (void*)b.IQ,
                    (void*)b.KW, (void*)b.Q8, (void*)b.WQ, (void*)b.CAND, (void*)b.CAND2, (void*)b.IDX, (void*)b.CNT,
                    (void*)b.PART, (void*)b.LSE, (void*)b.PART2, (void*)b.LSE2, (void*)b.O, (void*)b.H1, (void*)b.F,
                    (void*)b.SF, (void*)b.RL, (void*)b.RID, (void*)b.RW, (void*)b.RWP, (void*)b.Z, (void*)b.RP,
                    (void*)b.RN, (void*)b.RT, (void*)b.HN, (void*)b.HR, (void*)b.LOGH, (void*)b.LOG, (void*)b.FY, (void*)b.GO,
                    (void*)b.TAP, (void*)b.RLT, (void*)b.ZT, (void*)b.OCX})
      if (p) cudaFree(p);
  }
  for (auto& [n, t] : taps_) cudaFree(t.d);
  pc_.reset();
  comm_.reset();
  if (s_) cudaStreamDestroy(s_);
}

// P4816 moe_lat_mix's patch-state part (model.h lat_): P4670's join (the base's experts' own all-reduce would sum the
// moved partial's place), not with P4805's side routing (the experts fork after the route on main), TP2 P4940's halves
// (dsa.ux: a DSA block's carrier)
bool Engine::lat_on() const {
  return patch::on(patch::moe_lat_mix) && patch::on(patch::moe_join) && !patch::on(patch::moe_route_side) &&
         (c_.world == 1 || patch::on(patch::dsa_wsplit));
}

void Engine::alloc_buffers() {
  b_ = std::make_unique<Bufs>();
  Bufs& b = *b_;
  const size_t MR = c_.max_rows, LR = c_.logit_rows, H = kHidden, A = H / 32;
  auto mk = [this](auto*& p, size_t n) {
    p = dmalloc<std::remove_reference_t<decltype(*p)>>(n);
    buf_bytes_ += std::max<size_t>(n, 1) * sizeof(*p);
  };
  mk(b.S, MR * kStreams * H), mk(b.E, MR * H), mk(b.A, MR * H), mk(b.AQ, MR * H), mk(b.AQS, MR * A);
  // (U: TP2 room for P4804's rx rows after a decode step's rows — [M][3072] ‖ [M][kRxW], M ≤ kDecMaxRows)
  const size_t un = c_.world == 2 ? std::max(MR * H, std::min<size_t>(MR, kDecMaxRows) * (H + kRxW)) : MR * H;
  mk(b.C, MR * H), mk(b.FQ, MR * H), mk(b.FQS, MR * A), mk(b.U, un);
  mk(b.Y, MR * g_n_), mk(b.CORE, MR * g_core_);  // (TP2: kGdpN, kGdpCore)
  if (c_.world == 2 && patch::on(patch::gdp_owo)) mk(b.OCX, MR * 2 * kGdpCore);  // (P4887: 3 KiB a row)
  mk(b.QKV, MR * (4096 + 512)), mk(b.QN, MR * H), mk(b.IQ, MR * 512), mk(b.KW, MR * kKwLd), mk(b.Q8, MR * 512);
  if (c_.world == 2) {
    mk(b.WQ, MR * 4), mk(b.CAND, MR * kDsaLd), mk(b.CAND2, MR * 2 * kDsaLd), mk(b.IDX, MR * kDsaLd), mk(b.CNT, MR);
    mk(b.PART, MR * 4096), mk(b.LSE, MR * 16), mk(b.PART2, MR * 2 * 4096), mk(b.LSE2, MR * 2 * 16), mk(b.O, MR * 4096);
  } else {  // world 1: the list is the selection, the attention writes O (no partials, lse, nor the other rank's list)
    mk(b.WQ, MR * 4), mk(b.CAND, MR * kDsaLd), mk(b.IDX, MR * kDsaLd), mk(b.CNT, MR), mk(b.O, MR * 4096);
  }
  // (P4816, TP2: SF holds a decode step's FFN all-reduce region [M][3072] ‖ the up's halves [2][M][1536], RP the latent
  // partials' slots [M][2][768] of a DSA block — M ≤ kDecMaxRows)
  const size_t D2 = c_.world == 2 ? std::min<size_t>(MR, kDecMaxRows) : 0;
  mk(b.H1, MR * ffn_dense_), mk(b.F, MR * H), mk(b.SF, std::max(MR * kSfJoin, D2 * 2 * H));  // (H1 TP2: 6144)
  mk(b.RL, MR * kMoeExperts), mk(b.RID, MR * kMoeTopK), mk(b.RW, MR * kMoeTopK), mk(b.RWP, MR * kRwp);
  mk(b.Z, MR * kMoeLatent), mk(b.RP, std::max(MR, 2 * D2) * kMoeLatent), mk(b.RN, MR * kMoeLatent), mk(b.RT, MR * H);
  if (c_.world == 2) {  // P4804: this rank's router logits / latent columns (a decode step's rows)
    const size_t D = std::min<size_t>(MR, kDecMaxRows);
    mk(b.RLT, D * (kMoeExperts / 2)), mk(b.ZT, D * (kMoeLatent / 2));
  }
  mk(b.HN, MR * H), mk(b.HR, LR * H);
  if (c_.world == 2) mk(b.LOGH, LR * kVocabHalf);  // (world 1: the head writes LOG itself)
  mk(b.LOG, LR * kVocab);
  HN_ = b.HN, LOG_ = b.LOG;
  if (dfl_) {  // P3301: the drafter's taps [rows][5][3072] and its context rows' metadata (decode size, prompt size)
    mk(b.TAP, MR * kDflTapsW);
    mi_.init({size_t(kDecMaxRows) * sizeof(dsk::CtxRow), MR * sizeof(dsk::CtxRow)});
  }
  // the step's inputs: the decode-size row arrays first (a graph step copies one prefix), then the prefill-size ones
  const size_t S = c_.slots, D = kDecMaxRows;
  si_.init({D * 4, D * 4, D * 4, (S + 1) * 4, S * sizeof(DsaSeq), S * 4, LR * 4, kGdpLayers * S * sizeof(void*),
            kGdpLayers * S * sizeof(void*), kMaxLanes * sizeof(DsaSeq), (2 * kMaxLanes + 4 * kCiMax) * 4, LR * 4, MR * 4, MR * 4,
            MR * 4});  // (11: P840's windows — a decode-size array)
  d_ss_ = reinterpret_cast<int*>(si_.at(3));
  d_dseq_ = reinterpret_cast<DsaSeq*>(si_.at(4));
  d_npend_ = reinterpret_cast<int*>(si_.at(5));
  d_lr_ = reinterpret_cast<int*>(si_.at(6));
  d_gst_ = reinterpret_cast<GdpState**>(si_.at(7));
  d_grec_ = reinterpret_cast<GdpRec**>(si_.at(8));
  d_ldseq_ = reinterpret_cast<DsaSeq*>(si_.at(9));
  d_lss_ = reinterpret_cast<int*>(si_.at(10));
  d_cw_ = reinterpret_cast<float*>(si_.at(11));
  if (W_.cert.q8.q8) mk(d_crm_, LR * size_t(c_.world) * 4);  // (P840: every rank's screen maxima)
  qlog::info("model", "rank %d · step buffers %.2f GiB (%zu rows, %zu logit rows)", c_.rank,
             buf_bytes_ / double(1 << 30), MR, LR);
}

DsaKv Engine::dsa_kv(int l) const { return kv_.at(l); }
DsaKeys Engine::dsa_keys(int l) const { return keys_.at(l); }
const bf16* Engine::emb() const { return b_->E; }

bool Engine::has_drafter() const {
#if M5N_MTP
  return mtp_ != nullptr;
#else
  return false;
#endif
}

// ---- the step ---------------------------------------------------------------------------------------------------
const float* Engine::step(const std::vector<int>& ids, const std::vector<int>& pos_in, const std::vector<int>& slot,
                          const std::vector<int>& ss, bool all_logits, const std::vector<int>& rows, bool prefill,
                          bool verify, const SpecTree* tree) {
  const std::vector<CiReq> ciq = std::move(ci_req_);  // (server.checkpoint_inside: this step's only — a throw below
  ci_req_.clear(), ci_done_.clear(), ci_pts_.clear();    // leaves none pending)
  const int B = int(slot.size()), M = int(ids.size()), S = c_.slots;
  if (B < 1 || B > S || int(ss.size()) != B + 1 || ss[0] != 0 || ss[B] != M || int(pos_in.size()) != M)
    qlog::fail("step", "%d sequences, %d rows, %zu starts, %zu positions", B, M, ss.size(), pos_in.size());
  if (M > c_.max_rows || (!prefill && M > kDecMaxRows) || (verify && prefill))
    qlog::fail("step", "%d rows (%s%s)", M, prefill ? "prefill" : "decode", verify ? ", verify" : "");
  // P813 (model/tree.cc): a tree verify's rows come at their depth positions; the target is position-free (NoPE: a
  // row's position only says which tokens it sees), so the step runs them at index positions (each row's KV row and
  // index key there; tree_index: the first chain at p0 + j, a side row on the rank that owns its depth position, past
  // its parent) and each row sees the committed tokens and its own path's (kernels/dsa DsaTree) — pos below is those
  std::vector<int> ipos;
  if (tree) {
    if (!verify || int(tree->par.size()) != M || int(tree->depth.size()) != M || int(tree->anc.size()) != M)
      qlog::fail("step", "tree verify: %d rows, verify %d, %zu parents, %zu depths, %zu ancestors", M, verify,
                 tree->par.size(), tree->depth.size(), tree->anc.size());
    ipos.resize(M);
    for (int b = 0; b < B; b++) {
      const int p0 = pos_in[ss[b]];
      for (int j = 0; j < ss[b + 1] - ss[b]; j++) {
        const int r = ss[b] + j, pr = tree->par[r];
        const bool ok = pos_in[r] == p0 + tree->depth[r] &&
                        (j ? pr >= ss[b] && pr < r && tree->depth[r] == tree->depth[pr] + 1 &&
                                 tree->anc[r] == (tree->anc[pr] | (1ull << j))
                           : pr < 0 && tree->depth[r] == 0 && tree->anc[r] == 1ull);
        if (!ok) qlog::fail("step", "sequence %d: tree row %d (parent %d, depth %d, position %d)", b, j, pr,
                            tree->depth[r], pos_in[r]);
      }
    }
    tree_index(pos_in, ss, *tree, ipos);
  }
  const std::vector<int>& pos = tree ? ipos : pos_in;
  std::vector<char> seen(S, 0);
  std::vector<long> end(B);
  int mp = 0;
  for (int b = 0; b < B; b++) {
    const int sl = slot[b], n = ss[b + 1] - ss[b];
    if (sl < 0 || sl >= S || seen[sl] || n < 1 || (verify && n > (tree ? kTreeSeqRows : kMaxSeqRows)))
      qlog::fail("step", "sequence %d: slot %d, %d rows", b, sl, n);
    seen[sl] = 1;
    const int p0 = pos[ss[b]];
    if (p0 != hist_[sl]) qlog::fail("step", "slot %d: first position %d, history %ld", sl, p0, hist_[sl]);
    int e = p0 + n;  // (P813: a tree's index positions are unique and past p0, not consecutive — tree_index)
    if (tree)
      for (int j = 1; j < n; j++) e = std::max(e, pos[ss[b] + j] + 1);
    else
      for (int j = 1; j < n; j++)
        if (pos[ss[b] + j] != p0 + j) qlog::fail("step", "slot %d: positions not consecutive", sl);
    if (e > c_.ctx) qlog::fail("step", "slot %d: position %d past the context %ld", sl, e - 1, c_.ctx);
    end[b] = e;
    mp = std::max(mp, e - 1);
  }
  for (int r : vrows_)  // vision: given embeddings in prompt steps, rows of this step
    if (verify || r < 0 || r >= M) qlog::fail("step", "given embedding row %d (M %d, verify %d)", r, M, verify);
  // pending verify rows of these slots go into the states first (a plain / prefill step advances them itself)
  if (!verify) {
    std::vector<int> fl;
    for (int sl : slot)
      if (cache_->rec_pending(k_gdp_, sl)) fl.push_back(sl);
    if (!fl.empty()) flush_gdp(fl);
  }
  cache_->reserve(slot, end, s_);  // (KvFull before anything changed)
  if (!ciq.empty()) ci_begin(ciq, pos, slot, prefill, verify);  // (after the flush: the save holds the committed state)
  mtp_before_step(ids, pos, slot, ss, verify);
  // the step's host arrays
  M_ = M, B_ = B, prefill_ = prefill, verify_ = verify;
  vpart_ = verify && spec && spec->part_only;  // P812: the round's accept from the parts (target() part)
  ids_ = ids, pos_ = pos, slot_ = slot, ss_ = ss;
  maxpos_ = pos_bucket(mp, c_.ctx + kSlack);
  rslot_.resize(M), dseq_.resize(B), npend_.assign(B, 0);
  for (int b = 0; b < B; b++) {
    for (int m = ss[b]; m < ss[b + 1]; m++) rslot_[m] = slot[b];
    dseq_[b] = DsaSeq{slot[b], pos[ss[b]], ss[b], ss[b + 1] - ss[b]};
    if (verify) npend_[b] = cache_->rec_pending(k_gdp_, slot[b]);
  }
  lr_.clear();
  if (all_logits) {
    if (M > c_.logit_rows) qlog::fail("step", "%d logit rows > %d", M, c_.logit_rows);
    for (int m = 0; m < M; m++) lr_.push_back(m);
  } else if (!rows.empty()) {
    for (int r : rows)
      if (r < 0 || r >= M) qlog::fail("step", "logit row %d of %d", r, M);
    lr_ = rows;
  } else {
    for (int b = 0; b < B; b++) lr_.push_back(ss[b + 1] - 1);
  }
  if (int(lr_.size()) > c_.logit_rows) qlog::fail("step", "%zu logit rows > %d", lr_.size(), c_.logit_rows);
  R_ = int(lr_.size());
  tree_ = tree != nullptr;
  if (dfl_) {  // (P3301: the step's context rows for the drafter — layer.cc draft.ctx; a P813 tree step: none — side
               // rows share positions — tree_commit writes the kept rows')
    if (tree_) segs_.clear(), meta_.clear();
    else dfl_segs(pos, slot, ss, prefill);
  }
  if (tree_) tree_plan(slot, ss, *tree);  // (model/tree.cc: the step's tree arrays, its GDP virtual sequences)
  // P840 cert_head: a verify whose every logit row has a window (core/spec.h cert_w) and no slot asking logit_bias /
  // logprobs (they read or move the rows beyond the draws) — the head's certified screen (layer.cc)
  vcert_ = false;
  if (verify && W_.cert.q8.q8 && patch::on(patch::cert_head) && spec && spec->cert && int(spec->cert_w.size()) == M &&
      R_ == M &&
      R_ <= W_.cert.rows && (c_.world == 1 || R_ >= kCertMinRowsTp2) && (!tl_ || tl_->idle()) &&
      lin_sel_takes(W_.head, R_)) {
    vcert_ = true;
    for (float w : spec->cert_w) vcert_ = vcert_ && w >= 0.f;
    if (vcert_) cw_ = spec->cert_w;
  }
  // (tests: M5N_CERT_TEST_WIN=<w> — a decode-kind step with every row's logits outside the round loop, e.g. step_prof
  // --ab's verify widths, every row with window w)
  if (!vcert_ && !prefill && W_.cert.q8.q8 && patch::on(patch::cert_head) && cert_test_win_ >= 0.f && R_ == M &&
      R_ <= W_.cert.rows && (!tl_ || tl_->idle()) && lin_sel_takes(W_.head, R_) && (!spec || spec->cert_w.empty()))
    vcert_ = true, cw_.assign(size_t(R_), cert_test_win_);
  run_step();
  if (vcert_ && cert_stat_) cert_note();
  tok_tail();  // *opt* logit_bias / tok_lp: before anything draws from the rows
  ci_pts_.clear();  // (server.checkpoint_inside: the saves' copies are queued)
  const bool img = nv_ > 0;
  nv_ = 0, vemb_ = nullptr, vrows_.clear();
  if (verify) {  // the replayed records are in the states; the new rows wait for commit()
    cache_->rec_applied(k_gdp_, slot);
    vslots_ = slot, vp0_.assign(B, 0), vn_.assign(B, 0);
    for (int b = 0; b < B; b++) vp0_[b] = pos[ss[b]], vn_[b] = ss[b + 1] - ss[b];
  } else {
    for (int b = 0; b < B; b++) hist_[slot[b]] = end[b];
    mtp_after_step(ids, pos, slot, ss, end, prefill, img);
  }
  next_after.clear();
  return b_->LOG;
}

// *opt* logit_bias / tok_lp (kernels/lp/tok_lp.h; model/lp.cc): the step's logit rows, before anything draws
// from them — logit row r is step row lr_[r], its slot rslot_[lr_[r]]
void Engine::tok_tail() {
  if (!tl_ || tl_->idle() || R_ <= 0) return;
  std::vector<int> rs(static_cast<size_t>(R_));
  for (int r = 0; r < R_; r++) rs[size_t(r)] = rslot_.at(size_t(lr_.at(size_t(r))));
  const bool part = vpart_ && c_.world > 1;
  tl_->tail(part ? b_->LOGH : b_->LOG, part ? vocab_r_ : kVocab, R_, rs.data(), part, s_);
}

// P840 (M5N_CERT_STAT): every 64 certified verifies, the certified head's running totals (kernels/cert CertHead::acc:
// calls, full-head fallbacks, kept tokens, kept tiles — this rank's part) — one sync then
void Engine::cert_note() {
  if (++cert_steps_ % 64) return;
  unsigned long long t[4];
  cert_totals(W_.cert, t, s_);
  qlog::info("cert", "rank %d · %llu certified verifies · full head %llu (%.1f %%) · kept %.1f tokens · %.1f tiles a call "
             "(cap %d)", c_.rank, t[0], t[1], 100.0 * double(t[1]) / double(std::max(1ull, t[0])),
             double(t[2]) / double(std::max(1ull, t[0])), double(t[3]) / double(std::max(1ull, t[0])), W_.cert.cap);
}

void Engine::put_logits(const float* rows, int R) {
  if (R < 1 || R > c_.logit_rows) qlog::fail("step", "%d logit rows given (≤ %d)", R, c_.logit_rows);
  if (rows != b_->LOG)
    CUDA_CHECK(cudaMemcpyAsync(b_->LOG, rows, size_t(R) * kVocab * 4, cudaMemcpyDeviceToDevice, s_));
  R_ = R;
}

// ---- P4820 dsa_rsplit (dsa.h; layer.cc dsa.ctx / dsa.kv / dsa.lx / dsa.attn — Mistral 5 Flash's form) ---------------
// The stages: every DSA layer's peer rows of one slot, [kDsaLayers][kRsStageRows][528] (Nano 264 MiB). Made at init
// with the patch on (before the server's pool), else at the first row-split step — on every rank or on none.
bool Engine::rs_alloc() {
  if (rs_stage_) return true;
  if (rs_tried_ || !rs_ok_) return false;
  rs_tried_ = true;
  // (P4886 dsa_rs_long, read here: the stages of positions to kRsMaxPosHi — 528 MiB)
  const int srows = patch::on(patch::dsa_rs_long) ? kRsStageRowsHi : kRsStageRows;
  const size_t bytes = size_t(kDsaLayers) * srows * kDsaRow;
  void* p = nullptr;
  if (cudaMalloc(&p, bytes) != cudaSuccess) (void)cudaGetLastError(), p = nullptr;
  const auto ok = all_ranks(*comm_, p ? 1.f : 0.f, s_);
  if (!(ok[0] > 0.f && ok[1] > 0.f)) {
    if (p) cudaFree(p);
    qlog::warn("model", "rank %d · P4820 dsa_rsplit: no room for its stages (%.0f MiB) — the position split stays",
               c_.rank, bytes / double(1 << 20));
    return false;
  }
  rs_stage_ = static_cast<uint8_t*>(p), rs_stage_rows_ = srows;
  qlog::info("model", "rank %d · P4820 dsa_rsplit stages %.0f MiB (positions below %d)", c_.rank,
             bytes / double(1 << 20), 2 * srows);
  return true;
}
// ---- P4885 dsa_fk (model.h; layer.cc dsa.kctx / kstore / sel / merge) ------------------------------------------------
// The key stages, [kDsaLayers][kRsMaxPos / 64] blocks of 8448 B (Nano 132 MiB), and the lanes' own-part views: made at
// init with the patch on (before the server's pool), else at the first such step — on every rank or on none
bool Engine::fk_alloc() {
  if (fk_stage_) return true;
  if (fk_tried_ || !rs_ok_) return false;
  fk_tried_ = true;
  const size_t bytes = size_t(kDsaLayers) * kFkBlocks * kFkBlockBytes;
  void* p = nullptr;
  void* q = nullptr;
  if (cudaMalloc(&p, bytes) != cudaSuccess) (void)cudaGetLastError(), p = nullptr;
  if (p && cudaMalloc(&q, kMaxLanes * sizeof(DsaSeq)) != cudaSuccess) (void)cudaGetLastError(), q = nullptr;
  const auto ok = all_ranks(*comm_, p && q ? 1.f : 0.f, s_);
  if (!(ok[0] > 0.f && ok[1] > 0.f)) {
    if (p) cudaFree(p);
    if (q) cudaFree(q);
    qlog::warn("model", "rank %d · P4885 dsa_fk: no room for its key stages (%.0f MiB) — the threshold exchange stays",
               c_.rank, bytes / double(1 << 20));
    return false;
  }
  fk_stage_ = static_cast<uint8_t*>(p), d_fkseq_ = static_cast<DsaSeq*>(q);
  qlog::info("model", "rank %d · P4885 dsa_fk key stages %.0f MiB", c_.rank, bytes / double(1 << 20));
  return true;
}
// dsa.kctx's collective: both ranks' index keys of slot rs_slot_, 512-position page pairs from fk_from_ through the
// step's start (local pages a … e − 1) → layer di's stage in token order: one row all-gather, a row = a local page
// (4 blocks, 33,792 B) landing at global page 2 · lp + rank (this rank's own copied too). A pair past the step's start
// holds this step's tokens too: dsa.kstore writes them after it (ordered: both write KST)
int Engine::fk_gather(int di, bool async, cudaStream_t s) {
  const int a = fk_from_ / 512, e = (rs_p0_ + 511) / 512;
  if (e <= a) return -1;
  const DsaKeys& k = keys_.at(di);
  const long long w = 4LL * kFkBlockBytes;
  const uint8_t* own = k.keys + (size_t(rs_slot_) * k.slot_blocks + size_t(a) * 4) * kFkBlockBytes;
  uint8_t* st = fk_keys(di).keys + size_t(2 * a) * w;
  const AgPiece pc{own, st, w, 2 * w, 0, w, int(w)};
  if (async) return comm_->all_gather_rows_async(&pc, 1, e - a, s);
  comm_->all_gather_rows(&pc, 1, e - a, s);
  return -1;
}
int Engine::rs_lim() const {
  return patch::on(patch::dsa_rs_long) && rs_stage_rows_ == kRsStageRowsHi ? kRsMaxPosHi : kRsMaxPos;
}
// dsa.ctx's collective: the peer's rows of positions [rs_from_, rs_p0_) of slot rs_slot_ (whole 512-position page
// pairs a … e − 1) → layer di's stage at their local index — one row all-gather of 256-row pages, this rank's own slot
// in place (its cache rows: core/comm writes nothing there), the peer's slot the stage. A page past rs_p0_'s rows holds
// this step's tokens: their stage rows are written after it by this rank's dsa.kv (ordered: both write HSP).
int Engine::rs_gather(int di, bool async, cudaStream_t s) {
  const int a = rs_from_ / 512, e = (rs_p0_ + 511) / 512;
  if (e <= a) return -1;
  const DsaKv& kv = kv_.at(di);
  if (kv.table) qlog::fail("model", "P4820: a paged DSA cache (one slot's rows contiguous expected)");
  const long long w = 256LL * kDsaRow;
  uint8_t* own = kv.kv + (size_t(rs_slot_) * kv.slot_rows + size_t(a) * 256) * kDsaRow;
  uint8_t* st = rs_stage(di) + size_t(a) * w;
  const long long d = (long long)(reinterpret_cast<uintptr_t>(st) - reinterpret_cast<uintptr_t>(own));
  const AgPiece pc = c_.rank == 0 ? AgPiece{own, own, w, w, 0, d, int(w)} : AgPiece{own, st, w, w, 0, -d, int(w)};
  if (async) return comm_->all_gather_rows_async(&pc, 1, e - a, s);
  comm_->all_gather_rows(&pc, 1, e - a, s);
  return -1;
}

void Engine::run_step() {
  const int M = M_, B = B_;
  // P4820 dsa_rsplit: a one-sequence prompt step's rows below kRsMaxPos take the DSA row split (a prefill rule: chosen
  // by the step kind and each row's position, never by M — a row's bits whatever chunk it falls in)
  rs_on_ = false;
  // (P4886 dsa_rs_long: the reach kRsMaxPosHi — rs_lim)
  if (c_.world == 2 && prefill_ && B == 1 && patch::on(patch::dsa_rsplit) && rs_alloc() && pos_[0] < rs_lim()) {
    const int sl = slot_[0];
    rs_on_ = true, rs_slot_ = sl, rs_p0_ = pos_[0];
    rs_split_ = int(std::min<long>(M, rs_lim() - pos_[0]));
    rs_from_ = rs_have_slot_ == sl && rs_have_gen_ == kv_gen_[sl] ? int(std::min<long>(rs_have_, pos_[0])) : 0;
    rs_have_slot_ = -1;  // (the stages as this step leaves them: set after it)
  }
  // P4882 dsa_qp: its plan form only in a step whose rows are all in the row split (a row past it attends by the
  // position split: every row on both ranks) — the gates the plans read (keyed by the patch state), set every step
  {
    const bool qp = patch::on(patch::dsa_qp) && rs_on_ && rs_split_ == M;
    patch::set(patch::dsa_qp_step, qp);
    patch::set(patch::dsa_qkv_sp, qp || patch::on(patch::sp_dsa_qkv));
  }
  // the scheduling: decode path (graph parts, prefetch), prefill lanes, else the eager table
  enum { kEager, kDec, kLanes } mode = kEager;
  PMode pm;
  const bool dec_kind = !prefill_;
  if (tap_rows_.empty() && !sync_mode()) {
    // (server.checkpoint_inside: a step with a save inside runs eagerly or in lanes — never the decode path's graph,
    // whose key does not hold the split)
    if (!nv_ && ci_pts_.empty() &&
        decode_path(M, dec_kind, 64, patch::on(patch::conc_rows), std::min(c_.logit_rows, kDecMaxRows)) &&
        M <= kDecMaxRows) {
      mode = kDec;
      pm.l2pf = patch::on(patch::l2pf);
      if (patch::on(patch::graph_split)) pm.cuts = prog_.auto_cuts(2, 3.0);
    } else if (prefill_ && B == 1 && M >= 1024 && !nv_ && patch::on(patch::pf_lanes)) {
      const char* e = std::getenv(PLUS_ENV("PF_LANES"));
      // 4 lanes (M5N_PF_LANES: dev). (P4878 pf_lanes_2k — lanes of 2,048 above 8,192-row steps — retired 2027-01-01:
      // no step is larger, common linear's kMaxRows)
      const int want = std::clamp(e && *e ? std::atoi(e) : 4, 2, kMaxLanes);
      lanes_.plan(M, want, 128);
      // P261 with an odd M: the last lane's rows are odd — Lanes::odd_last, rank 1's SP part running one scratch row
      // past the step (row M < max_rows of every activation buffer: computed from whatever is there, never read; the
      // wres boundaries' own halves already ran that way — Lanes::part) — Qwen3.8 / ERNIE's form, the same calls per
      // row: the same bits. Before, every odd fill ran without SP (C–D 12-18, the server's cold prompts: a first fill of
      // 7,467 / 7,469 rows 1,072–1,079 ms against 7,456–7,472 even rows 986–998; 7,167 1,032 against 7,168 948–955)
      // (world 1: no SP — P261 is the pair's; core/program needs world ≥ 2 for it too)
      bool sp = patch::on(patch::pf_sp) && c_.world > 1;
      lanes_.odd_last = sp && M % 2 && M < c_.max_rows;
      if (patch::on(patch::gdp_pf_chunk) && lanes_.n() >= 2) {  // P2966: the lanes' bounds on the GDP chunk grid
        for (int k = 1; k < lanes_.n(); k++) lanes_.b[k] -= (pos_[0] + lanes_.b[k]) % kGdpGrid;  // (a cut elsewhere
        if (sp && !lanes_.even()) sp = false, lanes_.odd_last = false;  // changes its bits; odd rows: no SP)
      }
      if (rs_on_ && rs_split_ < M && lanes_.n() >= 2) {  // P4820: a lane boundary at the split (a lane in it or not)
        std::vector<int>& v = lanes_.b;
        if (std::find(v.begin(), v.end(), rs_split_) == v.end()) v.insert(std::upper_bound(v.begin(), v.end(), rs_split_), rs_split_);
        if (lanes_.n() > kMaxLanes) lanes_.clear();
        else if (sp && !lanes_.even()) sp = false, lanes_.odd_last = false;
      }
      if (lanes_.n() >= 2)  // (P261: the SP ops are layer.cc's kSpOps)
        mode = kLanes, pm.lanes = &lanes_, pm.sp = sp;
    }
  }
  rwp_step_ = mode == kLanes && pm.sp;  // (core/program's SP needs even lanes too: a superset — copies, same rows)
  // P4887 gdp_owo: its plan form (gdp.cx's exchange / gather, gdp.wo on the whole wo, no all-reduce of U) in EVERY
  // prompt step with the whole wo loaded — option B (2027-01-01): the form picked by the row kind, never by the step
  // form (lanes with or without SP, eager, the decode path); decode / verify steps keep the halves. The gate the plans
  // read (keyed by the patch state), set every step
  patch::set(patch::gdp_owo_step, patch::on(patch::gdp_owo) && prefill_ && owo_loaded_ && b_->OCX);
  // P4885 dsa_fk: a P4882 step run in lanes with SP (its rows the lanes' parts) — the stage from fk_from_ (its key
  // stages hold positions below kRsMaxPos: a P4886 step reaching past them takes the threshold exchange — the same list)
  fk_on_ = false;
  if (patch::on(patch::dsa_qp_step) && patch::on(patch::dsa_fk) && mode == kLanes && rwp_step_ &&
      long(pos_[0]) + M <= kRsMaxPos && fk_alloc()) {
    const int sl = slot_[0];
    fk_on_ = true;
    fk_from_ = fk_have_slot_ == sl && fk_have_gen_ == kv_gen_[sl] ? int(std::min<long>(fk_have_, pos_[0])) : 0;
    fk_have_slot_ = -1;  // (the stages as this step leaves them: set after it)
    fkseq_.clear();
    for (int k = 0; k < lanes_.n(); k++) {  // (rs_rows' part of lane k: its first ⌈rows / 2⌉ on rank 0, the rest on 1)
      const int o = lanes_.off(k), n = lanes_.rows(k), h = (n + 1) / 2;
      const int ra = o + c_.rank * h, rn = std::max(0, std::min(h, n - c_.rank * h));
      fkseq_.push_back(DsaSeq{sl, pos_[rn > 0 ? ra : o], 0, rn});
    }
    CUDA_CHECK(cudaMemcpyAsync(d_fkseq_, fkseq_.data(), fkseq_.size() * sizeof(DsaSeq), cudaMemcpyHostToDevice, s_));
  }
  // P4940 / P4804 / P4805 (layer.cc): the TP2 decode layout of a decode-kind step (no taps: a tapped step reads every
  // column on its rank), and the side stream of the decode plan's routing path (the op's own gate places it)
  {
    const bool dec = c_.world == 2 && !prefill_ && tap_rows_.empty() && M <= kDecMaxRows;
    lay_q_ = dec && M <= kWsplitRows && patch::on(patch::dsa_wsplit);
    const bool rc = patch::on(patch::moe_rcand);  // (P4945: the candidates' form — its rows up to kRcandRows)
    // P4816 (model.h lat_): TP2 with P4940's halves this step (dsa.ux: a DSA block's carrier), world 1 ≤ 128 rows
    lat_ = lat_on() && !prefill_ && tap_rows_.empty() && M <= kDecMaxRows && (c_.world == 1 || lay_q_);
    const bool rh = dec && M <= (rc ? kRcandRows : kRsplitRows) && patch::on(patch::moe_rsplit);
    lay_r_ = rh && !lat_;  // (P4804's rx rows ride the mixer's all-reduce — after a P4816 step's experts: not there)
    lay_c_ = lay_r_ && rc;
    lat_g_ = rh && lat_, lat_gc_ = lat_g_ && rc;  // (P4804 in a P4816 step: the halves' own gather, moe.rx)
    side_step_ = mode == kDec && patch::on(patch::moe_route_side);
    if (side_step_ || (mode == kDec && (patch::on(patch::dsa_idx_side) || patch::on(patch::shared_side) ||
                                        patch::on(patch::moe_lat_side))))
      pm.sides = true;  // (P4805 / P4806 / P4807 / P4817: each op's own gate keeps it on main when its patch is off)
  }
  // P4820: a row-split prompt step not in lanes (eager: M < 1,024; the decode path: M ≤ 64) — the stage's missing peer
  // rows (rs_from_ … rs_p0_: decode rows, or every row after a reset / restore / set_history / another slot) fetched
  // here, one gather a DSA layer before the step: those plans are core/program build_dec's, which never issues dsa.ctx
  // (its PColl::on is false — it must stay out of decode plans). Without it such a step attended stale stage rows (an
  // older row's bytes: silent). The same rows the lanes plan's dsa.ctx gathers (the page of this step's first tokens
  // too: rewritten by dsa.kv after) — Mistral 5 Flash 1.0.29's fix
  if (rs_on_ && mode != kLanes)
    for (int di = 0; di < kDsaLayers; di++) rs_gather(di, false, s_);
  // lane sub-steps (one sequence)
  ldseq_.clear(), lss_.clear(), lane_maxpos_.clear();
  if (mode == kLanes)
    for (int k = 0; k < lanes_.n(); k++) {
      const int o = lanes_.off(k), n = lanes_.rows(k);
      ldseq_.push_back(DsaSeq{slot_[0], pos_[o], 0, n});
      lss_.push_back(0), lss_.push_back(n);
      lane_maxpos_.push_back(pos_bucket(pos_[o + n - 1], c_.ctx + kSlack));
    }
  if (!ci_pts_.empty()) {  // server.checkpoint_inside: the GDP core call holding each saved row (a lane, else the step)
    lss_.resize(2 * kMaxLanes, 0);
    for (size_t i = 0; i < ci_pts_.size(); i++) {
      CiPt& p = ci_pts_[i];
      p.lo = 0, p.hi = M;
      if (mode == kLanes)
        for (int k = 0; k < lanes_.n(); k++)
          if (p.row >= lanes_.off(k) && p.row < lanes_.off(k) + lanes_.rows(k))
            p.lo = lanes_.off(k), p.hi = lanes_.off(k) + lanes_.rows(k);
      const int a = i && ci_pts_[i - 1].lo == p.lo ? ci_pts_[i - 1].row : p.lo;  // (the piece before: from the call's
      lss_.insert(lss_.end(), {0, p.row - a, 0, p.hi - p.row});                  // start or the previous save in it)
    }
  }
  // inputs: the decode-size row arrays for M ≤ 128, else the prefill-size ones
  const bool small = M <= kDecMaxRows;
  d_ids_ = reinterpret_cast<int*>(si_.at(small ? 0 : 12));
  d_pos_ = reinterpret_cast<int*>(si_.at(small ? 1 : 13));
  d_rslot_ = reinterpret_cast<int*>(si_.at(small ? 2 : 14));
  const int S = c_.slots;
  std::vector<GdpState*> gst(size_t(kGdpLayers) * S, nullptr);
  std::vector<GdpRec*> grc(size_t(kGdpLayers) * S, nullptr);
  for (int l = 0; l < kGdpLayers; l++)
    for (int b = 0; b < B; b++) {
      gst[size_t(l) * S + b] = d_gst_tbl_ + size_t(l) * S + slot_[b];
      grc[size_t(l) * S + b] = d_grec_tbl_ + size_t(l) * S + slot_[b];
    }
  std::vector<StepInputs::Up> up = {
      {d_ids_, ids_.data(), size_t(M) * 4},
      {d_pos_, pos_.data(), size_t(M) * 4},
      {d_rslot_, rslot_.data(), size_t(M) * 4},
      {d_ss_, ss_.data(), size_t(B + 1) * 4},
      {d_dseq_, dseq_.data(), size_t(B) * sizeof(DsaSeq)},
      {d_npend_, npend_.data(), size_t(B) * 4},
      {d_lr_, lr_.data(), size_t(R_) * 4},
      {d_gst_, gst.data(), gst.size() * sizeof(void*)},
      {d_grec_, grc.data(), grc.size() * sizeof(void*)},
      {d_ldseq_, ldseq_.data(), ldseq_.size() * sizeof(DsaSeq)},
      {d_lss_, lss_.data(), lss_.size() * 4},
      {d_cw_, cw_.data(), vcert_ ? cw_.size() * 4 : 0},
  };
  const bool graph = mode == kDec && patch::on(patch::step_graph) && !ecount_;  // (tests: expert_count eager)
  if (ecount_) esteps_++;
  if (graph) si_.send_pinned(up.data(), int(up.size()), size_t(si_.at(12) - si_.base()), s_);
  else si_.send(up.data(), int(up.size()), s_);
  if (dfl_ && !meta_.empty()) {  // P3301: the context rows' metadata (≤ kDecMaxRows rows: the decode-size block)
    const bool sm = meta_.size() <= size_t(kDecMaxRows);
    d_meta_ = reinterpret_cast<dsk::CtxRow*>(mi_.at(sm ? 0 : 1));
    const StepInputs::Up mu{d_meta_, meta_.data(), meta_.size() * sizeof(dsk::CtxRow)};
    if (graph && sm) mi_.send_pinned(&mu, 1, size_t(kDecMaxRows) * sizeof(dsk::CtxRow), s_);
    else mi_.send(&mu, 1, s_);
  }
  for (auto& [n, t] : taps_) t.fresh = false;  // (stale taps: not returned)
  chk_begin(s_);
  // P4670: SF's rows as its all-reduce moves them this step (the shared output alone, or shared ‖ latent partial)
  // (P4816, TP2: the FFN all-reduce's region — the shared rows then the up's halves, 2 · 3072 elements a row)
  const bool lat2 = lat_ && c_.world == 2;
  prog_.set_row(b_->bSF, long(lat2 ? 2 * kHidden : patch::on(patch::moe_join) ? kSfJoin : kHidden) * 2);
  // P4804: U's rows as the mixer's all-reduce moves them this step — U [M][3072] then the rx rows [M][kRxW] right
  // after the step's M rows (a GDP block's moe.pack writes them; decode plans take rows from 0). P4816 (TP2): U then
  // the experts' latent partial rows [M][768] (the GDP + MoE blocks')
  prog_.set_row(b_->bU, long(lay_r_ ? kHidden + (lay_c_ ? kRcW : kRxW) : lat2 ? kHidden + kMoeLatent : kHidden) * 2);
  const auto& P = prog_.plan(M, pm);
  if (graph) {
    // (rs: a decode-path prompt step's row split — its calls read rs_split_ at capture; a step reaching past the split's
    // reach shares maxpos_'s bucket with one wholly past it)
    const long rs = rs_on_ ? rs_split_ : -1;
    prog_.run(P, &graphs_,
              {M, B, R_, long(verify_), long(prefill_), long(maxpos_), long(vpart_), long(vcert_), long(tree_), rs},
              patch::on(patch::graph_cache) ? size_t(c_.graph_cap) : size_t(32));
  } else {
    prog_.exec(P);
  }
  if (rs_on_) rs_have_slot_ = rs_slot_, rs_have_gen_ = kv_gen_[rs_slot_], rs_have_ = rs_p0_ + rs_split_;
  if (fk_on_) fk_have_slot_ = rs_slot_, fk_have_gen_ = kv_gen_[rs_slot_], fk_have_ = rs_p0_ + M;
  const auto c = prog_.count(P);
  char b[256];
  std::snprintf(b, sizeof b, "M %d · %s · %d parts · %d runs · %d collectives (%d async)", M,
                mode == kDec ? (graph ? "decode path, graph" : "decode path") : mode == kLanes ? "lanes" : "eager",
                c.parts, c.runs, c.colls, c.async);
  info_ = b;
  if (std::getenv(PLUS_ENV("PLAN_DESC"))) desc_ = prog_.describe(P);
}

void Engine::flush_gdp(const std::vector<int>& slots) {
  const int B = int(slots.size()), S = c_.slots;
  if (!B) return;
  std::vector<GdpState*> st(size_t(kGdpLayers) * B);
  std::vector<GdpRec*> rc(size_t(kGdpLayers) * B);
  std::vector<int> n(B);
  for (int b = 0; b < B; b++) {
    n[b] = cache_->rec_pending(k_gdp_, slots[b]);
    for (int l = 0; l < kGdpLayers; l++) {
      st[size_t(l) * B + b] = d_gst_tbl_ + size_t(l) * S + slots[b];
      rc[size_t(l) * B + b] = d_grec_tbl_ + size_t(l) * S + slots[b];
    }
  }
  CUDA_CHECK(cudaMemcpyAsync(d_fst_, st.data(), st.size() * sizeof(void*), cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d_frec_, rc.data(), rc.size() * sizeof(void*), cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d_fn_, n.data(), B * 4, cudaMemcpyHostToDevice, s_));
  gdp_commit(d_fst_, d_frec_, d_fn_, kGdpLayers, B, s_, g_heads_);
  CUDA_CHECK(cudaStreamSynchronize(s_));  // (the host vectors)
  cache_->rec_applied(k_gdp_, slots);
}

void Engine::commit(const std::vector<int>& slots, const std::vector<int>& keep) {
  if (slots.size() != keep.size()) qlog::fail("commit", "%zu slots, %zu counts", slots.size(), keep.size());
  for (size_t i = 0; i < slots.size(); i++) {
    const auto it = std::find(vslots_.begin(), vslots_.end(), slots[i]);
    if (it == vslots_.end()) qlog::fail("commit", "slot %d was not in the last verify", slots[i]);
    const size_t b = size_t(it - vslots_.begin());
    if (keep[i] < 0 || keep[i] > vn_[b]) qlog::fail("commit", "slot %d keeps %d of %d rows", slots[i], keep[i], vn_[b]);
    hist_[slots[i]] = vp0_[b] + keep[i];
  }
  cache_->commit(slots, keep, s_);
}

void Engine::reset(int slot) {
  if (slot < 0 || slot >= c_.slots) qlog::fail("reset", "slot %d", slot);
  CUDA_CHECK(cudaStreamSynchronize(s_));
  cache_->reset(slot, s_);
  hist_[slot] = 0, hold_pos_[slot] = -1, kv_gen_[slot]++;
  drop_mrows(slot);
#if M5N_MTP
  if (mtp_) mtp_->reset(slot);
#endif
  if (dfl_) dby_[size_t(slot)] = -1, dforced_[size_t(slot)] = 0;
  if (tl_) tl_->clear(slot);  // (logit_bias / tok_lp: reset clears them)
  CUDA_CHECK(cudaStreamSynchronize(s_));
}

void Engine::set_history(int slot, long n) {
  if (slot < 0 || slot >= c_.slots || n < 0 || n > c_.ctx) qlog::fail("history", "slot %d at %ld", slot, n);
  if (cache_->rec_pending(k_gdp_, slot)) flush_gdp({slot});
  hist_[slot] = n, hold_pos_[slot] = -1, kv_gen_[slot]++;
  drop_mrows(slot);
}

void Engine::drop_mrows(int slot) {
  for (MtpRowsT& m : mrows_)
    if (m.slot == slot) m.n = 0, m.next.clear();
}

// ---- the drafter's rows (GLM-5.3-Flash's frame) ------------------------------------------------------------------
// before a step: the kept rows of the last verify that no draft() took go into the drafter before this step
// overwrites their hidden rows; a slot's held row gets its next token (this step's first)
void Engine::mtp_before_step(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                             const std::vector<int>& ss, bool verify) {
#if M5N_MTP
  if (!mtp_) return;
  const int B = int(slot.size());
  if (mrows_open_) {
    std::vector<MtpRows> rws;
    for (MtpRows& m : mrows_) {
      if (m.n < 1 || hold_pos_[m.slot] >= 0) continue;
      MtpRows r = m;
      m.pos0 += m.n, m.n = 0, m.next.clear();
      int nx = -1;
      for (int b = 0; b < B; b++)
        if (slot[b] == m.slot && pos[ss[b]] == r.pos0 + r.n) nx = ids[ss[b]];
      r.next.push_back(nx);
      if (nx < 0) {
        hold_pos_[m.slot] = r.pos0 + r.n - 1;
        CUDA_CHECK(cudaMemcpyAsync(hold_ + size_t(m.slot) * kHidden, HN_ + size_t(r.row + r.n - 1) * kHidden,
                                   kHidden * 2, cudaMemcpyDeviceToDevice, s_));
      }
      rws.push_back(std::move(r));
    }
    mrows_open_ = false;
    if (!rws.empty()) mtp_->feed(HN_, kHidden, rws, false);
  }
  std::vector<MtpRows> rws;
  for (int b = 0; b < B; b++) {
    const int sl = slot[b];
    if (hold_pos_[sl] < 0 || hold_pos_[sl] != pos[ss[b]] - 1) continue;
    MtpRows r;
    r.slot = sl, r.pos0 = int(hold_pos_[sl]), r.n = 1, r.row = sl, r.next = {ids[ss[b]]};
    if (vemb_ && ids[ss[b]] == kImgTok)  // (an image token's next-row embedding: its staging row, rank 0)
      for (size_t i = 0; i < vrows_.size(); i++)
        if (vrows_[i] == ss[b]) r.e = {vemb_ + i * kHidden};
    rws.push_back(r);
    hold_pos_[sl] = -1;
  }
  if (!rws.empty()) mtp_->feed(hold_, kHidden, rws, false);
  if (verify)
    for (int sl : slot) hold_pos_[sl] = -1;
#else
  (void)ids, (void)pos, (void)slot, (void)ss, (void)verify;
#endif
}
// after a plain / prefill step: the drafter's caches for these rows; a last row with no next token yet is held
void Engine::mtp_after_step(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                            const std::vector<int>& ss, const std::vector<long>& end, bool prefill, bool img) {
#if M5N_MTP
  if (!mtp_) return;
  const int B = int(slot.size());
  std::vector<MtpRows> rws(B);
  for (int b = 0; b < B; b++) {
    MtpRows& r = rws[b];
    r.slot = slot[b], r.pos0 = pos[ss[b]], r.n = ss[b + 1] - ss[b], r.row = ss[b];
    r.next.assign(ids.begin() + ss[b] + 1, ids.begin() + ss[b + 1]);
    const int nx = b < int(next_after.size()) ? next_after[b] : -1;
    r.next.push_back(nx);
    if (img && c_.rank == 0)  // an image token's next-row embedding: the step's own row (the tower's, all-reduced)
      for (int j = 0; j + 1 < r.n; j++)
        if (r.next[j] == kImgTok) {
          r.e.resize(r.n, nullptr);
          r.e[j] = b_->E + size_t(ss[b] + j + 1) * kHidden;
        }
    hold_pos_[slot[b]] = nx < 0 ? end[b] - 1 : -1;
    if (nx < 0)
      CUDA_CHECK(cudaMemcpyAsync(hold_ + size_t(slot[b]) * kHidden, HN_ + size_t(ss[b + 1] - 1) * kHidden, kHidden * 2,
                                 cudaMemcpyDeviceToDevice, s_));
  }
  mtp_->feed(HN_, kHidden, rws, prefill);
#else
  (void)ids, (void)pos, (void)slot, (void)ss, (void)end, (void)prefill, (void)img;
#endif
}

SpecTarget Engine::target() {
  SpecTarget t;
  t.reserve = [this](const std::vector<int>& sl, const std::vector<long>& end) { cache_->reserve(sl, end, s_); };
  t.verify = [this](const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& sl,
                    const std::vector<int>& ss, bool) { return step(ids, pos, sl, ss, true, {}, false, true); };
  t.commit = [this](const std::vector<SpecSeq*>& q, const std::vector<int>& p0, const std::vector<int>& n,
                    const std::vector<int>& keep) {
    if (dfl_) dfl_commit(q, n, keep);  // (P3301: the chooser's rounds, the counters)
    std::vector<int> sl(q.size());
    mrows_.assign(q.size(), MtpRowsT{});
    for (size_t b = 0; b < q.size(); b++) {
      sl[b] = q[b]->slot;
      MtpRowsT& r = mrows_[b];  // the kept rows: row = the sequence's first verify row (ss_ of the verify step)
      r.slot = sl[b], r.pos0 = p0[b], r.n = keep[b], r.row = ss_.at(b);
      for (int j = 1; j < keep[b]; j++) r.next.push_back(ids_.at(ss_[b] + j));
    }
    mrows_open_ = true;  // (until draft() takes them, or the next step feeds them)
    commit(sl, keep);
  };
#if M5N_MTP
  if (mtp_)  // the round's verify lengths: the drafter's rule (model/mtp_len.h; P3301: a DFlash2 round's, dfl_len)
    t.lengths = [this](const std::vector<SpecSeq*>& q) {
      auto by = [this](const std::vector<SpecSeq*>& q) {
        if (!dfl_) return mtp_->lengths(q);
        std::vector<SpecSeq*> qm, qd;  // (one drafter a round — a reply's first drafts may have come from the other)
        for (SpecSeq* x : q) (dby_[size_t(x->slot)] == 1 ? qd : qm).push_back(x);
        if (qd.empty()) return mtp_->lengths(q);
        if (qm.empty()) return dfl_len(q);
        const std::vector<int> lm = mtp_->lengths(qm), ld = dfl_len(qd);
        std::vector<int> out(q.size());
        size_t im = 0, id = 0;
        for (size_t b = 0; b < q.size(); b++) out[b] = dby_[size_t(q[b]->slot)] == 1 ? ld[id++] : lm[im++];
        return out;
      };
      std::vector<int> n = by(q);
      // a decode-kind step holds at most min(logit rows, 128) rows: a round past it (decode.copy_shared — a shared
      // round's copies, whole in the MTP's rule, beside DFlash2 rounds cut to it alone) cut longest first, as dfl_len
      // cuts (a round within it — every round without copies — is left as it is)
      const int cap = std::min(c_.logit_rows, kDecMaxRows);
      int R = 0;
      for (size_t b = 0; b < n.size(); b++) R += 1 + n[b];
      while (R > cap) {
        size_t m = 0;
        for (size_t b = 1; b < n.size(); b++)
          if (n[b] > n[m]) m = b;
        if (n[m] <= 0) break;
        n[m]--, R--;
      }
      return n;
    };
#endif
  if (dfl_) {  // P813 (model/tree.cc; whatever the patch now: the drafter fills SpecSeq::side only while it is on)
    t.tree_verify = [this](const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& sl,
                           const std::vector<int>& ss, const SpecTree& tr) {
      return step(ids, pos, sl, ss, true, {}, false, true, &tr);
    };
    t.tree_commit = [this](const std::vector<SpecSeq*>& q, const std::vector<int>&, const std::vector<int>&,
                           const std::vector<int>& keep, const std::vector<std::vector<int>>& path) {
      tree_commit(q, keep, path);
    };
  }
  t.draft = [this](const std::vector<SpecSeq*>& q) {
    if (dfl_ && spec) {  // P3301: one drafter for the whole round (P3341's choice, or dfl_force's)
      const int d = pick_round(q);
      for (SpecSeq* x : q) dby_[size_t(x->slot)] = d, dforced_[size_t(x->slot)] = dforce_ >= 0;
      if (d == 1) {  // the MTP's caches take this round's kept rows at the next step (mrows_ stays open)
        dfl_->d.draft(q, spec, c_.ctx, s_, dsw());
        return;
      }
    }
#if M5N_MTP
    if (mtp_ && spec) {
      for (const MtpRowsT& m : mrows_)
        if (m.n == 0) hold_pos_[m.slot] = -1;  // (the drafter's held row is the source)
      mtp_->draft(q, HN_, kHidden, mrows_, *spec);
      mrows_open_ = false;
      return;
    }
#endif
    mrows_open_ = false;
    if (draft) draft(q);
  };
  if (patch::on(patch::dist_sample)) {  // P812: the accept from this rank's vocabulary half (the head's LOGH)
    t.part = [this]() { return SpecTarget::Part{b_->LOGH, vocab_r_, c_.rank * vocab_r_, vocab_r_}; };
    t.full = [this]() -> const float* {
      const long hw = long(kVocabHalf) * 4;
      const AgPiece pp{b_->LOGH, b_->LOG, hw, 2 * hw, 0, hw, int(hw)};
      comm_->all_gather_rows(&pp, 1, R_, s_);
      return b_->LOG;
    };
    t.xchg = [this](const void* a, void* b, size_t n) {
      comm_->all_gather_f32(static_cast<const float*>(a), static_cast<float*>(b), n / 4, s_);
    };
  }
  if (comm_ && comm_->world() > 1) {  // P816 spec_agree (common core/spec round): rank 0's verify counts and verified
    // drafts on every rank — the round's n ints all-gathered on the main stream (4 bytes a value, the rank order), rank
    // 0's part back; the buffer grows to the largest round (every rank alike: the same n at the same call)
    t.agree = [this](int* v, int n) {
      const int W = comm_->world();
      const size_t need = size_t(W + 1) * size_t(n) * 4;
      if (need > agree_cap_) {
        CUDA_CHECK(cudaStreamSynchronize(s_));
        if (agree_buf_) CUDA_CHECK(cudaFree(agree_buf_));
        CUDA_CHECK(cudaMalloc(&agree_buf_, need));
        agree_cap_ = need;
      }
      int* send = agree_buf_ + size_t(W) * n;
      CUDA_CHECK(cudaMemcpyAsync(send, v, size_t(n) * 4, cudaMemcpyHostToDevice, s_));
      comm_->all_gather_f32(reinterpret_cast<const float*>(send), reinterpret_cast<float*>(agree_buf_), size_t(n), s_);
      CUDA_CHECK(cudaMemcpyAsync(v, agree_buf_, size_t(n) * 4, cudaMemcpyDeviceToHost, s_));  // (rank 0's part)
      CUDA_CHECK(cudaStreamSynchronize(s_));
    };
  }
  return t;
}

void Engine::draft_held(const std::vector<SpecSeq*>& q) {
  mrows_.assign(q.size(), MtpRowsT{});
  mrows_open_ = false;
  for (size_t b = 0; b < q.size(); b++) mrows_[b].slot = q[b]->slot, mrows_[b].pos0 = q[b]->pos, mrows_[b].n = 0;
  // P3301: a reply's first drafts — the chooser's start drafter (PickN::start: the MTP), the forced one, or DFlash-2
  // with P3341 off; on DFlash-2 the MTP's held row stays held: the next step feeds it (mtp_before_step)
  if (dfl_ && spec) {
    const bool d1 = pick_first() == 1;
    for (SpecSeq* x : q) dby_[size_t(x->slot)] = d1 ? 1 : 0, dforced_[size_t(x->slot)] = dforce_ >= 0;
    if (d1) {
      dfl_->d.draft(q, spec, c_.ctx, s_, dsw());
      return;
    }
  }
  for (size_t b = 0; b < q.size(); b++) hold_pos_[q[b]->slot] = -1;  // (the drafter's held row is its source now)
#if M5N_MTP
  if (mtp_ && spec) {
    mtp_->draft(q, HN_, kHidden, mrows_, *spec);
    return;
  }
#endif
  if (draft) draft(q);
}

bool Engine::ckpt_save(int slot, int id) {
  last_.erase(id);
  return cache_->ckpt_save(slot, id, hist_.at(slot), s_);
}

// server.checkpoint_resend (model.h): the state after a prompt's LAST step + its held last row's hidden
bool Engine::last_save(int slot, int id) {
  last_.erase(id);
  if (slot < 0 || slot >= c_.slots) qlog::fail("ckpt", "last_save: slot %d", slot);
  const long L = hist_.at(slot);
  if (L < 1 || hold_pos_.at(slot) != L - 1 || !has_drafter() || cache_->rec_pending(k_gdp_, slot)) {
    cache_->ckpt_drop(id);  // (no held prompt row: not right after its LAST step)
    return false;
  }
  if (!cache_->ckpt_save(slot, id, L, s_)) return false;
  std::vector<bf16> h(kHidden);
  CUDA_CHECK(cudaMemcpyAsync(h.data(), hold_ + size_t(slot) * kHidden, kHidden * 2, cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  last_[id] = {L, std::move(h)};
  return true;
}

long Engine::last_load(int slot, int id) {
  const auto it = last_.find(id);
  if (slot < 0 || slot >= c_.slots || it == last_.end() || cache_->ckpt_pos(id) != it->second.first ||
      cache_->ckpt_slot(id) != slot)
    return -1;
  const long L = it->second.first;
  const long q = ckpt_restore(slot, id);  // (the caches, the history; the drafter rewound, P4820's stages stale)
  if (q < 0) return q;
  if (q != L) qlog::fail("ckpt", "last_load: buffer %d restored at %ld, saved at %ld", id, q, L);
  // the held row as the LAST step left it: Engine's (mtp_after_step) and the MTP's (Mtp::feed)
  bf16* hr = hold_ + size_t(slot) * kHidden;
  CUDA_CHECK(cudaMemcpyAsync(hr, it->second.second.data(), kHidden * 2, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  hold_pos_[slot] = L - 1;
#if M5N_MTP
  if (mtp_) mtp_->hold(slot, L - 1, hr);
#endif
  // logit row 0: the step's head op (layer.cc head.screen's row gather + head.lm without vcert_ — a prompt step never
  // certifies) on that one row — lin_forward_f32, fp32 logits (TP2: this rank's vocabulary half, then the halves
  // gathered as the op's collective; world 1: the whole vocabulary straight into LOG) — then the step's tail
  Bufs& b = *b_;
  const bool solo = c_.world == 1;
  CUDA_CHECK(cudaMemcpyAsync(b.HR, hr, kHidden * 2, cudaMemcpyDeviceToDevice, s_));
  vpart_ = false, vcert_ = false;
  lin_forward_f32(W_.head, b.HR, solo ? b.LOG : b.LOGH, 1, s_);
  if (!solo) {
    const long hw = long(kVocabHalf) * 4;
    const AgPiece pp{b.LOGH, b.LOG, hw, 2 * hw, 0, hw, int(hw)};
    comm_->all_gather_rows(&pp, 1, 1, s_);
  }
  lr_.assign(1, 0), rslot_.assign(1, slot), R_ = 1;
  tok_tail();
  CUDA_CHECK(cudaStreamSynchronize(s_));
#if M5N_MTP
  if (mtp_) CUDA_CHECK(cudaDeviceSynchronize());  // (the drafter's stream: its held row copied before its next draft)
#endif
  return L;
}

// server.checkpoint_inside: this step's save (model.h ckpt_inside). Refused — buffer q.id emptied — unless the step is
// a prompt piece of q.slot's sequence alone with P146 and d (q.at rounded down to kCiAlign) lies in its rows'
// positions [max(1, p0), end) (d = p0: the state as the step finds it, ckpt_save alone). Qwen3.8's form.
// Several requests (last_ckpts, Mistral 5 Flash's form): each as alone, in order — points ascending, one buffer each
// (a point not past the previous saved one, or past kCiMax: refused).
void Engine::ckpt_inside_n(int slot, const std::vector<long>& at, const std::vector<int>& id) {
  ci_req_.clear(), ci_done_.clear();
  if (at.size() != id.size()) qlog::fail("ckpt", "inside: %zu points, %zu buffers", at.size(), id.size());
  for (size_t i = 0; i < at.size(); i++) ci_req_.push_back(CiReq{slot, at[i], id[i]});
}

void Engine::ci_begin(const std::vector<CiReq>& qs, const std::vector<int>& pos, const std::vector<int>& slot,
                      bool prefill, bool verify) {
  long prev = -1;
  for (const CiReq& q : qs) {
    const long d = q.at - q.at % kCiAlign;
    const bool one = q.slot >= 0 && slot.size() == 1 && slot[0] == q.slot;
    const long p0 = one ? pos.front() : 0, end = one ? long(pos.back()) + 1 : 0;
    if (q.id >= 0) last_.erase(q.id);
    if (!(one && prefill && !verify && cache_->ckpt_on() && d >= std::max(1L, p0) && d < end && d > prev &&
          int(ci_pts_.size()) < kCiMax) ||
        !cache_->ckpt_save(q.slot, q.id, d, s_)) {
      if (q.id >= 0) cache_->ckpt_drop(q.id);
      ci_done_.push_back(-1);
      continue;
    }
    ci_done_.push_back(d), prev = d;
    if (d > p0) ci_slot_ = q.slot, ci_pts_.push_back(CiPt{q.id, int(d - p0), 0, 0});
  }
}

bool Engine::ci_at(const PCtx& c) const {
  bool in = false;
  for (const CiPt& p : ci_pts_) {
    if (p.row < c.r0 || p.row >= c.r0 + c.n) continue;
    if (c.r0 != p.lo || c.r0 + c.n != p.hi)
      qlog::fail("ckpt", "inside: a GDP call of rows [%d, %d), the save planned in [%d, %d)", c.r0, c.r0 + c.n, p.lo,
                 p.hi);
    in = true;
  }
  return in;
}

void Engine::ci_copy(int gl, int i, cudaStream_t s) {
  const int id = ci_pts_.at(i).id;
  uint8_t* dst = cache_->ckpt_state(id, k_gdp_, gl);
  if (!dst) qlog::fail("ckpt", "inside: buffer %d holds no GDP state of layer %d", id, gl);
  CUDA_CHECK(cudaMemcpyAsync(dst, cache_->state(k_gdp_, gl).page(ci_slot_, 0), gdp_state_bytes(g_heads_),
                             cudaMemcpyDeviceToDevice, s));
}
long Engine::ckpt_restore(int slot, int id) {
  const long q = cache_->ckpt_restore(slot, id, hist_.at(slot), s_);
  if (q < 0) return q;
  hist_[slot] = q, hold_pos_[slot] = -1, kv_gen_[slot]++;
  drop_mrows(slot);
#if M5N_MTP
  if (mtp_) mtp_->rewind(slot, q);
#endif
  return q;
}
void Engine::disk_placed(int dst, long q) {
  if (dst < 0 || dst >= c_.slots || hist_.at(dst)) qlog::fail("prefix", "placed: slot %d holds %ld positions", dst, hist_.at(dst));
  hist_[dst] = q, hold_pos_[dst] = -1, kv_gen_[dst]++;
  drop_mrows(dst);
#if M5N_MTP
  if (mtp_) mtp_->reset(dst, q);
#endif
}
long Engine::ckpt_share(int dst, int id) {
  const int src = cache_->ckpt_slot(id);
  if (src < 0 || src >= c_.slots || src == dst) qlog::fail("ckpt", "share to slot %d from buffer %d (slot %d)", dst, id, src);
  if (hist_.at(dst)) qlog::fail("ckpt", "share: slot %d holds %ld positions (reset it first)", dst, hist_[dst]);
  const long q = cache_->ckpt_share(dst, id, hist_.at(src), s_);
  if (q < 0) return q;
  hist_[dst] = q, hold_pos_[dst] = -1, kv_gen_[dst]++;
  drop_mrows(dst);
#if M5N_MTP
  if (mtp_) mtp_->reset(dst, q);
#endif
  return q;
}

// ---- memory (plan.md §7; DeepSeek-V4.1 1.0.2's form) ------------------------------------------------------------------
std::vector<double> Engine::mem_free() {
  auto f = PLUS_NS::mem_free(*comm_, s_);
  if (c_.mem_hard_gib > 0) {  // below the hard floor on any rank: no new step graphs (every rank: the same values)
    const bool hold = *std::min_element(f.begin(), f.end()) < c_.mem_hard_gib;
    if (hold != graphs_.holding())
      qlog::warn("graphs", "rank%d · %s (server.memory_hard_floor_gib %.1f)", c_.rank,
                 hold ? "below the hard floor: no new step graphs, new shapes run eagerly" : "above the hard floor: "
                 "step graphs captured again", c_.mem_hard_gib);
    graphs_.hold(hold);
  }
  if (graphs_.made() >= graphs_said_ + 16) {  // every 16 captures: the cache's count against its cap
    graphs_said_ = graphs_.made();
    qlog::info("graphs", "rank%d · %zu step graphs kept (cap %d) · %ld captured · %ld let go", c_.rank, graphs_.held(),
               patch::on(patch::graph_cache) ? c_.graph_cap : 32, graphs_.made(), graphs_.made() - long(graphs_.held()));
  }
  return f;
}

std::string Engine::draft_lr(const std::string& dir, long tag) {
  std::string why = "no drafter";
#if M5N_MTP
  if (mtp_) why = dir.empty() ? "no factor files" : mtp_->lr_load(dir, false);
#endif
  const auto ok = all_ranks(*comm_, why.empty() ? 1.f : 0.f, s_);
  const auto tg = all_ranks(*comm_, float(tag & 0xffffff), s_);
  for (size_t r = 0; r < ok.size(); r++)
    if (ok[r] < 0.5) return why.empty() ? "rank " + std::to_string(r) + ": no factor files of its own" : why;
#if M5N_MTP
  why = mtp_->lr_load(dir, true);
  if (!why.empty()) qlog::fail("mtp", "P3306: %s (after every rank checked its files)", why.c_str());
#endif
  if (*std::min_element(tg.begin(), tg.end()) != *std::max_element(tg.begin(), tg.end()))
    qlog::warn("mtp", "rank%d · P3306: the ranks' factors differ (each built from its own draft states)", c_.rank);
  return "";
}

void Engine::draft_gdump(const std::string& prefix, int cap) {
#if M5N_MTP
  mtp_gdump(prefix, cap);
  if (mtp_) mtp_->drop_graphs(false);
#endif
  if (dfl_) dfl_->d.drop_graphs();
}

double Engine::mem_reclaim(const std::function<void()>& also) {
  // the step and draft graphs outside the warm-up set let go (captured again at their next use: the same kernels, the
  // same bits; the warm-up's replay on — without a warm_end every one), the binding's also, then the free pages of the
  // process's heap (glibc keeps what a large request's tokenizing / rendering / call arguments freed: malloc_trim)
  return PLUS_NS::mem_reclaim([this] {
    if (warm_pinned_) graphs_.drop_unpinned();
    else graphs_.clear();
#if M5N_MTP
    if (mtp_) mtp_->drop_graphs(warm_pinned_);
#endif
    if (dfl_) dfl_->d.drop_graphs();  // (P3301: the DFlash-2 draft graphs, captured again at their next use)
  }, [&] {
    if (also) also();
    malloc_trim(0);
  });
}

void Engine::warm() {
  const auto t0 = std::chrono::steady_clock::now();
  CUDA_CHECK(cudaDeviceSynchronize());
  const double m0 = mem_available_gib();
  if (!lp_) lp_ = std::make_unique<Lp>(*comm_, kVocab, vocab_r_, c_.rank * vocab_r_);  // (prompt_lp's tile: before the pool)
  int steps = 0;
  double took[2] = {0, 0};  // MemAvailable the eager runs / the graph captures took
  const int vr = has_drafter() ? c_.ndraft + 1 : 0;
  for (int B = 1; B <= c_.slots; B++)
    for (int n = 0; n <= vr; n++) {  // n 0: a plain decode step (one row a sequence), else a verify of n rows
      const int rows = n ? n : 1;
      if (B * rows > c_.logit_rows || B * rows > kDecMaxRows) continue;
      for (int rep = 0; rep < 2; rep++) {  // (eager, then the graph captured and launched)
        std::vector<int> ids, pos, slot, ss{0};
        for (int b = 0; b < B; b++) {
          for (int j = 0; j < rows; j++) ids.push_back(1000 + 7 * b + j), pos.push_back(j);
          slot.push_back(b), ss.push_back(ss.back() + rows);
        }
        const double a = mem_available_gib();
        step(ids, pos, slot, ss, n != 0, {}, false, n != 0);
        for (int b = 0; b < B; b++) reset(b);
        took[rep] += a - mem_available_gib();
        steps++;
      }
    }
  CUDA_CHECK(cudaDeviceSynchronize());
  warm_graphs_ = graphs_.held(), warm_graph_gib_ = std::max(0.0, took[1]), graphs_said_ = graphs_.made();
  qlog::ok("engine", "rank%d · warm-up · %d decode / verify steps · %.1f s · MemAvailable %.1f → %.1f GiB (eager runs "
           "%.2f · %zu graphs, %zu nodes %.2f)", c_.rank, steps,
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), m0, mem_available_gib(), took[0],
           graphs_.held(), graphs_.nodes(), took[1]);
}

void Engine::warm_end(double rounds_gib, long draft_made) {
  const size_t n0 = warm_graphs_;
  graphs_.pin();
  warm_graphs_ = graphs_.held();  // (the serving rounds' steps may have captured shapes the warm-up loop had not)
  if (n0 > 0) warm_graph_gib_ *= double(warm_graphs_) / double(n0);  // (the same size a graph)
#if M5N_MTP
  if (mtp_) {
    mtp_->pin_graphs();
    warm_draft_graphs_ = mtp_->graphs_held();
    draft_graph_gib_ = draft_made > 0 ? std::max(0.0, rounds_gib) / double(draft_made) : 0.0;
  }
#endif
  // the sizes as the rank that read the most (the same graphs on every rank; a rank's MemAvailable may drift up while
  // it warms — C–D 12-18: rank 1 read 0.03 GiB for the 80 graphs rank 0 read 0.39 for — and undercount them)
  const auto g = all_ranks(*comm_, float(warm_graph_gib_), s_);
  const auto d = all_ranks(*comm_, float(draft_graph_gib_), s_);
  warm_graph_gib_ = *std::max_element(g.begin(), g.end()), draft_graph_gib_ = *std::max_element(d.begin(), d.end());
  warm_pinned_ = true;
  graphs_said_ = graphs_.made();
}

double Engine::draft_budget_gib() const {  // the draft graphs up to their cap at the serving rounds' size bound
  double g = 0.0;
#if M5N_MTP
  if (mtp_ && patch::on(patch::step_graph))
    g = double(std::max<long>(0, long(mtp_->graph_cap()) - long(warm_draft_graphs_))) * draft_graph_gib_;
#endif
  // P3301: DFlash-2's draft graphs (core/drafter.cc keeps ≤ 32, LRU) at the MTP's per-graph bound [estimate: a block
  // forward's graph about an MTP chain's]
  if (dfl_ && patch::on(patch::draft_graph)) g += 32.0 * draft_graph_gib_;
  return g;
}

double Engine::graph_budget_gib() const {  // (core/post_load.h; no graphs or no warm-up: 0)
  return PLUS_NS::graph_budget_gib(patch::on(patch::step_graph), patch::on(patch::graph_cache) ? c_.graph_cap : 32,
                                   long(warm_graphs_), warm_graph_gib_);
}

size_t Engine::kv_pool_init(double reserve_gib, double max_gib) {
  const size_t n = PLUS_NS::kv_pool_init(*comm_, *cache_, pool_.get(), reserve_gib, max_gib, c_.ctx, s_);
  // the post-load check (the server's hard floor): what this rank still takes after start — its step graphs up to the
  // cap at the warm-up's measured size each, rank 0's HTTP process, a dip (cfg.extra)
  std::vector<std::pair<std::string, double>> takes{
      {"step graphs " + std::to_string(warm_graphs_) + " → " +
           std::to_string(patch::on(patch::graph_cache) ? c_.graph_cap : 32), graph_budget_gib()}};
#if M5N_MTP
  if (mtp_ && warm_pinned_)  // (the draft graphs past the warm-up's, up to their cap)
    takes.push_back({"draft graphs " + std::to_string(warm_draft_graphs_) + " → " + std::to_string(mtp_->graph_cap()),
                     draft_budget_gib()});
#endif
  takes.push_back({"rank 0 server", c_.rank == 0 ? c_.mem_rank0_gib : 0.0});
  takes.push_back({"dip", c_.mem_dip_gib});
  post_load_check(*comm_, c_.mem_hard_gib, takes, s_);
  return n;
}

// ---- vision -----------------------------------------------------------------------------------------------------------
void Engine::set_input_embeds(const std::vector<int>& rows, const bf16* emb) {
  if (rows.size() > size_t(c_.max_rows)) qlog::fail("step", "%zu given embedding rows > %d", rows.size(), c_.max_rows);
  vrows_ = rows, nv_ = int(rows.size()), vemb_ = emb;
  if (nv_) CUDA_CHECK(cudaMemcpyAsync(d_vrows_, vrows_.data(), size_t(nv_) * 4, cudaMemcpyHostToDevice, s_));
}

// ---- taps (tests) -------------------------------------------------------------------------------------------------------
void Engine::expert_count(bool on) {
  CUDA_CHECK(cudaStreamSynchronize(s_));
  if (!ecnt_) CUDA_CHECK(cudaMalloc(&ecnt_, size_t(kBlocks) * 2 * sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemsetAsync(ecnt_, 0, size_t(kBlocks) * 2 * sizeof(unsigned long long), s_));
  ecount_ = on, esteps_ = 0;
}
std::vector<double> Engine::expert_take(long* steps) {
  std::vector<unsigned long long> c(size_t(kBlocks) * 2, 0);
  if (ecnt_) CUDA_CHECK(cudaMemcpyAsync(c.data(), ecnt_, c.size() * sizeof(c[0]), cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  if (steps) *steps = esteps_;
  std::vector<double> out(kBlocks, 0.0);
  ebytes_.assign(kBlocks, 0.0);
  double ne = 0, nb = 0;
  for (int i = 0; i < kBlocks && esteps_; i++) {
    out[i] = double(c[2 * i]) / esteps_, ebytes_[i] = double(c[2 * i + 1]) / esteps_;
    ne += out[i], nb += ebytes_[i];
  }
  // (step_prof prints the experts; the bytes here: this rank's floor of the step's expert reads)
  qlog::info("model", "rank %d · expert count · %ld steps · Σ blocks %.1f experts · %.1f MB a step (this rank)", c_.rank,
             esteps_, ne, nb / 1e6);
  if (ecnt_) CUDA_CHECK(cudaMemsetAsync(ecnt_, 0, c.size() * sizeof(c[0]), s_));
  esteps_ = 0;
  return out;
}

void Engine::set_taps(const std::vector<int>& rows) {
  CUDA_CHECK(cudaStreamSynchronize(s_));
  for (int r : rows)
    if (r < 0 || r >= c_.max_rows) qlog::fail("taps", "row %d", r);
  tap_rows_ = rows;
  if (rows.empty()) return;
  Bufs& b = *b_;
  if (!b.FY) b.FY = dmalloc<bf16>(size_t(c_.max_rows) * kHidden), b.GO = dmalloc<bf16>(size_t(c_.max_rows) * g_core_);
  if (int(rows.size()) > tap_cap_) {
    if (d_tap_rows_) CUDA_CHECK(cudaFree(d_tap_rows_));
    tap_cap_ = std::max<int>(int(rows.size()), 256);
    d_tap_rows_ = dmalloc<int>(tap_cap_);
  }
  CUDA_CHECK(cudaMemcpy(d_tap_rows_, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice));
}

void Engine::tap(const char* name, int block, const void* src, size_t row, std::vector<long> shape, int dtype,
                 cudaStream_t s, size_t ld) {
  const std::string k = block >= 0 ? "b" + std::to_string(block) + "." + name : std::string(name);
  const size_t n = tap_rows_.size();
  Tap& t = taps_[k];
  if (t.row != row || t.cap < n) {
    if (t.d) CUDA_CHECK(cudaFree(t.d));
    t.cap = std::max<size_t>(n, 64), t.row = row;
    // (gdp.o / gdp.y: room for both ranks' heads after taps()' gather)
    CUDA_CHECK(cudaMalloc(&t.d, t.cap * row * 2));
  }
  t.shape = shape, t.dtype = dtype, t.fresh = true;
  gather_rows(src, long(ld ? ld : row), d_tap_rows_, int(n), t.d, long(row), int(row), s);
}

std::vector<Engine::TapOut> Engine::taps() {
  CUDA_CHECK(cudaStreamSynchronize(s_));
  const long n = long(tap_rows_.size());
  std::vector<TapOut> v;
  for (auto& [name, t] : taps_) {  // (a std::map: the same order on both ranks — the gathers pair up)
    if (!t.fresh) continue;
    std::vector<long> sh{n};
    sh.insert(sh.end(), t.shape.begin(), t.shape.end());
    // (world 1: the rank's taps hold all 24 heads — its own shape, no gather)
    const bool heads = c_.world > 1 && name.size() > 6 && (name.compare(name.size() - 6, 6, ".gdp.o") == 0 ||
                                                           name.compare(name.size() - 6, 6, ".gdp.y") == 0);
    if (heads) {  // this rank's 12 heads → both ranks' 24 (rank 0 heads 0–11): [n][768] each → [n][1536]
      const size_t piece = size_t(n) * t.row;
      if (tap_gather_cap_ < 2 * piece) {
        if (tap_gather_) CUDA_CHECK(cudaFree(tap_gather_));
        tap_gather_cap_ = 2 * piece;
        CUDA_CHECK(cudaMalloc(&tap_gather_, tap_gather_cap_));
      }
      comm_->all_gather_bf16(static_cast<const bf16*>(t.d), static_cast<bf16*>(tap_gather_), piece / 2, s_);
      for (int r = 0; r < 2; r++)
        CUDA_CHECK(cudaMemcpy2DAsync(static_cast<uint8_t*>(t.d) + r * t.row, 2 * t.row,
                                     static_cast<uint8_t*>(tap_gather_) + r * piece, t.row, t.row, size_t(n),
                                     cudaMemcpyDeviceToDevice, s_));
      CUDA_CHECK(cudaStreamSynchronize(s_));
      if (name.compare(name.size() - 6, 6, ".gdp.o") == 0) sh = {n, 2 * kGdpH, kGdpDV};
      else sh = {n, 2 * kGdpCore};
    }
    v.push_back(TapOut{name, t.d, sh, t.dtype});
  }
  return v;
}

}  // namespace PLUS_NS
