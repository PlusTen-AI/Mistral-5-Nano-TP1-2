// tree.cc — P813 spec_tree on Mistral 5 Nano (common core/tree.h + core/spec Spec::round: side branches beside each
// sequence's DFlash-2 drafts in one target step; the round's accept and the exact law are the library's). This file:
// the rows rule's table and side rows (dfl_len), the tree step's arrays, its commit. Nothing here runs while the patch
// is off: the drafter fills no side candidates (dsw Switches::tree 0), so no round reaches tree_verify.
//   positions  the target is position-free (NoPE; GDP's position only sets P2966's prompt grid): a tree row runs at an
//              index position (tree_index: the first chain at p0 + j as a chain's rows; a side row past its parent's
//              on the rank that owns its depth position — TP2 attends each rank's own tokens, so every token a row sees
//              sits on the rank and in the order of the chain of its path) — a row's depth only says which tokens it
//              sees: the committed prefix and its own path (core/tree.h SpecTree)
//   DSA        the indexer selects over those tokens (kernels/dsa DsaTree: each row a DSA sequence of its own at its
//              index position, the unseen positions in [p0, self) at the lowest key in the scores, then dropped from
//              the final list) — the rule's list over the seen tokens, in token order: the attention reads the same KV
//              rows on the same ranks in the same order as for the chain of that path
//   GDP        every root-to-leaf path a virtual sequence (tree_plan): the rows of a path segment and its ancestors
//              gathered from Y past the step's rows, verified from the slot's committed state (the pending rows
//              committed first, commit_kernel's arithmetic = the chain verify's in-place replay), each step row's core
//              from the chain that owns it; the first chain records into the slot's records, the others into the
//              side chains' (kTreeChains); a row's bits are those of the chain verify of its path (rows of a
//              sequence never depend on others; the state replay is the same arithmetic)
//   commit     the kept path → positions p0 … p0 + keep − 1: the GDP records of the chain holding it (the side chain's
//              copied into the slot's), every DSA layer's KV row and index key of a moved row from the step's side rows
//              (kernels/dsa dsa_tree_move: every rank stored every row, so the token's owner copies it whatever rank
//              owned the step row), the MTP's rows (the path's hidden rows gathered past the step's rows) and DFlash-2's
//              context rows of the path (its taps gathered the same way) — what a chain commit of that path leaves
#include <algorithm>
#include <cmath>

#include "core/log.h"
#include "kernels/glue/glue.h"
#include "kernels/misc/misc.h"
#include "model/layer.h"
#include "model/model.h"
#include "model/patches.h"

namespace PLUS_NS {

namespace {
// a side node's value factor in the rows rule (core/tree.h TreeRowSeq::side_scale): Muse Glimmer's measured acceptance
// of DFlash-2 side rows over their conf (0.35–0.39) [Glimmer's, not measured here]
constexpr float kSideScale = 0.37f;
// what a tree round costs beyond the table's rows [estimate from the bytes, 237 GB/s]: the pending rows committed apart
// (S read + written: 25 / 12.6 MB a step at world 1 / 2), the paths' Y rows gathered (~37 / 18.5 KB a row and layer,
// ~30 rows), a side chain's state read (25 / 12.6 MB), the commit's moves and context rows
constexpr float kTreeFixMs[3] = {0.f, 0.75f, 0.4f};
constexpr float kTreeChainMs[3] = {0.f, 0.11f, 0.055f};
int chains_of(const TreeLayout& L) {  // side chains (rows that do not follow their parent's row)
  int n = 0;
  for (int r = 1; r < L.rows(); r++) n += L.par[r] != r - 1;
  return n;
}
}  // namespace

// draft_init's DFlash-2 table (dcost_) as the tree rows' (core/tree.h TreeCost): a B of one sequence also past its 16
// chain rows to kTreeSeqRows along its last segment [estimate: the table's own extrapolation — a tree sequence's rows
// are not one chain]; B > 1 none past 16 · B (Glimmer's rule: the widths measured)
void Engine::tree_cost() {
  tcost_ = TreeCost{};
  if (!dcost_.on()) return;
  tcost_.rmax = dcost_.rmax, tcost_.ms = dcost_.ms;
  const int W = dcost_.rmax + 1, nb = int(dcost_.ms.size()) / W;
  for (int B = 1; B <= nb; B++)
    for (int R = B * (B == 1 ? kTreeSeqRows : kDflBlock) + 1; R < W; R++) tcost_.ms[size_t(B - 1) * W + R] = INFINITY;
}

// the side and walk rows of a DFlash-2 round (dfl_len's spine n kept): core/tree.h tree_rows over tcost_, the
// candidates of the drafter's lattice (q->side, best-first), Glimmer's spec_lengths form — then the step's bounds
// (≤ kTreeChains side chains in all, ≤ kTreeSeqRows rows a sequence: the latest side candidates dropped) and the tree's
// own cost (a round with side rows pays kTreeFixMs + kTreeChainMs a chain): no side rows when the chain alone has more
// tokens per ms. Host fp32 on what every rank holds alike (rank 0's lattice under P3110): the same rows on every rank.
void Engine::tree_lengths(const std::vector<SpecSeq*>& q, const std::vector<int>& n) const {
  for (SpecSeq* s : q) s->side_use.clear(), s->spine_walk = 0;
  if (!spec || !tcost_.on() || q.empty() || q.size() * size_t(tcost_.rmax + 1) > tcost_.ms.size() ||
      long(q.size()) > tcost_.rmax)
    return;
  for (const SpecSeq* s : q)
    if (s->qp.empty() && !s->drafts.empty()) return;  // (a shared round's copies: chains)
  const int B = int(q.size());
  std::vector<TreeRowSeq> t(static_cast<size_t>(B));
  std::vector<char> on(size_t(B), 0);
  int R0 = 0;
  float E0 = 0.f;
  for (int b = 0; b < B; b++) {
    SpecSeq& s = *q[size_t(b)];
    TreeRowSeq& r = t[size_t(b)];
    r.qp = s.qp.data(), r.rate = dcost_.rate, r.cap = s.cap, r.prob = s.temp > 0.f, r.side_scale = kSideScale;
    r.spine_fixed = n[size_t(b)];
    const Spec::QDraw& w = spec->qd.at(size_t(s.slot));
    on[size_t(b)] = s.qp.size() == s.drafts.size() && s.drafts.size() <= size_t(kDflLenMax) && s.src_ok &&
                    !(w.prob && !(w.t == s.temp)) && !s.penal() && !spec->gm_on(s.slot) &&
                    dby_[size_t(s.slot)] == 1 &&
                    (c_.world == 1 || s.pos + 4L * kDsaPage + kTreeSeqRows <= c_.ctx);  // (TP2: tree_index's pages)
    r.drafts = on[size_t(b)] ? int(s.drafts.size()) : n[size_t(b)];
    r.side = on[size_t(b)] && !s.side.tok.empty() ? &s.side : nullptr;
    // (the chain's own expected tokens and rows: the rule's values of its n drafts)
    float pr = 1.f;
    E0 += 1.f, R0 += 1 + n[size_t(b)];
    for (int j = 0; j < n[size_t(b)] && j < int(s.qp.size()); j++) E0 += pr * dcost_.rate[j + 1], pr *= s.qp[size_t(j)];
  }
  const std::vector<TreeRowPick> pk = tree_rows(t, tcost_);
  const int cap = std::min(c_.logit_rows, kDecMaxRows);  // (a decode-kind step's rows: every row a logit row)
  int chains = 0, R = R0;
  float E = 0.f;
  for (int b = 0; b < B; b++) {
    SpecSeq& s = *q[size_t(b)];
    const TreeRowPick& p = pk[size_t(b)];
    if (!on[size_t(b)] || (p.side.empty() && !p.walk)) continue;
    std::vector<int> use = p.side;
    int kw = p.walk;
    // the step's bounds: the latest side candidates out until the chains and rows fit (walk rows extend the spine)
    for (;;) {
      const TreeLayout L = tree_layout(s.last, s.drafts, n[size_t(b)], s.side, use, kw);
      if (chains + chains_of(L) <= kTreeChains && L.rows() <= kTreeSeqRows && R + L.rows() - 1 - n[size_t(b)] <= cap) {
        chains += chains_of(L), R += L.rows() - 1 - n[size_t(b)];
        // (its rows' expected tokens: the picks' values — walk rows the spine's reach × qp × scale, side the reach
        // × conf × scale, as tree_rows valued them)
        double reach = 1.0;
        for (int j = 0; j < n[size_t(b)]; j++) reach *= double(s.qp[size_t(j)]);
        for (int j = 0; j < L.rows() - 1 - n[size_t(b)]; j++) {
          const int nd = L.node[size_t(n[size_t(b)] + 1 + j)];
          if (nd <= int(s.drafts.size())) {  // a walk row (draft nd)
            reach *= double(s.qp[size_t(nd - 1)]);
            E += float(reach * kSideScale);
          } else {
            const int i = nd - int(s.drafts.size()) - 1;
            E += s.side.v[size_t(i)] * kSideScale;  // (v: its reach, the spine's included)
          }
        }
        s.side_use = use, s.spine_walk = kw;
        break;
      }
      if (!use.empty()) use.pop_back();
      else if (kw > 0) kw--;
      else break;
    }
  }
  if (!chains && R == R0) return;
  const float* ms = tcost_.ms.data() + size_t(B - 1) * (tcost_.rmax + 1);
  const int w = std::min(c_.world, 2);
  const bool keep = R <= tcost_.rmax && std::isfinite(ms[R]) &&
                    (E0 + E) / (ms[R] + kTreeFixMs[w] + kTreeChainMs[w] * chains) > E0 / ms[R0];
  if (!keep)
    for (SpecSeq* s : q) s->side_use.clear(), s->spine_walk = 0;
}

// the tree step's device arrays and the side chains' records (made at the first tree step — or at load: nothing
// until a tree round asks): [kGdpLayers][kTreeChains] records of kGdpRecRows rows, the DSA side rows
void Engine::tree_alloc() {
  const size_t D = kDecMaxRows, BM = size_t(c_.slots) + kTreeChains, VM = D + size_t(kTreeChains) * kMaxSeqRows;
  ti_.init({D * 4, D * 4, D * kTreePath * 4, VM * 4, D * 4, (BM + 1) * 4, BM * 4, 16, kGdpLayers * BM * sizeof(void*),
            kGdpLayers * BM * sizeof(void*), D * sizeof(DsaSeq)});
  d_tp0_ = reinterpret_cast<int*>(ti_.at(0)), d_tself_ = reinterpret_cast<int*>(ti_.at(1));
  d_tpath_ = reinterpret_cast<int*>(ti_.at(2));
  d_vrow_ = reinterpret_cast<int*>(ti_.at(3)), d_vown_ = reinterpret_cast<int*>(ti_.at(4));
  d_vss_ = reinterpret_cast<int*>(ti_.at(5)), d_vnp_ = reinterpret_cast<int*>(ti_.at(6));
  d_vn_ = reinterpret_cast<int*>(ti_.at(7));
  d_vst_ = reinterpret_cast<GdpState**>(ti_.at(8)), d_vrc_ = reinterpret_cast<GdpRec**>(ti_.at(9));
  d_tdseq_ = reinterpret_cast<DsaSeq*>(ti_.at(10));
  // tree_commit: moves [D][3], gathered rows [D], record spans src / dst [kGdpLayers · B · 2]
  tc_.init({D * 3 * 4, D * 4, size_t(kGdpLayers) * c_.slots * sizeof(void*), size_t(kGdpLayers) * c_.slots * sizeof(void*)});
  const size_t rb = gdp_rec_row_bytes(g_heads_), one = rb * kGdpRecRows;
  CUDA_CHECK(cudaMalloc(&trec_, one * kGdpLayers * kTreeChains));
  std::vector<GdpRec> rc(size_t(kGdpLayers) * kTreeChains);
  for (size_t i = 0; i < rc.size(); i++) rc[i] = gdp_rec_at(static_cast<char*>(trec_) + i * one, g_heads_);
  CUDA_CHECK(cudaMalloc(&d_trec_tbl_, rc.size() * sizeof(GdpRec)));
  CUDA_CHECK(cudaMemcpy(d_trec_tbl_, rc.data(), rc.size() * sizeof(GdpRec), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMalloc(&tskv_, size_t(kDsaLayers) * D * kDsaRow));
  CUDA_CHECK(cudaMalloc(&tskeys_, size_t(kDsaLayers) * (D / 64) * (64 * kIdxKeyRow)));
  CUDA_CHECK(cudaMalloc(&d_tzero_, D * 4));
  CUDA_CHECK(cudaMemset(d_tzero_, 0, D * 4));
  tside_ = DsaTreeSide{};
  for (int l = 0; l < kDsaLayers; l++) tside_.kv[l] = kv_.at(l), tside_.keys[l] = keys_.at(l);
  tside_.skv = tskv_, tside_.skeys = tskeys_, tside_.layers = kDsaLayers, tside_.rows = int(D);
  CUDA_CHECK(cudaDeviceSynchronize());
  tree_made_ = true;
  qlog::info("tree", "rank %d · P813 tree steps: %d side chains (records %.1f MiB), DSA side rows %.2f MiB", c_.rank,
             kTreeChains, double(one) * kGdpLayers * kTreeChains / (1 << 20),
             double(size_t(kDsaLayers) * D * (kDsaRow + (64 * kIdxKeyRow) / 64)) / (1 << 20));
}

DsaKv Engine::tree_side_kv(int di) const {
  DsaKv v;
  v.kv = tskv_ + size_t(di) * kDecMaxRows * kDsaRow, v.slot_rows = kDecMaxRows, v.rank = 0, v.nrank = 1;
  return v;
}
DsaKeys Engine::tree_side_keys(int di) const {
  DsaKeys k;
  k.keys = tskeys_ + size_t(di) * (kDecMaxRows / 64) * (64 * kIdxKeyRow), k.slot_blocks = kDecMaxRows / 64;
  k.rank = 0, k.nrank = 1;
  return k;
}

// a tree step's index positions (model.h): sequence b's first chain (rows 0 … f − 1: each row the child of the row
// before) at p0 + j, as a chain's rows; then each later row in row order (a parent before its children) at the first
// position ≥ its parent's + 1 and ≥ the rank's next free one that the rank owning p0 + depth owns (the DSA pages,
// kDsaPage tokens, dealt round the ranks) — unique, increasing along every path, and every token a row sees on the
// rank of that token's depth position: the row's DSA tokens are the chain's of its path on the same ranks in the same
// order (TP2 attends each rank's own tokens and merges the two partials: the chain's sums). World 1: every row at p0 + j.
void Engine::tree_index(const std::vector<int>& pos, const std::vector<int>& ss, const SpecTree& tr,
                        std::vector<int>& ipos) const {
  const int W = c_.world, B = int(ss.size()) - 1;
  auto own = [&](long t) { return int((t / kDsaPage) % W); };
  for (int b = 0; b < B; b++) {
    const int r0 = ss[b], n = ss[b + 1] - r0, p0 = pos[r0];
    int f = 1;
    while (f < n && tr.par[r0 + f] == r0 + f - 1) f++;
    for (int j = 0; j < n; j++) ipos[r0 + j] = p0 + j;
    if (W == 1 || f == n) continue;
    std::vector<long> cur(size_t(W), long(p0) + f);
    for (int j = f; j < n; j++) {
      const int r = r0 + j, w = own(long(p0) + tr.depth[r]);
      long t = std::max(cur[size_t(w)], long(ipos[size_t(tr.par[r])]) + 1);
      while (own(t) != w) t = (t / kDsaPage + 1) * kDsaPage;  // (the rank's next page)
      ipos[r] = int(t), cur[size_t(w)] = t + 1;
    }
  }
}

// the step's tree arrays (step(): pos_ holds the index positions, hist_ each sequence's p0): per row its p0 (−1: a
// chain sequence), its index position and its path's, its DSA view (a sequence of its own at its index position);
// the GDP virtual sequences — per sequence its first chain (rows 0 … f − 1: the slot's records) and one a later
// segment (a row whose parent is not the row before starts one; its ancestors' rows then its own: a side chain's
// records) — padded to tbp_ = B + kTreeChains sequences (a graph's launches: the step's M and B key it)
void Engine::tree_plan(const std::vector<int>& slot, const std::vector<int>& ss, const SpecTree& tr) {
  if (!tree_made_) tree_alloc();
  const int B = int(slot.size()), M = ss[B], S = c_.slots;
  tbp_ = B + kTreeChains, tvcap_ = kDecMaxRows + kTreeChains * kMaxSeqRows;
  std::vector<int> tp0(M, -1), tself(M, 0), tpath(size_t(M) * kTreePath, -1), vrow, vss{0}, vown(M, 0), vslot, vch;
  std::vector<DsaSeq> tdseq(M);
  town_.assign(M, -1), tss_.assign(ss.begin(), ss.end());
  int nc = 0;
  for (int b = 0; b < B; b++) {
    const int r0 = ss[b], n = ss[b + 1] - r0;
    const long p0 = hist_[slot[b]];
    bool tr_b = false;
    for (int j = 1; j < n; j++) tr_b |= tr.par[r0 + j] != r0 + j - 1;
    for (int j = 0; j < n; j++) {
      const int r = r0 + j;
      tp0[r] = tr_b ? int(p0) : -1, tself[r] = pos_[r];
      tdseq[r] = DsaSeq{slot[b], pos_[r], r, 1};
      std::vector<int> up;  // (the row's path, root first: its index positions)
      for (int a = r; a >= 0; a = tr.par[a]) up.push_back(pos_[a]);
      if (int(up.size()) > kTreePath) qlog::fail("tree", "sequence %d: row %d at depth %zu", b, j, up.size() - 1);
      std::reverse(up.begin(), up.end());
      std::copy(up.begin(), up.end(), tpath.begin() + size_t(r) * kTreePath);
    }
    for (int j0 = 0; j0 < n;) {
      int j1 = j0;
      while (j1 + 1 < n && tr.par[r0 + j1 + 1] == r0 + j1) j1++;
      std::vector<int> up;  // the segment's ancestors, root first
      for (int a = j0 ? tr.par[r0 + j0] : -1; a >= 0; a = tr.par[a]) up.push_back(a);
      std::reverse(up.begin(), up.end());
      vrow.insert(vrow.end(), up.begin(), up.end());
      for (int j = j0; j <= j1; j++) vown[r0 + j] = int(vrow.size()), town_[r0 + j] = int(vss.size()) - 1, vrow.push_back(r0 + j);
      if (int(vrow.size()) - vss.back() > kMaxSeqRows)
        qlog::fail("tree", "sequence %d: a path of %d rows (≤ %d)", b, int(vrow.size()) - vss.back(), kMaxSeqRows);
      vss.push_back(int(vrow.size())), vslot.push_back(slot[b]), vch.push_back(j0 ? nc++ : -1);
      j0 = j1 + 1;
    }
  }
  const int Bv = int(vss.size()) - 1, V = int(vrow.size());
  if (nc > kTreeChains || Bv > tbp_ || V > tvcap_)
    qlog::fail("tree", "%d side chains (≤ %d), %d paths (≤ %d), %d path rows (≤ %d)", nc, kTreeChains, Bv, tbp_, V,
               tvcap_);
  vss.resize(size_t(tbp_) + 1, V);
  tchain_ = vch;
  std::vector<GdpState*> vst(size_t(kGdpLayers) * tbp_);
  std::vector<GdpRec*> vrc(size_t(kGdpLayers) * tbp_);
  for (int l = 0; l < kGdpLayers; l++)
    for (int v = 0; v < tbp_; v++) {
      const int u = v < Bv ? v : 0;  // (a padded sequence has no rows: never read)
      vst[size_t(l) * tbp_ + v] = d_gst_tbl_ + size_t(l) * S + vslot[u];
      vrc[size_t(l) * tbp_ + v] = vch[u] < 0 ? d_grec_tbl_ + size_t(l) * S + vslot[u] : d_trec_tbl_ + size_t(l) * kTreeChains + vch[u];
    }
  const std::vector<int> vnp(size_t(tbp_), 0);
  const int vn[4] = {V, 0, 0, 0};
  const StepInputs::Up up[] = {{d_tp0_, tp0.data(), size_t(M) * 4},          {d_tself_, tself.data(), size_t(M) * 4},
                               {d_tpath_, tpath.data(), tpath.size() * 4},   {d_vrow_, vrow.data(), size_t(V) * 4},
                               {d_vown_, vown.data(), size_t(M) * 4},        {d_vss_, vss.data(), vss.size() * 4},
                               {d_vnp_, vnp.data(), vnp.size() * 4},         {d_vn_, vn, 16},
                               {d_vst_, vst.data(), vst.size() * sizeof(void*)},
                               {d_vrc_, vrc.data(), vrc.size() * sizeof(void*)},
                               {d_tdseq_, tdseq.data(), tdseq.size() * sizeof(DsaSeq)}};
  ti_.send_pinned(up, 11, size_t(ti_.at(10) - ti_.base()) + tdseq.size() * sizeof(DsaSeq), s_);  // (one copy)
  dtree_ = DsaTree{d_tp0_, d_tself_, d_tpath_};
}

// P813 SpecTarget::tree_commit: sequence b of the last tree step keeps keep[b] rows, path[b] (indices into its rows,
// path[0] = 0, row path[j] at depth j) → positions p0 … p0 + keep − 1 (the file's header)
void Engine::tree_commit(const std::vector<SpecSeq*>& q, const std::vector<int>& keep,
                         const std::vector<std::vector<int>>& path) {
  if (q.size() != keep.size() || path.size() != q.size())
    qlog::fail("commit", "tree: %zu sequences, %zu counts, %zu paths", q.size(), keep.size(), path.size());
  const size_t rb = gdp_rec_row_bytes(g_heads_), one = rb * kGdpRecRows;
  std::vector<int> mv, rows, sp, ssl, sl(q.size()), nv(q.size());
  std::vector<const void*> src;
  std::vector<void*> dst;
  std::vector<size_t> spb;
  mrows_.assign(q.size(), MtpRowsT{});
  for (size_t i = 0; i < q.size(); i++) {
    sl[i] = q[i]->slot;
    const auto it = std::find(vslots_.begin(), vslots_.end(), sl[i]);
    if (it == vslots_.end()) qlog::fail("commit", "slot %d was not in the last verify", sl[i]);
    const size_t b = size_t(it - vslots_.begin());
    const std::vector<int>& pt = path[i];
    const int kp = keep[i], p0 = vp0_[b], r0 = tss_.at(b);
    nv[i] = vn_[b];
    if (kp < 1 || kp > vn_[b] || int(pt.size()) != kp || pt[0] != 0)
      qlog::fail("commit", "slot %d keeps %d of %d rows (path of %zu)", sl[i], kp, vn_[b], pt.size());
    bool chain = true;
    for (int j = 0; j < kp; j++) {
      if (j && (pt[j] <= pt[j - 1] || pt[j] >= vn_[b])) qlog::fail("commit", "slot %d: path row %d", sl[i], pt[j]);
      if (pt[j] != j) chain = false, mv.insert(mv.end(), {sl[i], r0 + pt[j], p0 + j});
      rows.push_back(r0 + pt[j]), sp.push_back(p0 + j), ssl.push_back(sl[i]);
    }
    const int c = tchain_.at(size_t(town_.at(size_t(r0 + pt[kp - 1]))));
    if (c >= 0) {  // the path's records: rows 0 … kp − 1 of its side chain (the path to its last row is that chain's start)
      for (int l = 0; l < kGdpLayers; l++) {
        src.push_back(static_cast<const char*>(trec_) + (size_t(l) * kTreeChains + c) * one);
        dst.push_back(cache_->rec(k_gdp_, l).at(sl[i], 0));
      }
      spb.push_back(size_t(kp) * rb);
    } else if (!chain) {
      qlog::fail("commit", "slot %d: a side path in the first chain", sl[i]);
    }
    hist_[sl[i]] = p0 + kp;
    MtpRowsT& r = mrows_[i];  // the MTP's kept rows: the step's rows of a chain, else the path's gathered past M
    r.slot = sl[i], r.pos0 = p0, r.n = kp, r.row = chain ? r0 : -1;
    for (int j = 1; j < kp; j++) r.next.push_back(ids_.at(size_t(r0 + pt[j])));
  }
  const int K = int(rows.size()), nm = int(mv.size() / 3);
  if (K > kDecMaxRows || M_ + K > c_.max_rows) qlog::fail("commit", "tree: %d kept rows (step %d)", K, M_);
  int* d_mv = reinterpret_cast<int*>(tc_.at(0));
  int* d_rows = reinterpret_cast<int*>(tc_.at(1));
  const void** d_src = reinterpret_cast<const void**>(tc_.at(2));
  void** d_dst = reinterpret_cast<void**>(tc_.at(3));
  const StepInputs::Up up[] = {{d_mv, mv.data(), mv.size() * 4},
                               {d_rows, rows.data(), rows.size() * 4},
                               {d_src, src.data(), src.size() * sizeof(void*)},
                               {d_dst, dst.data(), dst.size() * sizeof(void*)}};
  tc_.send_pinned(up, 4, size_t(tc_.at(3) - tc_.base()) + dst.size() * sizeof(void*), s_);
  {  // the side chains' records into the slots' (a launch a span size: kp differs by sequence)
    size_t o = 0;
    for (size_t k = 0; k < spb.size(); k++, o += kGdpLayers)
      copy_spans(d_src + o, d_dst + o, spb[k], kGdpLayers, s_);
  }
  for (int l = 0; l < kDsaLayers; l++) tside_.kv[l] = kv_.at(l), tside_.keys[l] = keys_.at(l);
  dsa_tree_move(tside_, d_mv, nm, s_);
  // the MTP's and DFlash-2's rows of the kept paths: HN (the MTP reads its rows there) and the taps, gathered past M
  gather_rows(HN_, long(kHidden) * 2, d_rows, K, HN_ + size_t(M_) * kHidden, long(kHidden) * 2, kHidden * 2, s_);
  for (size_t i = 0, o = 0; i < q.size(); o += size_t(keep[i]), i++)
    if (mrows_[i].row < 0) mrows_[i].row = M_ + int(o);
  mrows_open_ = true;
  if (dfl_) {
    Bufs& b = *b_;
    bf16* g = b.TAP + size_t(M_) * kDflTapsW;
    gather_rows(b.TAP, long(kDflTapsW) * 2, d_rows, K, g, long(kDflTapsW) * 2, kDflTapsW * 2, s_);
    dfl_->d.ctx(g, sp, ssl, s_, dsw());
    dfl_commit(q, nv, keep);
  }
  cache_->commit(sl, keep, s_);
}

}  // namespace PLUS_NS
