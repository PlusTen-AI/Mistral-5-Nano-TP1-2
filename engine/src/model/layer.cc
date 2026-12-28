// layer.cc — the Mistral 5 Nano op table on core/program: per block kind the kernel calls in the reference's order
// (docs/model.md "Block order"; the eager plan is the forward), each with what it reads and writes, its row rule, the
// collective after it and the weights it reads. The derived plans (prefetch P350, graph parts P383, prefill lanes P260)
// move these calls only (core/program.h), so every one is bitwise the eager plan.
//
// A program layer is a block (40): kinds gdp_dense (blocks 0, 1, 38) · gdp_dense_last (39: its FFN write is followed by
// the readout) · gdp (a bare GDP mixer) · gdp_moe · dsa_moe. pre: the embedding + S = [e, e, e] + block 0's reads.
// post: the head. Each block ends with a wres_step that writes its last sublayer and reads for the next block (the
// mixer read, and — the next block has an MoE — the shortcut read: the routing path reads S before that block's mixer).
// A lane (PCtx::lane ≥ 0) is a sub-step of one prefill sequence: its rows r0 … r0 + n − 1 at positions pos0 + r0 …;
// calls with sequence views get the lane's (d_ldseq_, d_lss_), row-wise calls only the row offset.
// SP (P261, with the lanes): the replicated row-wise ops named in kSpOps below run on this rank's half of each lane's
// rows; core/program all-gathers what a non-SP op then reads and turns an all-reduce read only by SP ops into a
// reduce-scatter (the same kernels per row: same bits). The wres boundaries write S on the own half only (S is read
// by the boundaries alone) — the all-reduces of the mixer, the FFN and the experts before them become reduce-scatters,
// the mixer / FFN reads after them gathers.
// MoE (P4670 moe_join): the experts' latent partial is written beside the shared w2's partial (SF [rows][3840]) and both
// are all-reduced in one call after the shared expert; the latent norm and up run after it (the table's order holds
// for both: the base all-reduces the experts' RP on its own and the shared SF [rows][3072] after it).
// World 1 (one GPU: model.h): the same table with no collectives (every op's PColl dropped: a partial is the sum, a
// gather this rank's rows) and the DSA's tail of one rank — dsa.sel (the list) → dsa.merge (idx_merge of that one list)
// → dsa.attn writing o (nrank 1) → dsa.wo; no dsa.win, no dsa.omerge. GDP at 24 heads, the FFNs at their whole hidden,
// embed / head over the whole vocabulary (the head's logits straight into LOG).
#include <cstring>

#include "core/log.h"
#include "kernels/glue/glue.h"
#include "kernels/misc/misc.h"
#include "kernels/vision/tower.h"
#include "kernels/wres/wres.h"
#include "model/layer.h"
#include "model/patches.h"

namespace PLUS_NS {

namespace {
POp op(std::string n, std::vector<int> rd, std::vector<int> wr, Rows rows) {
  POp o;
  o.name = std::move(n), o.reads = std::move(rd), o.writes = std::move(wr), o.rows = rows;
  o.sp = false;
  return o;
}
void gw(const GemmLin& L, std::vector<L2Range>& v) {
  if (!L.w) return;
  v.push_back(L2Range{L.w, size_t(L.npad) * L.k});
  v.push_back(L2Range{L.s, size_t(L.npad) * L.k / 32});
}
void lw(const Lin& L, std::vector<L2Range>& v) {
  if (L.pk && (!L.w || patch::on(patch::lin_pack12))) {
    v.push_back(L2Range{L.pk, size_t(L.npad / 16) * (L.k / 32) * 768});
    return;
  }
  if (L.w) v.push_back(L2Range{L.w, size_t(L.npad) * L.k * 2});
}
constexpr int H = kHidden;
constexpr int kAqs = kHidden / 32;  // MXFP8 scale bytes a 3072 row
constexpr int kQkvN = 4096 + 256 + 256;
}  // namespace

void Engine::build_program() {
  Bufs& b = *b_;
  Program& p = prog_;
  // ---- buffers
  b.bS = p.buf("S", b.S, kStreams * H * 2), b.bE = p.buf("E", b.E, H * 2), b.bA = p.buf("A", b.A, H * 2);
  b.bAQ = p.buf("AQ", b.AQ, H), b.bAQS = p.buf("AQS", b.AQS, kAqs), b.bC = p.buf("C", b.C, H * 2);
  b.bFQ = p.buf("FQ", b.FQ, H), b.bFQS = p.buf("FQS", b.FQS, kAqs);
  const bool solo = c_.world == 1;  // (one GPU: no collectives, the DSA of one rank — the head comment)
  b.bU = p.buf("U", b.U, H * 2), b.bY = p.buf("Y", b.Y, g_n_ * 2), b.bCORE = p.buf("CORE", b.CORE, g_core_ * 2);
  b.bQKV = p.buf("QKV", b.QKV, kQkvN * 2), b.bQN = p.buf("QN", b.QN, H * 2), b.bIQ = p.buf("IQ", b.IQ, 512 * 2);
  b.bKW = p.buf("KW", b.KW, 132 * 2), b.bQ8 = p.buf("Q8", b.Q8, 512), b.bWQ = p.buf("WQ", b.WQ, 16);
  if (!solo) {
    b.bCAND = p.buf("CAND", b.CAND, kDsaLd * 8), b.bCAND2 = p.buf("CAND2", b.CAND2, 2 * kDsaLd * 8);
    b.bIDX = p.buf("IDX", b.IDX, kDsaLd * 4 + 4), b.bPART = p.buf("PART", b.PART, 4096 * 4 + 64);
    b.bPART2 = p.buf("PART2", b.PART2, 2 * (4096 * 4 + 64)), b.bO = p.buf("O", b.O, 4096 * 2);
  } else {  // (world 1: no other rank's lists, no partials — not made)
    b.bCAND = p.buf("CAND", b.CAND, kDsaLd * 8), b.bIDX = p.buf("IDX", b.IDX, kDsaLd * 4 + 4);
    b.bO = p.buf("O", b.O, 4096 * 2), b.bCAND2 = b.bPART = b.bPART2 = -1;
  }
  b.bH1 = p.buf("H1", b.H1, ffn_dense_ * 2), b.bF = p.buf("F", b.F, H * 2), b.bRL = p.buf("RL", b.RL, 512 * 4);
  b.bSF = p.buf("SF", b.SF, H * 2);  // (P4670: re-typed to kSfJoin · 2 bytes a row per step — model.cc run_step)
  b.bRID = p.buf("RID", b.RID, 40), b.bRW = p.buf("RW", b.RW, 40), b.bRWP = p.buf("RWP", b.RWP, kRwp);
  b.bZ = p.buf("Z", b.Z, 768 * 2);
  b.bRP = p.buf("RP", b.RP, 768 * 2);
  b.bRN = p.buf("RN", b.RN, 768 * 2), b.bRT = p.buf("RT", b.RT, H * 2), b.bHN = p.buf("HN", b.HN, H * 2);
  b.bHEAD = p.buf("HEAD", b.HR, 0);
  b.bKV = p.buf("kv", nullptr, 0, true, true), b.bKEYS = p.buf("keys", nullptr, 0, true, true);
  b.bGDP = p.buf("gdp", nullptr, 0, true, true);
  // P4820 dsa_rsplit: a DSA layer's stage (the peer's rows of the slot a row-split step attends: model.h rs_stage_)
  b.bHSP = p.buf("HSP", nullptr, 0, true, true);
  if (b.TAP) b.bTAP = p.buf("TAP", b.TAP, long(kDflTapsW) * 2);  // (P3301: the second drafter's taps)

  // ---- step-time views
  auto gk = [this] { return prefill_ ? kGemmPrefill : kGemmDec; };
  struct SV {
    const DsaSeq* dseq;
    const int* ss;
    int B, maxpos;
  };
  auto sv = [this](const PCtx& c) {
    if (c.lane >= 0) return SV{d_ldseq_ + c.lane, d_lss_ + 2 * c.lane, 1, lane_maxpos_.at(c.lane)};
    return SV{d_dseq_, d_ss_, B_, maxpos_};
  };
  auto BW = [this](int L) -> const BlockW& { return W_.blocks[L]; };
  // P4670: SF's row (elements) — shared ‖ latent partial while the join is on, else the shared output alone
  auto join = [] { return patch::on(patch::moe_join); };
  auto sf_ld = [join] { return join() ? kSfJoin : H; };
  auto R0 = [](const PCtx& c, auto* base, long row) { return base + size_t(c.r0) * row; };

  // ---- the reads a boundary makes for block L (the mixer's; its MoE's shortcut) → count
  auto reads_for = [this](int L, const PCtx& c, WresRead* r) {
    Bufs& b = *b_;
    const BlockW& N = W_.blocks[L];
    r[0] = WresRead{};
    r[0].rho = N.attn.rho(), r[0].w = N.attn_norm, r[0].eps = kNormEps;
    r[0].y = b.A + size_t(c.r0) * H, r[0].ldy = H;
    if (N.dsa)  // (q / k / v take the read's MXFP8 bytes: the bytes their GEMM's own quantization writes)
      r[0].q = b.AQ + size_t(c.r0) * H, r[0].qs = b.AQS + size_t(c.r0) * kAqs, r[0].ldq = H;
    if (N.ffn != 'm') return 1;
    r[1] = WresRead{};
    r[1].rho = N.sc.rho(), r[1].w = N.m.sc_norm, r[1].eps = kNormEps;
    r[1].y = b.C + size_t(c.r0) * H, r[1].ldy = H;
    return 2;
  };
  // the FFN's read of block L: its MXFP8 bytes (the shared / dense w1 activation; y only for the taps)
  auto ffn_read = [this](int L, const PCtx& c, WresRead* r) {
    Bufs& b = *b_;
    const BlockW& B = W_.blocks[L];
    r[0] = WresRead{};
    r[0].rho = B.ffnc.rho(), r[0].w = B.ffn_norm, r[0].eps = kNormEps;
    if (tapping(c)) r[0].y = b.FY + size_t(c.r0) * H, r[0].ldy = H;
    r[0].q = b.FQ + size_t(c.r0) * H, r[0].qs = b.FQS + size_t(c.r0) * kAqs, r[0].ldq = H;
    return 1;
  };
  auto tap_res = [this](const PCtx& c) {
    if (tapping(c)) tap("res", c.layer, b_->S, kStreams * H * 2, {kStreams, H}, 0, c.s);
  };

  // ---- boundaries (kernels/wres): the mixer's write, the FFN's write
  auto wr_attn = [&](bool ffn) {
    // (writes: the FFN read's bytes, or the next block's reads — every read a block may need)
    POp o = op("wr.attn", {b.bS, b.bU},
               ffn ? std::vector<int>{b.bS, b.bFQ, b.bFQS} : std::vector<int>{b.bS, b.bA, b.bAQ, b.bAQS, b.bC},
               Rows::kRep);
    o.run = [=](const PCtx& c) {
      Bufs& b = *b_;
      const BlockW& B = BW(c.layer);
      if (tapping(c)) tap("mix.out", c.layer, b.U, H * 2, {H}, 0, c.s);
      WresWrite w;
      w.omega = B.attn.omega(), w.kappa = B.attn.kappa(), w.max_forget = kMaxForget;
      w.u = R0(c, b.U, H), w.ldu = H;
      WresRead r[2];
      const int nr = ffn ? ffn_read(c.layer, c, r) : reads_for(c.layer + 1, c, r);
      wres_step(R0(c, b.S, kStreams * H), kStreams * H, c.n, nullptr, 0, &w, r, nr, c.s);
      if (tapping(c)) {
        if (ffn) tap("ffn.in", c.layer, b.FY, H * 2, {H}, 0, c.s);
        else tap_res(c);
      }
    };
    return o;
  };
  auto wr_ffn = [&](bool moe, bool last) {
    POp o = op("wr.ffn", moe ? std::vector<int>{b.bS, b.bSF, b.bRT} : std::vector<int>{b.bS, b.bF},
               last ? std::vector<int>{b.bS, b.bHN} : std::vector<int>{b.bS, b.bA, b.bAQ, b.bAQS, b.bC}, Rows::kRep);
    o.run = [=](const PCtx& c) {
      Bufs& b = *b_;
      const BlockW& B = BW(c.layer);
      const int lsf = sf_ld();
      if (tapping(c)) {
        if (moe) {  // (ffn.out = bf16(routed + shared): taps() makes it from these two)
          tap("moe.routed", c.layer, b.RT, H * 2, {H}, 0, c.s);
          tap("moe.shared", c.layer, b.SF, H * 2, {H}, 0, c.s, size_t(lsf) * 2);
        } else {
          tap("ffn.out", c.layer, b.F, H * 2, {H}, 0, c.s);
        }
      }
      WresWrite w;
      w.omega = B.ffnc.omega(), w.kappa = B.ffnc.kappa(), w.max_forget = kMaxForget;
      if (moe) w.u = R0(c, b.RT, H), w.ldu = H, w.u2 = R0(c, b.SF, lsf), w.ldu2 = lsf;
      else w.u = R0(c, b.F, H), w.ldu = H;
      WresRead r[2];
      int nr;
      if (last) {  // the readout + final norm: the lm_head's input and the drafter's hidden (F/model.py:757-760)
        r[0] = WresRead{};
        r[0].rho = W_.readout.rho(), r[0].w = W_.norm, r[0].eps = kNormEps;
        r[0].y = R0(c, b.HN, H), r[0].ldy = H;
        nr = 1;
      } else {
        nr = reads_for(c.layer + 1, c, r);
      }
      wres_step(R0(c, b.S, kStreams * H), kStreams * H, c.n, nullptr, 0, &w, r, nr, c.s);
      tap_res(c);
      if (last && tapping(c)) tap("hidden", -1, b.HN, H * 2, {H}, 0, c.s);
    };
    return o;
  };

  // ---- GDP mixer (32 blocks): the merged projection (this rank's heads) → the core → wo (input half) → all-reduce
  auto gdp_ops = [&](std::vector<POp>& v) {
    {
      POp o = op("gdp.in", {b.bA}, {b.bY}, Rows::kHeads);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        if (tapping(c)) tap("mix.in", c.layer, b.A, H * 2, {H}, 0, c.s);
        lin_forward(BW(c.layer).g.in, R0(c, b.A, H), R0(c, b.Y, g_n_), c.n, c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { lw(W_.blocks[L].g.in, v); };
      v.push_back(o);
    }
    {
      POp o = op("gdp.core", {b.bY, b.bGDP}, {b.bCORE, b.bGDP}, Rows::kHeads);
      o.causal = true;
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const SV q = sv(c);
        const BlockW& B = BW(c.layer);
        const int S = c_.slots;
        const GdpIn in = gdp_in(R0(c, b.Y, g_n_), g_n_, g_heads_);  // (TP2: kGdpN, kGdpCore, 12 heads)
        bf16* core = R0(c, b.CORE, g_core_);
        GdpState* const* st = d_gst_ + size_t(B.gi) * S;
        if (verify_) {
          GdpRec* const* rc = d_grec_ + size_t(B.gi) * S;
          gdp_verify(B.g.core, in, core, st, rc, rc, d_npend_, q.ss, q.B, c.n, c.s);
        } else if (ci_at(c)) {  // server.checkpoint_inside: the rows before the saved one, the state into the buffer,
          const int a = ci_row_ - c.r0;  // the rest (one sequence: its state is st[0])
          const int* ps = d_lss_ + 2 * kMaxLanes;
          if (a) gdp_forward(GdpKind::prefill, B.g.core, in, core, st, ps, 1, a, c.s, nullptr, d_pos_ + c.r0);
          ci_copy(B.gi, c.s);
          gdp_forward(GdpKind::prefill, B.g.core, gdp_in(b.Y + size_t(ci_row_) * g_n_, g_n_, g_heads_),
                      b.CORE + size_t(ci_row_) * g_core_, st, ps + 2, 1, c.n - a, c.s, nullptr, d_pos_ + ci_row_);
        } else {
          const bool t = tapping(c);
          gdp_forward(prefill_ ? GdpKind::prefill : GdpKind::dec, B.g.core, in, core, st, q.ss, q.B, c.n, c.s,
                      t ? R0(c, b.GO, g_core_) : nullptr, d_pos_ + c.r0);  // (pos: P2966's chunk grid)
          if (t) tap("gdp.o", c.layer, b.GO, g_core_ * 2, {g_heads_, kGdpDV}, 0, c.s);
        }
        if (tapping(c)) tap("gdp.y", c.layer, b.CORE, g_core_ * 2, {g_core_}, 0, c.s);
      };
      v.push_back(o);
    }
    {
      POp o = op("gdp.wo", {b.bCORE}, {b.bU}, Rows::kCols);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        lin_forward(BW(c.layer).g.wo, R0(c, b.CORE, g_core_), R0(c, b.U, H), c.n, c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { lw(W_.blocks[L].g.wo, v); };
      o.coll.kind = PColl::kAllReduce, o.coll.buf = b.bU;
      v.push_back(o);
    }
  };

  // ---- DSA mixer (8 blocks; kernels/dsa, dsa.md's order)
  // P4820 dsa_rsplit (model.h rs_on_; Mistral 5 Flash's form): this call's rows in the row split (from c.r0: the step's
  // rows below rs_split_ — a lane holds such rows only or none, run_step cuts a lane there), and the rows this rank
  // attends of them: its SP part of a lane (P261), else every one (eager: both ranks every row — wo reads every row)
  auto rs_n = [this](const PCtx& c) { return rs_on_ ? std::clamp(rs_split_ - c.r0, 0, c.n) : 0; };
  auto rs_rows = [this](const PCtx& c, int ns, int& r0, int& n) {
    r0 = c.r0, n = ns;
    if (c.lane >= 0 && rwp_step_) {
      const int h = (c.n + 1) / 2;
      r0 = c.r0 + c.rank * h, n = std::max(0, std::min(h, ns - c.rank * h));
    }
  };
  // dsa.attn's partial gather of a call's rows from c.r0 + ns (P4820: past the split's rows; else ns 0)
  auto part_pieces = [this](const PCtx& c, int ns, AgPiece* pc) {
    Bufs& b = *b_;
    const long pr = 4096L * 4, lr = 16L * 4;
    const size_t r = size_t(c.r0) + ns;
    pc[0] = AgPiece{b.PART + r * 4096, b.PART2 + r * 8192, pr, 2 * pr, 0, pr, int(pr)};
    pc[1] = AgPiece{b.LSE + r * 16, b.LSE2 + r * 32, lr, 2 * lr, 0, lr, int(lr)};
    return 2;
  };
  auto dsa_ops = [&](std::vector<POp>& v) {
    if (!solo) {  // P4820: the peer's rows of positions rs_from_ … rs_p0_ − 1 (the stage lacks them) → this layer's
                  // stage, once a step (the first lane), hoisted under the previous FFN front; no collective unless the
                  // patch is on, none in decode plans (rs_gather: model.cc)
      POp o = op("dsa.ctx", {}, {}, Rows::kCols);
      o.coll.kind = PColl::kCustom, o.coll.reads = {}, o.coll.writes = {b.bHSP}, o.coll.window = 0;
      o.coll.need = patch::dsa_rsplit;
      o.coll.on = [] { return false; };
      o.coll.custom = [this](const PCtx& c, PComm&, bool async) -> int {
        if (!rs_on_ || c.r0 != 0) return -1;
        return rs_gather(W_.blocks[c.layer].di, async, c.s);
      };
      o.hoist = true;
      v.push_back(o);
    }
    {
      POp o = op("dsa.qkv", {b.bAQ, b.bAQS}, {b.bQKV}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        if (tapping(c)) tap("mix.in", c.layer, b.A, H * 2, {H}, 0, c.s);
        const GemmAct a = gemm_aq(R0(c, b.AQ, H), R0(c, b.AQS, kAqs), H);  // (qs: ldq / 32 bytes a row)
        gemm(gk(), GemmOut{&BW(c.layer).d.qkv, R0(c, b.QKV, kQkvN), kQkvN, kEpiBf16}, a, c.n, gws_, c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { gw(W_.blocks[L].d.qkv, v); };
      v.push_back(o);
    }
    {
      POp o = op("dsa.kv", {b.bQKV}, {b.bKV, b.bHSP}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const bf16* k = R0(c, b.QKV, kQkvN) + 4096;
        const DsaKv& kv = kv_.at(BW(c.layer).di);
        dsa_kv_store(k, kQkvN, k + 256, kQkvN, d_rslot_ + c.r0, d_pos_ + c.r0, c.n, kv, c.s);
        // P4820: the split's rows also into the stage at the peer's local index (its tokens: the peer's writer's bytes)
        if (const int ns = rs_n(c))
          dsa_kv_store(k, kQkvN, k + 256, kQkvN, d_rslot_ + c.r0, d_pos_ + c.r0, ns,
                       dsa_kv_peer(kv, rs_stage(BW(c.layer).di)), c.s);
      };
      v.push_back(o);
    }
    {
      POp o = op("dsa.qn", {b.bA}, {b.bQN}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const DsaW& d = BW(c.layer).d;
        dsa_qnorm(R0(c, b.A, H), H, IdxNorm{d.iqn_w, d.iqn_b}, c.n, R0(c, b.QN, H), H, c.s);
      };
      v.push_back(o);
    }
    {
      POp o = op("dsa.iq", {b.bQN}, {b.bIQ}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        gemm(gk(), GemmOut{&BW(c.layer).d.iq, R0(c, b.IQ, 512), 512, kEpiBf16}, GemmAct{R0(c, b.QN, H), H}, c.n, gws_,
             c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { gw(W_.blocks[L].d.iq, v); };
      v.push_back(o);
    }
    {
      POp o = op("dsa.ikw", {b.bA}, {b.bKW}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        lin_forward(BW(c.layer).d.ikw, R0(c, b.A, H), R0(c, b.KW, 132), c.n, c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { lw(W_.blocks[L].d.ikw, v); };
      v.push_back(o);
    }
    {
      POp o = op("dsa.kstore", {b.bKW}, {b.bKEYS}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const DsaW& d = BW(c.layer).d;
        idx_kstore(R0(c, b.KW, 132), 132, IdxNorm{d.ikn_w, d.ikn_b}, d_rslot_ + c.r0, d_pos_ + c.r0, c.n,
                   keys_.at(BW(c.layer).di), c.s);
      };
      v.push_back(o);
    }
    {
      POp o = op("dsa.query", {b.bIQ, b.bKW}, {b.bQ8, b.bWQ}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        idx_query(R0(c, b.IQ, 512), 512, R0(c, b.KW, 132) + 128, 132, c.n, R0(c, b.Q8, 512), R0(c, b.WQ, 4), c.s);
      };
      v.push_back(o);
    }
    auto dsa_wo = [&] {
      POp o = op("dsa.wo", {b.bO}, {b.bU}, Rows::kRep);  // (every head on every rank: no all-reduce)
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        gemm(gk(), GemmOut{&BW(c.layer).d.wo, R0(c, b.U, H), H, kEpiBf16}, GemmAct{R0(c, b.O, 4096), 4096}, c.n, gws_,
             c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { gw(W_.blocks[L].d.wo, v); };
      v.push_back(o);
    };
    if (solo) {  // world 1: every token here — the rank's list is the selection, its attention the output
      {
        // the top-2048 of every token → the list [rows][2048]
        POp o = op("dsa.sel", {b.bQ8, b.bWQ, b.bKEYS}, {b.bCAND}, Rows::kHeads);
        o.causal = true;
        o.run = [=](const PCtx& c) {
          Bufs& b = *b_;
          const SV q = sv(c);
          idx_select(R0(c, b.Q8, 512), R0(c, b.WQ, 4), q.dseq, q.B, c.n, q.maxpos, prefill_, keys_.at(BW(c.layer).di),
                     R0(c, b.CAND, kDsaLd), idx_ws_, idx_ws_bytes_, c.s);
        };
        v.push_back(o);
      }
      {
        // the one list → tokens ascending (−1 after the count), the count (dense rows: every token 0 … t)
        POp o = op("dsa.merge", {b.bCAND}, {b.bIDX}, Rows::kHeads);
        o.run = [=](const PCtx& c) {
          Bufs& b = *b_;
          const SV q = sv(c);
          idx_merge(R0(c, b.CAND, kDsaLd), 1, q.dseq, q.B, c.n, R0(c, b.IDX, kDsaLd), b.CNT + c.r0, c.s);
          if (tapping(c)) {
            tap("idx.topk", c.layer, b.IDX, kDsaLd * 4, {kDsaLd}, 2, c.s);
            tap("idx.nsel", c.layer, b.CNT, 4, {}, 2, c.s);
          }
        };
        v.push_back(o);
      }
      {
        // all 16 heads over the selected tokens → o (bf16, wo's input: dsa_attn nrank 1 — no partials)
        POp o = op("dsa.attn", {b.bQKV, b.bIDX, b.bKV}, {b.bO}, Rows::kHeads);
        o.causal = true;
        o.run = [=](const PCtx& c) {
          Bufs& b = *b_;
          DsaOut out;
          out.o = R0(c, b.O, 4096), out.ldo = 4096;
          dsa_attn(R0(c, b.QKV, kQkvN), kQkvN, R0(c, b.IDX, kDsaLd), b.CNT + c.r0, d_rslot_ + c.r0, c.n,
                   kv_.at(BW(c.layer).di), out, dsa_ws_, prefill_, c.s);
          if (tapping(c)) tap("dsa.o", c.layer, b.O, 4096 * 2, {4096}, 0, c.s);
        };
        v.push_back(o);
      }
      dsa_wo();
      return;
    }
    // P2971 dsa_thr (prefill lanes): the ranks agree on the threshold of the global top 2048 (two small exchanges in
    // the CAND2 rows: the fence records, then the windows) instead of gathering both lists; each rank's IDX row then
    // holds its own tokens of that set (dsa.h). Off, or decode / verify / unlaned steps: the lists' gather + idx_merge.
    auto thr = [](const PCtx& c) { return c.lane >= 0 && patch::on(patch::dsa_thr); };
    auto thr_x = [this](const PCtx& c) { return reinterpret_cast<uint8_t*>(b_->CAND2 + size_t(2) * c.r0 * kDsaLd); };
    {
      // this rank's top-2048 of its own tokens → the lists of both ranks [2][rows][2048] (rank order) | P2971: this
      // rank's sorted list and fence record → both records
      POp o = op("dsa.sel", {b.bQ8, b.bWQ, b.bKEYS}, {b.bCAND, b.bCAND2}, Rows::kHeads);
      o.causal = true;
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const SV q = sv(c);
        idx_select(R0(c, b.Q8, 512), R0(c, b.WQ, 4), q.dseq, q.B, c.n, q.maxpos, prefill_, keys_.at(BW(c.layer).di),
                   R0(c, b.CAND, kDsaLd), idx_ws_, idx_ws_bytes_, c.s);
        if (thr(c)) idx_thr_fence(R0(c, b.CAND, kDsaLd), c.n, thr_x(c), kThrRow, c.s);
      };
      o.coll.kind = PColl::kGather, o.coll.reads = {b.bCAND, b.bCAND2}, o.coll.writes = {b.bCAND2};
      o.coll.pieces = [this, thr, thr_x](const PCtx& c, AgPiece* pc) {
        Bufs& b = *b_;
        if (thr(c)) {
          uint8_t* x = thr_x(c);
          pc[0] = AgPiece{x + kThrFx, x + kThrFx2, kThrRow, kThrRow, 0, kThrRec, kThrRec};
          return 1;
        }
        const long row = long(kDsaLd) * sizeof(DsaCand);
        pc[0] = AgPiece{b.CAND + size_t(c.r0) * kDsaLd, b.CAND2 + size_t(2) * c.r0 * kDsaLd, row, row, 0,
                        (long long)c.n * row, int(row)};
        return 1;
      };
      v.push_back(o);
    }
    {
      // P2971: both records → this rank's window → both windows (else nothing; decode plans never issue it)
      POp o = op("dsa.win", {b.bCAND, b.bCAND2}, {b.bCAND2}, Rows::kHeads);
      o.run = [=](const PCtx& c) {
        if (thr(c)) idx_thr_window(R0(c, b_->CAND, kDsaLd), thr_x(c), kThrRow, c.n, c.rank, c.s);
      };
      o.coll.kind = PColl::kCustom, o.coll.reads = {b.bCAND2}, o.coll.writes = {b.bCAND2};
      o.coll.on = [] { return false; };
      o.coll.custom = [thr, thr_x](const PCtx& c, PComm& cm, bool async) -> int {
        if (!thr(c)) return -1;
        uint8_t* x = thr_x(c);
        const AgPiece pc{x + kThrWx, x + kThrWx2, kThrRow, kThrRow, 0, kThrWin, kThrWin};
        return cm.gather_rows(&pc, 1, c.n, c.s, async);
      };
      v.push_back(o);
    }
    {
      POp o = op("dsa.merge", {b.bCAND, b.bCAND2}, {b.bIDX}, Rows::kHeads);  // (P2971: this rank's tokens)
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const SV q = sv(c);
        if (thr(c)) {  // (P4820: the share's record too — dsa.lx exchanges it)
          idx_thr_pick(R0(c, b.CAND, kDsaLd), thr_x(c), kThrRow, q.dseq, q.B, c.n, c.rank, 2, R0(c, b.IDX, kDsaLd),
                       b.CNT + c.r0, c.s, rs_n(c) > 0);
          return;
        }
        idx_merge(b.CAND2 + size_t(2) * c.r0 * kDsaLd, 2, q.dseq, q.B, c.n, R0(c, b.IDX, kDsaLd), b.CNT + c.r0, c.s);
        if (tapping(c)) {
          tap("idx.topk", c.layer, b.IDX, kDsaLd * 4, {kDsaLd}, 2, c.s);
          tap("idx.nsel", c.layer, b.CNT, 4, {}, 2, c.s);
        }
      };
      v.push_back(o);
    }
    {
      // P4820 (prompt rows in the split, P2971's share in a lane): this rank's record of each row ↔ the peer's — an
      // exchange (P261: a rank gets the peer's records of its own part's rows), else every row's; nothing otherwise
      POp o = op("dsa.lx", {}, {}, Rows::kHeads);
      o.coll.kind = PColl::kCustom, o.coll.reads = {b.bCAND2}, o.coll.writes = {b.bCAND2};
      o.coll.need = patch::dsa_rsplit;
      o.coll.on = [] { return false; };
      o.coll.custom = [this, thr, thr_x, rs_n](const PCtx& c, PComm& cm, bool async) -> int {
        if (!rs_n(c) || !thr(c)) return -1;
        uint8_t* x = thr_x(c);
        const AgPiece pc{x + kRsSrc, x + kRsDst, kThrRow, kThrRow, 0, kRsRec, kRsRec};
        return rwp_step_ ? cm.exchange_rows(&pc, 1, c.n, c.s, async) : cm.gather_rows(&pc, 1, c.n, c.s, async);
      };
      v.push_back(o);
    }
    {
      // all 16 heads over the selected tokens this rank owns → fp32 partial + lse; both ranks' gathered (rank order).
      // P4820: the split's rows — this rank's rows of them (rs_rows) over every listed token → o directly (P2971's
      // shares merged first); the call's other rows (positions ≥ kRsMaxPos) as before
      POp o = op("dsa.attn", {b.bQKV, b.bIDX, b.bKV, b.bCAND2, b.bHSP}, {b.bPART, b.bO, b.bIDX}, Rows::kHeads);
      o.causal = true;
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const int ns = rs_n(c);
        const DsaKv& kv = kv_.at(BW(c.layer).di);
        if (ns > 0) {
          int r0, n;
          rs_rows(c, ns, r0, n);
          const SV q = sv(c);
          if (thr(c))
            dsa_rs_merge(R0(c, b.IDX, kDsaLd), b.CNT + c.r0, thr_x(c), kThrRow, q.dseq, q.B, r0 - c.r0, n, c.rank, c.s);
          dsa_attn_rs(b.QKV + size_t(r0) * kQkvN, kQkvN, b.IDX + size_t(r0) * kDsaLd, b.CNT + r0, d_rslot_ + r0, n, kv,
                      rs_stage(BW(c.layer).di), b.O + size_t(r0) * 4096, 4096, c.s);
        }
        if (ns == c.n) return;
        const size_t r = size_t(c.r0) + ns;
        DsaOut out;
        out.part = b.PART + r * 4096, out.part_bf16 = false, out.ldp = 4096;
        out.lse = b.LSE + r * 16, out.ldl = 16;
        dsa_attn(b.QKV + r * kQkvN, kQkvN, b.IDX + r * kDsaLd, b.CNT + r, d_rslot_ + r, c.n - ns, kv, out, dsa_ws_,
                 prefill_, c.s);
      };
      o.coll.kind = PColl::kGather, o.coll.reads = {b.bPART}, o.coll.writes = {b.bPART2};
      o.coll.xchg = patch::dsa_pf_xchg;  // (P2992: dsa.omerge, an SP op, reads PART2 alone — a row exchange)
      o.coll.off = patch::dsa_rsplit;    // (P4820: dsa.attn.x's in its place)
      o.coll.pieces = [part_pieces](const PCtx& c, AgPiece* pc) { return part_pieces(c, 0, pc); };
      v.push_back(o);
    }
    {
      // P4820 on: dsa.attn's gather in every plan (decode too) as a custom one — the same pieces and call (P2992's
      // exchange in an SP lane plan, as core/program picks it for dsa.attn: lanes + SP + P2992), over the call's rows
      // outside the split (none: nothing)
      POp o = op("dsa.attn.x", {}, {}, Rows::kHeads);
      o.coll.kind = PColl::kCustom, o.coll.reads = {b.bPART}, o.coll.writes = {b.bPART2};
      o.coll.need = patch::dsa_rsplit;
      o.coll.custom = [this, rs_n, part_pieces](const PCtx& c, PComm& cm, bool async) -> int {
        const int ns = rs_n(c);
        if (ns >= c.n) return -1;
        AgPiece pc[2];
        part_pieces(c, ns, pc);
        if (c.lane >= 0 && rwp_step_ && patch::on(patch::dsa_pf_xchg)) return cm.exchange_rows(pc, 2, c.n - ns, c.s, async);
        return cm.gather_rows(pc, 2, c.n - ns, c.s, async);
      };
      v.push_back(o);
    }
    {
      POp o = op("dsa.omerge", {b.bPART2}, {b.bO}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const int ns = rs_n(c);  // (P4820: the split's rows have o already)
        if (ns < c.n) {
          const size_t r = size_t(c.r0) + ns;
          const float* p0 = b.PART2 + r * 8192;
          const float* l0 = b.LSE2 + r * 32;
          dsa_merge(p0, l0, p0 + 4096, l0 + 16, 8192, 32, false, c.n - ns, 0, kDsaHeads, b.O + r * 4096, 4096, c.s);
        }
        if (tapping(c)) tap("dsa.o", c.layer, b.O, 4096 * 2, {4096}, 0, c.s);
      };
      v.push_back(o);
    }
    dsa_wo();
  };

  // ---- FFN: w1 (MXFP8, the read's bytes; clamped ReLU² epilogue) → w2 → all-reduce (dense: 6144 a rank, shared: 2048;
  // world 1: 12288 / 4096, no all-reduce)
  auto mlp_ops = [&](std::vector<POp>& v, bool shared) {
    const int hid = shared ? ffn_shared_ : ffn_dense_;
    {
      POp o = op(shared ? "sh.w1" : "dense.w1", {b.bFQ, b.bFQS}, {b.bH1}, Rows::kCols);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const GemmLin& L = shared ? BW(c.layer).m.sh1 : BW(c.layer).f.w1;
        const GemmAct a = gemm_aq(R0(c, b.FQ, H), R0(c, b.FQS, kAqs), H);
        gemm(gk(), GemmOut{&L, R0(c, b.H1, hid), hid, kEpiRelu2}, a, c.n, gws_, c.s);
      };
      o.weights = [this, shared](int L, std::vector<L2Range>& v) {
        gw(shared ? W_.blocks[L].m.sh1 : W_.blocks[L].f.w1, v);
      };
      v.push_back(o);
    }
    {
      // (the MoE's shared output: SF — with P4670 its all-reduce carries the experts' latent partial too)
      const int out = shared ? b.bSF : b.bF;
      POp o = op(shared ? "sh.w2" : "dense.w2", {b.bH1}, {out}, Rows::kCols);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const GemmLin& L = shared ? BW(c.layer).m.sh2 : BW(c.layer).f.w2;
        const int ld = shared ? sf_ld() : H;
        gemm(gk(), GemmOut{&L, R0(c, shared ? b.SF : b.F, ld), ld, kEpiBf16}, GemmAct{R0(c, b.H1, hid), hid}, c.n, gws_,
             c.s);
      };
      o.weights = [this, shared](int L, std::vector<L2Range>& v) {
        gw(shared ? W_.blocks[L].m.sh2 : W_.blocks[L].f.w2, v);
      };
      o.coll.kind = PColl::kAllReduce, o.coll.buf = out;
      v.push_back(o);
    }
  };
  // ---- MoE (kernels/moe): the routing path on the shortcut c — the block's first ops: it reads S before the mixer
  // (the previous boundary's second read), so in the table it goes ahead of the mixer (the fork's order: the routed
  // path beside the mixer); then, after the mixer's write, the experts (a partial), the shared expert on the FFN read,
  // and the latent norm + up after the experts' all-reduce (base: its own, RP; P4670: the shared one's, SF)
  auto moe_route_ops = [&](std::vector<POp>& v) {
    {
      POp o = op("moe.router", {b.bC}, {b.bRL}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        if (tapping(c)) tap("moe.c", c.layer, b.C, H * 2, {H}, 0, c.s);
        lin_forward_f32(BW(c.layer).m.router, R0(c, b.C, H), R0(c, b.RL, 512), c.n, c.s);
        if (tapping(c)) tap("moe.rl", c.layer, b.RL, 512 * 4, {512}, 1, c.s);  // (the router logits: tie checks)
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { lw(W_.blocks[L].m.router, v); };
      v.push_back(o);
    }
    {
      // (SP steps: its rows also into RWP — the program's view of ids / w, 16-byte rows for SP's gather)
      POp o = op("moe.route", {b.bRL}, {b.bRID, b.bRW, b.bRWP}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        moe_route(R0(c, b.RL, 512), 512, BW(c.layer).m.bias, c.n, R0(c, b.RID, kMoeTopK), R0(c, b.RW, kMoeTopK), c.s);
        if (rwp_step_) {
          gather_rows(b.RID, kMoeTopK * 4, d_iota_ + c.r0, c.n, R0(c, b.RWP, kRwp), kRwp, kMoeTopK * 4, c.s);
          gather_rows(b.RW, kMoeTopK * 4, d_iota_ + c.r0, c.n, R0(c, b.RWP, kRwp) + 48, kRwp, kMoeTopK * 4, c.s);
        }
        if (tapping(c)) {
          tap("moe.ids", c.layer, b.RID, kMoeTopK * 4, {kMoeTopK}, 2, c.s);
          tap("moe.w", c.layer, b.RW, kMoeTopK * 4, {kMoeTopK}, 1, c.s);
        }
      };
      v.push_back(o);
    }
    {
      POp o = op("moe.down", {b.bC}, {b.bZ}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        lin_forward(BW(c.layer).m.down, R0(c, b.C, H), R0(c, b.Z, kMoeLatent), c.n, c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { lw(W_.blocks[L].m.down, v); };
      v.push_back(o);
    }
  };
  auto moe_ops = [&](std::vector<POp>& v) {
    {
      // the rank's half of every expert's hidden over all rows of the step (the experts' weights read once a chunk) →
      // a partial latent, all-reduced bf16 (P4670: written into SF's latent columns, its all-reduce off — the shared
      // w2's carries it)
      // (reads ids / w as RWP: an SP step takes every row back from it into RID / RW first; otherwise RID / RW as
      // the route wrote them)
      POp o = op("moe.experts", {b.bZ, b.bRWP}, {b.bRID, b.bRW, b.bRP, b.bSF}, Rows::kWhole);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        if (rwp_step_) {
          gather_rows(b.RWP, kRwp, d_iota_ + c.r0, c.n, R0(c, b.RID, kMoeTopK), kMoeTopK * 4, kMoeTopK * 4, c.s);
          gather_rows(b.RWP + 48, kRwp, d_iota_ + c.r0, c.n, R0(c, b.RW, kMoeTopK), kMoeTopK * 4, kMoeTopK * 4, c.s);
        }
        bf16* part = join() ? R0(c, b.SF, kSfJoin) + H : R0(c, b.RP, kMoeLatent);
        moe_experts(BW(c.layer).m.ex, msc_, R0(c, b.Z, kMoeLatent), kMoeLatent, R0(c, b.RID, kMoeTopK),
                    R0(c, b.RW, kMoeTopK), c.n, part, join() ? kSfJoin : kMoeLatent, c.s);
        if (ecount_) moe_count_used(BW(c.layer).m.ex, msc_, ecnt_ + 2 * c.layer, c.s);  // (tests: expert_count)
      };
      o.coll.kind = PColl::kAllReduce, o.coll.buf = b.bRP, o.coll.off = patch::moe_join;
      v.push_back(o);
    }
    mlp_ops(v, true);
    {
      POp o = op("moe.norm", {b.bRP, b.bSF}, {b.bRN}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const bool j = join();
        const bf16* lat = j ? R0(c, b.SF, kSfJoin) + H : R0(c, b.RP, kMoeLatent);
        const int ld = j ? kSfJoin : kMoeLatent;
        if (tapping(c)) tap("moe.lat", c.layer, lat, kMoeLatent * 2, {kMoeLatent}, 0, c.s, size_t(ld) * 2);
        moe_latent_norm(lat, ld, BW(c.layer).m.lnorm, c.n, R0(c, b.RN, kMoeLatent), kMoeLatent, c.s);
      };
      v.push_back(o);
    }
    {
      POp o = op("moe.up", {b.bRN}, {b.bRT}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        lin_forward(BW(c.layer).m.up, R0(c, b.RN, kMoeLatent), R0(c, b.RT, H), c.n, c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { lw(W_.blocks[L].m.up, v); };
      v.push_back(o);
    }
  };

  // ---- SP (P261, lanes): the replicated row-wise ops a rank runs for its half of each lane's rows (by name: the DSA ops
  // are dsa_ops' own), each with the patch its SP also needs (0: none). Chosen by the bytes: an op whose output a non-SP
  // op reads costs that output's gather — the boundaries (S stays on the own half; the mixer / FFN all-reduces before
  // them become reduce-scatters), the routing path up to the experts (their z / ids / w gathered: 1.6 KB a row), the
  // latent norm + up (the experts' all-reduce a reduce-scatter), DSA o-merge + wo (nothing gathered: wr.attn reads U);
  // dsa.qkv only with P4671 (q ‖ k ‖ v gathered, 9 KB a row, instead of the read's MXFP8 bytes, 3 KB)
  static const std::pair<const char*, int> kSpOps[] = {
      {"wr.init", 0},     {"wr.attn", 0},  {"wr.ffn", 0}, {"moe.router", 0}, {"moe.route", 0},
      {"moe.down", 0},    {"moe.norm", 0}, {"moe.up", 0}, {"dsa.omerge", 0}, {"dsa.wo", 0},
      {"dsa.qkv", patch::sp_dsa_qkv}};
  auto mark_sp = [](std::vector<POp>& v) {
    for (POp& o : v)
      for (const auto& [n, g] : kSpOps)
        if (o.name == n) o.sp = true, o.sp_gate = g;
  };
  // world 1: no collectives — a partial is the sum, a gather this rank's rows in place (the ops' own buffers)
  auto solo_ops = [solo](std::vector<POp>& v) {
    if (solo)
      for (POp& o : v) o.coll = PColl{};
  };
  auto make = [&](bool dsa, char ffn, bool last) {
    std::vector<POp> v;
    if (ffn == 'm') moe_route_ops(v);
    if (dsa) dsa_ops(v);
    else gdp_ops(v);
    v.push_back(wr_attn(ffn != 0));
    if (ffn == 'd') mlp_ops(v, false);
    else if (ffn == 'm') moe_ops(v);
    if (ffn) v.push_back(wr_ffn(ffn == 'm', last));
    mark_sp(v);
    solo_ops(v);
    return v;
  };
  const int k_gd = p.kind("gdp_dense", make(false, 'd', false));
  const int k_gl = p.kind("gdp_dense_last", make(false, 'd', true));
  const int k_g = p.kind("gdp", make(false, 0, false));
  const int k_gm = p.kind("gdp_moe", make(false, 'm', false));
  const int k_dm = p.kind("dsa_moe", make(true, 'm', false));
  // P3301: the DSA blocks whose mixer read is one of the second drafter's taps (model/dflash.h kDflTapBlock) — their
  // attention-norm rows (A, written by the boundary before) copied into the tap rows first; a kind of their own, so
  // the other blocks' plans stay as they were
  int k_dt = -1;
  if (b.TAP) {
    std::vector<POp> v;
    POp o = op("dfl.tap", {b.bA}, {b.bTAP}, Rows::kRep);
    o.run = [=](const PCtx& c) {
      Bufs& b = *b_;
      const int i = dfl_tap_block(c.layer);
      if (i < 0) qlog::fail("model", "dfl.tap in block %d (not a tap block)", c.layer);
      CUDA_CHECK(cudaMemcpy2DAsync(b.TAP + size_t(c.r0) * kDflTapsW + size_t(i) * H, size_t(kDflTapsW) * 2,
                                   b.A + size_t(c.r0) * H, size_t(H) * 2, size_t(H) * 2, size_t(c.n),
                                   cudaMemcpyDeviceToDevice, c.s));
    };
    v.push_back(o);
    std::vector<POp> d = make(true, 'm', false);
    // (after the routing ops, which read C, not A: before the DSA's first op)
    size_t at = 0;
    while (at < d.size() && d[at].name.rfind("moe.", 0) == 0) at++;
    d.insert(d.begin() + long(at), v.begin(), v.end());
    k_dt = p.kind("dsa_moe_tap", d);
  }
  std::vector<int> kinds(kBlocks);
  for (int L = 0; L < kBlocks; L++) {
    const BlockW& B = W_.blocks[L];
    const bool last = L == kBlocks - 1;
    if (last && (B.dsa || B.ffn != 'd')) qlog::fail("model", "the last block is not GDP + dense");
    if (B.dsa && B.ffn != 'm') qlog::fail("model", "block %d: DSA without an MoE", L);
    kinds[L] = last ? k_gl : B.dsa ? (k_dt >= 0 && dfl_tap_block(L) >= 0 ? k_dt : k_dm) : !B.ffn ? k_g
               : B.ffn == 'd' ? k_gd : k_gm;
    if (k_dt >= 0 && dfl_tap_block(L) >= 0 && !B.dsa) qlog::fail("model", "tap block %d is not a DSA block", L);
  }
  p.layers(kinds);

  // ---- pre: embed (vocab half + all-reduce; the tower's rows) → S = [e, e, e] + block 0's reads
  {
    std::vector<POp> pre;
    {
      POp o = op("embed", {}, {b.bE}, Rows::kCols);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        // (this rank's vocabulary rows: TP2 the half at rank · 131,072; world 1 every one)
        embed_half(W_.embed, c.rank * vocab_r_, vocab_r_, H, d_ids_ + c.r0, c.n, R0(c, b.E, H), c.s);
        // vision: the given rows (image tokens) — the tower's on rank 0, zeros on rank 1 (no lanes in such a step;
        // world 1: the tower's rows themselves — nothing to add)
        if (nv_) vis::put_rows(b.E, H, d_vrows_, nv_, vemb_, vemb_ == nullptr, c.s);
      };
      o.coll.kind = PColl::kAllReduce, o.coll.buf = b.bE;
      pre.push_back(o);
    }
    {
      POp o = op("wr.init", {b.bE}, {b.bS, b.bA, b.bAQ, b.bAQS, b.bC}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        if (tapping(c)) tap("embed", -1, b.E, H * 2, {H}, 0, c.s);
        WresRead r[2];
        const int nr = reads_for(0, c, r);
        wres_step(R0(c, b.S, kStreams * H), kStreams * H, c.n, R0(c, b.E, H), H, nullptr, r, nr, c.s);
      };
      pre.push_back(o);
    }
    mark_sp(pre);
    solo_ops(pre);
    p.pre(std::move(pre));
  }
  // ---- post: the head (lm_head over the logit rows, vocab half fp32 → all-gather; world 1: the whole vocabulary
  // straight into LOG)
  {
    std::vector<POp> post;
    if (b.TAP) {  // P3301: the final readout into the taps' last column, then the drafter's context rows — every row of
                  // a decode-kind step (verify rows too: a rejected one is rewritten before a draft reads it), a prompt
                  // chunk's last ring_rows() rows a sequence (the only ones a later block reads); segs_ from step()
      POp dc = op("draft.ctx", {b.bHN, b.bTAP}, {b.bTAP}, Rows::kWhole);
      dc.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const bool pdl = patch::on(patch::dsp_pdl);
        for (const Seg& g : segs_) {
          CUDA_CHECK(cudaMemcpy2DAsync(b.TAP + size_t(g.row) * kDflTapsW + size_t(kDflTaps - 1) * H,
                                       size_t(kDflTapsW) * 2, b.HN + size_t(g.row) * H, size_t(H) * 2, size_t(H) * 2,
                                       size_t(g.n), cudaMemcpyDeviceToDevice, c.s));
          dfl_->d.ctx_dev(b.TAP + size_t(g.row) * kDflTapsW, d_meta_ + g.meta, g.n, c.s, pdl);
        }
      };
      post.push_back(dc);
    }
    POp o = op("head.lm", {b.bHN}, {b.bHEAD}, Rows::kWhole);
    o.run = [=](const PCtx& c) {
      Bufs& b = *b_;
      if (R_ <= 0) return;
      gather_rows(b.HN, H * 2, d_lr_, R_, b.HR, H * 2, H * 2, c.s);
      lin_forward_f32(W_.head, b.HR, solo ? b.LOG : b.LOGH, R_, c.s);
    };
    o.weights = [this](int, std::vector<L2Range>& v) { lw(W_.head, v); };
    o.coll.kind = PColl::kCustom, o.coll.reads = {b.bHEAD}, o.coll.writes = {b.bHEAD};
    o.coll.custom = [this](const PCtx& c, PComm& pc, bool async) {
      Bufs& b = *b_;
      if (R_ <= 0 || vpart_) return -1;  // (P812: the round's accept reads this rank's half — target() part)
      const long hw = long(kVocabHalf) * 4;
      const AgPiece pp{b.LOGH, b.LOG, hw, 2 * hw, 0, hw, int(hw)};
      return pc.gather_rows(&pp, 1, R_, c.s, async);
    };
    post.push_back(o);
    solo_ops(post);
    p.post(std::move(post));
  }
}

}  // namespace PLUS_NS
