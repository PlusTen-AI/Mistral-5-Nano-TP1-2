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
// P4816 moe_lat_mix / P4817 moe_lat_side (decode / verify, model.h lat_): the routed experts right after the routing
// (side stream 1 beside the mixer with P4817), their latent partial in the mixer's collective (TP2: a GDP block's
// latent rows after U's, a DSA block's RP slot in dsa.ux's gather), the latent norm + the up's halves before the FFN's
// all-reduce of [shared rows ‖ up halves] (kernels/wres wres_step_u / wres_ar_step_u); world 1: the experts' latent in
// RP, joined at the base latent norm. Every sum the all-reduce's: the same bits.
// World 1 (one GPU: model.h): the same table with no collectives (every op's PColl dropped: a partial is the sum, a
// gather this rank's rows) and the DSA's tail of one rank — dsa.sel (the list) → dsa.merge (idx_merge of that one list)
// → dsa.attn writing o (nrank 1) → dsa.wo; no dsa.win, no dsa.omerge. GDP at 24 heads, the FFNs at their whole hidden,
// embed / head over the whole vocabulary (the head's logits straight into LOG).
#include <cstring>

#include "core/log.h"
#include "kernels/glue/glue.h"
#include "kernels/misc/misc.h"
#include "kernels/vision/tower.h"
#include "kernels/w2k/w2k.h"
#include "kernels/wres/wres.h"
#include "kernels/wres/wres_x.h"
#include "model/layer.h"
#include "model/patches.h"
#include "model/rows.h"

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
constexpr int kQh = 2048, kHh = kHidden / 2;  // P4940: a rank's q columns (8 heads) / wo outputs
constexpr int kExpH = kMoeExperts / 2, kLatH = kMoeLatent / 2;  // P4804: a rank's router experts / latent columns
// a decode linear's first launch is a programmatic dependent (kernels/linear P061 / P773): core/program cuts a side
// stream before such a fork / join (POp::pdl)
std::function<bool(int)> pdl_lin() {
  return [](int M) { return (M <= 32 && patch::on(patch::lin_pdl)) || (M <= 64 && patch::on(patch::lin_pdl_async)); };
}
std::function<bool(int)> pdl_on() { return [](int) { return true; }; }  // (kernels/gemm: always)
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
  b.bKW = p.buf("KW", b.KW, kKwLd * 2), b.bQ8 = p.buf("Q8", b.Q8, 512), b.bWQ = p.buf("WQ", b.WQ, 16);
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
  // P4804: this rank's router logits [256] / latent columns [384] (world 1: not made — never read or written)
  b.bRLT = p.buf("RLT", b.RLT, kExpH * 4), b.bZT = p.buf("ZT", b.ZT, kLatH * 2);
  b.bRP = p.buf("RP", b.RP, 768 * 2);
  b.bRN = p.buf("RN", b.RN, 768 * 2), b.bRT = p.buf("RT", b.RT, H * 2), b.bHN = p.buf("HN", b.HN, H * 2);
  b.bHEAD = p.buf("HEAD", b.HR, 0);
  b.bKV = p.buf("kv", nullptr, 0, true, true), b.bKEYS = p.buf("keys", nullptr, 0, true, true);
  b.bGDP = p.buf("gdp", nullptr, 0, true, true);
  // P4820 dsa_rsplit: a DSA layer's stage (the peer's rows of the slot a row-split step attends: model.h rs_stage_)
  b.bHSP = p.buf("HSP", nullptr, 0, true, true);
  if (!solo) {
    // P4882 dsa_qp: the step's packed KV rows (528 B, kDsaRow) in PART's memory — only P4882's steps use it, and those
    // write no partials (every row in P4820's split: dsa.attn writes o)
    b.bKVP = p.buf("KVP", b.PART, kDsaRow);
    b.bKST = p.buf("KST", nullptr, 0, true, true);  // P4885 dsa_fk: the key stages (model.h fk_stage_)
    if (b.OCX) b.bOCX = p.buf("OCX", b.OCX, 2 * kGdpCore * 2);  // P4887 gdp_owo: [2][768] bf16 a row
  }
  if (b.TAP) b.bTAP = p.buf("TAP", b.TAP, long(kDflTapsW) * 2);  // (P3301: the second drafter's taps)
  // P4816 / P4817 (layer.h): names only — the moved experts' latent partial, moe.route.g's ids / w
  b.bLAT = p.buf("LAT", nullptr, 0), b.bLRT = p.buf("LRT", nullptr, 0);

  // ---- step-time views
  auto gk = [this] { return prefill_ ? kGemmPrefill : kGemmDec; };
  // P4955 (with P1065): a prompt chunk's FFN w1 writes H1 as w2's MXFP8 activation (kEpiRelu2Q) — w1 and w2 of a call
  // decide alike (the same rows)
  auto h1q = [this](const PCtx& c) {
    return prefill_ && c.n > 512 && patch::on(patch::pf_mxw) && patch::on(patch::ffn_h1q);
  };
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
  // P813: a tree step's DSA view — each row a sequence of its own at its index position (model/tree.cc tree_plan)
  auto tdq = [this](const SV& q) { return tree_ ? static_cast<const DsaSeq*>(d_tdseq_) : q.dseq; };
  auto tdb = [this](const SV& q) { return tree_ ? M_ : q.B; };
  // P4670: SF's row (elements) — shared ‖ latent partial while the join is on, else the shared output alone
  auto join = [] { return patch::on(patch::moe_join); };
  // (P4816, TP2: the FFN region's shared rows [M][3072] — the up's halves follow them, uph below)
  auto sf_ld = [this, join] { return lat_ && c_.world == 2 ? H : join() ? kSfJoin : H; };
  auto R0 = [](const PCtx& c, auto* base, long row) { return base + size_t(c.r0) * row; };
  // P4940 / P4804 (model.h lay_q_ / lay_r_, set a step): this call takes the halves — a decode-kind step of TP2 (every
  // call of it: rows from 0, no lanes); the MoE's of a DSA block only with P4940's gather (its carrier)
  auto wsp = [this](const PCtx& c) { return lay_q_ && c.lane < 0; };
  auto rsp = [this](const PCtx& c) { return lay_r_ && c.lane < 0 && (!W_.blocks[c.layer].dsa || lay_q_); };
  // the rx rows (kernels/moe moe_rx_pack): right after the step's M rows of U — the all-reduce's rows (model.cc set_row)
  auto rx = [this](const PCtx& c) {
    if (c.r0 || c.n != M_) qlog::fail("model", "P4804: rx rows of a call at row %d (%d of %d)", c.r0, c.n, M_);
    return b_->U + size_t(M_) * H;
  };
  // … their width this step: P4945 moe_rcand's candidates' form (lay_c_: [z₀ | z₁ | c₀ | c₁], kRcW) or the logits' (kRxW)
  auto rxw = [this] { return lay_c_ ? kRcW : kRxW; };
  // P4816 moe_lat_mix (model.h lat_, set a step): this call takes the moved experts' form — a decode-kind step (every
  // call of it: rows from 0, no lanes); tp2: with the collectives (the latent in the mixer's, the up by halves)
  auto lat = [this](const PCtx& c) { return lat_ && c.lane < 0; };
  auto lat2 = [this](const PCtx& c) { return lat_ && c.lane < 0 && c_.world == 2; };
  // … TP2: a GDP + MoE block's latent rows right after the step's M rows of U (rx()'s place: the all-reduce's rows),
  // the FFN region's up halves after SF's M shared rows (half h at + h · M · 1536: kernels/linear writes [M][1536])
  auto lrow = [this](const PCtx& c) {
    if (c.r0 || c.n != M_) qlog::fail("model", "P4816: latent rows of a call at row %d (%d of %d)", c.r0, c.n, M_);
    return b_->U + size_t(M_) * H;
  };
  auto uph = [this](const PCtx& c, int h) {
    if (c.r0 || c.n != M_) qlog::fail("model", "P4816: up halves of a call at row %d (%d of %d)", c.r0, c.n, M_);
    return b_->SF + size_t(M_) * H + size_t(h) * M_ * kHh;
  };
  // … P4804's halves in such a step: gathered on main before the route (moe.rx), lat_gc_ the candidates' records
  // (P4945)
  auto gsp = [this](const PCtx& c) { return lat_g_ && c.lane < 0; };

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

  // ---- boundaries (kernels/wres): the mixer's write, the FFN's write — their write / reads (the boundary op's and P4946's
  // fused all-reduce's)
  auto attn_args = [=](const PCtx& c, bool ffn, WresWrite& w, WresRead* r) {
    const BlockW& B = BW(c.layer);
    w = WresWrite{};
    w.omega = B.attn.omega(), w.kappa = B.attn.kappa(), w.max_forget = kMaxForget;
    w.u = R0(c, b_->U, H), w.ldu = H;
    return ffn ? ffn_read(c.layer, c, r) : reads_for(c.layer + 1, c, r);
  };
  auto ffn_args = [=](const PCtx& c, bool moe, bool last, WresWrite& w, WresRead* r) {
    Bufs& b = *b_;
    const BlockW& B = BW(c.layer);
    const int lsf = sf_ld();
    w = WresWrite{};
    w.omega = B.ffnc.omega(), w.kappa = B.ffnc.kappa(), w.max_forget = kMaxForget;
    if (moe) w.u = R0(c, b.RT, H), w.ldu = H, w.u2 = R0(c, b.SF, lsf), w.ldu2 = lsf;
    else w.u = R0(c, b.F, H), w.ldu = H;
    if (last) {  // the readout + final norm: the lm_head's input and the drafter's hidden (F/model.py:757-760)
      r[0] = WresRead{};
      r[0].rho = W_.readout.rho(), r[0].w = W_.norm, r[0].eps = kNormEps;
      r[0].y = R0(c, b.HN, H), r[0].ldy = H;
      return 1;
    }
    return reads_for(c.layer + 1, c, r);
  };
  auto wr_attn = [&](bool ffn) {
    // (writes: the FFN read's bytes, or the next block's reads — every read a block may need)
    POp o = op("wr.attn", {b.bS, b.bU},
               ffn ? std::vector<int>{b.bS, b.bFQ, b.bFQS} : std::vector<int>{b.bS, b.bA, b.bAQ, b.bAQS, b.bC},
               Rows::kRep);
    o.run = [=](const PCtx& c) {
      Bufs& b = *b_;
      const bool fused = wf_mix_ == c.layer;  // (P4946: ar.mix ran the step in its all-reduce's kernel)
      if (fused) wf_mix_ = -1;
      if (tapping(c)) tap("mix.out", c.layer, b.U, H * 2, {H}, 0, c.s);
      if (!fused) {
        WresWrite w;
        WresRead r[2];
        const int nr = attn_args(c, ffn, w, r);
        wres_step(R0(c, b.S, kStreams * H), kStreams * H, c.n, nullptr, 0, &w, r, nr, c.s);
      }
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
      const int lsf = sf_ld();
      const bool fused = wf_ffn_ == c.layer;  // (P4946: ar.ffn ran the step in its all-reduce's kernel)
      if (fused) wf_ffn_ = -1;
      if (tapping(c)) {
        if (moe) {  // (ffn.out = bf16(routed + shared): taps() makes it from these two)
          tap("moe.routed", c.layer, b.RT, H * 2, {H}, 0, c.s);
          tap("moe.shared", c.layer, b.SF, H * 2, {H}, 0, c.s, size_t(lsf) * 2);
        } else {
          tap("ffn.out", c.layer, b.F, H * 2, {H}, 0, c.s);
        }
      }
      if (!fused) {
        WresWrite w;
        WresRead r[2];
        const int nr = ffn_args(c, moe, last, w, r);
        if (moe && lat2(c))  // P4816: the update from the shared rows and the up's halves (the region's all-reduce)
          wres_step_u(R0(c, b.S, kStreams * H), kStreams * H, c.n, b.SF, uph(c, 0), &w, r, nr, c.s);
        else
          wres_step(R0(c, b.S, kStreams * H), kStreams * H, c.n, nullptr, 0, &w, r, nr, c.s);
      }
      tap_res(c);
      if (last && tapping(c)) tap("hidden", -1, b.HN, H * 2, {H}, 0, c.s);
    };
    return o;
  };

  // ---- P4946 ar_wres / P4947 ar_lnorm (decode / verify plans: PColl::dec_only, the patch's need) — Mistral 5 Flash's
  // P4871 form: an all-reduce as an op of its own right after the op it sums (that op's own all-reduce `on` = the patch
  // off), over RDMA the pair's fused path (Comm::ar_rows; a size off that path or another transport: the plain
  // all-reduce) with the next work in its kernel — ar.mix (GDP blocks) / ar.ffn (dense FFN): the boundary's step
  // (common kernels/wres wres_ar_step; with P4804's rx rows in the call kernels/wres/wres_x.h wres_ar_step_x), the
  // boundary op then skipping its call (wf_mix_ / wf_ffn_); ar.lat (MoE FFN, P4670's SF rows): the latent norm
  // (kernels/moe moe_ar_latent_norm), moe.norm skipping (wf_lat_). The same sums, the same step / norm: the same bits.
  // No buffers declared (Flash's form): what it reads / writes is the all-reduce's and the skipped op's, both declared,
  // on the main stream in table order — no side op is in flight on them there (P4805's routing path is joined at
  // moe.pack, P4806's indexer ops are a DSA block's, P4807's sh.w1 at sh.w2). World 1: no collective (solo_ops) —
  // nothing, the skipped op runs
  auto ar_op = [&](const char* name, int need, std::function<bool(const PCtx&)> fused,
                   std::function<void(const PCtx&, bf16*&, size_t&)> plain) {
    POp o = op(name, {}, {}, Rows::kCols);
    o.coll.kind = PColl::kCustom, o.coll.dec_only = true, o.coll.need = need;
    o.coll.custom = [this, fused, plain](const PCtx& c, PComm& cm, bool async) -> int {
      if (!prefill_ && c.lane < 0 && fused(c)) return -1;
      bf16* u = nullptr;
      size_t n = 0;
      plain(c, u, n);
      const int t = cm.all_reduce(u, n, false, c.s, async);
      if (!async) cm.join(t, c.s);
      return async ? t : -1;
    };
    return o;
  };
  auto plain_mix = [] { return !patch::on(patch::ar_wres); };   // (dense.w2's own all-reduce)
  // gdp.wo's own all-reduce: ar.mix issues it in decode plans with P4946, with P4817 (the side experts' join — before
  // the mixer's all-reduce, after gdp.wo's GEMM — is at ar.mix) and with P4804 (each block's own rows: P4804's rx rows
  // — P4816's latent rows — only in the GDP + MoE blocks' call; gdp.wo's all-reduce moves U's re-typed rows, the rx
  // rows too, in every GDP block of the step: 12 blocks' 5.5 KiB a row no op reads, a 1-row call off the LL path) —
  // a plain all-reduce there when P4946 is off: the same sums of what is read
  auto mix_op = [] {
    return patch::on(patch::ar_wres) || patch::on(patch::moe_lat_side) || patch::on(patch::moe_rsplit);
  };
  auto plain_gmix = [mix_op] { return !mix_op(); };
  // sh.w2's own all-reduce: ar.lat issues it with P4947, and with P4816 (its steps' FFN region: the shared rows and the
  // up's halves — fused with wr.ffn's step by P4946, else the plain all-reduce of the region)
  auto lat_op = [] { return patch::on(patch::ar_lnorm) || patch::on(patch::moe_lat_mix); };
  auto plain_lat = [lat_op] { return !lat_op(); };
  // GDP blocks: U's rows (+ P4804's rx rows in a GDP + MoE block: U [M][H] then rx [M][rxw()], the base all-reduce's
  // one contiguous call; in the other GDP blocks of such a step U's rows alone — the base moves the rx rows there too,
  // which no op reads)
  // P4816 (lat2): a GDP + MoE block's call carries the moved experts' latent rows [M][768] after U's (wres_x's second
  // piece, as P4804's rx rows) — P4817's side experts are joined right before it (coll reads LAT); P4817 without P4946:
  // the plain all-reduce here (mix_op)
  auto ar_mix = [&] {
    POp o = ar_op(
        "ar.mix", patch::ar_wres,
        [=](const PCtx& c) {
          if (!patch::on(patch::ar_wres)) return false;  // (P4817 alone: the plain all-reduce)
          Bufs& b = *b_;
          const bool lt = lat2(c) && BW(c.layer).ffn == 'm';
          const bool x = (rsp(c) || lt) && BW(c.layer).ffn == 'm';
          WresWrite w;
          WresRead r[2];
          const int nr = attn_args(c, BW(c.layer).ffn != 0, w, r);
          bf16* S = R0(c, b.S, kStreams * H);
          bool ok;
          if (x) {
            const int lx = lt ? kMoeLatent : rxw();
            bf16* xr = lt ? lrow(c) : rx(c);
            // P4948 ar_route: moe.route.x's route in the same kernel (warp 0 of each row's CTA, from the summed rx row)
            WresRoute ro;
            const bool rt = patch::on(patch::ar_route) && !lt;
            if (rt) ro.bias = BW(c.layer).m.bias, ro.ids = b.RID, ro.w = b.RW, ro.cand = lay_c_;
            ok = comm_->ar_rows(b.U, c.n, H + lx, H + lx, c.s, [&](const ArRowsDesc& d, cudaStream_t s) {
              wres_ar_step_x(d, xr, lx, S, kStreams * H, &w, r, nr, s, rt ? &ro : nullptr);
            });
            if (ok && rt) wf_route_ = c.layer;
          } else {
            ok = comm_->ar_rows(R0(c, b.U, H), c.n, H, H, c.s, [&](const ArRowsDesc& d, cudaStream_t s) {
              wres_ar_step(d, 0, S, kStreams * H, &w, r, nr, s);
            });
          }
          if (ok) wf_mix_ = c.layer;
          return ok;
        },
        [=](const PCtx& c, bf16*& u, size_t& n) {
          const bool m = BW(c.layer).ffn == 'm';
          const int lx = m && lat2(c) ? kMoeLatent : m && rsp(c) ? rxw() : 0;
          u = R0(c, b_->U, H), n = size_t(c.n) * size_t(H + lx);
        });
    o.coll.need = 0, o.coll.on = mix_op;
    o.coll.off = patch::gdp_owo_step;  // (P4887 option B: a prompt step's U complete on each rank — no all-reduce)
    o.coll.reads = {b.bLAT};  // (P4817: the side experts' latent rows — joined before the all-reduce that sums them)
    return o;
  };
  auto ar_ffn = [&] {  // dense FFN: F's rows → wr.ffn's step (the readout's in the last block)
    return ar_op(
        "ar.ffn", patch::ar_wres,
        [=](const PCtx& c) {
          Bufs& b = *b_;
          WresWrite w;
          WresRead r[2];
          const int nr = ffn_args(c, false, c.layer == kBlocks - 1, w, r);
          bf16* S = R0(c, b.S, kStreams * H);
          const bool ok = comm_->ar_rows(R0(c, b.F, H), c.n, H, H, c.s, [&](const ArRowsDesc& d, cudaStream_t s) {
            wres_ar_step(d, 0, S, kStreams * H, &w, r, nr, s);
          });
          if (ok) wf_ffn_ = c.layer;
          return ok;
        },
        [=](const PCtx& c, bf16*& u, size_t& n) { u = R0(c, b_->F, H), n = size_t(c.n) * H; });
  };
  // MoE FFN: SF's rows (shared ‖ latent with P4670) → the latent norm into RN (P4947); a P4816 step's region (the
  // shared rows, the up's halves) → wr.ffn's step (P4946: kernels/wres wres_ar_step_u, wr.ffn then skips)
  auto ar_lat = [&] {
    POp o = ar_op(
        "ar.lat", patch::ar_lnorm,
        [=](const PCtx& c) {
          Bufs& b = *b_;
          if (lat2(c)) {
            if (!patch::on(patch::ar_wres)) return false;
            WresWrite w;
            WresRead r[2];
            const int nr = ffn_args(c, true, false, w, r);
            bf16* S = R0(c, b.S, kStreams * H);
            bf16* up = uph(c, 0);
            const bool ok = comm_->ar_rows(b.SF, c.n, 2 * H, H + kHh, c.s, [&](const ArRowsDesc& d, cudaStream_t s) {
              wres_ar_step_u(d, up, S, kStreams * H, &w, r, nr, s);
            });
            if (ok) wf_ffn_ = c.layer;
            return ok;
          }
          // (no join: the latent has moe.experts' all-reduce)
          if (!patch::on(patch::ar_lnorm) || !join()) return false;
          bf16* rn = R0(c, b.RN, kMoeLatent);
          const bf16* lw8 = BW(c.layer).m.lnorm;
          const bool ok = comm_->ar_rows(R0(c, b.SF, kSfJoin), c.n, kSfJoin, kSfJoin, c.s,
                                         [&](const ArRowsDesc& d, cudaStream_t s) {
                                           moe_ar_latent_norm(d, H, lw8, rn, kMoeLatent, s);
                                         });
          if (ok) wf_lat_ = c.layer;
          return ok;
        },
        [=](const PCtx& c, bf16*& u, size_t& n) {
          const int l = lat2(c) ? 2 * H : sf_ld();  // (P4816: the region's 2 · M · 3072 elements)
          u = R0(c, b_->SF, l), n = size_t(c.n) * l;
        });
    o.coll.need = 0, o.coll.on = lat_op;
    return o;
  };

  // ---- the MoE's route (logits RL → ids / w; SP steps: its rows also into RWP — the program's view of ids / w, 16-byte
  // rows for SP's gather) — moe.route's call; P4805 runs it in moe.pack, P4804 in moe.route.x
  auto route_run = [this, R0](const PCtx& c) {
    Bufs& b = *b_;
    moe_route(R0(c, b.RL, 512), 512, W_.blocks[c.layer].m.bias, c.n, R0(c, b.RID, kMoeTopK), R0(c, b.RW, kMoeTopK), c.s);
    if (rwp_step_) {
      gather_rows(b.RID, kMoeTopK * 4, d_iota_ + c.r0, c.n, R0(c, b.RWP, kRwp), kRwp, kMoeTopK * 4, c.s);
      gather_rows(b.RW, kMoeTopK * 4, d_iota_ + c.r0, c.n, R0(c, b.RWP, kRwp) + 48, kRwp, kMoeTopK * 4, c.s);
    }
    if (tapping(c)) {
      tap("moe.ids", c.layer, b.RID, kMoeTopK * 4, {kMoeTopK}, 2, c.s);
      tap("moe.w", c.layer, b.RW, kMoeTopK * 4, {kMoeTopK}, 1, c.s);
    }
  };
  // ---- moe.pack (an MoE block's, before its mixer's last projection — gdp.wo / dsa.wo): P4804 — this rank's router /
  // latent halves into the collective that carries them (a GDP block: the rx rows of U's all-reduce; a DSA block: its
  // places of RL / Z, which dsa.ux's gather sends in place); else, in a decode plan with P4805's side stream, the route.
  // Either way a plain kernel: the side routing path is joined here, never at a programmatic launch (core/program
  // POp::pdl, step.h Sides::cut). SP in lanes (kSpOps; its run is nothing there): reading the SP router / down's
  // buffers adds no gather
  auto moe_pack = [&] {
    POp o = op("moe.pack", {b.bRL, b.bRLT, b.bZT}, {b.bRID, b.bRW}, Rows::kRep);
    o.run = [=](const PCtx& c) {
      Bufs& b = *b_;
      if (rsp(c)) {
        const float* bias = BW(c.layer).m.bias;
        if (BW(c.layer).dsa) {
          if (lay_c_)  // P4945: this rank's ten candidates' record into its place of RL's row (bytes), z half into Z
            moe_cand_own(b.RLT, kExpH, bias, b.ZT, c.rank, c.n, reinterpret_cast<uint8_t*>(b.RL), long(kMoeExperts) * 4,
                         b.Z, kMoeLatent, c.s);
          else moe_rx_own(b.RLT, b.ZT, c.rank, c.n, b.RL, kMoeExperts, b.Z, kMoeLatent, c.s);
        } else {
          if (lay_c_) moe_cand_pack(b.RLT, kExpH, bias, b.ZT, kLatH, c.rank, c.n, rx(c), kRcW, c.s);  // (P4945)
          else moe_rx_pack(b.RLT, kExpH, b.ZT, kLatH, c.rank, c.n, rx(c), kRxW, c.s);
        }
      } else if (side_step_) {
        route_run(c);
      }
    };
    return o;
  };
  // ---- moe.route.x (after the mixer's collective; no buffers declared: on the main chain after it in every plan): P4804
  // — the route of the logits that collective brought (a GDP block: moe_route_rx on the rx rows; a DSA block: RL)
  auto moe_route_x = [&] {
    POp o = op("moe.route.x", {}, {}, Rows::kRep);
    o.run = [=](const PCtx& c) {
      if (!rsp(c)) return;
      if (wf_route_ == c.layer) {  // (P4948: ar.mix's kernel wrote ids / w)
        wf_route_ = -1;
        return;
      }
      Bufs& b = *b_;
      const BlockW& B = BW(c.layer);
      if (lay_c_) {  // P4945: the two ranks' candidate records (DSA: RL's rows as dsa.ux left them; GDP: the rx rows)
        if (B.dsa)
          moe_route_crec(reinterpret_cast<const uint8_t*>(b.RL), long(kMoeExperts) * 4, B.m.bias, c.n, b.RID, b.RW, c.s);
        else moe_route_crx(rx(c), kRcW, B.m.bias, c.n, b.RID, b.RW, c.s);
      } else if (B.dsa) {
        moe_route(b.RL, kMoeExperts, B.m.bias, c.n, b.RID, b.RW, c.s);
      } else {
        moe_route_rx(rx(c), kRxW, B.m.bias, c.n, b.RID, b.RW, c.s);
      }
    };
    return o;
  };

  // P4887 gdp_owo: this call runs P4889's form (a prompt step with the gate on — every prompt step form: gdp.cx's
  // exchange / gather, gdp.wo on the whole wo over both ranks' heads; 2027-01-01 option B: picked by the row kind, a
  // prompt row's wo the same one fp32 chain over K 1,536 in lanes (SP: this rank's rows), eager and decode-path steps)
  auto owo = [this](const PCtx& c) { (void)c; return prefill_ && patch::on(patch::gdp_owo_step); };
  // ---- GDP mixer (32 blocks): the merged projection (this rank's heads) → the core → wo (input half) → all-reduce
  auto gdp_ops = [&](std::vector<POp>& v, bool moe) {
    {
      POp o = op("gdp.in", {b.bA}, {b.bY}, Rows::kHeads);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        if (tapping(c)) tap("mix.in", c.layer, b.A, H * 2, {H}, 0, c.s);
        // P4879 inproj_side: in an MoE block whose routed experts run beside the mixer (P4816 + P4817 steps), the in-proj
        // in common linear's side footprint (lin_forward_side: ≤ 2 CTAs an SM, 30 KB left for an expert CTA) — the
        // same kernel and bits
        if (moe && lat(c) && patch::on(patch::moe_lat_side) && patch::on(patch::inproj_side))
          lin_forward_side(BW(c.layer).g.in, R0(c, b.A, H), R0(c, b.Y, g_n_), c.n, c.s);
        else lin_forward(BW(c.layer).g.in, R0(c, b.A, H), R0(c, b.Y, g_n_), c.n, c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { lw(W_.blocks[L].g.in, v); };
      o.pdl = pdl_lin();  // (P4805: a join here would take a cut)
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
        if (verify_ && tree_) {  // P813 (model/tree.cc): every path of the tree a sequence of its own (a virtual one)
          GdpRec* const* rc = d_grec_ + size_t(B.gi) * S;
          // the pending rows into the states first (every virtual sequence of a slot starts from its committed state:
          // commit_kernel's arithmetic — the replay a chain verify does in place), then the paths' rows gathered from
          // Y past the step's rows, their verify (records: the first chain's into the slot's, the others' into
          // the side chains'), each step row's core from its own chain's row
          gdp_commit(st, rc, d_npend_, 1, q.B, c.s, g_heads_);
          bf16* yv = b.Y + size_t(M_) * g_n_;
          bf16* cv = b.CORE + size_t(M_) * g_core_;
          tree_gather(b.Y, long(g_n_) * 2, d_vrow_, d_vn_, tvcap_, yv, long(g_n_) * 2, g_n_ * 2, c.s);
          gdp_verify(B.g.core, gdp_in(yv, g_n_, g_heads_), cv, d_vst_ + size_t(B.gi) * tbp_,
                     d_vrc_ + size_t(B.gi) * tbp_, d_vrc_ + size_t(B.gi) * tbp_, d_vnp_, d_vss_, tbp_, c.n, c.s);
          gather_rows(cv, long(g_core_) * 2, d_vown_, c.n, core, long(g_core_) * 2, g_core_ * 2, c.s);
        } else if (verify_) {
          GdpRec* const* rc = d_grec_ + size_t(B.gi) * S;
          gdp_verify(B.g.core, in, core, st, rc, rc, d_npend_, q.ss, q.B, c.n, c.s);
        } else if (ci_at(c)) {  // server.checkpoint_inside: the rows before each saved one, the state into its
          const int* ps = d_lss_ + 2 * kMaxLanes;  // buffer, then the rest (one sequence: its state is st[0])
          auto piece = [&](int r, int n, const int* pss) {
            gdp_forward(GdpKind::prefill, B.g.core, gdp_in(b.Y + size_t(r) * g_n_, g_n_, g_heads_),
                        b.CORE + size_t(r) * g_core_, st, pss, 1, n, c.s, nullptr, d_pos_ + r);
          };
          int r = c.r0, last = -1;
          for (int i = 0; i < int(ci_pts_.size()); i++) {
            const int row = ci_pts_[i].row;
            if (row < c.r0 || row >= c.r0 + c.n) continue;
            if (row > r) piece(r, row - r, ps + 4 * i);
            ci_copy(B.gi, i, c.s);
            r = row, last = i;
          }
          piece(r, c.r0 + c.n - r, ps + 4 * last + 2);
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
    if (moe) v.push_back(moe_pack());  // (P4804 / P4805: before the all-reduce that carries it)
    // P4887 gdp_owo (P4889's steps: a lanes plan with SP, the whole wo loaded — Mistral 5 Flash's P4861 at a bf16 wo):
    // this rank's 12 heads of every lane row (CORE, the gated-norm output) → the row exchange (each rank the peer's 768
    // of its own SP rows, into OCX's slot of that rank: [2][768] = the whole wo's input in head order) → gdp.wo
    // row-owned (core/program POp::sp_own: its own rows, every head, the whole wo — its all-reduce not issued; wr.attn,
    // an SP op, reads U's own rows): 1,536 B a row cross instead of the reduce-scatter of U (6,144 B). Every other plan:
    // nothing (the gather never issued). Option B (2027-01-01): the same in every prompt step form — a lanes plan
    // without SP, an eager plan (< 1,024 rows) and the decode path (≤ 64 prompt rows) gather the peer's 768 of every
    // row (1,536 B a row) and run the whole wo on every row on both ranks (U complete on each: gdp.wo's and ar.mix's
    // all-reduces not issued — PColl::off). Decode / verify steps (the gate off): the halves + the all-reduce as before
    if (b.bOCX >= 0) {
      POp o = op("gdp.cx", {b.bCORE}, {b.bOCX}, Rows::kHeads);
      o.prompt_none_off = patch::gdp_owo_step, o.dec_none = true;
      o.coll.kind = PColl::kGather, o.coll.reads = {b.bCORE}, o.coll.writes = {b.bOCX};
      o.coll.need = patch::gdp_owo_step, o.coll.xchg = patch::gdp_owo_step;  // (decode plans: `need` — a prompt step's)
      o.coll.pieces = [this, R0](const PCtx& c, AgPiece* pc) {
        const long row = long(kGdpCore) * 2;
        pc[0] = AgPiece{R0(c, b_->CORE, kGdpCore), R0(c, b_->OCX, 2 * kGdpCore), row, 2 * row, 0, row, int(row)};
        return 1;
      };
      v.push_back(o);
    }
    {
      POp o = op("gdp.wo", b.bOCX >= 0 ? std::vector<int>{b.bCORE, b.bOCX} : std::vector<int>{b.bCORE}, {b.bU},
                 Rows::kCols);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        if (owo(c)) {  // P4887: this rank's SP rows, the whole wo on both ranks' heads — U complete (one fp32 chain over
                       // K 1,536, one rounding: the fork's TP1 form, not the two bf16-rounded halves)
          lin_forward(BW(c.layer).g.wof, R0(c, b.OCX, 2 * kGdpCore), R0(c, b.U, H), c.n, c.s);
          return;
        }
        lin_forward(BW(c.layer).g.wo, R0(c, b.CORE, g_core_), R0(c, b.U, H), c.n, c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { lw(W_.blocks[L].g.wo, v); };
      o.coll.kind = PColl::kAllReduce, o.coll.buf = b.bU;
      o.coll.on = plain_gmix;  // (P4946 / P4817: ar.mix's)
      o.coll.off = patch::gdp_owo_step;  // (P4887 option B: U complete on each rank in every prompt plan)
      o.sp = true, o.sp_own = patch::gdp_owo_step;  // (P4887)
      v.push_back(o);
    }
    v.push_back(ar_mix());  // (P4946: U's all-reduce with wr.attn's step; nothing while the patch is off)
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
  // P4882 dsa_qp (P4883 dsa_qp_step: run_step's gate — P4882 on, every row of the step in P4820's split): this lanes
  // call runs P4882's form (the plan's SP marks are P4883's: dsa.kvp / qn / iq / ikw / query on the SP part, dsa.attn
  // row-owned) — Mistral 5 Flash's P4836
  auto qp = [](const PCtx& c) { return c.lane >= 0 && patch::on(patch::dsa_qp_step); };
  // a call on its lane's SP part only (core/program: an SP / row-owned call) → the lane's whole view (rs_rows then picks
  // that part again: Lanes::own / part are rs_rows' halves)
  auto lane_ctx = [this](const PCtx& c) {
    PCtx l = c;
    if (c.lane >= 0 && c.n < lanes_.rows(c.lane)) l.r0 = lanes_.off(c.lane), l.n = lanes_.rows(c.lane);
    return l;
  };
  // P4885 dsa_fk (model.h fk_on_; Mistral 5 Flash's P1448): this lanes call selects its rank's attended rows against the
  // key stage — the rows [ra, ra + rn) of the step (rs_rows' part of the lane; the view d_fkseq_ + lane)
  auto fk = [this](const PCtx& c) { return fk_on_ && c.lane >= 0; };
  auto fk_rows = [this](const PCtx& c, int& ra, int& rn) {
    const int o = lanes_.off(c.lane), n = lanes_.rows(c.lane), h = (n + 1) / 2;
    ra = o + c.rank * h, rn = std::max(0, std::min(h, n - c.rank * h));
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
  // P4806 dsa_idx_side: the indexer's preparation (qn, iq, ikw, kstore, query) on side stream 2 in decode plans, beside
  // dsa.qkv + dsa.kv (Mistral 5 Flash's P4682) — joined at dsa.sel (kernels/dsa's plain launches: no programmatic join);
  // dsa.iq's GEMM on its own workspace there (gws_idx_). The same kernels on the same operands: same bits
  auto idx_side = [](POp& o) { o.side = true, o.stream = 2, o.side_rows = kDecMaxRows, o.gate = patch::dsa_idx_side; };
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
    if (!solo) {  // P4885 dsa_fk: both ranks' keys of positions fk_from_ … the step's start → this layer's key stage,
                  // once a step (the first lane), hoisted as dsa.ctx; nothing unless fk_on_ (fk_gather: model.cc)
      POp o = op("dsa.kctx", {}, {}, Rows::kCols);
      o.coll.kind = PColl::kCustom, o.coll.reads = {b.bKEYS}, o.coll.writes = {b.bKST}, o.coll.window = 0;
      o.coll.need = patch::dsa_fk;
      o.coll.on = [] { return false; };
      o.coll.custom = [this](const PCtx& c, PComm&, bool async) -> int {
        if (!fk_on_ || c.lane < 0 || c.r0 != 0) return -1;
        return fk_gather(W_.blocks[c.layer].di, async, c.s);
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
        const DsaW& d = BW(c.layer).d;
        bf16* y = R0(c, b.QKV, kQkvN);
        if (wsp(c)) {  // P4940: this rank's 8 heads of q and k ‖ v (dsa.sel's gather brings the peer's q)
          const GemmOut out[2] = {{&d.qh[c.rank], y + c.rank * kQh, kQkvN, kEpiBf16}, {&d.kvh, y + 4096, kQkvN, kEpiBf16}};
          gemm(gk(), out, 2, a, c.n, gws_, c.s);
        } else {
          gemm(gk(), GemmOut{&d.qkv, y, kQkvN, kEpiBf16}, a, c.n, gws_, c.s);
        }
      };
      o.weights = [this](int L, std::vector<L2Range>& v) {
        const DsaW& d = W_.blocks[L].d;
        if (c_.world == 2 && patch::on(patch::dsa_wsplit)) gw(d.qh[c_.rank], v), gw(d.kvh, v);  // (decode: the halves)
        else gw(d.qkv, v);
      };
      o.pdl = pdl_on();  // (P4805: a join here would take a cut)
      v.push_back(o);
    }
    {
      POp o = op("dsa.kv", {b.bQKV}, {b.bKV, b.bHSP}, Rows::kRep);
      o.prompt_none_on = patch::dsa_qp_step;  // (P4882: dsa.kvp / dsa.kvx store the rows)
      o.run = [=](const PCtx& c) {
        if (qp(c)) return;
        Bufs& b = *b_;
        const bf16* k = R0(c, b.QKV, kQkvN) + 4096;
        const DsaKv& kv = kv_.at(BW(c.layer).di);
        dsa_kv_store(k, kQkvN, k + 256, kQkvN, d_rslot_ + c.r0, d_pos_ + c.r0, c.n, kv, c.s);
        if (tree_)  // P813: every row also at its step row of the side rows (tree_commit's moves; model/tree.cc)
          dsa_kv_store(k, kQkvN, k + 256, kQkvN, d_tzero_, d_iota_, c.n, tree_side_kv(BW(c.layer).di), c.s);
        // P4820: the split's rows also into the stage at the peer's local index (its tokens: the peer's writer's bytes)
        if (const int ns = rs_n(c))
          dsa_kv_store(k, kQkvN, k + 256, kQkvN, d_rslot_ + c.r0, d_pos_ + c.r0, ns,
                       dsa_kv_peer(kv, rs_stage(BW(c.layer).di)), c.s);
      };
      v.push_back(o);
    }
    if (!solo) {
      // P4882 dsa_qp: this rank's SP rows' KV rows — dsa_kv_store's writer into KVP at the step row (a view of one
      // rank: token t at row t − the step's first position) — gathered for dsa.kvx; nothing otherwise
      POp o = op("dsa.kvp", {b.bQKV}, {b.bKVP}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        if (!qp(c)) return;
        Bufs& b = *b_;
        const int n = std::min(c.n, M_ - c.r0);  // (P261's odd last lane: rank 1's scratch row past the step)
        if (n <= 0) return;
        const bf16* k = R0(c, b.QKV, kQkvN) + 4096;
        DsaKv w;
        w.kv = reinterpret_cast<uint8_t*>(b.PART) - size_t(pos_[0]) * kDsaRow, w.rank = 0, w.nrank = 1;
        dsa_kv_store(k, kQkvN, k + 256, kQkvN, d_rslot_ + c.r0, d_pos_ + c.r0, n, w, c.s);
      };
      v.push_back(o);
    }
    if (!solo) {
      // P4882 dsa_qp: every row's KV row (KVP, gathered) → this rank's cache (its tokens) and the stage (the peer's:
      // P4820's split) — the bytes dsa.kv writes; nothing otherwise
      POp o = op("dsa.kvx", {b.bKVP}, {b.bKV, b.bHSP}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        if (!qp(c)) return;
        Bufs& b = *b_;
        const int di = BW(c.layer).di;
        dsa_kv_put(reinterpret_cast<const uint8_t*>(b.PART) + size_t(c.r0) * kDsaRow, d_rslot_ + c.r0, d_pos_ + c.r0,
                   c.n, kv_.at(di), rs_n(c) ? rs_stage(di) : nullptr, c.s);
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
      idx_side(o);
      v.push_back(o);
    }
    {
      POp o = op("dsa.iq", {b.bQN}, {b.bIQ}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        gemm(gk(), GemmOut{&BW(c.layer).d.iq, R0(c, b.IQ, 512), 512, kEpiBf16}, GemmAct{R0(c, b.QN, H), H}, c.n,
             c.sid ? gws_idx_ : gws_, c.s);  // (P4806: side stream 2's workspace)
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { gw(W_.blocks[L].d.iq, v); };
      idx_side(o);
      o.pdl = pdl_on();  // (kernels/gemm: a programmatic launch — a fork onto a stream ending in a kernel takes a cut)
      v.push_back(o);
    }
    {
      POp o = op("dsa.ikw", {b.bA}, {b.bKW}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        lin_forward(BW(c.layer).d.ikw, R0(c, b.A, H), R0(c, b.KW, kKwLd), c.n, c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { lw(W_.blocks[L].d.ikw, v); };
      idx_side(o);
      o.pdl = pdl_lin();
      v.push_back(o);
    }
    {
      POp o = op("dsa.kstore", {b.bKW}, solo ? std::vector<int>{b.bKEYS} : std::vector<int>{b.bKEYS, b.bKST}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const DsaW& d = BW(c.layer).d;
        idx_kstore(R0(c, b.KW, kKwLd), kKwLd, IdxNorm{d.ikn_w, d.ikn_b}, d_rslot_ + c.r0, d_pos_ + c.r0, c.n,
                   keys_.at(BW(c.layer).di), c.s);
        // P4885: every row's key into the stage too (one rank's view: the same writer, the same bytes)
        if (fk(c))
          idx_kstore(R0(c, b.KW, kKwLd), kKwLd, IdxNorm{d.ikn_w, d.ikn_b}, d_rslot_ + c.r0, d_pos_ + c.r0, c.n,
                     fk_keys(BW(c.layer).di), c.s);
        if (tree_)  // P813: the side rows (above)
          idx_kstore(R0(c, b.KW, kKwLd), kKwLd, IdxNorm{d.ikn_w, d.ikn_b}, d_tzero_, d_iota_, c.n,
                     tree_side_keys(BW(c.layer).di), c.s);
      };
      idx_side(o);
      v.push_back(o);
    }
    {
      POp o = op("dsa.query", {b.bIQ, b.bKW}, {b.bQ8, b.bWQ}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        idx_query(R0(c, b.IQ, 512), 512, R0(c, b.KW, kKwLd) + 128, kKwLd, c.n, R0(c, b.Q8, 512), R0(c, b.WQ, 4), c.s);
      };
      idx_side(o);
      v.push_back(o);
    }
    auto dsa_wo = [&] {
      POp o = op("dsa.wo", {b.bO}, {b.bU}, Rows::kRep);  // (every head on every rank: no all-reduce)
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const DsaW& d = BW(c.layer).d;
        if (wsp(c))  // P4940: this rank's 1,536 outputs (dsa.ux gathers the peer's)
          gemm(gk(), GemmOut{&d.oh[c.rank], R0(c, b.U, H) + c.rank * kHh, H, kEpiBf16}, GemmAct{R0(c, b.O, 4096), 4096},
               c.n, gws_, c.s);
        else
          gemm(gk(), GemmOut{&d.wo, R0(c, b.U, H), H, kEpiBf16}, GemmAct{R0(c, b.O, 4096), 4096}, c.n, gws_, c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) {
        const DsaW& d = W_.blocks[L].d;
        if (c_.world == 2 && patch::on(patch::dsa_wsplit)) gw(d.oh[c_.rank], v);
        else gw(d.wo, v);
      };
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
          idx_select(R0(c, b.Q8, 512), R0(c, b.WQ, 4), tdq(q), tdb(q), c.n, q.maxpos, prefill_, keys_.at(BW(c.layer).di),
                     R0(c, b.CAND, kDsaLd), idx_ws_, idx_ws_bytes_, c.s, tree_ ? &dtree_ : nullptr);
        };
        v.push_back(o);
      }
      {
        // the one list → tokens ascending (−1 after the count), the count (dense rows: every token 0 … t)
        POp o = op("dsa.merge", {b.bCAND}, {b.bIDX}, Rows::kHeads);
        o.run = [=](const PCtx& c) {
          Bufs& b = *b_;
          const SV q = sv(c);
          idx_merge(R0(c, b.CAND, kDsaLd), 1, tdq(q), tdb(q), c.n, R0(c, b.IDX, kDsaLd), b.CNT + c.r0, c.s);
          if (tree_) idx_tree_filter(R0(c, b.IDX, kDsaLd), b.CNT + c.r0, c.n, dtree_, c.s);  // (P813)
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
      v.push_back(moe_pack());  // (P4805: the join's plain kernel; a DSA block always has an MoE)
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
      POp o = op("dsa.sel", {b.bQ8, b.bWQ, b.bKEYS, b.bKST}, {b.bCAND, b.bCAND2}, Rows::kHeads);
      o.causal = true;
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const SV q = sv(c);
        if (fk(c)) {  // P4885: this rank's attended rows, every key — the row's global top 2048 (the same rule)
          int ra, rn;
          fk_rows(c, ra, rn);
          if (rn > 0)
            idx_select(b.Q8 + size_t(ra) * 512, b.WQ + size_t(ra) * 4, d_fkseq_ + c.lane, 1, rn, q.maxpos, true,
                       fk_keys(BW(c.layer).di), b.CAND + size_t(ra) * kDsaLd, idx_ws_, idx_ws_bytes_, c.s);
          return;
        }
        idx_select(R0(c, b.Q8, 512), R0(c, b.WQ, 4), tdq(q), tdb(q), c.n, q.maxpos, prefill_, keys_.at(BW(c.layer).di),
                   R0(c, b.CAND, kDsaLd), idx_ws_, idx_ws_bytes_, c.s, tree_ ? &dtree_ : nullptr);
        if (thr(c)) idx_thr_fence(R0(c, b.CAND, kDsaLd), c.n, thr_x(c), kThrRow, c.s);
      };
      // (a custom collective with the pieces below — the gather a kGather issues — so that a P4885 call issues
      // nothing: kCustom is called each run, the plan unchanged)
      o.coll.kind = PColl::kCustom, o.coll.reads = {b.bCAND, b.bCAND2}, o.coll.writes = {b.bCAND2};
      // (P4940: the peer's q heads ride along — QKV is not declared: dsa.attn, its reader, is on the main chain after it)
      auto sel_pieces = [this, thr, thr_x, wsp](const PCtx& c, AgPiece* pc) {
        Bufs& b = *b_;
        if (thr(c)) {
          uint8_t* x = thr_x(c);
          pc[0] = AgPiece{x + kThrFx, x + kThrFx2, kThrRow, kThrRow, 0, kThrRec, kThrRec};
          return 1;
        }
        const long row = long(kDsaLd) * sizeof(DsaCand);
        pc[0] = AgPiece{b.CAND + size_t(c.r0) * kDsaLd, b.CAND2 + size_t(2) * c.r0 * kDsaLd, row, row, 0,
                        (long long)c.n * row, int(row)};
        if (!wsp(c)) return 1;
        bf16* y = b.QKV + size_t(c.r0) * kQkvN;  // P4940: q's halves in place, 4 KiB a row a rank
        pc[1] = AgPiece{y + c.rank * kQh, y, long(kQkvN) * 2, long(kQkvN) * 2, 0, long(kQh) * 2, kQh * 2};
        return 2;
      };
      o.coll.custom = [sel_pieces, fk](const PCtx& c, PComm& cm, bool async) -> int {
        if (fk(c)) return -1;  // (P4885: nothing to exchange)
        AgPiece pc[kAgMaxPieces];
        const int np = sel_pieces(c, pc);
        return cm.gather_rows(pc, np, c.n, c.s, async);
      };
      v.push_back(o);
    }
    {
      // P2971: both records → this rank's window → both windows (else nothing; decode plans never issue it)
      POp o = op("dsa.win", {b.bCAND, b.bCAND2}, {b.bCAND2}, Rows::kHeads);
      o.run = [=](const PCtx& c) {
        if (thr(c) && !fk(c)) idx_thr_window(R0(c, b_->CAND, kDsaLd), thr_x(c), kThrRow, c.n, c.rank, c.s);
      };
      o.coll.kind = PColl::kCustom, o.coll.reads = {b.bCAND2}, o.coll.writes = {b.bCAND2};
      o.coll.on = [] { return false; };
      o.coll.custom = [thr, thr_x, fk](const PCtx& c, PComm& cm, bool async) -> int {
        if (!thr(c) || fk(c)) return -1;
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
        if (fk(c)) {  // P4885: the attended rows' lists from their global top 2048 (one list a row: tokens ascending)
          int ra, rn;
          fk_rows(c, ra, rn);
          if (rn > 0)  // (idx_merge(cand, 1, …)'s bytes by k_fk_list: dsa.cu)
            dsa_fk_list(b.CAND + size_t(ra) * kDsaLd, d_fkseq_ + c.lane, rn, b.IDX + size_t(ra) * kDsaLd, b.CNT + ra, c.s);
          return;
        }
        if (thr(c)) {  // (P4820: the share's record too — dsa.lx exchanges it)
          idx_thr_pick(R0(c, b.CAND, kDsaLd), thr_x(c), kThrRow, q.dseq, q.B, c.n, c.rank, 2, R0(c, b.IDX, kDsaLd),
                       b.CNT + c.r0, c.s, rs_n(c) > 0);
          return;
        }
        idx_merge(b.CAND2 + size_t(2) * c.r0 * kDsaLd, 2, tdq(q), tdb(q), c.n, R0(c, b.IDX, kDsaLd), b.CNT + c.r0, c.s);
        if (tree_) idx_tree_filter(R0(c, b.IDX, kDsaLd), b.CNT + c.r0, c.n, dtree_, c.s);  // (P813)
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
      o.coll.custom = [this, thr, thr_x, rs_n, fk](const PCtx& c, PComm& cm, bool async) -> int {
        if (!rs_n(c) || !thr(c) || fk(c)) return -1;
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
      // P4882: row-owned in P4883's lanes plans (its rows are rs_rows' part: the call widened back to the lane below)
      o.sp = true, o.sp_own = patch::dsa_qp_step, o.sp_causal = patch::dsa_qp_step;
      o.run = [=](const PCtx& c0) {
        const PCtx c = lane_ctx(c0);
        Bufs& b = *b_;
        const int ns = rs_n(c);
        const DsaKv& kv = kv_.at(BW(c.layer).di);
        if (ns > 0) {
          int r0, n;
          rs_rows(c, ns, r0, n);
          const SV q = sv(c);
          if (thr(c) && !fk(c))  // (P4885: dsa.merge wrote the rows' lists)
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
      o.prompt_none_on = patch::dsa_qp_step;  // (P4882: every row in the split — nothing to gather)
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
    v.push_back(moe_pack());  // (P4804 / P4805)
    dsa_wo();
    {
      // P4940 (decode / verify): the peer's output half into U — a row all-gather in place, 3 KiB a row a rank — and with
      // P4804 both ranks' router / latent halves (moe.pack put this rank's in its places of RL / Z: in place too, 1 KiB
      // + 768 B a row a rank). No buffers declared (the prompt plans' SP analysis never sees it — its collective is
      // nothing there; the lanes cut a segment at it): every reader of what it writes is on the main chain after it.
      // P4816 (lat2): the moved experts' latent partials — this rank's slot of RP [M][2][768] (1.5 KiB a row a rank;
      // the latent norm adds the two slots); P4817's side experts are joined before it (coll reads LAT)
      POp o = op("dsa.ux", {}, {}, Rows::kHeads);
      o.coll.kind = PColl::kCustom;
      o.coll.need = patch::dsa_wsplit;
      o.coll.reads = {b.bLAT};
      o.coll.custom = [this, wsp, rsp, lat2, R0](const PCtx& c, PComm& cm, bool async) -> int {
        if (!wsp(c)) return -1;
        Bufs& b = *b_;
        AgPiece pc[3];
        int np = 0;
        bf16* u = R0(c, b.U, H);
        pc[np++] = AgPiece{u + c.rank * kHh, u, long(H) * 2, long(H) * 2, 0, long(kHh) * 2, kHh * 2};
        if (lat2(c)) {
          bf16* rp = R0(c, b.RP, 2 * kMoeLatent);
          const long ld = long(2 * kMoeLatent) * 2;
          pc[np++] = AgPiece{rp + c.rank * kMoeLatent, rp, ld, ld, 0, long(kMoeLatent) * 2, kMoeLatent * 2};
        }
        if (rsp(c)) {
          float* rl = R0(c, b.RL, kMoeExperts);
          bf16* z = R0(c, b.Z, kMoeLatent);
          if (lay_c_) {  // P4945: the candidate records (64 B a row a rank at the row's start)
            uint8_t* rb = reinterpret_cast<uint8_t*>(rl);
            pc[np++] = AgPiece{rb + c.rank * kRcRec, rb, long(kMoeExperts) * 4, long(kMoeExperts) * 4, 0, kRcRec, kRcRec};
          } else {
            pc[np++] = AgPiece{rl + c.rank * kExpH, rl, long(kMoeExperts) * 4, long(kMoeExperts) * 4, 0,
                               long(kExpH) * 4, kExpH * 4};
          }
          pc[np++] = AgPiece{z + c.rank * kLatH, z, long(kMoeLatent) * 2, long(kMoeLatent) * 2, 0, long(kLatH) * 2,
                             kLatH * 2};
        }
        return cm.gather_rows(pc, np, c.n, c.s, async);
      };
      v.push_back(o);
    }
  };

  // ---- FFN: w1 (MXFP8, the read's bytes; clamped ReLU² epilogue) → w2 → all-reduce (dense: 6144 a rank, shared: 2048;
  // world 1: 12288 / 4096, no all-reduce)
  auto mlp_ops = [&](std::vector<POp>& v, bool shared) {
    const int hid = shared ? ffn_shared_ : ffn_dense_;
    w2z_on();  // (test-only: M5N_PROF_ZSTAT, kernels/w2k)
    {
      POp o = op(shared ? "sh.w1" : "dense.w1", {b.bFQ, b.bFQS}, {b.bH1}, Rows::kCols);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const GemmLin& L = shared ? BW(c.layer).m.sh1 : BW(c.layer).f.w1;
        const GemmAct a = gemm_aq(R0(c, b.FQ, H), R0(c, b.FQS, kAqs), H);
        GemmWs& ws = c.sid == 3 ? gws_sh_ : gws_;  // (P4807: side stream 3's own workspace)
        if (h1q(c)) {  // P4955: H1 rows as w2's MXFP8 input [q hid | qs hid / 32] in the bf16 row's 2·hid bytes
          GemmOut o{&L, nullptr, 0, kEpiRelu2Q};
          o.q = reinterpret_cast<uint8_t*>(R0(c, b.H1, hid)), o.qs = o.q + hid, o.ldq = 2 * hid;
          gemm(gk(), o, a, c.n, ws, c.s);
        } else {
          gemm(gk(), GemmOut{&L, R0(c, b.H1, hid), hid, kEpiRelu2}, a, c.n, ws, c.s);
        }
      };
      o.weights = [this, shared](int L, std::vector<L2Range>& v) {
        gw(shared ? W_.blocks[L].m.sh1 : W_.blocks[L].f.w1, v);
      };
      // P4807 shared_side (decode / verify plans): the shared w1 on side stream 3 beside the routed experts (Mistral 5
      // Flash's P4683) — forked after wr.attn (its FQ / FQS), joined before sh.w2 (H1)
      if (shared) o.side = true, o.stream = 3, o.side_rows = kDecMaxRows, o.gate = patch::shared_side;
      o.pdl = pdl_on();  // (kernels/gemm: a programmatic launch — a fork onto a stream ending in a kernel takes a cut)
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
        if (!prefill_) w2z_rows(R0(c, b.H1, hid), hid, c.n, hid, c.layer, c.s);  // (test-only: M5N_PROF_ZSTAT)
        // P4808 (dense) / P4809 (shared, ≤ kW2kShRows rows) / P4815 (shared, ≤ 16): the live neurons' bytes only
        const bool skip = shared ? patch::on(patch::w2_skip_sh) && (c.n <= kW2kShRows || patch::on(patch::w2_skip_sh16))
                                 : patch::on(patch::w2_skip);
        GemmAct a{R0(c, b.H1, hid), hid};
        if (h1q(c)) {  // P4955: w1 wrote the MXFP8 bytes (no gemm_act_quant launch here; prompt steps only)
          uint8_t* q = reinterpret_cast<uint8_t*>(R0(c, b.H1, hid));
          a = gemm_aq(q, q + hid, 2 * hid), a.ldqs = 2 * hid / 4;
        }
        if (skip && !prefill_ && !h1q(c) && c.n <= w2k_rows(L))
          w2k_gemm(L, R0(c, b.H1, hid), hid, c.n, R0(c, shared ? b.SF : b.F, ld), ld, gws_, c.s);
        else
          gemm(gk(), GemmOut{&L, R0(c, shared ? b.SF : b.F, ld), ld, kEpiBf16}, a, c.n, gws_, c.s);
      };
      o.weights = [this, shared](int L, std::vector<L2Range>& v) {
        gw(shared ? W_.blocks[L].m.sh2 : W_.blocks[L].f.w2, v);
      };
      o.coll.kind = PColl::kAllReduce, o.coll.buf = out;
      o.coll.on = shared ? std::function<bool()>(plain_lat) : std::function<bool()>(plain_mix);  // (P4947 / P4946)
      // (kernels/gemm and P4808–4962's w2k launch programmatically: P4807's join of sh.w1 here takes a cut)
      o.pdl = pdl_on();
      v.push_back(o);
    }
    v.push_back(shared ? ar_lat() : ar_ffn());  // (P4947 / P4946; nothing while the patch is off)
  };
  // ---- MoE (kernels/moe): the routing path on the shortcut c — the block's first ops: it reads S before the mixer
  // (the previous boundary's second read), so in the table it goes ahead of the mixer (the fork's order: the routed
  // path beside the mixer); then, after the mixer's write, the experts (a partial), the shared expert on the FFN read,
  // and the latent norm + up after the experts' all-reduce (base: its own, RP; P4670: the shared one's, SF)
  // P4805 moe_route_side: the three on side stream 1 in decode plans (pm.sides: model.cc side_step_), beside the mixer
  // — router, route (chained behind it: P672), down — joined at moe.pack (its plain kernel). P4804 (rsp): the router /
  // down halves into RLT / ZT (moe.pack moves them into their collective); the route then runs in moe.route.x
  auto route_side = [](POp& o) {
    o.side = true, o.stream = 1, o.side_rows = kDecMaxRows, o.gate = patch::moe_route_side;
  };
  auto moe_route_ops = [&](std::vector<POp>& v) {
    {
      POp o = op("moe.router", {b.bC}, {b.bRL, b.bRLT}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        if (tapping(c)) tap("moe.c", c.layer, b.C, H * 2, {H}, 0, c.s);
        const MoeW& m = BW(c.layer).m;
        if (rsp(c) || gsp(c)) lin_forward_f32(m.rh[c.rank], R0(c, b.C, H), b.RLT, c.n, c.s);  // P4804: its 256 experts
        else lin_forward_f32(m.router, R0(c, b.C, H), R0(c, b.RL, 512), c.n, c.s);
        if (tapping(c)) tap("moe.rl", c.layer, b.RL, 512 * 4, {512}, 1, c.s);  // (the router logits: tie checks)
      };
      o.weights = [this](int L, std::vector<L2Range>& v) {
        const MoeW& m = W_.blocks[L].m;
        if (c_.world == 2 && patch::on(patch::moe_rsplit)) lw(m.rh[c_.rank], v);  // (decode: the half it reads)
        else lw(m.router, v);
      };
      route_side(o);
      o.pdl = pdl_lin();
      v.push_back(o);
    }
    {
      // (P4805 / P4804 steps: nothing here — moe.pack / moe.route.x run it; P4804 in a P4816 step: moe.route.g)
      POp o = op("moe.route", {b.bRL}, {b.bRID, b.bRW, b.bRWP}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        if (!rsp(c) && !gsp(c) && !side_step_) route_run(c);
      };
      route_side(o);
      v.push_back(o);
    }
    {
      POp o = op("moe.down", {b.bC}, {b.bZ, b.bZT}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const MoeW& m = BW(c.layer).m;
        if (rsp(c) || gsp(c)) lin_forward(m.dh[c.rank], R0(c, b.C, H), b.ZT, c.n, c.s);  // P4804: its 384 columns
        else lin_forward(m.down, R0(c, b.C, H), R0(c, b.Z, kMoeLatent), c.n, c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) {
        const MoeW& m = W_.blocks[L].m;
        if (c_.world == 2 && patch::on(patch::moe_rsplit)) lw(m.dh[c_.rank], v);
        else lw(m.down, v);
      };
      route_side(o);
      o.pdl = pdl_lin();
      v.push_back(o);
    }
    {
      // P4804 in a P4816 step (gsp): this rank's router / latent halves into their places of RL / Z (moe_rx_own; P4945:
      // its candidate record at bytes [rank · 64, + 64) of RL's row, moe_cand_own) and both ranks' gathered in place —
      // one row all-gather of two pieces (1 KiB or 64 B, + 768 B a row a rank: Mistral 5 Flash's P4862 moe.rx; the
      // mixer's collective, P4804's carrier elsewhere, comes after the experts there). No buffers declared, nothing in
      // any other step (decode plans only: dec_only); its readers are on the main chain after it (moe.route.g, the
      // experts forked after that)
      POp o = op("moe.rx", {}, {}, Rows::kHeads);
      o.run = [=](const PCtx& c) {
        if (!gsp(c)) return;
        Bufs& b = *b_;
        if (lat_gc_)
          moe_cand_own(b.RLT, kExpH, BW(c.layer).m.bias, b.ZT, c.rank, c.n, reinterpret_cast<uint8_t*>(b.RL),
                       long(kMoeExperts) * 4, b.Z, kMoeLatent, c.s);
        else moe_rx_own(b.RLT, b.ZT, c.rank, c.n, b.RL, kMoeExperts, b.Z, kMoeLatent, c.s);
      };
      o.coll.kind = PColl::kCustom, o.coll.dec_only = true, o.coll.need = patch::moe_lat_mix;
      o.coll.custom = [this, gsp](const PCtx& c, PComm& cm, bool async) -> int {
        if (!gsp(c)) return -1;
        Bufs& b = *b_;
        AgPiece pc[2];
        uint8_t* rb = reinterpret_cast<uint8_t*>(b.RL);
        const long lr = long(kMoeExperts) * 4, lz = long(kMoeLatent) * 2;
        if (lat_gc_) pc[0] = AgPiece{rb + c.rank * kRcRec, rb, lr, lr, 0, kRcRec, kRcRec};
        else pc[0] = AgPiece{b.RL + c.rank * kExpH, b.RL, lr, lr, 0, long(kExpH) * 4, kExpH * 4};
        pc[1] = AgPiece{b.Z + c.rank * kLatH, b.Z, lz, lz, 0, long(kLatH) * 2, kLatH * 2};
        return cm.gather_rows(pc, 2, c.n, c.s, async);
      };
      v.push_back(o);
    }
    {
      // … and the route of the gathered halves (moe_route on RL; P4945: moe_route_crec on the records). It names LRT
      // only — the moved experts' fork point (their one declared read: this op comes after every routing op on main);
      // in any other step nothing
      POp o = op("moe.route.g", {}, {b.bLRT}, Rows::kHeads);
      o.run = [=](const PCtx& c) {
        if (!gsp(c)) return;
        Bufs& b = *b_;
        const float* bias = BW(c.layer).m.bias;
        if (lat_gc_)
          moe_route_crec(reinterpret_cast<const uint8_t*>(b.RL), long(kMoeExperts) * 4, bias, c.n, b.RID, b.RW, c.s);
        else moe_route(b.RL, kMoeExperts, bias, c.n, b.RID, b.RW, c.s);
      };
      v.push_back(o);
    }
    {
      // P4816 moe_lat_mix (lat): the routed experts right after the routing (Mistral 5 Flash's P4930 / P4949; its
      // inputs Z, ids, w are the block start's) — their latent partial into the collective that carries it: TP2 a GDP
      // block's latent rows after U's (ar.mix / gdp.wo's all-reduce), a DSA block's RP slot (dsa.ux's gather); world 1
      // RP (the latent itself). The base moe.experts skips such steps. P4817: on side stream 1, beside the mixer —
      // forked after the routing: it names LRT alone, moe.route.g's (on main after moe.router, moe.route, moe.down and
      // moe.rx — their Z, ids and w), no row buffer: a prompt lanes plan's SP gathers of Z / RWP keep their joins at
      // the base experts (a reader of Z / RWP here would join them before the mixer's lanes) — joined before the
      // collective (ar.mix / dsa.ux name LAT) or, world 1, at the base latent norm (moe.norm names LAT): nothing on
      // main or the other side streams between writes Z, RID, RW, the experts' scratch or the partial's place, nor
      // reads the place. Its kernels (kernels/expert lat_a8) never trigger their dependents early: the programmatic
      // collective kernel after the join reads the partial after its full completion (no Sides::cut). Every other step:
      // a call that does nothing
      POp o = op("moe.experts", {b.bLRT}, {b.bLAT}, Rows::kHeads);
      o.side = true, o.stream = 1, o.side_rows = solo ? kDecMaxRows : kWsplitRows, o.gate = patch::moe_lat_side;
      o.run = [=](const PCtx& c) {
        if (!lat(c)) return;
        Bufs& b = *b_;
        const BlockW& B = BW(c.layer);
        bf16* part = R0(c, b.RP, kMoeLatent);
        int ld = kMoeLatent;
        if (!solo && B.dsa) part = R0(c, b.RP, 2 * kMoeLatent) + c.rank * kMoeLatent, ld = 2 * kMoeLatent;
        else if (!solo) part = lrow(c);
        moe_experts(B.m.ex, msc_, R0(c, b.Z, kMoeLatent), kMoeLatent, R0(c, b.RID, kMoeTopK), R0(c, b.RW, kMoeTopK),
                    c.n, part, ld, c.s);
        if (ecount_) moe_count_used(B.m.ex, msc_, ecnt_ + 2 * c.layer, c.s);  // (tests: expert_count)
      };
      v.push_back(o);
    }
  };
  // P4816 (lat2: TP2) after the mixer's write: the latent norm of the summed latent (a GDP block: the latent rows the
  // mixer's all-reduce summed; a DSA block: the two gathered slots, added as the all-reduce adds) — its kernel also
  // writes −0.0 into the peer's half of the FFN region's up halves — and this rank's half of the up into its own half
  // (model/rows.h view: the whole's columns). They declare no buffers: they run only in such steps, on the main stream
  // in the table's order (no side op touches U's latent rows, RP, RN or SF: P4806's indexer ops are joined before,
  // P4807's sh.w1 writes H1); in every other plan a call that does nothing. The base moe.norm / moe.up skip such steps
  auto lat_up = [&](std::vector<POp>& v) {
    {
      POp o = op("moe.norm", {}, {}, Rows::kHeads);
      o.run = [=](const PCtx& c) {
        if (!lat2(c)) return;
        Bufs& b = *b_;
        const BlockW& B = BW(c.layer);
        const bf16* l = B.dsa ? R0(c, b.RP, 2 * kMoeLatent) : lrow(c);
        const int ld = B.dsa ? 2 * kMoeLatent : kMoeLatent;
        moe_latent_norm_x(l, ld, B.dsa ? l + kMoeLatent : nullptr, ld, B.m.lnorm, c.n, R0(c, b.RN, kMoeLatent),
                          kMoeLatent, uph(c, 1 - c.rank), kHh, kHh, c.s);
      };
      v.push_back(o);
    }
    {
      POp o = op("moe.up", {}, {}, Rows::kHeads);
      o.run = [=](const PCtx& c) {
        if (!lat2(c)) return;
        Bufs& b = *b_;
        lin_forward(BW(c.layer).m.uh[c.rank], R0(c, b.RN, kMoeLatent), uph(c, c.rank), c.n, c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) {
        if (c_.world == 2 && lat_on()) lw(W_.blocks[L].m.uh[c_.rank], v);  // (decode plans: the half it reads)
      };
      v.push_back(o);
    }
  };
  auto moe_ops = [&](std::vector<POp>& v) {
    lat_up(v);
    {
      // the rank's half of every expert's hidden over all rows of the step (the experts' weights read once a chunk) →
      // a partial latent, all-reduced bf16 (P4670: written into SF's latent columns, its all-reduce off — the shared
      // w2's carries it)
      // (reads ids / w as RWP: an SP step takes every row back from it into RID / RW first; otherwise RID / RW as
      // the route wrote them)
      POp o = op("moe.experts", {b.bZ, b.bRWP}, {b.bRID, b.bRW, b.bRP, b.bSF}, Rows::kWhole);
      o.run = [=](const PCtx& c) {
        if (lat(c)) return;  // (P4816: ran right after the routing)
        Bufs& b = *b_;
        if (rwp_step_) {
          gather_rows(b.RWP, kRwp, d_iota_ + c.r0, c.n, R0(c, b.RID, kMoeTopK), kMoeTopK * 4, kMoeTopK * 4, c.s);
          gather_rows(b.RWP + 48, kRwp, d_iota_ + c.r0, c.n, R0(c, b.RW, kMoeTopK), kMoeTopK * 4, kMoeTopK * 4, c.s);
        }
        bf16* part = join() ? R0(c, b.SF, kSfJoin) + H : R0(c, b.RP, kMoeLatent);
        // (P4804, a GDP block: z in the rx rows the mixer's all-reduce brought)
        const bool x = rsp(c) && !BW(c.layer).dsa;
        moe_experts(BW(c.layer).m.ex, msc_, x ? rx(c) + kRxZ : R0(c, b.Z, kMoeLatent), x ? rxw() : kMoeLatent,
                    R0(c, b.RID, kMoeTopK), R0(c, b.RW, kMoeTopK), c.n, part, join() ? kSfJoin : kMoeLatent, c.s);
        if (ecount_) moe_count_used(BW(c.layer).m.ex, msc_, ecnt_ + 2 * c.layer, c.s);  // (tests: expert_count)
      };
      o.coll.kind = PColl::kAllReduce, o.coll.buf = b.bRP, o.coll.off = patch::moe_join;
      v.push_back(o);
    }
    mlp_ops(v, true);
    {
      // (P4816: TP2 it ran before the FFN's all-reduce; world 1 the moved experts' latent is RP — LAT: P4817's join)
      POp o = op("moe.norm", {b.bRP, b.bSF, b.bLAT}, {b.bRN}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        if (lat2(c)) return;
        Bufs& b = *b_;
        const bool j = join() && !lat(c);
        const bf16* lp = j ? R0(c, b.SF, kSfJoin) + H : R0(c, b.RP, kMoeLatent);
        const int ld = j ? kSfJoin : kMoeLatent;
        if (tapping(c)) tap("moe.lat", c.layer, lp, kMoeLatent * 2, {kMoeLatent}, 0, c.s, size_t(ld) * 2);
        if (wf_lat_ == c.layer) {  // (P4947: ar.lat wrote RN in its all-reduce's kernel)
          wf_lat_ = -1;
          return;
        }
        moe_latent_norm(lp, ld, BW(c.layer).m.lnorm, c.n, R0(c, b.RN, kMoeLatent), kMoeLatent, c.s);
      };
      v.push_back(o);
    }
    {
      POp o = op("moe.up", {b.bRN}, {b.bRT}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        if (lat2(c)) return;  // (P4816: its half ran before the FFN's all-reduce)
        Bufs& b = *b_;
        lin_forward(BW(c.layer).m.up, R0(c, b.RN, kMoeLatent), R0(c, b.RT, H), c.n, c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) {
        if (!(c_.world == 2 && lat_on())) lw(W_.blocks[L].m.up, v);  // (P4816's decode plans: the early half)
      };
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
      // dsa.qkv with P4671 or P4882 (P4884 dsa_qkv_sp: its gate); P4882 (P4883): the KV rows' pack and the indexer's
      // projections (KVP 528 B, KW 264 B, q8 ‖ wq 528 B gathered instead of the mixer read)
      {"dsa.qkv", patch::dsa_qkv_sp},      {"moe.pack", 0},
      {"dsa.kvp", patch::dsa_qp_step},     {"dsa.qn", patch::dsa_qp_step}, {"dsa.iq", patch::dsa_qp_step},
      {"dsa.ikw", patch::dsa_qp_step},     {"dsa.query", patch::dsa_qp_step}};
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
    else gdp_ops(v, ffn == 'm');
    if (ffn == 'm') v.push_back(moe_route_x());  // (P4804: after the mixer's collective)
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
        if (tree_) {  // P813: the readout into the taps of every row, no context rows (tree_commit writes the kept ones)
          CUDA_CHECK(cudaMemcpy2DAsync(b.TAP + size_t(kDflTaps - 1) * H, size_t(kDflTapsW) * 2, b.HN, size_t(H) * 2,
                                       size_t(H) * 2, size_t(M_), cudaMemcpyDeviceToDevice, c.s));
          return;
        }
        for (const Seg& g : segs_) {
          CUDA_CHECK(cudaMemcpy2DAsync(b.TAP + size_t(g.row) * kDflTapsW + size_t(kDflTaps - 1) * H,
                                       size_t(kDflTapsW) * 2, b.HN + size_t(g.row) * H, size_t(H) * 2, size_t(H) * 2,
                                       size_t(g.n), cudaMemcpyDeviceToDevice, c.s));
          dfl_->d.ctx_dev(b.TAP + size_t(g.row) * kDflTapsW, d_meta_ + g.meta, g.n, c.s, pdl);
        }
      };
      post.push_back(dc);
    }
    // P840 cert_head (a verify with vcert_: model.cc step): the logit rows' INT8 screen and its bound (kernels/cert), then
    // TP2 every rank's per-row maxima gathered (16 B a row) — the head below keeps the tiles that can matter, computes
    // them with its own kernel and −inf elsewhere (or the full head on a fallback). Without vcert_: the rows' gather only
    {
      POp o = op("head.screen", {b.bHN}, {b.bHEAD}, Rows::kWhole);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        if (R_ <= 0) return;
        gather_rows(b.HN, H * 2, d_lr_, R_, b.HR, H * 2, H * 2, c.s);
        if (vcert_) cert_screen(W_.cert, b.HR, R_, solo ? b.LOG : b.LOGH, c.s);
      };
      o.coll.kind = PColl::kCustom, o.coll.reads = {b.bHEAD}, o.coll.writes = {b.bHEAD};
      o.coll.custom = [this](const PCtx& c, PComm& pc, bool async) {
        if (R_ <= 0 || !vcert_) return -1;
        const AgPiece pp{W_.cert.rm, d_crm_, 16, 32, 0, 16, 16};
        return pc.gather_rows(&pp, 1, R_, c.s, async);
      };
      post.push_back(o);
    }
    POp o = op("head.lm", {b.bHN}, {b.bHEAD}, Rows::kWhole);
    o.run = [=](const PCtx& c) {
      Bufs& b = *b_;
      if (R_ <= 0) return;
      float* y = solo ? b.LOG : b.LOGH;
      if (vcert_) {
        cert_pick(W_.cert, solo ? W_.cert.rm : d_crm_, solo ? 1 : 2, d_cw_, R_, y, c.s);
        cert_exact(W_.cert, W_.head, b.HR, R_, y, c.s);
      } else {
        lin_forward_f32(W_.head, b.HR, y, R_, c.s);
      }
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
