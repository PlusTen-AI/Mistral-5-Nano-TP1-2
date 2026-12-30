// dfl_pick.cc — the engine's side of two drafters (patches 3301 dflash2, 3341 dfl_pick): tlwu's DFlash-2 block drafter
// (model/dflash.h, the common dsk library) loaded beside the MTP (model/mtp.h), one drafter a round, the chooser's
// accounting. model.cc / layer.cc hold the call sites only; nothing here runs while dfl_ is null (patch 3301 off — the
// default — or the drafter's files missing). From GLM-5.3-Flash's model/dfl_pick.cc (P3301 / P3309 / P3310, measured
// there 12-12 / 12-13) with the round rule of 12-13 (CLAUDE.md §4 ①–⑤):
//   who drafts   ④ one drafter for the whole round (all MTP or all DFlash2, never mixed): P3341 pick_round — per
//                sequence decayed windows of each drafter's own rounds (tokens emitted, verify rows; PickN), the round
//                given to the drafter with the most expected tokens per table ms of the whole round — draft_init's
//                tables (no clock: the same on both ranks and on every replay): the verify of all its rows + that
//                drafter's forward; another than now only right after its probe and only on evidence: ahead by 2 %
//                plus 1.5 (onto DFlash-2) / 0.5 (back onto the MTP) standard errors of the two estimates (each window's
//                spread with a prior — DFlash-2's tokens a round are heavy-tailed; windows decayed 31/32 a round of their
//                drafter); a reply starts on the MTP (the verified baseline), DFlash-2 probed after 8 rounds and then
//                every 32 … 128 rounds — a probe 4 rounds, longer (≤ 16)
//                only while the probed drafter looks ahead but not yet clearly — and on the MTP early after 2 saturated
//                MTP rounds (P3309's);
//                a sequence's probe due → the whole round probes. Off (with P3301): DFlash2 every round.
//                dfl_force (tests): every round on the given drafter.
//   lengths      ① ③ each drafter's own rule over its own round-cost table: the MTP's model/mtp_len.h (Mtp::lengths,
//                its set_cost table — unchanged), DFlash2's model/dfl_len.h over draft_init's dfl_round_cost (the verify
//                + the block forward); ② both rules are one for every temperature (the drafts' own q probabilities).
//                A stopping time of the drafts: exact for drawn drafts and greedy ones alike.
//   kept current the drafter that does not draft a round still gets the round's rows, so the other can take the
//                sequence at any round: DFlash2's context rows are written in every step (layer.cc draft.ctx: a
//                decode-kind step's every row, a prompt chunk's last 2176 rows a sequence); the MTP's caches take a
//                DFlash2 round's kept rows at the next step (model.cc mtp_before_step: the kept-rows feed, the last row's
//                next token the round's first verify token).
//   counters     SpecTarget::commit → the chooser's round of each sequence (n rows verified, keep = the tokens it
//                emitted); copy rounds and forced rounds are not the chooser's.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>

#include "core/log.h"
#include "core/mem.h"
#include "kernels/glue/glue.h"
#include "model/layer.h"
#include "model/model.h"
#include "model/patches.h"

namespace PLUS_NS {

namespace {
bool readable(const std::string& f) { return !f.empty() && ::access(f.c_str(), R_OK) == 0; }
std::string dir_of(const std::string& f) {
  const size_t s = f.rfind('/');
  return s == std::string::npos ? std::string(".") : f.substr(0, s);
}
}  // namespace

// ---- load ------------------------------------------------------------------------------------------------------------
// Its folder: M5N_DFLASH2 (a file or folder), else /draft (the dev tools' MODELS_DRAFT mount), else beside the checkpoint
// (../NemoChonk-Nano-95B-A7B-DFlash2-tlwu). Every rank must have it (each reads the whole file, quantizes the 4-bit
// matrices the same way and cuts its part): decided with all ranks, else the engine runs with the MTP alone. Hooks: the
// target's BF16 embedding rows (this rank's vocabulary rows + the bf16 all-reduce at world 2: exact) and this rank's
// vocabulary part of the head's fp32 logits (the MTP's draft-only NVFP4 head copy when it was made — read at call time,
// the MTP is made after this — else the target's lm_head) — the drafter runs on the steps' stream between steps.
void Engine::dfl_load() {
  std::string dir;
  const char* f = std::getenv(PLUS_ENV("DFLASH2"));
  if (f && *f) dir = readable(std::string(f) + "/model.safetensors") ? std::string(f) : dir_of(f);
  else if (readable("/draft/model.safetensors")) dir = "/draft";
  else dir = c_.model_dir + "/../NemoChonk-Nano-95B-A7B-DFlash2-tlwu";
  const std::string file = dir + "/model.safetensors";
  const bool have = readable(file) && readable(dir + "/config.json");
  const auto all = all_ranks(*comm_, have ? 1.f : 0.f, s_);
  if (*std::min_element(all.begin(), all.end()) < 0.5) {
    qlog::warn("dflash", "rank %d · DFlash-2 (patch dflash2) asked but %s on %s — the MTP alone", c_.rank,
               have ? "another rank lacks its files" : (dir + "/{model.safetensors,config.json} not readable").c_str(),
               have ? "a rank" : "this rank");
    return;
  }
  const double t0 = mem_available_gib(false);
  dfl_ = std::make_unique<Dflash2>();
  Dflash2::Init in;
  in.file = file, in.rank = c_.rank, in.world = c_.world, in.comm = pc_.get(), in.slots = c_.slots;
  in.ctx_rows = std::max(kDflCtxRows, c_.max_rows);  // (a prompt step of several sequences: each one's tail)
  in.whole_m = patch::on(patch::dfl_whole_m);
  dsk::Hooks hk;
  hk.embed = [this](const int* tok, int B, bf16* out, cudaStream_t s) {
    embed_half(W_.embed, c_.rank * vocab_r_, vocab_r_, kHidden, tok, B, out, s);
    if (c_.world > 1) pc_->all_reduce(out, size_t(B) * kHidden, false, s, false);
  };
  hk.head = [this](const bf16* h, int M, float* out, cudaStream_t s) {
    if (mtp_ && mtp_->head_lr(h, M, out, s)) return;  // P3307: the factor's shortlist (when loaded)
    const Lin* q = mtp_ ? mtp_->head_nvfp4() : nullptr;
    lin_forward_f32(q ? *q : W_.head, h, out, M, s);
  };
  dfl_->load(in, hk, s_);
  CUDA_CHECK(cudaStreamSynchronize(s_));
  {  // its file was read whole: its pages out of the page cache, as weights_done does for the shards (P125 sizes the
     // pool by MemAvailable)
    const int fd = ::open(file.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd >= 0) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED), ::close(fd);
  }
  qlog::ok("dflash", "rank %d · DFlash-2 %s · %d drafts a round, top %d · weights %.2f GiB (linears 4-bit %.2f · convs "
           "%.2f · selector %.2f; %ld subnormal scales) · buffers %.3f GiB · ring %d rows × %zu B · context %s · %s · "
           "MemAvailable %.2f → %.2f GiB", c_.rank, dir.c_str(), dfl_->d.drafts(), kDflTopK, dfl_->d.weight_gib(),
           dfl_->d.part_gib(0), dfl_->d.part_gib(1), dfl_->d.part_gib(2), dfl_->q4_subnormal, dfl_->d.buffer_gib(),
           dfl_->d.ring_rows(), dfl_->d.row_bytes(), dfl_->d.ctx_by_layer() ? "by layer" : "fused",
           patch::on(patch::dfl_pick) ? "the chooser (P3341)" : "every round DFlash2 (P3341 off)", t0,
           mem_available_gib(false));
}

dsk::Switches Engine::dsw() const {
  dsk::Switches w;
  w.graph = patch::on(patch::draft_graph), w.pdl = patch::on(patch::dsp_pdl);
  w.agree = patch::on(patch::draft_agree) && c_.world > 1, w.ctx_pin = patch::on(patch::dsp_ctx_pin);
  // every draft kept with its q probability (greedy ones too, greedy_conf_rows): the round's verify rows come from
  // model/dfl_len.h (SpecTarget::lengths) — one rule for every temperature
  w.lengths = true, w.greedy = true, w.adapt = false;
  w.conf32 = patch::on(patch::dfl_conf32);  // (P3342: a greedy call's q probabilities over the 32 candidates)
  // P813: side candidates from the call's lattice (core/tree.h tree_side) — dfl_len's tree rows pick them (model/tree.cc)
  w.tree = patch::on(patch::spec_tree) ? kTreeSide : 0;
  return w;
}

// the step's context rows (layer.cc draft.ctx): a decode-kind step's every row (one piece — a graph keyed by M bakes
// the same call), a prompt step's last ring_rows() rows of each sequence (a piece each; contiguous ones merged)
void Engine::dfl_segs(const std::vector<int>& pos, const std::vector<int>& slot, const std::vector<int>& ss,
                      bool prefill) {
  segs_.clear();
  std::vector<int> sp, ssl;
  const int B = int(slot.size()), tail = dfl_->d.ring_rows();
  for (int b = 0; b < B; b++) {
    const int n = ss[b + 1] - ss[b], t = prefill ? std::min(n, tail) : n, r0 = ss[b + 1] - t;
    if (!segs_.empty() && segs_.back().row + segs_.back().n == r0) segs_.back().n += t;
    else segs_.push_back(Seg{r0, int(sp.size()), t});
    for (int m = r0; m < ss[b + 1]; m++) sp.push_back(pos[m]), ssl.push_back(slot[b]);
  }
  meta_ = dsk::Drafter::ctx_meta(sp, ssl);
}

// ---- P3341: the drafter of each round ---------------------------------------------------------------------------------
void PickN::reset(int slot) {
  Slot& q = s.at(size_t(slot));
  const Slot o = q;
  q = Slot{};
  q.per = period, q.cur = start;
  q.rounds[0] = o.rounds[0], q.rounds[1] = o.rounds[1], q.probes = o.probes, q.takeovers = o.takeovers;
}

void PickN::probe_start(Slot& q, int d) {
  q.probing = d, q.left = probe, q.pr = 0, q.probes++, q.first = false;
  q.wn[d] *= 0.5, q.wt[d] *= 0.5, q.wq[d] *= 0.5, q.wr[d] *= 0.5;
}

void PickN::round(int slot, int d, int emitted, int rows, bool full) {
  Slot& q = s.at(size_t(slot));
  if (d < 0 || d > 1 || rows < 1) return;
  q.rounds[d]++;
  const double e = emitted;
  q.wn[d] = q.wn[d] * decay + 1.0, q.wt[d] = q.wt[d] * decay + e, q.wq[d] = q.wq[d] * decay + e * e;
  q.wr[d] = q.wr[d] * decay + rows;
  if (q.probing >= 0) {  // (the probe's end: Engine::pick_round, on the evidence)
    if (d == q.probing) q.left--, q.pr++;
    return;
  }
  q.since++, q.last_early++;
  q.full_run = d == 0 && full ? q.full_run + 1 : 0;
  // the other drafter probed after `warm` rounds of a reply, then every `per` (32 … 64: a probe not taken doubles it —
  // core/spec.h SpecPick's schedule, GLM-5.3-Flash P3302) — and on the MTP early after `up` saturated rounds (the whole
  // chain verified, every draft accepted), at most one every per / 4 (P3309's)
  const bool early = q.cur == 0 && q.full_run >= up && q.last_early >= q.per / 4 && q.since >= probe;
  if (q.since >= (q.first ? warm : q.per) || early) {
    probe_start(q, 1 - q.cur);
    if (early) q.last_early = 0;
  }
}

namespace {
// ms of a round of B sequences and R verify rows from a table (R clamped to its rows; B past its rows: the last row's
// B extended by the table's per-sequence step — a guard: the tables cover the slots)
double tab_ms(const DflCost& c, int B, int R) {
  const int W = c.rmax + 1, nb = int(c.ms.size() / size_t(W));
  const int b = std::clamp(B, 1, nb), r = std::clamp(R, 0, c.rmax);
  return double(c.ms[size_t(b - 1) * W + r]);
}
}  // namespace

int Engine::pick_round(const std::vector<SpecSeq*>& q) {
  const int B = int(q.size());
  if (!B) return 0;
  if (dforce_ >= 0) return dforce_;
  if (!patch::on(patch::dfl_pick)) return 1;
  if (!dcost_.on() || !mcost_.on()) return 0;  // (no tables: the MTP — draft_init gives them)
  auto Z = [&](int b) -> PickN::Slot& { return pickn_.s[size_t(q[size_t(b)]->slot)]; };
  // the round's current drafter: the one most of its sequences are on (ties: the MTP)
  int on1 = 0;
  for (int b = 0; b < B; b++) on1 += Z(b).cur;
  const int now = 2 * on1 > B ? 1 : 0;
  // the round with every sequence on drafter d: expected tokens per table ms and its standard error — each sequence's
  // tokens a round from its window (mean, and the variance of that mean: the window's spread over its weight, at least
  // 0.25 a round; a sequence without a window of d: 1 token, 1 row, variance 4), the round's ms from d's table at the
  // windows' rows (no clock: the same on both ranks)
  auto stat = [&](int d, double& eff, double& se) {
    double t = 0, r = 0, v = 0;
    for (int b = 0; b < B; b++) {
      const PickN::Slot& z = Z(b);
      if (z.wn[d] >= 0.5) {
        const double mt = z.wt[d] / z.wn[d], n = z.wn[d];
        t += mt, r += z.wr[d] / n;
        const double vs = std::max(z.wq[d] / n - mt * mt, 0.0);
        v += (n * vs + pickn_.k0 * pickn_.var0[d]) / (n + pickn_.k0) / std::max(n, 1.0);  // (the prior: PickN::var0)
      } else {
        t += 1.0, r += 1.0, v += 4.0 * pickn_.var0[d];
      }
    }
    const double ms = tab_ms(d ? dcost_ : mcost_, B, int(std::lround(r)));
    eff = t / ms, se = std::sqrt(v) / ms;
  };
  // a probe of any sequence → the whole round probes that drafter (one drafter a round); it ends when every probing
  // sequence ran its `probe` rounds and the gap is clear either way (|gap| > z · its error), or at probe_max rounds
  int probe = -1;
  for (int b = 0; b < B; b++)
    if (Z(b).probing >= 0) probe = Z(b).probing;
  bool judged = false;
  if (probe >= 0) {
    bool mins = true;
    int prm = 0;
    for (int b = 0; b < B; b++) {
      PickN::Slot& z = Z(b);
      if (z.probing != probe) pickn_.probe_start(z, probe);
      mins = mins && z.left <= 0, prm = std::max(prm, z.pr);
    }
    if (!mins) return probe;
    double eo, so, en, sn;
    stat(probe, eo, so), stat(1 - probe, en, sn);
    // (it goes on only while the probed drafter looks ahead but not yet clearly so: one that looks behind ends at its
    // `probe` rounds — a probe of the worse drafter costs 4 rounds)
    const double gap = eo - en * (1.0 + pickn_.margin), sd = std::sqrt(so * so + sn * sn);
    if (gap > 0 && !(gap > pickn_.z_to[probe] * sd) && prm < pickn_.probe_max) return probe;
    for (int b = 0; b < B; b++) {
      PickN::Slot& z = Z(b);
      z.probing = -1, z.since = 0, z.full_run = 0, z.judge = true;
    }
    judged = true;
  }
  const int other = 1 - now;
  int best = now;
  // a switch only right after the other drafter's probe (its window just measured) and when it is ahead by the margin
  // plus z standard errors (12-25 r2 – r7: switches on stale or 4-round windows — GLM P3309's — flipped on DFlash-2's
  // heavy-tailed rounds: r7 8K prose c 1 −14 % against the MTP alone)
  bool seen1 = true;
  for (int b = 0; b < B; b++) seen1 = seen1 && Z(b).wn[1] >= 0.5;
  if (judged && (other == 0 || seen1)) {
    double eo, so, en, sn;
    stat(other, eo, so), stat(now, en, sn);
    if (eo - en * (1.0 + pickn_.margin) > pickn_.z_to[other] * std::sqrt(so * so + sn * sn)) best = other;
  }
  for (int b = 0; b < B; b++) {
    PickN::Slot& z = Z(b);
    if (best != z.cur) z.cur = best, z.since = 0, z.full_run = 0, z.per = pickn_.period, z.takeovers++;
    else if (z.judge) z.per = std::min(z.per * 2, pickn_.period_max);  // (a probe whose drafter was not taken)
    z.judge = false;
  }
  return best;
}

// DFlash2's verify rows of a round (model/dfl_len.h over draft_init's dfl table; none: each sequence's stopping rule with
// the round loop's thresholds). Host fp32 on the drafts' q probabilities, which every rank holds alike (P3110: rank 0's)
// — the same lengths on every rank. A decode-kind step holds at most min(logit rows, 128) rows: the longest cut first
std::vector<int> Engine::dfl_len(const std::vector<SpecSeq*>& q) const {
  std::vector<DflLenSeq> v(q.size());
  for (size_t b = 0; b < q.size(); b++) {
    v[b].qp = q[b]->qp.data(), v[b].drafts = int(std::min(q[b]->drafts.size(), q[b]->qp.size()));
    v[b].cap = q[b]->cap, v[b].prob = q[b]->temp > 0.f;
  }
  // (dall_, tests — the rates' measurement: every draft, no table, no rule)
  std::vector<int> n = dall_ ? dfl_lengths(v, DflCost{}, nullptr, nullptr)
                             : dfl_lengths(v, dcost_, spec ? spec->rule.th : nullptr, spec ? spec->rule.thg : nullptr);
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
  // P813: the side and walk rows beside this spine (model/tree.cc; off: none — no round reaches tree_verify)
  if (patch::on(patch::spec_tree) && !dall_) tree_lengths(q, n);
  else for (SpecSeq* s : q) s->side_use.clear(), s->spine_walk = 0;
  return n;
}

// SpecTarget::commit: each sequence's round for the counters and the chooser (n rows verified, keep = the tokens it
// emitted); the slot's drafts in hand are spent
void Engine::dfl_commit(const std::vector<SpecSeq*>& q, const std::vector<int>& n, const std::vector<int>& keep) {
  for (size_t b = 0; b < q.size(); b++) {
    const int sl = q[b]->slot, d = dby_[size_t(sl)];
    const bool forced = dforced_[size_t(sl)];
    dby_[size_t(sl)] = -1, dforced_[size_t(sl)] = 0;
    const int rows = n[b], drafts = rows - 1, kp = keep[b];
    // (a round whose rule verified none of the drafter's drafts is still its round: one token for one row — DFlash-2's
    // table rule can verify none, GLM's drafters always verified one)
    if (d < 0 || rows < 1) continue;
    dcnt_[d] += 1, dcnt_[2 + d] += rows, dcnt_[4 + d] += kp;
    const int full = d ? kDflDrafts : c_.ndraft;
    if (!forced && dforce_ < 0) pickn_.round(sl, d, kp, rows, kp == rows && drafts >= full);
  }
}

void Engine::dfl_force(int f) {
  if (!dfl_) qlog::fail("dflash", "dfl_force: one drafter is loaded (patch dflash2 off, or its files missing)");
  if (f < -1 || f > 1) qlog::fail("dflash", "dfl_force %d (−1 the chooser, 0 the MTP, 1 DFlash2)", f);
  dforce_ = f;
}

std::map<std::string, double> Engine::pick_stats(bool reset) {
  std::map<std::string, double> m;
  if (!dfl_) return m;
  long probes = 0, takeovers = 0;
  for (const PickN::Slot& z : pickn_.s) probes += z.probes, takeovers += z.takeovers;
  m["pick_rounds_mtp"] = dcnt_[0], m["pick_rounds_dflash"] = dcnt_[1];
  m["pick_rows_mtp"] = dcnt_[2], m["pick_rows_dflash"] = dcnt_[3];
  m["pick_tokens_mtp"] = dcnt_[4], m["pick_tokens_dflash"] = dcnt_[5];
  m["pick_probes"] = double(probes), m["pick_takeovers"] = double(takeovers);
  if (reset) {
    for (double& x : dcnt_) x = 0;
    for (PickN::Slot& z : pickn_.s) z.probes = 0, z.takeovers = 0;
  }
  return m;
}

int Engine::pick_first() const { return dforce_ >= 0 ? dforce_ : !patch::on(patch::dfl_pick) ? 1 : pickn_.start; }

void Engine::pick_begin(int slot) {
  if (!dfl_ || slot < 0 || slot >= c_.slots) return;
  pickn_.reset(slot);
  dby_[size_t(slot)] = -1, dforced_[size_t(slot)] = 0;
}

const bf16* Engine::dfl_taps() const { return dfl_ && b_ ? b_->TAP : nullptr; }

void Engine::copy_round(int slot) {
  if (dfl_ && slot >= 0 && slot < c_.slots) dby_[size_t(slot)] = -1, dforced_[size_t(slot)] = 0;
}

}  // namespace PLUS_NS
