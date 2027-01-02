// engine.cpp — binding of the whole Mistral 5 Nano engine (engine/src), iface 1 (docs/iface.md): init(cfg), step
// (logits copied out), fill, verify / commit, reset, taps — and the server's calls: run (a step whose last row of each
// sequence is sampled on the GPU; kernels/sample), penalty state per slot, the speculative round loop (core/spec with
// the model's target; the drafter model/mtp when the build has it), the vision tower's feed, the memory calls. Built by
// tests/ext.py (family "engine": every source under src/). Every rank makes the same calls (tools/tp2.sh runs both; the
// server mirrors rank 0's). cfg.world 2 (the pair) or 1 (one GPU: the table's --world 1, EngineCfg::world).
// Kinds → kernels (docs/iface.md §1.3): PROMPT, LAST, INJECT → the prefill kernels (any rows; several sequences too:
// server.prefill_pack — the table is by kind only, so each row gets the bits of its sequence alone); DECODE → the
// decode kernels; VERIFY → the decode kernels with the GDP verify records (commit() keeps a prefix).
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "core/log.h"
#include "core/mem.h"
#include "core/names.h"
#include "core/spec.h"
#include "core/stage.h"
#include "kernels/sample/sample.h"
#include "model/model.h"
#include "model/patches.h"
#include "disk_bind.h"
#include "iface_bind.h"
#include "lp_bind.h"
#include "spec_bind.h"

using namespace PLUS_NS;

namespace {
std::unique_ptr<Engine> g_e;
std::unique_ptr<Spec> g_spec;
SpecTarget g_tg;
std::map<int, SpecSeq> g_sq;  // per slot
// slots whose spec_begin(draft false) left their first drafts to spec_draft (server.prefill_gather_ms)
std::set<int> g_first;
spb::Pens g_pen;
spb::Samp g_s;
const float* g_last_verify = nullptr;
int g_last_verify_rows = 0;
int g_ndraft = 0;  // drafts a round (0: no drafter)
// P808 tool_grammar (iface *opt* spec_mask): run()'s masks — run draws with spb::Samp, not core/spec, so the binding
// keeps each slot's first mask row for its next run() and puts it on that row itself (kernels/sample allow_rows);
// spec_begin / spec_round / spec_copy use core/spec's copy (Spec::gm_set). Whichever draw comes first uses it and
// clears the other. The device block: rows [logit_rows] ints + masks [logit_rows][W] words, made at the first use.
std::map<int, std::vector<uint32_t>> g_rmask;
int* g_rm_dev = nullptr;
constexpr int kMaskW = (kVocab + 31) / 32;
torch::Tensor rows_out(const float* lg, int R) { return spb::rows_out(lg, R, kVocab, g_e->stream()); }
// *opt* logit_bias / tok_lp / tok_lp_out (docs/iface.md §1.2; lp_bind.h, kernels/lp/tok_lp.h): each draw call's
// records of the tokens it drew for the asking slots (the engine's kept raw rows of the last step)
lpb::Glp g_glp;
LpOut glp_rec(const std::vector<int>& rows, const std::vector<int>& t, int top) { return g_e->tok_lp_rows(rows, t, top); }

bool off_word(const std::string& v) { return v.empty() || v == "off" || v == "False" || v == "false" || v == "0"; }
template <class T, class F>
T num(const ifb::Cfg& k, const char* key, T def, F parse) {
  const std::string v = k.get(key);
  if (v.empty() || v == "None") return def;
  try {
    return parse(v);
  } catch (...) {
    qlog::fail("init", "cfg.extra %s = \"%s\"", key, v.c_str());
  }
}

// iface 1 init(cfg) → facts. cfg.draft: {kind "mtp", n ≤ 3} — the drafter is made here (its caches with the target's);
// None: no drafter. cfg.extra: graph_cap, idx_ws_mib (server/model.py init_extra), the server's memory floors.
py::dict init(const py::dict& cfg) {
  const ifb::Cfg k = ifb::read_cfg(cfg);
  if (k.world != 1 && k.world != 2)
    qlog::fail("init", "world %d: Mistral 5 Nano's engine runs on 2 ranks or 1 GPU (server/model.py WORLDS)", k.world);
  if (k.draft && k.draft_kind != "mtp") qlog::fail("init", "drafter %s (this engine: mtp)", k.draft_kind.c_str());
  if (!off_word(k.get("prefill_8bit", "off")))
    qlog::fail("init", "prefill_8bit \"%s\": no 8-bit prompt chunks in this engine (server/model.py PREFILL_8BIT)",
               k.get("prefill_8bit").c_str());
  if (!off_word(k.get("prefill_attn_fp8", "False")))
    qlog::fail("init", "prefill_attn_fp8: no FP8 prompt attention in this engine (server/model.py PREFILL_ATTN_FP8)");
  EngineCfg c;
  c.model_dir = k.model, c.table = k.table, c.world = k.world, c.rank = k.rank, c.head_ip = k.head_ip, c.port = k.port;
  c.slots = k.slots, c.ctx = k.ctx, c.max_rows = k.max_rows, c.logit_rows = std::max(k.logit_rows, k.slots);
  // (cfg.draft.n: the most drafts a round of any drafter — 15 with P3301's DFlash-2 block; the MTP's chain ≤ 3)
  c.mtp = k.draft, c.ndraft = k.draft ? std::min(k.draft_n, kMtpDrafts) : kMtpDrafts;
  c.graph_cap = std::max(32, num<int>(k, "graph_cap", 128, [](const std::string& v) { return std::stoi(v); }));
  c.idx_ws_mib = num<size_t>(k, "idx_ws_mib", size_t(512), [](const std::string& v) { return std::stoul(v); });
  const auto gib = [](const std::string& v) { return std::stod(v); };
  c.mem_hard_gib = num<double>(k, "memory_hard_floor_gib", 0.0, gib);
  c.mem_rank0_gib = num<double>(k, "memory_rank0_gib", 0.0, gib);
  c.mem_dip_gib = num<double>(k, "memory_dip_gib", 0.0, gib);
  {
    py::gil_scoped_release nogil;
    g_e = std::make_unique<Engine>(c);
    g_s.init(g_e->cfg().logit_rows);
    g_pen.init(k.slots, kVocab);
  }
  // (P3301, both drafters: the longer one's — the DFlash-2 block's 15)
  g_ndraft = g_e->has_drafter() ? g_e->max_drafts() : 0;
  return ifb::facts(k.world, kVocab, kMaxSeqRows, g_ndraft);
}
void engine_close() {
  dkb::shutdown();  // ([prefix]: its threads and pinned buffers before the engine)
  if (g_e) cudaStreamSynchronize(g_e->stream());
  g_sq.clear(), g_first.clear(), g_glp = lpb::Glp{};
  g_spec.reset();
  g_s.free_all(), g_pen.free_all();
  g_rmask.clear();
  if (g_rm_dev) cudaFree(g_rm_dev), g_rm_dev = nullptr;
  g_e.reset();
}

void slot_reset(int s) {
  g_sq.erase(s), g_first.erase(s), g_e->reset(s);
  g_glp.drop(s);  // (logit_bias / tok_lp: reset clears them — the engine's side in reset)
  g_rmask.erase(s);
  if (g_spec) g_spec->gm_set(s, nullptr, 0);  // (P808: no mask outlives the slot's sequence)
}

bool pf_kind(int kind) { return kind == kPrompt || kind == kLast || kind == kInject; }
torch::Tensor step(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                   const std::vector<int>& ss, bool all_logits, const std::vector<int>& rows,
                   const std::vector<int>& next) {
  ifb::check_kind(kind, ifb::kStepKinds, "step");
  g_e->next_after = next;
  const float* lg = g_e->step(ids, pos, slot, ss, all_logits, rows, pf_kind(kind), kind == kVerify);
  return rows_out(lg, g_e->logit_rows_last());
}
void fill(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
          const std::vector<int>& ss, const std::vector<int>& next) {
  ifb::check_kind(kind, ifb::kFillKinds, "fill");
  g_e->next_after = next;
  g_e->step(ids, pos, slot, ss, false, {}, true, false);
  CUDA_CHECK(cudaStreamSynchronize(g_e->stream()));
}
// *opt* server.checkpoint_inside (docs/iface.md): fill of one sequence (PROMPT) that also saves its state at `at`
// rounded down to kCiAlign (64), inside its rows, into checkpoint buffer id (Engine::ckpt_inside) → the position saved,
// or −1 (buffer id empty — also when the fill throws, e.g. KV pool full: the server's books count it free)
long fill_ckpt(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
               const std::vector<int>& ss, const std::vector<int>& nxt, long at, int id) {
  ifb::check_kind(kind, ifb::kFillKinds, "fill_ckpt");
  g_e->ckpt_inside(slot.size() == 1 && kind == kPrompt ? slot[0] : -1, at, id);
  try {
    fill(kind, ids, pos, slot, ss, nxt);
  } catch (...) {
    g_e->ckpt_inside(-1, 0, -1);  // (a throw before the step: no request left for a later one)
    g_e->ckpt_drop(id);
    throw;
  }
  return g_e->ckpt_inside_done();
}
// *opt* server.checkpoint_inside + draft rounds (docs/iface.md last_ckpts; Mistral 5 Flash's form): a prompt's LAST
// step of one sequence (step(kind, …, false, {}): the last row's logits kept for spec_begin) that also saves its state
// at each point of `at` (ascending, each rounded down to kCiAlign 64, inside its rows) into checkpoint buffer id[i] —
// Engine::ckpt_inside_n, the same split as fill_ckpt's at every point (a LAST step is prefill-kind: the same rows and
// bytes; the GDP state at a point can only be copied while the step passes it — no ckpt_save_at) → each position
// saved, or −1 (that buffer empty — every buffer when the step throws)
std::vector<long> last_ckpts(int kind, const std::vector<int>& ids, const std::vector<int>& pos,
                             const std::vector<int>& slot, const std::vector<int>& ss, const std::vector<long>& at,
                             const std::vector<int>& id) {
  ifb::check_kind(kind, ifb::kStepKinds, "last_ckpts");
  if (at.size() != id.size() || at.size() > size_t(kCiMax))
    qlog::fail("last_ckpts", "%zu points, %zu buffers (at most %d)", at.size(), id.size(), kCiMax);
  g_e->ckpt_inside_n(slot.size() == 1 && kind == kLast ? slot[0] : -1, at, id);
  try {
    step(kind, ids, pos, slot, ss, false, {}, {});  // (the scheduler's plain LAST step, as called without saves)
  } catch (...) {
    g_e->ckpt_inside(-1, 0, -1);  // (a throw before the step took them: no request left for a later one)
    for (int k : id) g_e->ckpt_drop(k);
    throw;
  }
  return g_e->ckpt_inside_done_n(at.size());
}
// P808: the pending run masks of these rows' slots onto their rows of lg [B][kVocab] (every other logit −inf; the
// penalties after it leave −inf as it is), each used once
void run_masks(float* lg, const std::vector<int>& slot, cudaStream_t s) {
  std::vector<int> rows;
  std::vector<uint32_t> m;
  for (int b = 0; b < int(slot.size()); b++) {
    auto it = g_rmask.find(slot[b]);
    if (it == g_rmask.end()) continue;
    rows.push_back(b);
    m.insert(m.end(), it->second.begin(), it->second.end());
    g_rmask.erase(it);
    if (g_spec) g_spec->gm_set(slot[b], nullptr, 0);
  }
  if (rows.empty()) return;
  const int cap = g_e->cfg().logit_rows;
  if (int(rows.size()) > cap) qlog::fail("run", "%zu masked rows > %d", rows.size(), cap);
  if (!g_rm_dev) CUDA_CHECK(cudaMalloc(&g_rm_dev, size_t(cap) * (1 + size_t(kMaskW)) * 4));
  uint32_t* dm = reinterpret_cast<uint32_t*>(g_rm_dev + cap);
  CUDA_CHECK(cudaMemcpyAsync(g_rm_dev, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(dm, m.data(), m.size() * 4, cudaMemcpyHostToDevice, s));
  allow_rows(lg, kVocab, kVocab, int(rows.size()), g_rm_dev, dm, kMaskW, s);
  CUDA_CHECK(cudaStreamSynchronize(s));  // (the host vectors go out of scope)
}
void draft_make();
// iface *opt* spec_mask(slot, mask): the slot's next draw only among the ids whose bit is set (rows of ⌈vocab / 32⌉
// little-endian uint32 words; b"" clears) — core/spec gm_set for spec_begin / spec_round / spec_copy, the first row
// kept here for run()
void spec_mask(int s, const std::string& v) {
  if (v.size() % (4 * size_t(kMaskW))) qlog::fail("spec_mask", "%zu bytes: not rows of %d words", v.size(), kMaskW);
  if (v.empty()) {
    g_rmask.erase(s);
  } else {
    std::vector<uint32_t>& r = g_rmask[s];
    r.resize(kMaskW);
    std::memcpy(r.data(), v.data(), size_t(kMaskW) * 4);
  }
  if (!g_spec && g_ndraft && !v.empty()) draft_make();
  if (g_spec) g_spec->gm_set(s, v.empty() ? nullptr : v.data(), v.size());
}
void rmask_drop(const std::vector<int>& slots) {  // (core/spec's draw used its own copy)
  for (int s : slots) g_rmask.erase(s);
}
std::vector<int> run(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                     const std::vector<int>& ss, const std::vector<double>& temp, const std::vector<int>& top_k,
                     const std::vector<double>& top_p, const std::vector<double>& min_p,
                     const std::vector<int64_t>& seed, const std::vector<int64_t>& ctr, const std::vector<double>& rep,
                     const std::vector<double>& freq, const std::vector<double>& pres) {
  ifb::check_kind(kind, ifb::kRunKinds, "run");
  const int B = int(slot.size());
  if (B > g_s.cap) qlog::fail("run", "%d sequences > %d", B, g_s.cap);
  cudaStream_t s = g_e->stream();
  float* lg = const_cast<float*>(g_e->step(ids, pos, slot, ss, false, {}, pf_kind(kind), false));
  const bool pen = g_s.put(g_pen, slot, temp, top_k, top_p, min_p, seed, ctr, rep, freq, pres, s);
  if (!g_rmask.empty()) run_masks(lg, slot, s);  // P808 (no mask pending: nothing here)
  std::vector<int> t = g_s.draw(lg, B, kVocab, pen, s);
  if (g_glp.on()) {  // (*opt* tok_lp: sequence b's token from logit row b)
    std::vector<std::vector<int>> lr(static_cast<size_t>(B)), tk(static_cast<size_t>(B));
    for (int b = 0; b < B; b++) lr[size_t(b)] = {b}, tk[size_t(b)] = {t[size_t(b)]};
    g_glp.after(glp_rec, slot, lr, tk);
  }
  return t;
}
void pen_begin(int slot, const std::vector<int>& prompt) { g_pen.begin(slot, prompt, g_e->stream()); }
void pen_add(int slot, const std::vector<int>& toks) { g_pen.add(slot, toks, g_e->stream()); }

// ---- speculative rounds (core/spec + the model's target) --------------------------------------------------------
void draft_make() {
  const EngineCfg& c = g_e->cfg();
  // (Spec's ndraft = the q rows' stride a slot: the longer drafter's when both are loaded — P3301)
  g_spec = std::make_unique<Spec>(c.slots, c.logit_rows, std::max(1, g_e->max_drafts()), kVocab, g_e->stream(), c.world);
  g_spec->agree = patch::on(patch::spec_agree);  // P816: rank 0's verify counts / drafts on every rank
  g_e->spec = g_spec.get();
  g_spec->cert = patch::on(patch::cert_head);  // P840: the rounds' windows for the certified head (core/spec.h)
  g_tg = g_e->target();
  auto verify = g_tg.verify;
  g_tg.verify = [verify](const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& sl,
                         const std::vector<int>& ss, bool copy) {
    const float* lg = verify(ids, pos, sl, ss, copy);
    g_last_verify = lg, g_last_verify_rows = int(ids.size());
    return lg;
  };
}
std::vector<SpecSeq*> seqs_of(const std::vector<int>& slots) { return spb::seqs_of(g_sq, slots); }
int spec_begin(int slot, double temp, int64_t seed, int lrow, int top_k, double top_p, double min_p, double rep,
               double freq, double pres, bool draft) {
  if (!g_spec) draft_make();
  g_first.erase(slot);
  SpecSeq q = spb::seq_of(g_pen, slot, temp, seed, top_k, top_p, min_p, rep, freq, pres, "spec");
  q.pos = int(g_e->history(slot));
  g_sq[slot] = q;
  SpecSeq& r = g_sq[slot];
  if (lrow < 0 || lrow >= g_e->logit_rows_last()) qlog::fail("spec", "logit row %d of %d", lrow, g_e->logit_rows_last());
  float* row = const_cast<float*>(g_e->step_logits()) + size_t(lrow) * kVocab;
  const int tok = g_spec->first(r, row);
  g_glp.after(glp_rec, {slot}, {{lrow}}, {{tok}});  // (*opt* tok_lp: the first token's record)
  rmask_drop({slot});
  r.src_ok = true;
  g_e->pick_begin(slot);  // (P3301: a new reply — the chooser's windows start over; nothing with one drafter)
  if (draft) g_e->draft_held({&r});
  else g_first.insert(slot);
  return tok;
}
void spec_draft(const std::vector<int>& slots) {
  if (!g_spec) draft_make();
  std::vector<SpecSeq*> kept, held;
  for (SpecSeq* q : seqs_of(slots)) (g_first.erase(q->slot) ? held : kept).push_back(q);
  if (!kept.empty()) g_tg.draft(kept);
  for (SpecSeq* q : held) g_e->draft_held({q});
}
std::vector<std::vector<int>> spec_round(const std::vector<int>& slots, bool draft_next, const std::vector<int>& caps) {
  if (!g_spec) draft_make();
  auto v = spb::round_seqs(g_sq, slots, caps, spb::kCapsSet);
  rmask_drop(slots);
  auto out = g_spec->round(g_tg, v, draft_next, false, 0.f);
  g_glp.round(glp_rec, *g_spec, v, out);  // (*opt* tok_lp: each emitted token's verify row)
  return out;
}
// *opt* decode.copy_shared (P168 copy drafts in shared rounds; docs/iface.md — ERNIE / Qwen3.8's form): spec_round with
// copies[i] (not empty) verified in place of sequence i's drafts — under the round's accept as a one-token draft (a
// one-hot q: greedy sequences keep plain decoding's tokens, sampled ones its distribution), no q probabilities (the
// verify lengths, model/mtp_len.h — the copy is no drafter's round (Engine::copy_round), take a copy whole, ≤ cap − 1, its rows counted in the round), ≤ kMaxSeqRows − 1
// of them (a sequence's verify rows); every sequence's next drafts as spec_round makes them
std::vector<std::vector<int>> spec_round_copy(const std::vector<int>& slots, bool draft_next, const std::vector<int>& caps,
                                              const std::vector<std::vector<int>>& copies) {
  if (!patch::on(patch::copy_draft)) qlog::fail("spec", "spec_round_copy with P168 copy_draft off");
  if (copies.size() != slots.size()) qlog::fail("spec", "spec_round_copy: %zu copies for %zu slots", copies.size(), slots.size());
  if (!g_spec) draft_make();
  auto v = seqs_of(slots);
  long rows = 0;
  for (size_t i = 0; i < v.size(); i++) {
    SpecSeq& q = *v[i];
    if (!copies[i].empty()) {
      const int k = int(copies[i].size());
      if (g_spec->gm_on(q.slot)) qlog::fail("spec", "spec_round_copy: slot %d is constrained (P808)", q.slot);
      if (k > kMaxSeqRows - 1 || (i < caps.size() && caps[i] > 0 && k > caps[i] - 1) || q.pos + k >= g_e->cfg().ctx)
        qlog::fail("spec", "spec_round_copy: slot %d: %d copied tokens (cap %d, ≤ %d, position %d of %d)", q.slot, k,
                   i < caps.size() ? caps[i] : 0, kMaxSeqRows - 1, q.pos, g_e->cfg().ctx);
      q.drafts = copies[i], q.conf.clear(), q.qp.clear(), q.src_ok = true;
      g_spec->qd.at(q.slot) = Spec::QDraw{};  // (one-hot q: not drawn)
      g_e->copy_round(q.slot);  // (P3301: the copy's tokens are no drafter's round)
    }
    rows += 1 + long(q.drafts.size());
  }
  if (rows > g_e->cfg().logit_rows) qlog::fail("spec", "spec_round_copy: %ld rows > logit_rows %d", rows, g_e->cfg().logit_rows);
  return spec_round(slots, draft_next, caps);
}
std::map<std::string, double> spec_stats(bool reset) {
  if (!g_spec) return {};
  const SpecStats s = g_spec->stats;
  if (reset) g_spec->stats = SpecStats{};
  std::map<std::string, double> m = {
      {"ms_verify", s.ms_verify}, {"ms_accept", s.ms_accept}, {"ms_commit", s.ms_commit}, {"ms_draft", s.ms_draft},
      {"rounds", double(s.rounds)}, {"seqs", double(s.seqs)}, {"rows", double(s.rows)},
      {"verified", double(s.verified)}, {"accepted", double(s.accepted)}, {"emitted", double(s.emitted)},
      {"tree_seqs", double(s.tree_seqs)}, {"side_rows", double(s.side_rows)}, {"side_kept", double(s.side_kept)}};
  // P3301: the sequence-rounds, rows and tokens by drafter, the chooser's probes (conc_prof's [pick] line)
  for (const auto& [k, v] : g_e->pick_stats(reset)) m[k] = v;
  return m;
}
// iface 1 draft_init(kind, args) → facts: kind must be the drafter init made. args (server/model.py draft_args, the
// same on every rank): round_cost (ms of a round by B sequences and R verify rows, flattened [B][rmax + 1]) + rmax +
// rate (r_1 … the conditional acceptance rates) → Mtp::set_cost (the round's verify lengths: model/mtp_len.h; none:
// every drafted draft), th (P684's thresholds of drafts 2 …, P809's greedy ones the same — one rule for every
// temperature; XX_SPEC_TH / XX_SPEC_THG override as before).
py::dict draft_init(const std::string& kind, const py::dict& args) {
  if (!g_e->cfg().mtp) qlog::fail("draft_init", "no drafter: init's cfg.draft was None");
  if (kind != "mtp") qlog::fail("draft_init", "drafter %s (this engine: mtp)", kind.c_str());
  MtpCost c;
  if (args.contains("round_cost")) {
    c.ms = args["round_cost"].cast<std::vector<float>>();
    c.rmax = args["rmax"].cast<int>();
    const auto r = args["rate"].cast<std::vector<float>>();
    if (r.empty() || r.size() > size_t(kMtpLenMax)) qlog::fail("draft_init", "rate: %zu values (1 … %d)", r.size(), kMtpLenMax);
    for (int j = 1; j <= kMtpLenMax; j++) c.rate[j] = r[size_t(std::min<int>(j, int(r.size())) - 1)];  // (the last repeated)
    if (c.rmax < 1 || c.ms.empty() || c.ms.size() % size_t(c.rmax + 1))  // (B = 1 … its rows; more: every draft)
      qlog::fail("draft_init", "round_cost: %zu values, not B rows of rmax %d + 1", c.ms.size(), c.rmax);
  }
  const std::vector<double> th = args.contains("th") ? args["th"].cast<std::vector<double>>() : std::vector<double>{};
  // P3301 (both drafters): dfl_round_cost (a DFlash-2 round's ms: the verify + the block, flattened [B][dfl_rmax + 1])
  // + dfl_rmax + dfl_rate (r_1 … r_15) → model/dfl_len.h; pick_mtp_cost (an MTP round's ms on the same verify points,
  // [B][dfl_rmax + 1]) → the chooser's (P3341). None: DFlash-2 rounds by each sequence's stopping rule, the chooser
  // keeps the MTP
  DflCost dc, mc;
  if (g_e->both() && args.contains("dfl_round_cost")) {
    dc.ms = args["dfl_round_cost"].cast<std::vector<float>>();
    dc.rmax = args["dfl_rmax"].cast<int>();
    const auto r = args["dfl_rate"].cast<std::vector<float>>();
    if (r.empty() || r.size() > size_t(kDflLenMax)) qlog::fail("draft_init", "dfl_rate: %zu values (1 … %d)", r.size(), kDflLenMax);
    for (int j = 1; j <= kDflLenMax; j++) dc.rate[j] = r[size_t(std::min<int>(j, int(r.size())) - 1)];
    if (dc.rmax < 1 || dc.ms.empty() || dc.ms.size() % size_t(dc.rmax + 1))
      qlog::fail("draft_init", "dfl_round_cost: %zu values, not B rows of dfl_rmax %d + 1", dc.ms.size(), dc.rmax);
    if (args.contains("pick_mtp_cost")) {
      mc.ms = args["pick_mtp_cost"].cast<std::vector<float>>(), mc.rmax = dc.rmax;
      if (mc.ms.size() != dc.ms.size()) qlog::fail("draft_init", "pick_mtp_cost: %zu values (dfl_round_cost's %zu)",
                                                    mc.ms.size(), dc.ms.size());
    }
  }
  // (tests — the rates' measurement: every DFlash-2 draft verified; args dfl_all or XX_DFL_ALL=1)
  const char* ea = std::getenv(PLUS_ENV("DFL_ALL"));
  const bool dall = (args.contains("dfl_all") && args["dfl_all"].cast<int>() != 0) || (ea && *ea && *ea != '0');
  {
    py::gil_scoped_release nogil;
    draft_make();
    g_e->mtp()->set_cost(c);  // (empty: the rule off — every drafted draft verified)
    if (g_e->both()) g_e->set_dfl_cost(dc, mc, dall);
    SpecRule& r = g_spec->rule;
    const char* e1 = std::getenv(PLUS_ENV("SPEC_TH"));
    const char* e2 = std::getenv(PLUS_ENV("SPEC_THG"));
    for (size_t i = 0; i < th.size() && i + 2 <= size_t(kSpecRuleMax); i++) {
      if (!(e1 && *e1)) r.th[i + 2] = float(th[i]);
      if (!(e2 && *e2)) r.thg[i + 2] = float(th[i]);
    }
  }
  py::dict f;
  f["drafts"] = g_ndraft;
  f["rmax"] = c.rmax;
  if (g_e->both()) f["dfl_rmax"] = dc.rmax;
  return f;
}
// tests (gate.py C): the drafts of a round from the slot's held last prompt row (bonus = its next token, at pos)
std::pair<std::vector<int>, std::vector<float>> draft_at(int slot, int last, int pos, int n) {
  if (!g_e->has_drafter()) qlog::fail("draft_at", "no drafter in this build / init");
  if (!g_spec) draft_make();
  (void)n;
  SpecSeq q;
  q.slot = slot, q.last = last, q.pos = pos;
  g_e->draft_held({&q});
  return {q.drafts, q.conf};
}

// ---- the warm-up's serving rounds (kv_pool_init's warm, after Engine::warm's decode / verify shapes) ----------------
// What the server's first requests run once, in its call order: a prompt (fill PROMPT, then the LAST step), its first
// token and first drafts (spec_begin: the sampler, the drafter's step 0) and draft rounds (verify, accept, commit, the
// drafter's chain) — for B 1, 4 and every slot at once, at the serving sampling (T 1) and greedy (T 0), three rounds each
// (a shape's first sight runs eagerly, the second is captured, the third replays); without a drafter run(LAST) and
// run(DECODE) the same way. So the lazy first uses (kernel modules the prompt kernels load, the sampler's, the draft
// graphs of those batch sizes) are taken before the pool sizes itself; then every slot is reset (nothing of it is
// served) and the round counters zeroed. Then Engine::warm_end pins the graphs held as the kept set. One [engine] line:
// per (T, B) what it took (MemAvailable, the device's free memory, this process's anonymous RSS, draft graphs made).
double rss_anon_gib() {
  FILE* f = std::fopen("/proc/self/status", "r");
  if (!f) return 0.0;
  char ln[256];
  double kb = 0;
  while (std::fgets(ln, sizeof ln, f))
    if (std::strncmp(ln, "RssAnon:", 8) == 0) kb = std::atof(ln + 8);
  std::fclose(f);
  return kb / (1024.0 * 1024.0);
}
double dev_free_gib() {
  size_t fr = 0, tot = 0;
  CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
  return double(fr) / double(1ull << 30);
}
void warm_serving() {
  const auto t0 = std::chrono::steady_clock::now();
  const EngineCfg& c = g_e->cfg();
  const int S = c.slots, n = 24;  // (a short prompt each: the prompt kernels' modules load at any size — S5 probe)
  std::vector<int> Bs{1};
  for (int b : {4, S})
    if (b > Bs.back() && b <= S) Bs.push_back(b);
  auto draft_held = [] {
#if M5N_MTP
    return g_e->mtp() ? long(g_e->mtp()->graphs_held()) : 0L;
#else
    return 0L;
#endif
  };
  CUDA_CHECK(cudaDeviceSynchronize());
  const double m0 = mem_available_gib();
  double cap_gib = 0;  // the capture rounds' MemAvailable (each group's second round) …
  long cap_n = 0;      // … and the draft graphs they made: a draft graph's size at most
  std::string parts;
  int rounds = 0;
  for (double temp : {1.0, 0.0}) {
    for (int B : Bs) {
      CUDA_CHECK(cudaDeviceSynchronize());
      const double a = mem_available_gib(), dv = dev_free_gib(), ra = rss_anon_gib();
      const long dg = draft_held();
      std::vector<int> sl;
      for (int b = 0; b < B; b++) {
        std::vector<int> ids, pos;
        for (int j = 0; j < n; j++) ids.push_back(1000 + 37 * b + 11 * j), pos.push_back(j);
        fill(kPrompt, std::vector<int>(ids.begin(), ids.end() - 1), std::vector<int>(pos.begin(), pos.end() - 1), {b},
             {0, n - 1}, {ids.back()});
        if (g_ndraft) {
          step(kLast, {ids.back()}, {n - 1}, {b}, {0, 1}, false, {}, {});
          spec_begin(b, temp, 7 + b, 0, -1, 1.0, temp > 0 ? 0.005 : 0.0, 1.0, 0.0, 0.0, true);
        } else {
          run(kLast, {ids.back()}, {n - 1}, {b}, {0, 1}, {temp}, {-1}, {1.0}, {0.0}, {7 + b}, {n - 1}, {1.0}, {0.0},
              {0.0});
        }
        sl.push_back(b);
      }
      for (int r = 0; r < 3; r++, rounds++) {
        double ca = 0;
        long cg = 0;
        if (r == 1) {
          CUDA_CHECK(cudaDeviceSynchronize());
          ca = mem_available_gib(), cg = draft_held();
        }
        if (g_ndraft) {
          spec_round(sl, true, std::vector<int>(size_t(B), 64));
        } else {
          std::vector<int> ids, pos, ss{0};
          for (int b = 0; b < B; b++) ids.push_back(2000 + b), pos.push_back(n + r), ss.push_back(b + 1);
          run(kDecode, ids, pos, sl, ss, std::vector<double>(size_t(B), temp), std::vector<int>(size_t(B), -1),
              std::vector<double>(size_t(B), 1.0), std::vector<double>(size_t(B), 0.0),
              std::vector<int64_t>(size_t(B), 7), std::vector<int64_t>(size_t(B), n + r),
              std::vector<double>(size_t(B), 1.0), std::vector<double>(size_t(B), 0.0),
              std::vector<double>(size_t(B), 0.0));
        }
        if (r == 1) {
          CUDA_CHECK(cudaDeviceSynchronize());
          cap_gib += ca - mem_available_gib(), cap_n += draft_held() - cg;
        }
      }
      for (int b : sl) g_sq.erase(b), g_first.erase(b), g_e->reset(b);
      CUDA_CHECK(cudaDeviceSynchronize());
      char buf[160];
      std::snprintf(buf, sizeof buf, "%sT %g B %d %+.2f (device %+.2f · anon %+.2f · %ld draft graphs)",
                    parts.empty() ? "" : " · ", temp, B, mem_available_gib() - a, dev_free_gib() - dv,
                    rss_anon_gib() - ra, draft_held() - dg);
      parts += buf;
    }
  }
  // the long positions once: a prompt past 16K positions — the indexer's paths there (a prompt step's sampled bound,
  // the decode / verify prefix levels, the merge of a last row's dense lists), an 8192-row fill's lanes, the drafter at
  // those positions — filled in steps of the engine's rows, its last row, first token, drafts and 3 rounds (T 1, B 1):
  // their kernels' modules load here, before the pool sizes itself (mem.md 12-18: after a load to 112K positions and an
  // idle reclaim rank 0 held 0.27 GiB more than at start, +66 MiB of it device memory on both ranks). Measured (ck.md,
  // C–D 12-18): 2.5 s, MemAvailable −0.01 / +0.02 GiB. Skipped (said) when the context or the warm-up's pool room is
  // shorter.
  {
    const int L = 16384 + 1024 + 1;  // (the last fill [16384, 17408): positions in the 32K bucket, a lanes step)
    const bool fits = c.ctx >= L + 64 && (!g_e->caches().pooled() || g_e->kv_free() >= g_e->kv_need(L + 64));
    if (!fits) {
      parts += " · long prompt skipped (context or warm-up pool room)";
    } else {
      CUDA_CHECK(cudaDeviceSynchronize());
      const double a = mem_available_gib(), dv = dev_free_gib(), ra = rss_anon_gib();
      const long dg = draft_held();
      const auto t1 = std::chrono::steady_clock::now();
      std::vector<int> ids(L);
      for (int j = 0; j < L; j++) ids[j] = 1000 + int((long(j) * 7919) % 120000);
      for (int p0 = 0; p0 < L - 1; p0 += c.max_rows) {
        const int p1 = std::min(L - 1, p0 + c.max_rows);
        std::vector<int> pos(p1 - p0);
        for (int j = p0; j < p1; j++) pos[j - p0] = j;
        fill(kPrompt, std::vector<int>(ids.begin() + p0, ids.begin() + p1), pos, {0}, {0, p1 - p0}, {ids[p1]});
      }
      if (g_ndraft) {
        step(kLast, {ids[L - 1]}, {L - 1}, {0}, {0, 1}, false, {}, {});
        spec_begin(0, 1.0, 7, 0, -1, 1.0, 0.005, 1.0, 0.0, 0.0, true);
        for (int r = 0; r < 3; r++, rounds++) spec_round({0}, true, {64});
      } else {
        run(kLast, {ids[L - 1]}, {L - 1}, {0}, {0, 1}, {1.0}, {-1}, {1.0}, {0.0}, {7}, {L - 1}, {1.0}, {0.0}, {0.0});
      }
      g_sq.erase(0), g_first.erase(0), g_e->reset(0);
      CUDA_CHECK(cudaDeviceSynchronize());
      char buf[200];
      std::snprintf(buf, sizeof buf, " · long prompt %d positions %.1f s %+.2f (device %+.2f · anon %+.2f · %ld draft "
                    "graphs)", L, std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count(),
                    mem_available_gib() - a, dev_free_gib() - dv, rss_anon_gib() - ra, draft_held() - dg);
      parts += buf;
    }
  }
  if (g_spec) g_spec->stats = SpecStats{};
  CUDA_CHECK(cudaDeviceSynchronize());
  const double m1 = mem_available_gib();
  g_e->warm_end(cap_gib, cap_n);
  qlog::ok("engine", "rank%d · warm-up · serving rounds (prompt %d rows, first token, %d rounds) · %.1f s · MemAvailable "
           "%.2f → %.2f GiB: %s · capture rounds %.3f GiB for %ld draft graphs", c.rank, n, rounds,
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), m0, m1, parts.c_str(), cap_gib,
           cap_n);
}

// ---- vision (model/vision.h; server/media.py feed): the tower's rows into a prompt step's [IMG] rows -----------------
// pixels float32 [3, H, W] on the cpu (the processor's normalized CHW image) → the tower's rows (rank 0; P4818
// vis_csplit: both ranks run their column halves, the output on rank 0 — model/vision.h)
void vision_encode(torch::Tensor pix) {
  Vision* v = g_e->vision();
  if (!v) return;  // (a rank without a part of the tower: its rows are zeros)
  TORCH_CHECK(pix.device().is_cpu() && pix.dtype() == torch::kFloat32 && pix.dim() == 3 && pix.size(0) == 3,
              "vision: pixels float32 [3, H, W] on the cpu");
  pix = pix.contiguous();
  VisImage im;
  im.chw = pix.data_ptr<float>(), im.H = int(pix.size(1)), im.W = int(pix.size(2));
  py::gil_scoped_release nogil;
  v->encode({im});
}
void vision_stage(int r0, int n, int d0) {  // out() rows [r0, r0 + n) → staging rows [d0, d0 + n)
  Vision* v = g_e->vision();
  if (v && v->has_out()) v->stage(r0, n, d0);
}
void set_input_embeds(const std::vector<int>& rows) {  // (the rank without the tower's output: zeros in those rows)
  Vision* v = g_e->vision();
  g_e->set_input_embeds(rows, v && v->has_out() ? v->staging() : nullptr);
}

// tests (engine/tests/test_vis_tp2.py): the engine's tower — its form (0 none here, 1 whole, 2 column half), the last
// encode's output rows (the rank with the output; an empty tensor on the other), the stage profile (Vision::set_prof:
// (stage, ms) summed over the encodes while on); and a whole tower of its own on this GPU (the "ref": Weights rank 0
// of `world` over a table, built as the engine builds rank 0's — at world 2 with P4818 off: the d0 rows read whole —
// after the engine closed or beside it, its own stream) for the whole tower's bits and time in the same run
int vision_split() { return g_e && g_e->vision() ? g_e->vision()->split() : 0; }
torch::Tensor vis_rows(const Vision* v, cudaStream_t s) {
  if (!v || !v->has_out()) return torch::empty({0, vis::kOut}, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
  auto out = torch::empty({v->out_rows(), vis::kOut}, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
  CUDA_CHECK(cudaStreamSynchronize(s));
  if (out.numel()) CUDA_CHECK(cudaMemcpy(out.data_ptr(), v->out(), out.numel() * 2, cudaMemcpyDeviceToDevice));
  return out;
}
torch::Tensor vision_out() { return vis_rows(g_e->vision(), g_e->stream()); }
void vision_prof(bool on) {
  if (Vision* v = g_e->vision()) v->set_prof(on);
}
std::vector<std::tuple<std::string, double>> vision_prof_ms() {
  std::vector<std::tuple<std::string, double>> r;
  if (Vision* v = g_e->vision())
    for (auto& [n, ms] : v->prof()) r.push_back({n, ms});
  return r;
}
std::unique_ptr<Weights> g_rw;
std::unique_ptr<Vision> g_rv;
cudaStream_t g_rs = nullptr;
void vision_ref_close() {
  g_rv.reset(), g_rw.reset();
  if (g_rs) cudaStreamDestroy(g_rs), g_rs = nullptr;
}
double vision_ref_init(const std::string& model_dir, const std::string& table, int stage_rows, int world) {
  vision_ref_close();
  CUDA_CHECK(cudaSetDevice(0));
  CUDA_CHECK(cudaStreamCreateWithFlags(&g_rs, cudaStreamNonBlocking));
  g_rw = std::make_unique<Weights>(model_dir, table, 0, world);
  TORCH_CHECK(Vision::split_of(*g_rw) == 1, "vision_ref: no whole tower on rank 0 of ", world,
              " (P4818 vis_csplit off for a TP2 table)");
  Vision::Init in;
  in.w = g_rw.get(), in.s = g_rs, in.stage_rows = stage_rows;
  g_rv = std::make_unique<Vision>(in);
  return double(g_rv->own_bytes()) / double(1 << 30);
}
void vision_ref_encode(torch::Tensor pix) {
  TORCH_CHECK(g_rv, "vision_ref_init first");
  TORCH_CHECK(pix.device().is_cpu() && pix.dtype() == torch::kFloat32 && pix.dim() == 3 && pix.size(0) == 3,
              "vision: pixels float32 [3, H, W] on the cpu");
  pix = pix.contiguous();
  VisImage im;
  im.chw = pix.data_ptr<float>(), im.H = int(pix.size(1)), im.W = int(pix.size(2));
  py::gil_scoped_release nogil;
  g_rv->encode({im});
}
torch::Tensor vision_ref_out() { return vis_rows(g_rv.get(), g_rs); }

// ---- tests --------------------------------------------------------------------------------------------------------
// the last step's taps as the reference's keys (a collective: both ranks call it) — per MoE block also ffn.out =
// bf16(routed + shared) (the write's update, rounded once as the reference's tap)
py::dict taps() {
  py::dict d;
  const auto v = g_e->taps();
  std::map<std::string, torch::Tensor> got;
  for (const auto& t : v) {
    const auto dt = t.dtype == 2 ? torch::kInt32 : t.dtype == 1 ? torch::kFloat32 : torch::kBFloat16;
    const std::vector<int64_t> sh(t.shape.begin(), t.shape.end());
    auto x = torch::empty(sh, torch::dtype(dt).device(torch::kCUDA));
    CUDA_CHECK(cudaMemcpy(x.data_ptr(), t.d, x.numel() * x.element_size(), cudaMemcpyDeviceToDevice));
    got[t.name] = x;
  }
  for (auto& [n, x] : got) {
    d[py::str(n)] = x;
    const size_t p = n.rfind(".moe.routed");
    if (p != std::string::npos && p + 11 == n.size()) {
      const std::string b = n.substr(0, p);
      auto it = got.find(b + ".moe.shared");
      if (it != got.end()) d[py::str(b + ".ffn.out")] = (x.to(torch::kFloat32) + it->second.to(torch::kFloat32)).to(torch::kBFloat16);
    }
  }
  return d;
}
std::vector<std::tuple<std::string, int, double, long>> prof() {
  std::vector<std::tuple<std::string, int, double, long>> out;
  for (auto& p : prof_take()) out.emplace_back(p.what, p.line, p.ms, p.n);
  return out;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  using nogil = py::call_guard<py::gil_scoped_release>;
  m.def("init", &init, py::arg("cfg"));  // (reads the dict with the GIL, releases it around the load)
  m.def("close", &engine_close, nogil());
  m.def("step", &step, py::arg("kind"), py::arg("ids"), py::arg("pos"), py::arg("slot"), py::arg("seq_start"),
        py::arg("all_logits"), py::arg("rows") = std::vector<int>{}, py::arg("next") = std::vector<int>{}, nogil());
  m.def("fill", &fill, py::arg("kind"), py::arg("ids"), py::arg("pos"), py::arg("slot"), py::arg("seq_start"),
        py::arg("next") = std::vector<int>{}, nogil());
  m.def("fill_ckpt", &fill_ckpt, nogil());  // *opt* server.checkpoint_inside
  m.def("last_ckpts", &last_ckpts, nogil());  // *opt* server.checkpoint_inside + draft rounds
  m.def("verify",[](const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                     const std::vector<int>& ss) {
    return rows_out(g_e->step(ids, pos, slot, ss, true, {}, false, true), g_e->logit_rows_last());
  }, nogil());
  m.def("commit", [](const std::vector<int>& slots, const std::vector<int>& keep) { g_e->commit(slots, keep); }, nogil());
  // tests (P813, engine/tests/test_tree_eng.py): a tree verify step — every row's parent (a call row index, −1 for a
  // sequence's first row) and its depth position (pos[r] = p0 + depth), the ancestor bits from the parents — and its
  // commit: each slot's kept path (row indices into its rows, path[0] = 0)
  m.def("tree_verify", [](const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                          const std::vector<int>& ss, const std::vector<int>& par) {
    SpecTree tr;
    const int M = int(ids.size());
    tr.par = par, tr.depth.assign(size_t(M), 0), tr.anc.assign(size_t(M), 0);
    for (size_t b = 0; b + 1 < ss.size(); b++)
      for (int r = ss[b]; r < ss[b + 1]; r++) {
        const int p = par.at(size_t(r));
        tr.depth[size_t(r)] = p < 0 ? 0 : tr.depth[size_t(p)] + 1;
        tr.anc[size_t(r)] = (p < 0 ? 0ull : tr.anc[size_t(p)]) | (1ull << (r - ss[b]));
      }
    return rows_out(g_e->step(ids, pos, slot, ss, true, {}, false, true, &tr), g_e->logit_rows_last());
  }, nogil());
  m.def("tree_commit", [](const std::vector<int>& slots, const std::vector<std::vector<int>>& path) {
    std::vector<SpecSeq> sq(slots.size());
    std::vector<SpecSeq*> q;
    std::vector<int> keep;
    for (size_t i = 0; i < slots.size(); i++) sq[i].slot = slots[i], q.push_back(&sq[i]), keep.push_back(int(path[i].size()));
    g_e->tree_commit(q, keep, path);
  }, nogil());
  m.def("run", &run, py::arg("kind"), py::arg("ids"), py::arg("pos"), py::arg("slot"), py::arg("seq_start"),
        py::arg("temp"), py::arg("top_k"), py::arg("top_p"), py::arg("min_p"), py::arg("seed"), py::arg("ctr"),
        py::arg("rep"), py::arg("freq"), py::arg("pres"), nogil());
  m.def("pen_begin", &pen_begin, nogil());
  m.def("pen_add", &pen_add, nogil());
  m.def("reset", &slot_reset, nogil());
  m.def("history", [](int s) { return g_e->history(s); });
  m.def("set_history", [](int s, long n) { g_e->set_history(s, n); }, nogil());
  m.def("draft_init", &draft_init, py::arg("kind"), py::arg("args"));
  m.def("spec_begin", &spec_begin, py::arg("slot"), py::arg("temp"), py::arg("seed"), py::arg("lrow") = 0,
        py::arg("top_k") = 0, py::arg("top_p") = 1.0, py::arg("min_p") = 0.0, py::arg("rep") = 1.0,
        py::arg("freq") = 0.0, py::arg("pres") = 0.0, py::arg("draft") = true, nogil());
  m.def("spec_round", &spec_round, py::arg("slots"), py::arg("draft_next") = true, py::arg("caps") = std::vector<int>{},
        nogil());
  m.def("spec_round_copy", &spec_round_copy, py::arg("slots"), py::arg("draft_next"), py::arg("caps"),
        py::arg("copies"), nogil());  // *opt* decode.copy_shared
  m.def("spec_logits", []() { return rows_out(g_last_verify, g_last_verify_rows); }, nogil());
  // tests (engine/tests/pack_check.py): the logit rows the last step — or last_load — left for spec_begin
  m.def("last_logits", []() { return rows_out(g_e->step_logits(), g_e->logit_rows_last()); }, nogil());
  m.def("spec_stats", &spec_stats, py::arg("reset") = true);
  m.def("spec_verified", []() { return g_spec ? g_spec->verified : std::vector<int>{}; });
  m.def("spec_drafts", [](int s) { return g_sq.at(s).drafts; });
  m.def("spec_conf", [](int s) { return g_sq.at(s).conf; });  // (the MTP has no confidence head: empty)
  m.def("spec_rule", [](const std::vector<double>& th, int fixed, int solo) {
    if (!g_spec) draft_make();
    SpecRule& r = g_spec->rule;
    for (size_t i = 0; i < th.size() && i + 2 <= size_t(kSpecRuleMax); i++) r.th[i + 2] = float(th[i]);
    if (fixed > 0) r.fixed = fixed;
    if (solo > 0) r.solo = solo;
    std::vector<double> out{double(r.fixed), double(r.solo)};
    for (int i = 2; i <= kSpecRuleMax; i++) out.push_back(r.th[i]);
    return out;
  }, py::arg("th") = std::vector<double>{}, py::arg("fixed") = 0, py::arg("solo") = 0);
  m.def("spec_last", [](int s, int tok) {
    auto& q = g_sq.at(s);
    q.last = tok, q.drafts.clear(), q.conf.clear(), q.qp.clear(), q.src_ok = false;
    g_first.erase(s);
  }, py::arg("slot"), py::arg("token"));
  m.def("spec_draft", &spec_draft, nogil());
  m.def("spec_copy", [](int slot, const std::vector<int>& copy, int cap, int follow, bool draft_next) {
    if (!g_spec) draft_make();
    auto v = seqs_of({slot});
    v[0]->cap = cap;
    rmask_drop({slot});
    g_e->copy_round(slot);  // (P3301: the copy round's tokens are no drafter's)
    auto out = g_spec->copy(g_tg, *v[0], copy, follow, draft_next);
    g_glp.round(glp_rec, *g_spec, v, {out});
    return out;
  }, py::arg("slot"), py::arg("copy"), py::arg("cap") = 0, py::arg("follow") = -1, py::arg("draft_next") = true, nogil());
  m.def("spec_pos", [](int s) { return g_sq.at(s).pos; });
  // P3301 (tests: conc_prof dfl=, the unit): −1 the chooser, 0 every round on the MTP, 1 every round on DFlash-2;
  // dfl_both: both drafters are loaded; spec_qp: a slot's drafts' q probabilities (conc_prof [calib])
  m.def("dfl_force", [](int f) { g_e->dfl_force(f); }, nogil());
  m.def("dfl_both", []() { return g_e->both(); });
  m.def("spec_qp", [](int s) { return g_sq.at(s).qp; });
  // tests (test_dfl2.py): the last step's tap rows 0 … n − 1 [n][15360] bf16, and the last DFlash-2 draft call's
  // debug rows of B sequences — h [16 B][3072] bf16 (the final norm), ids / x [16 B][32] (the merged candidates and
  // their unary values), hp [16 B][256] bf16, S [15 B][32][32] fp32 (core/drafter.h dbg_*)
  m.def("dfl_taps", [](int n) {
    const bf16* t = g_e->dfl_taps();
    if (!t) qlog::fail("dfl_taps", "no DFlash-2 drafter (patch dflash2)");
    auto o = torch::empty({n, kDflTapsW}, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
    CUDA_CHECK(cudaStreamSynchronize(g_e->stream()));
    CUDA_CHECK(cudaMemcpy(o.data_ptr(), t, size_t(n) * kDflTapsW * 2, cudaMemcpyDeviceToDevice));
    return o;
  });
  // tests: the drafter's 4-bit form of one checkpoint tensor as the load makes it (model/dflash.cc q4_source) → (codes
  // u8 [n, k/2], scales u8 [n, k/16], global scale); a BF16-kept tensor: (its bf16 bytes as u8, empty, 0)
  m.def("dfl_q4", [](const std::string& file, const std::string& name) {
    const dsk::Tensor t = Dflash2::q4_source(file)(name);
    auto u8 = [](const std::vector<uint8_t>& v, std::vector<int64_t> sh) {
      auto o = torch::empty(sh, torch::dtype(torch::kUInt8));
      if (!v.empty()) std::memcpy(o.data_ptr(), v.data(), v.size());
      return o;
    };
    const int64_t n = t.shape.at(0), k = t.shape.size() > 1 ? t.shape[1] : 1;
    if (t.fmt != dsk::kTNVFP4) return py::make_tuple(u8(t.w, {int64_t(t.w.size())}), u8({}, {0}), 0.0);
    return py::make_tuple(u8(t.w, {n, k / 2}), u8(t.sc, {n, k / 16}), double(t.g));
  });
  m.def("dfl_dbg", [](int B) {
    if (!g_e->both()) qlog::fail("dfl_dbg", "no DFlash-2 drafter (patch dflash2)");
    const dsk::Drafter& d = g_e->dflash()->d;
    CUDA_CHECK(cudaStreamSynchronize(g_e->stream()));
    const int M = kDflBlock * B, T = kDflTopK;
    auto cp = [](const void* src, std::vector<int64_t> shape, torch::Dtype dt, size_t bytes) {
      auto o = torch::empty(shape, torch::dtype(dt).device(torch::kCUDA));
      CUDA_CHECK(cudaMemcpy(o.data_ptr(), src, bytes, cudaMemcpyDeviceToDevice));
      return o;
    };
    py::dict r;
    r["h"] = cp(d.dbg_h(), {M, kDflHidden}, torch::kBFloat16, size_t(M) * kDflHidden * 2);
    r["ids"] = cp(d.dbg_ids(), {M, T}, torch::kInt32, size_t(M) * T * 4);
    r["x"] = cp(d.dbg_x(), {M, T}, torch::kFloat32, size_t(M) * T * 4);
    r["hp"] = cp(d.dbg_hp(), {M, 256}, torch::kBFloat16, size_t(M) * 256 * 2);
    r["S"] = cp(d.dbg_S(), {kDflDrafts * B, T, T}, torch::kFloat32, size_t(kDflDrafts) * B * T * T * 4);
    return r;
  });
  // iface *opt* spec_mask (P808 tool_grammar, the server's call grammar — server/grammar.py)
  m.def("spec_mask", [](int s, const py::bytes& mask) {
    const std::string v = mask;
    py::gil_scoped_release nogil;
    spec_mask(s, v);
  }, py::arg("slot"), py::arg("mask"));
  m.def("draft_at", &draft_at, py::arg("slot"), py::arg("last"), py::arg("pos"), py::arg("n") = 0, nogil());
  m.def("ckpt_on", []() { return g_e->ckpt_on(); });
  m.def("ckpt_init", [](int n) { g_e->ckpt_init(n); }, nogil());
  m.def("ckpt_save", [](int s, int id) { return g_e->ckpt_save(s, id); }, nogil());
  m.def("ckpt_restore", [](int s, int id) {
    const long q = g_e->ckpt_restore(s, id);
    if (q >= 0) g_sq.erase(s), g_first.erase(s);
    return q;
  }, nogil());
  m.def("ckpt_share", [](int d, int id) { g_sq.erase(d), g_first.erase(d); return g_e->ckpt_share(d, id); }, nogil());
  m.def("ckpt_drop", [](int id) { g_e->ckpt_drop(id); }, nogil());
  // *opt* server.checkpoint_resend (docs/iface.md §1.2): right after a prompt's LAST step (before spec_begin) its state
  // at the prompt's end + the held last row (model.h last_save); last_load restores it with logit row 0 as that step
  // left it — spec_begin(slot, …, lrow 0) next, as after the cold read's step
  m.def("last_save", [](int s, int id) { return g_e->last_save(s, id); }, nogil());
  m.def("last_load", [](int s, int id) {
    const long q = g_e->last_load(s, id);
    if (q >= 0) g_sq.erase(s), g_first.erase(s);
    return q;
  }, nogil());
  m.def("ckpt_pos", [](int id) { return g_e->ckpt_pos(id); });
  m.def("ckpt_slot", [](int id) { return g_e->ckpt_slot(id); });
  m.def("ckpt_need", [](long q) { return g_e->ckpt_need(q); });
  m.def("ckpt_chunks", [](int id) { return g_e->ckpt_chunks(id); });
  m.def("vision_encode", &vision_encode);  // (releases the GIL around the tower)
  m.def("vision_stage", &vision_stage, nogil());
  m.def("set_input_embeds", &set_input_embeds, nogil());
  m.def("vision_split", &vision_split);
  m.def("vision_out", &vision_out);
  m.def("vision_prof", &vision_prof, nogil());
  m.def("vision_prof_ms", &vision_prof_ms);
  m.def("vision_ref_init", &vision_ref_init, nogil());
  m.def("vision_ref_encode", &vision_ref_encode);  // (releases the GIL around the tower)
  m.def("vision_ref_out", &vision_ref_out);
  m.def("vision_ref_close", &vision_ref_close, nogil());
  m.def("set_taps", [](const std::vector<int>& rows) { g_e->set_taps(rows); }, nogil());
  m.def("taps", &taps);
  m.def("info", [](bool full) { return g_e->plan_info(full); }, py::arg("full") = false);
  m.def("table", []() { return g_e->table(); });
  m.def("weight_bytes", []() { return g_e->weight_bytes(); });
  m.def("patch", [](const std::string& n, bool on) { patch::set(n, on); });
  // FNV-1a 64 of the last step's final-norm rows [rows][3072] bf16 (pf_timeline's arms: the same bits print the same)
  m.def("hidden_hash", [](int rows) {
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> h(size_t(rows) * 3072 * 2);
    CUDA_CHECK(cudaMemcpy(h.data(), g_e->hidden(), h.size(), cudaMemcpyDeviceToHost));
    uint64_t x = 1469598103934665603ull;
    for (uint8_t c : h) x = (x ^ c) * 1099511628211ull;
    return x;
  }, nogil());
  m.def("patch_on", [](const std::string& n) { return patch::on(n); });
  // tests (step_prof --experts): the main layers' routed experts while on (counting steps run without their graph) · per
  // block the mean distinct experts a step since the last take, and the steps · that take's mean bytes a step per block
  m.def("expert_count", [](bool on) { g_e->expert_count(on); }, py::arg("on"), nogil());
  m.def("expert_take", [] {
    long n = 0;
    auto v = g_e->expert_take(&n);
    return std::make_pair(v, n);
  }, nogil());
  m.def("expert_bytes", [] { return g_e->expert_bytes(); });
  m.def("sync_mode", [](int x) { set_sync_mode(x); });
  m.def("sync", []() {
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) qlog::fail("engine", "sync: %s", cudaGetErrorString(e));
  }, nogil());
  m.def("prof", &prof);
  m.def("mem_free", []() { return g_e->mem_free(); }, nogil());
  // (the binding's part: torch's cached blocks — the logit rows' tensors)
  m.def("mem_reclaim", []() { return g_e->mem_reclaim([] { c10::cuda::CUDACachingAllocator::emptyCache(); }); },
        nogil());
  // P3306 / P3307's factor at the first start (server/lrbuild.py): the draft states' dump on / off (the MTP's and the
  // second drafter's head inputs), its rows, the factor attached on every rank or none (a collective)
  m.def("draft_gdump", [](const std::string& prefix, int cap) { g_e->draft_gdump(prefix, cap); }, nogil());
  m.def("draft_gdump_rows", []() { return mtp_gdump_rows(); }, nogil());
  m.def("draft_lr", [](const std::string& dir, long tag) { return g_e->draft_lr(dir, tag); }, nogil());
  // the server's call (server/main.py): kv_pool_init(memory_free_gib, kv_pool_gib, warm) — warm: the serving shapes'
  // eager runs and graph captures first (their memory before the pool takes the room left), then the pool and the
  // post-load check
  m.def("kv_pool_init", [](double reserve, double max_gib, bool warm) {
    if (warm) {
      g_e->warm();
      g_sq.clear(), g_first.clear();  // (every slot was reset)
      warm_serving();
    }
    return g_e->kv_pool_init(reserve, max_gib);
  }, py::arg("reserve_gib"), py::arg("max_gib") = 0.0, py::arg("warm") = false, nogil());
  m.def("kv_on", []() { return g_e->caches().pooled(); });
  m.def("kv_need", [](long t) { return g_e->kv_need(t); });
  m.def("kv_held", [](int s) { return g_e->kv_held(s); });
  m.def("kv_sole", [](int s) { return g_e->kv_sole(s); });
  m.def("kv_shared", [](long q) { return g_e->kv_shared(q); });
  m.def("kv_copies", [](long q) { return g_e->kv_copies(q); });
  m.def("kv_free", []() { return g_e->kv_free(); });
  m.def("kv_total", []() { return g_e->kv_total(); });
  // *opt* prompt_lp(row0, targets, top) → (lp, rank, ids, lps): prompt log-probabilities (model/lp.cc)
  PLUS_NS::lpb::def(m, [](int row0, const std::vector<int>& t, int top) { return g_e->prompt_lp(row0, t, top); });
  // *opt* logit_bias(slot, ids, vals) M · tok_lp(slot, top) M (−1 off) · tok_lp_out(slot) P → (lp, rank, ids, lps)
  PLUS_NS::lpb::def_tok(m, g_glp, []() -> TokLp& { return g_e->tok_lp(); });
  // *opt* [prefix] disk_* (tests/bind/disk_bind.h): the caches' bytes on disk; a load's slot as ckpt_share leaves it
  PLUS_NS::dkb::def(m, [] {
    return PLUS_NS::dkb::caches_src(g_e->caches(), g_e->comm(), g_e->stream(), g_e->rank(), g_e->world(),
                                    [](int d, long q, const std::vector<int>&) {
                                      g_sq.erase(d), g_first.erase(d);
                                      g_e->disk_placed(d, q);
                                    }, &slot_reset);
  });
}
