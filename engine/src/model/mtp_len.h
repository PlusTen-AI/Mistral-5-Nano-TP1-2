// mtp_len.h — how many of a round's MTP drafts each sequence verifies (SpecTarget::lengths; model/mtp.h Mtp::lengths),
// the common drafter rule of 12-13 for a drafter without a confidence head. Host only (engine/tests/cpu/
// test_mtp_len.cpp runs it on the Mac).
//
// The rule (one for every temperature, one drafter): the round's verify rows are added one at a time — each the
// largest next value of any sequence — while each raises the round's expected emitted tokens per ms, ms(B, R) from the
// engine's round-cost table (B sequences, R verify rows: Σ (1 + k_b)); the first pick that does not ends the rows
// (DSV4.1 / Ergo / ERNIE P805 verify_joint's loop, model/spec_len.h there). The value of a sequence's draft j + 1 is the
// expected token it adds: P(drafts 1 … j + 1 accepted) ≈ Π_{i ≤ j} qp_i · r_{j+1} — the drafts already drawn accepted
// with their own q probability (EAGLE-2; core/spec.h P684's estimate), draft j + 1 with the engine's measured
// conditional rate r_{j+1} (the rate draft j + 1 is accepted after drafts ≤ j were). qp_i: a drawn draft's probability
// under the q it came from (sample_rows), a greedy draft's argmax probability at temperature 1 (greedy_conf_rows) —
// so greedy and sampled sequences run the same rule.
// Exact: the choice for draft j + 1 reads qp_1 … qp_j of its own sequence (never draft j + 1 itself) and the other
// sequences' drafts (independent draws) — a stopping time of the drafts: standard speculative sampling keeps the
// target's distribution (core/spec.h SpecRule's argument); greedy: any length gives plain decoding's tokens.
// Without a table (rmax 0) or with more sequences than its rows: every drafted draft (the drafting already chose their
// count: P684 in calls of ≤ rule.solo sequences, else rule.fixed). The cap: a greedy sequence verifies at most cap − 1
// drafts; drawn drafts are verified whatever the cap (it cuts the emitted tokens only — core/spec.cc).
#pragma once
#include <algorithm>
#include <vector>

namespace PLUS_NS {

constexpr int kMtpLenMax = 8;  // drafts a sequence at most (the rates' length)

struct MtpLenSeq {
  const float* qp = nullptr;  // the drafts' q probabilities (drafts of them)
  int drafts = 0;
  int cap = 0;                // > 0: at most cap tokens this round
  bool prob = false;          // drawn drafts (temp > 0)
  // a copy in a shared round (P168, decode.copy_shared — the binding's spec_round_copy): its drafts are copied tokens
  // without q probabilities, verified whole (≤ cap − 1: one-hot drafts at any temperature); with a table its rows count
  // in the round (each copied token as one expected token) and the others' rows are picked beside them
  bool copy = false;
};

// the engine's cost model (MODEL: measured — step_prof of the verify + chain at B sequences and R rows; nothing set:
// the rule is off)
struct MtpCost {
  std::vector<float> ms;            // [B][rmax + 1]: ms of a round of B sequences and R verify rows (R ≤ rmax)
  int rmax = 0;
  float rate[kMtpLenMax + 1] = {};  // r_j (j ≥ 1): draft j accepted after drafts < j were
  bool on() const { return rmax > 0 && !ms.empty(); }
};

inline std::vector<int> mtp_lengths(const std::vector<MtpLenSeq>& q, const MtpCost& c) {
  const int B = int(q.size()), W = c.rmax + 1;
  std::vector<int> n(B);
  int R = B;
  float E = float(B);  // every sequence emits a token (its first verify row's); a copy's rows whole
  for (int b = 0; b < B; b++) {
    n[b] = std::max(0, q[b].copy ? q[b].drafts : std::min(q[b].drafts, kMtpLenMax));
    if (q[b].cap > 0 && (q[b].copy || !q[b].prob)) n[b] = std::max(0, std::min(n[b], q[b].cap - 1));
    if (q[b].copy) R += n[b], E += float(n[b]);
  }
  if (!c.on() || !B || size_t(B) * W > c.ms.size() || R > c.rmax) return n;
  const float* ms = c.ms.data() + size_t(B - 1) * W;
  std::vector<float> p(B, 1.f);  // Π_{i ≤ k_b} qp_i of the drafts picked so far
  std::vector<int> k(B, 0), pick;
  float best = E / ms[R];
  size_t bm = 0;
  while (R < c.rmax) {
    int s = -1;
    float g = -1.f;
    for (int b = 0; b < B; b++)
      if (!q[b].copy && k[b] < n[b]) {
        const float v = p[b] * c.rate[k[b] + 1];
        if (v > g) g = v, s = b;
      }
    if (s < 0) break;
    if (!((E + g) / ms[R + 1] > best)) break;  // the first pick that does not raise tokens / ms ends the rows
    p[s] *= q[s].qp[k[s]], k[s]++, R++, E += g;
    pick.push_back(s);
    best = E / ms[R], bm = pick.size();
  }
  std::vector<int> out(B, 0);
  for (int b = 0; b < B; b++)
    if (q[b].copy) out[b] = n[b];
  for (size_t i = 0; i < bm; i++) out[pick[i]]++;
  return out;
}

// P3006 mtp_len_cut (model/mtp.cc: rounds whose lengths come from the table draw the chain step by step): whether
// mtp_lengths() verifies a draft n + 1 of some sequence — q as lengths() will see the round, every sequence that drafts
// holding n + 1 drafts (qp[n], draft n + 1's own probability, any value: the loop reads it only after picking that
// draft, for a draft n + 2 that is not there). Exact: the value of draft n + 1 reads qp_1 … qp_n alone (a stopping time
// of the drafts), and when no draft n + 1 is picked the picks with them available are the picks without them (each
// loop step's largest value is the same, or the refused one ends the loop where a value ≤ it ends it too) — so drawing
// draft n + 1 only when this is true leaves every verify length as the whole chain's.
inline bool mtp_len_more(const std::vector<MtpLenSeq>& q, const MtpCost& c, int n) {
  const std::vector<int> k = mtp_lengths(q, c);
  for (size_t b = 0; b < q.size(); b++)
    if (q[b].drafts > n && k[b] > n) return true;
  return false;
}

}  // namespace PLUS_NS
