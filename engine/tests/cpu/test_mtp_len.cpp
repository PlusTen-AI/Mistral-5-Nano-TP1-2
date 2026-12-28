// test_mtp_len.cpp — model/mtp_len.h (the MTP verify lengths) on the host:
//   c++ -std=c++17 -O2 -DPLUS_NS=m5n -I engine/src engine/tests/cpu/test_mtp_len.cpp -o /tmp/tml && /tmp/tml
// Cases: no table (every draft; a greedy sequence's cap) · free rows (every draft) · dear rows (none) · one sequence
// against brute force over its prefix lengths (the tokens / ms optimum) · two sequences (the larger next value first, a
// sequence's picks a prefix, a sampled sequence's cap ignored) · the stopping-time property (draft j + 1's choice does
// not move when qp_{j+1} … change) · a table with fewer rows than sequences (every draft).
#include "model/mtp_len.h"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace PLUS_NS;
static int bad = 0;
#define CHECK(c, ...)                                   \
  do {                                                  \
    if (!(c)) {                                         \
      bad++;                                            \
      std::printf("FAIL %s:%d  ", __FILE__, __LINE__);  \
      std::printf(__VA_ARGS__);                         \
      std::printf("\n");                                \
    }                                                   \
  } while (0)

// ms(B, R) = base + row · R, B ≤ 4, R ≤ 16
static MtpCost cost(float base, float row, std::vector<float> rate = {0.8f, 0.7f, 0.65f}) {
  MtpCost c;
  c.rmax = 16;
  for (int B = 1; B <= 4; B++)
    for (int R = 0; R <= c.rmax; R++) c.ms.push_back(base + row * R);
  for (size_t j = 0; j < rate.size(); j++) c.rate[j + 1] = rate[j];
  return c;
}

int main() {
  const std::vector<float> q1 = {0.9f, 0.8f, 0.7f}, q2 = {0.95f, 0.3f, 0.9f};
  auto seq = [](const std::vector<float>& q, int cap = 0, bool prob = false) {
    return MtpLenSeq{q.data(), int(q.size()), cap, prob};
  };
  {  // no table
    const auto k = mtp_lengths({seq(q1), seq(q2, 2), seq(q2, 2, true)}, MtpCost{});
    CHECK(k == (std::vector<int>{3, 1, 3}), "no table: %d %d %d", k[0], k[1], k[2]);
  }
  {  // free / dear rows
    auto k = mtp_lengths({seq(q1), seq(q2)}, cost(20.f, 0.001f));
    CHECK(k == (std::vector<int>{3, 3}), "free rows: %d %d", k[0], k[1]);
    k = mtp_lengths({seq(q1), seq(q2)}, cost(1.f, 100.f));
    CHECK(k == (std::vector<int>{0, 0}), "dear rows: %d %d", k[0], k[1]);
  }
  {  // one sequence: brute force over its prefix lengths
    const std::vector<float> rate = {0.8f, 0.7f, 0.65f};
    for (float row : {0.5f, 2.f, 5.f, 8.f, 12.f}) {
      const MtpCost c = cost(20.f, row, rate);
      const int k = mtp_lengths({seq(q1)}, c)[0];
      float E = 1.f, p = 1.f, best = E / c.ms[1];
      int kb = 0;
      bool up = true;
      for (int j = 0; j < 3 && up; j++) {
        const float g = p * rate[j];
        const float e = (E + g) / c.ms[2 + j];
        up = e > best;
        if (up) E += g, p *= q1[j], best = e, kb = j + 1;
      }
      CHECK(k == kb, "one sequence, row %g ms: %d (brute force %d)", row, k, kb);
    }
  }
  {  // two sequences: a prefix each, larger value first; q2's second draft worth little after its 0.3
    const auto k = mtp_lengths({seq(q1), seq(q2)}, cost(20.f, 6.f));
    CHECK(k[0] >= 1 && k[1] >= 1 && k[1] <= 2, "two sequences: %d %d", k[0], k[1]);
  }
  {  // stopping time: the choice for draft j + 1 never reads qp_{j+1}
    for (float x : {0.01f, 0.5f, 0.99f}) {
      const std::vector<float> a = {0.9f, x, 0.7f};
      const auto k = mtp_lengths({seq(a)}, cost(20.f, 3.f));
      const auto k0 = mtp_lengths({seq(std::vector<float>{0.9f, 0.5f, 0.7f})}, cost(20.f, 3.f));
      CHECK(std::min(k[0], 2) == std::min(k0[0], 2), "draft 2's choice moved with qp_2 = %g: %d vs %d", x, k[0], k0[0]);
    }
  }
  {  // more sequences than the table's rows
    MtpCost c = cost(20.f, 1.f);
    c.ms.resize(size_t(c.rmax + 1) * 2);
    const auto k = mtp_lengths({seq(q1), seq(q1), seq(q1)}, c);
    CHECK(k == (std::vector<int>{3, 3, 3}), "3 sequences, table of 2: %d %d %d", k[0], k[1], k[2]);
  }
  {  // P3006: the chain drawn step by step (draft n + 1 only when mtp_len_more) — the same lengths as the whole chain,
     // over random rounds: 1 … 4 sequences (some without drafts), greedy caps, sampled sequences, convex / concave /
     // stepped / measured-like tables, rates; and how often the third draft is drawn at all
    unsigned st = 12345u;
    auto rnd = [&st] { st = st * 1664525u + 1013904223u; return float(st >> 8) / float(1 << 24); };
    int trials = 0, cut = 0;
    for (int t = 0; t < 20000; t++) {
      MtpCost c;
      c.rmax = 16;
      const float base = 15.f + 30.f * rnd(), row = 0.2f + 4.f * rnd(), bend = rnd() - 0.5f;
      for (int B = 1; B <= 4; B++)
        for (int R = 0; R <= c.rmax; R++)
          c.ms.push_back(base + 2.f * B + row * R + bend * 0.1f * R * R + (rnd() < 0.05f ? 3.f * rnd() : 0.f));
      for (int j = 1; j <= 3; j++) c.rate[j] = 0.3f + 0.65f * rnd();
      const int B = 1 + int(rnd() * 4) % 4;
      std::vector<std::vector<float>> qp(B, std::vector<float>(3));
      std::vector<MtpLenSeq> whole(B);
      for (int b = 0; b < B; b++) {
        for (float& x : qp[b]) x = rnd() < 0.2f ? 1.f : rnd();
        const int nd = rnd() < 0.15f ? 0 : 3;  // (a sequence without drafts this round)
        whole[b] = MtpLenSeq{qp[b].data(), nd, rnd() < 0.2f ? 1 + int(rnd() * 4) : 0, rnd() < 0.5f};
      }
      const auto kw = mtp_lengths(whole, c);
      int n = 1;  // drafts drawn (step 0)
      std::vector<std::vector<float>> qd(B, std::vector<float>(4, 0.f));
      for (; n < 3; n++) {
        std::vector<MtpLenSeq> q = whole;
        for (int b = 0; b < B; b++) {
          if (!whole[b].drafts) continue;
          for (int i = 0; i < n; i++) qd[b][i] = qp[b][i];
          qd[b][n] = rnd();  // (draft n + 1's own: not drawn yet — any value)
          q[b].qp = qd[b].data(), q[b].drafts = n + 1;
        }
        if (!mtp_len_more(q, c, n)) break;
      }
      std::vector<MtpLenSeq> got = whole;
      for (int b = 0; b < B; b++)
        if (whole[b].drafts) got[b].drafts = n;
      const auto kc = mtp_lengths(got, c);
      trials++, cut += n < 3;
      bool same = kc == kw;
      CHECK(same, "step by step %d drafts: lengths differ from the whole chain (trial %d, B %d)", n, t, B);
      if (!same) break;
    }
    std::printf("P3006: %d rounds, the third draft not drawn in %d — lengths as the whole chain's\n", trials, cut);
  }
  {  // a copy in a shared round (spec_round_copy): copied tokens, no qp — whole (≤ cap − 1 at any temperature), its
     // rows counted in the round; past the table's rows every draft
    MtpLenSeq cp{nullptr, 10, 0, false};
    cp.copy = true;
    MtpLenSeq cs = cp;
    cs.cap = 6, cs.prob = true;
    const MtpCost c = cost(20.f, 1.f);
    const auto k = mtp_lengths({seq(q1), cp}, c), k1 = mtp_lengths({seq(q1), seq(q1)}, c);
    CHECK(k[1] == 10, "copy: every copied token (%d)", k[1]);
    CHECK(k[0] <= k1[0] && 2 + k[0] + k[1] <= c.rmax, "copy rows in the round: %d (without %d)", k[0], k1[0]);
    CHECK(mtp_lengths({seq(q1), cs}, c)[1] == 5, "sampled copy at cap 6: 5");
    CHECK(mtp_lengths({cs}, MtpCost{})[0] == 5, "copy, no table: cap 6 → 5");
    MtpLenSeq cl = cp;
    cl.drafts = 15;
    const auto kl = mtp_lengths({seq(q1), cl}, c);
    CHECK(kl[0] == 3 && kl[1] == 15, "rows past the table: every draft (%d / %d)", kl[0], kl[1]);
  }
  std::printf("%s (%d failed)\n", bad ? "FAILED" : "OK", bad);
  return bad != 0;
}
