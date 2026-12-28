// lp.cc — the optional iface call prompt_lp (docs/iface.md §1.2): Mistral 5 Nano's hook on the common pass
// (kernels/lp/lp.h). The head is the one the step's head.lm op runs (layer.cc): lm_head bf16 through kernels/linear,
// fp32 logits (lin_forward_f32 — a row's bits never depend on the rows beside it) over HN, the final-norm rows (the
// readout read + norm) every step leaves for all its rows on every rank (a P261 SP step all-gathers them before the
// head; the drafter reads the same rows); this rank's vocabulary part — TP2 the rank's half [131072 · rank, +131072),
// world 1 the whole vocabulary (the record gather is then this rank's own rows). No prompt step skips rows' work, so
// there is no prompt_lp_next.
#include "core/log.h"
#include "model/model.h"

namespace PLUS_NS {

LpOut Engine::prompt_lp(int row0, const std::vector<int>& targets, int top) {
  if (row0 < 0 || row0 + int(targets.size()) > M_)
    qlog::fail("lp", "rows %d … %zu of the last step's %d", row0, row0 + targets.size(), M_);
  if (!lp_) lp_ = std::make_unique<Lp>(*comm_, kVocab, vocab_r_, c_.rank * vocab_r_);
  return lp_->run([this](int r0, int n, float* y, cudaStream_t s) {
    lin_forward_f32(W_.head, HN_ + size_t(r0) * kHidden, y, n, s);
  }, row0, targets, top, s_);
}

// *opt* logit_bias / tok_lp / tok_lp_out (kernels/lp/tok_lp.h): the step's logit rows as step() leaves them — LOG's full
// rows (world 2: the head's halves gathered; every rank the same rows), or (P812) LOGH's half rows a part verify kept;
// logit row r is step row lr_[r], its slot rslot_[lr_[r]]. The drafters' heads write their own buffers: never here.
TokLp& Engine::tok_lp() {
  if (!tl_) tl_ = std::make_unique<TokLp>(c_.slots, c_.logit_rows, kVocab, vocab_r_, c_.rank * vocab_r_);
  return *tl_;
}

LpOut Engine::tok_lp_rows(const std::vector<int>& rows, const std::vector<int>& targets, int top) {
  if (!lp_) lp_ = std::make_unique<Lp>(*comm_, kVocab, vocab_r_, c_.rank * vocab_r_);
  return tok_lp().records(*lp_, rows, targets, top, s_);
}

}  // namespace PLUS_NS
