// consts.h — Mistral 5 Nano's part of core/common.h (included at its end, namespace PLUS_NS): params.json's text-model
// numbers the step assembly needs (checked at load: model/load.cc, kernels/* each check their own shapes). Formats:
// docs/model.md "Precision of the official path" — DSA / indexer wq_b / dense / shared / mtp_linear MXFP8 W8A8 (BF16 +
// qscale rounded once at load), routed experts MXFP4 W4A8, GDP / latent / indexer wk / embedding / lm_head bf16 (lm_head
// fp32 logits, router fp32 GEMM: bf16 MMA with fp32 sums), DSA KV and indexer keys FP8.
#pragma once

constexpr int kHidden = 3072;                    // dim
constexpr int kVocab = 262144, kVocabHalf = kVocab / 2;  // tekken v15 (1,000 special ids first); TP2: a rank's half
constexpr int kDenseHidden = 12288, kSharedHidden = 4096;  // dense FFN / shared expert hidden (a rank: ÷ world)
constexpr int kSubLayers = 72;                   // hybrid_layer_pattern's sublayers
constexpr int kBlocks = 40;                      // mixer + at most one FFN (F/common/layer_pattern.py)
constexpr int kGdpLayers = 32, kDsaLayers = 8, kMoeLayers = 28, kDenseLayers = 4;
constexpr int kStreams = 3;                      // residual.wide_residual.num_residuals
constexpr float kNormEps = 1e-5f;                // norm_eps
constexpr float kMaxForget = 0.1f;               // residual.wide_residual.retention.max_forget
constexpr int kBos = 1, kEos = 2, kImgTok = 10;  // <s>, </s>, [IMG]
// params.json hybrid_layer_pattern: M GDP mixer, * DSA mixer, E MoE, - dense FFN
constexpr const char* kPattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
