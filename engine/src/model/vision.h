// vision.h — Mistral 5 Nano's vision tower (Pixtral encoder + 2 × 2 patch merger + GELU-tanh adapter) on the rank that
// holds it. TP2: the tower sits on rank 0 only (the table's vision tensors `own:0`, 3.27 GB bf16 as stored); rank 1
// holds nothing (present() false) and writes zeros into the image rows of the summed input embedding (put_rows zero:
// x + 0 = x through the vocab-split embedding's bf16 all-reduce). A table that marks them `rep` runs the same code on
// both ranks (replicated: the same kernels on the same pixels give the same bits; one rank still adds zeros).
// Behaviour = Mistral's vLLM fork @16916ca8 vllm/model_executor/models/pixtral.py (PixtralForConditionalGeneration.
// _process_image_input: VisionTransformer.forward → pre_mm_projector_norm → PatchMerger → VisionLanguageAdapter) with the
// ML5 wrapper (F/model.py:1217-1253: GELU tanh, pre_mm_projector_norm eps 1e-5); kernels/vision/tower.h has each op's
// float operations:
//
//   x      = bf16(pixels)                     the processor's fp32 CHW image (mistral_common: RGB, INTER_AREA to the
//                                             28-px grid, /255, CLIP mean / std) → 14 × 14 patches, (c, py, px) = 588
//   r      = RMSNorm(bf16(x · Wpatchᵀ); ln_pre)                         [P][2048], no bias (patch_conv as a linear)
//   30 ×   n = RMSNorm(r; attention_norm)
//          q ‖ k ‖ v = bf16(n · [Wq ‖ Wk ‖ Wv]ᵀ);  q, k = rope2d(q, k)  16 heads × 128; pairs (2i, 2i + 1): i < 32 by the
//                                                                       patch row, i ≥ 32 by the column (theta 1e4)
//          r = bf16(r + bf16(attention(q, k, v) · Woᵀ))                per image, bidirectional, scale 128^-½ (vit::attn)
//          n = RMSNorm(r; ffn_norm);  r = bf16(r + W2 · silu_mul(W1 · n ‖ W3 · n))     6144
//   n      = RMSNorm(r; pre_mm_projector_norm)
//   m      = bf16(merge2x2(n) · Wmergeᵀ)                               [P/4][2048] (8192 channel-major → 2048)
//   out    = bf16(W_out · gelu_tanh(bf16(W_in · m)))                    [P/4][3072], no biases
// out() rows of image i = [out_offset(i), + L_i), L_i = P_i / 4, in the order of its prompt span's [IMG] tokens (the
// 2 × 2 blocks row-major); the span's [IMG_BREAK] / [IMG_END] rows take the text embedding of their ids.
//
// Memory: weights (bf16, 3.27 GB, kernels/linear Lins; the patch embedding padded to K 640) and buffers of its own (out
// [kMaxOut][3072], the staging rows [stage_rows][3072], the rope table, the row maps); the call's activations (≤
// kMaxPatches tower rows, 0.6 GB at the cap) in the engine's prefill activations (the donors: free between steps), what
// does not fit there in buffers of its own. Nothing grows after construction.
#pragma once
#include <string>
#include <utility>
#include <vector>

#include "core/common.h"
#include "core/weights.h"
#include "kernels/linear/linear.h"
#include "kernels/vision/tower.h"
#include "kernels/vision/vit.h"

namespace PLUS_NS {

// one image of an encode call: the processor's normalized fp32 pixels, CHW (3 × H × W, host), H and W multiples of 28
// (patch 14 × merge 2), each ≤ 1540 (the processor's max_image_size)
struct VisImage {
  const float* chw = nullptr;
  int H = 0, W = 0;
};

class Vision {
 public:
  static constexpr int kMaxPatches = 16384;            // tower rows a call (the largest image: 110 × 110 = 12,100)
  static constexpr int kMaxOut = kMaxPatches / 4;      // output rows a call
  static constexpr int kMaxImages = 64;                // images a call
  static constexpr int kMaxPx = vis::kMaxSide * vis::kPatch;  // 1540 px a side
  static constexpr int kMlpRows = 4096;                // rows a pass of the tower MLP (its gate ‖ up buffer)
  struct Init {
    const Weights* w = nullptr;
    cudaStream_t s = nullptr;
    int stage_rows = 0;                              // staging rows (a prefill step's rows)
    std::vector<std::pair<void*, size_t>> donors;    // device memory free between steps (the engine's activations)
  };
  static bool present(const Weights& w);  // the table places vision_encoder.* on this rank (else no tower)
  explicit Vision(const Init& in);
  ~Vision();
  Vision(const Vision&) = delete;
  Vision& operator=(const Vision&) = delete;
  size_t weight_bytes() const { return wbytes_; }
  size_t own_bytes() const { return wbytes_ + obytes_; }  // weights + buffers of its own (device)

  // images (host pixels, read before it returns) → out() [Σ L_i][3072]. Throws std::invalid_argument for a call it does
  // not take (a size not a multiple of 28 or above 1540, more than kMaxPatches patches or kMaxImages images).
  // Synchronizes the stream before it returns.
  void encode(const std::vector<VisImage>& imgs);
  const bf16* out() const { return out_; }
  int out_rows() const { return out_n_; }
  int out_offset(int i) const { return off_.at(size_t(i)); }  // image i's first out() row (the last encode)
  // out() rows [r0, r0 + n) → staging rows [d0, d0 + n) (the next prompt step's given rows)
  void stage(int r0, int n, int d0);
  const bf16* staging() const { return stage_; }
  int stage_rows() const { return stage_rows_; }

  // tests: copies of the last encode's stages (device bf16): "patch" (patch embedding) [P][2048], "embed" (ln_pre out),
  // "block<i>" (the residual after block i, 0 … 29), "pre_mm" (pre_mm_projector_norm out) [P][2048], "merged" (patch
  // merger out) [L][2048], "out" [L][3072]
  void set_taps(bool on) { taps_on_ = on; }
  std::vector<std::pair<std::string, std::pair<const bf16*, std::vector<long>>>> taps() const;
  const std::vector<float>& rope_host() const { return rope_h_; }  // the rope table (tower.h rope_table)

 private:
  struct Block {
    Lin qkv, o, w13, w2;
    const bf16 *n1 = nullptr, *n2 = nullptr;
  };
  cudaStream_t s_ = nullptr;
  int stage_rows_ = 0;
  size_t wbytes_ = 0, obytes_ = 0;
  std::vector<void*> allocs_;
  std::vector<Lin> lins_;
  Lin patch_, merge_, win_, wout_;
  std::vector<Block> B_;
  const bf16 *ln_pre_ = nullptr, *pre_mm_ = nullptr;
  float* rope_ = nullptr;
  std::vector<float> rope_h_;
  // the call's buffers (donors or own)
  float* pix_ = nullptr;
  bf16 *R_ = nullptr, *A_ = nullptr, *N_ = nullptr, *Q3_ = nullptr, *G_ = nullptr, *H_ = nullptr;
  // persistent: the row maps, the attention tiles, the output, the staging rows
  vis::PatchRow* rows_ = nullptr;
  int2* blocks_ = nullptr;
  int* tiles_ = nullptr;
  bf16 *out_ = nullptr, *stage_ = nullptr;
  int out_n_ = 0;
  std::vector<int> off_;
  bool taps_on_ = false;
  struct Tap {
    bf16* d = nullptr;
    size_t cap = 0;
    std::vector<long> shape;
  };
  std::vector<std::pair<std::string, Tap>> taps_v_;

  void* own(size_t bytes);
  const bf16* vec(const Weights& W, const std::string& name, size_t elems);  // a bf16 vector → device
  Lin plain(const Weights& W, const std::vector<std::string>& names, int n, int k);  // bf16 [n_i][k] fused along N
  void lin(const Lin& L, const bf16* x, bf16* y, int M);  // row passes of ≤ linear.h kMaxRows
  void tap(const std::string& name, const bf16* src, long rows, long cols);
};

}  // namespace PLUS_NS
