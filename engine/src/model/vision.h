// vision.h — Mistral 5 Nano's vision tower (Pixtral encoder + 2 × 2 patch merger + GELU-tanh adapter). TP2: the table
// (tools/tensor_table.py vision_rule, bf16 as stored) gives each rank the rows of its 8 heads of wq / wk / wv and its
// half of wo's, w1's, w3's and w2's output rows (d0), every norm and the patch embedding (rep), and rank 0
// pre_mm_projector_norm, the merger and the adapter (own:0). How the tower runs is decided when it is built (at load):
//   · P4818 vis_csplit on — every layer split by columns over the two ranks (Mistral 5 Flash's 12-24 m5fvis form):
//     encode() on both ranks (the command link replays the call with the pixels); both hold the whole residual r
//     [P][2048] and run each layer's norms on all of it; each computes its heads' q ‖ k ‖ v, rope and attention and its
//     half of o's / w13's / w2's output columns, every output element with the whole input row in the one-GPU tower's
//     chain (the same kernels — rope / swiglu at the rank's heads / width: each element's arithmetic unchanged; every
//     Lin split 1, as the whole tower's shapes are), and Init::gather (the engine's all_gather_rows: copies, exact) puts
//     both halves together where the next op needs the whole row — the attention output before o, o's output before
//     the residual add, the swiglu rows before w2, w2's output before the add (after the attention in 2048-row chunks,
//     each gather under the next chunk's op). So every row is the one-GPU tower's bits (engine/tests/test_vision.py
//     split), at half its FLOPs a rank plus 4 gathers a layer. Rank 0 runs the merger and the adapter.
//   · off — the whole tower on rank 0 (the d0 tensors read whole: Weights::raw), nothing on rank 1 (12-18's form).
// Either way rank 0 holds the output and the staging rows and rank 1 writes zeros into the image rows of the summed
// input embedding (put_rows zero: x + 0 = x through the vocabulary-split embedding's bf16 all-reduce) — the drafter's
// image rows as before. World 1 (the table's d0 whole there) and a table that places the whole tower on rank 0 (an
// older own:0 table, the tests' `rep` table) run it whole on that rank.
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
// Memory: this rank's weights (bf16 as stored, kernels/linear Lins; the patch embedding padded to K 640 — the whole
// tower 3.11 GiB, a column half 1.52 + the patch embedding, rank 0 + 0.06 the merger and the adapter) and buffers of
// its own (rank 0: out [kMaxOut][3072], the staging rows [stage_rows][3072]; both: the rope table, the row maps); the
// call's activations (≤ kMaxPatches tower rows, 0.6 GB at the cap; a rank's halves in the qkv rows) in the engine's
// prefill activations (the donors: free between steps), what does not fit there in buffers of its own. Nothing grows
// after construction.
#pragma once
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "core/common.h"
#include "core/transport.h"  // AgPiece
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
  static constexpr int kChunk = 2048;                  // the column split's row chunks (its gathers under the next chunk)
  struct Init {
    const Weights* w = nullptr;
    cudaStream_t s = nullptr;
    int stage_rows = 0;                              // staging rows (a prefill step's rows)
    std::vector<std::pair<void*, size_t>> donors;    // device memory free between steps (the engine's activations)
    // the column split: this rank (0 / 1) and the row gather both ranks call at the same points (core/transport.h
    // AgPiece: rank r's part of row m lands at dst + m·dst_ld + off + r·stride on both), on the stream
    int rank = 0;
    std::function<void(const AgPiece* p, int np, int M)> gather;
    std::function<int(const AgPiece* p, int np, int M)> gather_async;  // the same, asynchronous → a ticket for join
    std::function<void(int ticket)> join;                               // the stream waits for that gather
  };
  // the tower this rank builds from the table and P4818 vis_csplit's state now (it is read here, at load): 0 none, 1
  // the whole tower (the rank with the adapter), 2 this rank's column half of every layer (P4818 on, a d0 table at TP2)
  static int split_of(const Weights& w);
  static bool present(const Weights& w) { return split_of(w) > 0; }
  explicit Vision(const Init& in);
  ~Vision();
  Vision(const Vision&) = delete;
  Vision& operator=(const Vision&) = delete;
  bool has_out() const { return outp_; }  // the merger and the adapter: out() and the staging rows (rank 0)
  int split() const { return W_; }        // 1: the whole tower here, 2: this rank's column half of every layer
  size_t weight_bytes() const { return wbytes_; }
  size_t own_bytes() const { return wbytes_ + obytes_; }  // weights + buffers of its own (device)

  // images (host pixels, read before it returns) → out() [Σ L_i][3072] on the output rank (out_rows() 0 on the
  // other). Throws std::invalid_argument for a call it does not take (a size not a multiple of 28 or above 1540, more
  // than kMaxPatches patches or kMaxImages images) — both ranks alike, before any gather. Synchronizes the stream
  // before it returns.
  void encode(const std::vector<VisImage>& imgs);
  const bf16* out() const { return out_; }
  int out_rows() const { return out_n_; }
  int out_offset(int i) const { return off_.at(size_t(i)); }  // image i's first out() row (the last encode)
  // out() rows [r0, r0 + n) → staging rows [d0, d0 + n) (the next prompt step's given rows; the output rank)
  void stage(int r0, int n, int d0);
  const bf16* staging() const { return stage_; }
  int stage_rows() const { return stage_rows_; }

  // tests: copies of the last encode's stages (device bf16): "patch" (patch embedding) [P][2048], "embed" (ln_pre out),
  // "block<i>" (the residual after block i, 0 … 29), "pre_mm" (pre_mm_projector_norm out) [P][2048], "merged" (patch
  // merger out) [L][2048], "out" [L][3072] — "pre_mm" … "out" on the output rank
  void set_taps(bool on) { taps_on_ = on; }
  std::vector<std::pair<std::string, std::pair<const bf16*, std::vector<long>>>> taps() const;
  const std::vector<float>& rope_host() const { return rope_h_; }  // the rope table (tower.h rope_table)
  // tests: the GPU time of each stage of the encodes while on (a cudaEvent recorded on the stream between stages; the
  // work and its order unchanged — Mistral 5 Flash's / Muse Glimmer 1.5's vision prof), summed over those encodes —
  // (stage, ms) in first-seen order. set_prof(true) clears the sums.
  void set_prof(bool on);
  const std::vector<std::pair<std::string, double>>& prof() const { return prof_acc_; }

 private:
  struct Block {
    Lin qkv, o, w13, w2;
    const bf16 *n1 = nullptr, *n2 = nullptr;
  };
  cudaStream_t s_ = nullptr;
  int stage_rows_ = 0;
  bool outp_ = false;
  int W_ = 1, rank_ = 0, heads_ = vis::kHeads;  // the split, this rank, its heads
  std::function<void(const AgPiece*, int, int)> gather_;
  std::function<int(const AgPiece*, int, int)> gather_async_;
  std::function<void(int)> join_;
  bf16 *Oh_ = nullptr, *Ah_ = nullptr, *Hh_ = nullptr;  // the column split: this rank's attention / o or w2 / swiglu halves
  void gather_cols(const bf16* half, bf16* full, int M, int cols);  // [M][cols / W] halves → [M][cols] rows
  int gather_async(const bf16* half, bf16* full, int r0, int M, int cols);  // rows [r0, r0 + M) of the same → ticket
  void layer_split(const Block& b, const bf16* nxt, int P);  // the column split's layer after its attention (vision.cc)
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
  bool prof_on_ = false;
  std::vector<cudaEvent_t> ev_;
  std::vector<const char*> ev_name_;
  size_t ev_n_ = 0;
  std::vector<std::pair<std::string, double>> prof_acc_;
  void mark(const char* stage);  // (prof) the stream's work since the previous mark is `stage`
  void prof_add(const std::string& stage, double ms);

  void* own(size_t bytes);
  // a tower tensor's bytes and shape: this rank's part (W 2: Weights::slice) or the whole tensor as stored (W 1:
  // Weights::raw — a d0 table's halves read whole on rank 0 with P4818 off)
  std::vector<uint8_t> bytes(const Weights& W, const std::string& name, std::vector<int64_t>* shape) const;
  const bf16* vec(const Weights& W, const std::string& name, size_t elems);  // a bf16 vector → device
  Lin plain(const Weights& W, const std::vector<std::string>& names, int n, int k);  // bf16 [n_i][k] fused along N
  void lin(const Lin& L, const bf16* x, bf16* y, int M);  // row passes of ≤ linear.h kMaxRows
  void tap(const std::string& name, const bf16* src, long rows, long cols);
};

}  // namespace PLUS_NS
