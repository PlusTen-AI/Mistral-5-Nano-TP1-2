// tower.h — Mistral 5 Nano's vision-tower ops (Pixtral encoder + patch merger + adapter; model/vision.cc runs them,
// the attention is the common kernels/vision/vit.h vit::attn at head_dim 128, the linears the common kernels/linear
// bf16 Lins). Behaviour = the model maker's serving code, Mistral's vLLM fork @16916ca8
// vllm/model_executor/models/pixtral.py (VisionTransformer.forward_packed, TransformerBlock, Attention,
// apply_rotary_emb_vit, precompute_freqs_cis_2d, PatchMerger, VisionLanguageAdapter) with the ML5 wrapper
// vllm/models/mistral/mistral_large5/nvidia/model.py:1217-1253 (GELU tanh, pre_mm_projector_norm eps = the text
// model's 1e-5): every op's result rounded to bf16 where the fork's bf16 module code rounds, the fp32 work inside an op
// as there (vLLM RMSNorm, SiluAndMul, torch's GELU / complex multiply written as the same C++ expressions); the order of
// a row sum (RMSNorm statistics) and of a GEMM chain is ours (fixed). Every op is row-wise or per element: a row's bits
// never depend on the other rows of the call (deterministic, batch-invariant — several images a call give each image
// the rows it gets alone).
//
// Rows. A call holds images i = 0 … n−1 (each H_i × W_i px, multiples of 28: the processor's resized image), packed in
// order; image i is hp_i × wp_i patches of 14 × 14 px (hp = H / 14, wp = W / 14, both even), row-major = P_i tower rows
// (patch p at ph = p / wp, pw = p % wp); its 2 × 2 merge blocks row-major = L_i = P_i / 4 output rows (block (bi, bj)
// of hp/2 × wp/2) — out row l of image i = the [IMG] token l of its prompt span ([IMG] × wp/2 + [IMG_BREAK]) × hp/2
// with the last [IMG_BREAK] an [IMG_END] (the break / end rows take the text embedding of their ids).
//
// Ops (per value, fp32 unless said; bf16(·) = round to nearest even):
//   pack     x[p][c·196 + py·14 + px] = bf16(pix_i[c][ph·14 + py][pw·14 + px])   (pack_image_patches + .to(bf16)); the
//            processor's fp32 CHW pixels (mistral_common normalize: /255, − CLIP mean, / std); columns 588 … 639 = 0
//   linear   y = bf16(Σ_k x[k] · w[k]) — the common bf16 Lin chain (F.linear without bias: one rounding at the end)
//   rms      r = bf16(r + a) when a is given (the residual add h = x + r), then
//            y = bf16(bf16(r · rsqrt(Σ(r · r) / 2048 + 1e-5)) · w)  (vLLM RMSNorm: fp32 statistics, x · rsqrt rounded to
//            the input dtype, times the bf16 weight); rsqrtf
//   rope     on q (columns 0 … 2047) and k (2048 … 4095) of a qkv row, per head (128 dims): pair i < 64 = dims (2i, 2i + 1)
//            (view_as_complex), turned by (c, s) = tab[ph][i] for i < 32, tab[pw][i] for i ≥ 32 — the host table
//            (rope_table) of precompute_freqs_cis_2d: freqs[j] = 1 / 10000^(2j / 128) (fp32), angle = fp32(pos) ·
//            freqs[2i] (rows) or freqs[2(i − 32) + 1] (columns), (cos, sin) in fp32; (a, b) → (a·c − b·s, a·s + b·c)
//            as c10::complex's operator*= (the same expressions, nvcc's default contraction), one bf16 rounding
//   attn     vit::attn: per image, 16 heads × 128, o = softmax(q kᵀ / √128) v, bidirectional (MMEncoderAttention)
//   swiglu   g = gate (columns 0 … 6143 of w1 ‖ w3's output), u = up (6144 … 12287):
//            h = bf16(bf16(g / (1 + expf(−g))) · u)   (vLLM SiluAndMul: silu rounded to bf16, then the bf16 product)
//   merge    u[l][d·4 + k] = n[row of patch (2bi + k / 2, 2bj + k % 2)][d], k = 0 … 3, l = (bi, bj) row-major per image
//            (PatchMerger.permute: F.unfold(2, stride 2), channel-major)
//   gelu     y = bf16(0.5 · x · (1 + tanhf(β · (x + 0.044715 · x³))))   β = fp32(√2 · 2/√π · 0.5) (torch's GELU tanh)
#pragma once
#include <cstdint>

#include "core/common.h"

namespace PLUS_NS {
namespace vis {

constexpr int kPatch = 14, kPatchFeat = 3 * kPatch * kPatch, kPatchLd = 640;  // 588 features, zeros to a 64 multiple
constexpr int kDim = 2048, kHeads = 16, kHeadDim = 128, kDepth = 30, kInter = 6144, kGateUp = 2 * kInter;
constexpr int kQkv = 3 * kDim;                // q ‖ k ‖ v, head-major 128 each
constexpr int kMerge = 2, kMergeIn = kDim * kMerge * kMerge;  // the 2 × 2 patch merger: 8192 → 2048
constexpr int kOut = 3072;                    // the language model's hidden size (adapter w_in → GELU → w_out)
constexpr int kMaxSide = 110;                 // patches a side (image_size 1540 / 14): the rope table's rows
constexpr int kRopePairs = kHeadDim / 2;      // 64: 32 by the row, 32 by the column
constexpr float kEps = 1e-5f;                 // every norm of the tower and pre_mm_projector_norm (rms_norm_eps)
constexpr float kRopeTheta = 10000.f;

// a patch row of a call: where its image's pixels start (floats into the call's pixel buffer), the image's width in
// pixels, its height in pixels, its (ph, pw) in the grid as (ph << 16) | pw
struct PatchRow {
  int pix, W, H, pos;
};

// the rope table (host): tab[(pos · 64 + i) · 2 + {0, 1}] = (cos, sin) for pos < kMaxSide, i < 64 — pairs i < 32 by
// the row position, i ≥ 32 by the column (precompute_freqs_cis_2d's fp32 values: see rope above)
void rope_table(float* tab);

// pix fp32 (device: the call's images, each CHW), rows [P] (device) → x [P][kPatchLd]
void pack(const float* pix, const PatchRow* rows, int P, bf16* x, cudaStream_t s);
// r [P][2048] (in / out; a [P][2048] added first when given), w [2048] → y [P][2048]
void rms(bf16* r, const bf16* a, const bf16* w, bf16* y, int P, cudaStream_t s);
// qkv [P][3 · heads · 128] in place (heads 16, or 8: a rank's in the column split — q of its heads, k, v): q and k of
// every head rotated (each pair's arithmetic the same for any heads); rows (device) for the positions, tab (device)
// rope_table's
void rope(bf16* qkv, int P, const PatchRow* rows, const float* tab, cudaStream_t s, int heads = kHeads);
// gu [M][2 · inter] (gate ‖ up) → h [M][inter] (inter 6144, or 3072: a rank's in the column split)
void swiglu(const bf16* gu, bf16* h, int M, cudaStream_t s, int inter = kInter);
// n [P][2048] (pre_mm_projector_norm's rows) → u [L][8192]; blocks (device int2 [L]): {the block's top-left patch
// row, its image's patches a row}
void merge(const bf16* n, const int2* blocks, int L, bf16* u, cudaStream_t s);
// x [M][3072] → y [M][3072]
void gelu_tanh(const bf16* x, bf16* y, int M, cudaStream_t s);

// ---- the engine hook (the prompt rows whose input embedding is given) ----------------------------------------------
// e [M][H] bf16: e[rows[i]] = zero ? 0 : src[i] for i < n (rows device int [n], src [n][H]). H a multiple of 8.
// zero: the rank that adds nothing to a summed embedding (x + 0 = x through a bf16 all-reduce).
void put_rows(bf16* e, int H, const int* rows, int n, const bf16* src, bool zero, cudaStream_t s);

}  // namespace vis
}  // namespace PLUS_NS
