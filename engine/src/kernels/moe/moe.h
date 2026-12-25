// moe.h — Mistral 5 Nano's routed latent MoE on this rank (docs/model.md "MoE"; Mistral's vLLM fork @ 16916ca8 F/moe.py,
// F/mxfp4_routed_experts.py, F/flashinfer_cutedsl_mxfp4_moe.py; the expert arithmetic FlashInfer's CuTe W4A8 kernel the
// fork calls). The routing path reads the shortcut c (the MoE's read of the streams before the mixer, normed: bf16
// [M, 3072]); the step (S3) runs:
//   router   l = c · gate.weightᵀ          bf16 [512, 3072], replicated; lin_forward_f32 (bf16 MMA, fp32 out = the
//                                           fork's fp32 GEMM: bf16 products are exact in fp32)
//   route    moe_route (below)
//   down     z = c · routed_expert_down_projᵀ   bf16 [768, 3072], replicated; lin_forward → bf16 [M, 768]
//   experts  moe_experts: z → MXFP8 (FlashInfer's rule) → Σ_k w_k · E_k(z) over this rank's 2048 of the 4096 expert
//            hidden (w1 rows / w2 columns), E(z) = w2 · act(w1 · z), act = clamped ReLU² (limit 16) as FlashInfer's
//            epilogue, h → MXFP8 → part bf16 [M, 768] (the fp32 slot-order sum rounded once: the fork's per-rank bf16
//            output) — kernels/expert/lat_a8.cuh
//   [TP2]    all-reduce part, bf16 (one rounding of the two ranks' sum)
//   norm     moe_latent_norm: RMSNorm768 (routed_expert_norm.weight, eps 1e-5) → bf16 [M, 768]
//   up       routed = norm · routed_expert_up_projᵀ   bf16 [3072, 768], replicated; lin_forward → bf16 [M, 3072]
//   write    routed + shared (each bf16) summed in fp32 in the FFN write, one rounding (the wide residual's)
// The MTP layer's MoE is the same (prefix "mtp_layers.0."). Every kernel deterministic and batch-invariant (a row's
// result never depends on M or the other rows: per-output fixed chains, a plan by integer counting, no float atomics).
// World 1 (one GPU): every expert's whole hidden (4096) on the rank — the same kernels at I 4096 (lat_a8 Shape<512, 10,
// 768, 4096>), the part then the routed latent itself (no all-reduce); the experts and the scratch carry their hidden
// (moe_alloc / moe_scratch `hidden`: kMoeHiddenR TP2, kMoeHidden world 1 — moe_upload takes it from the table's world).
#pragma once
#include <string>

#include "core/common.h"

namespace PLUS_NS {
class Weights;

constexpr int kMoeExperts = 512, kMoeTopK = 10, kMoeLatent = 768, kMoeHidden = 4096;
constexpr int kMoeHiddenR = kMoeHidden / 2;  // TP2: this rank's expert hidden (world 1: kMoeHidden, every column)
constexpr float kMoeRoutedScale = 3.16f;     // params.json moe.routed_scale (fp32, as the fork's Triton argument)
constexpr float kMoeNormEps = 1e-5f;         // norm_eps

// ---- weights: the 512 experts of one MoE layer on this rank (opaque; ~0.86 GB: 1.67 MB an expert) ----------------
// P1200 moe_scale4 (read at moe_alloc): a matrix's weight scales as 2-bit offsets on a per-row base a 16-row tile
// (lat_a8.cuh "compact scales") when every row of that matrix (w1 or w2 of the layer, this rank) spans ≤ 3 scale values,
// else its byte form (logged) — every kernel expands them to the same byte: same bits. w1: 49,152 → 14,336 B an expert
// (1,671,168 → 1,636,352, −2.08 %); w2 (36,096 B less) rarely fits this checkpoint (layer 5: rows span up to 11 / 31).
// P2728 moe_w2_skip (read at moe_alloc): w2's codes per neuron (lat_a8.cuh KL: [6 blocks of 128 latent rows][hidden][64
// B], the same bytes, one copy) — the decode up writes each used expert's live mask, the decode down reads only the
// neurons whose h byte is not ±0 on some pair of the expert (lat_a8 run_k); the prefill tiles read the same layout.
struct MoeExperts;
MoeExperts* moe_alloc(int hidden = kMoeHiddenR);  // hidden: this rank's expert hidden (kMoeHiddenR | kMoeHidden)
size_t moe_expert_bytes(int hidden = kMoeHiddenR);  // device bytes a layer (this rank; P1200 on: the compact form's)
// one expert from this rank's checkpoint bytes (host, row-major): w1 [2048][384] e2m1 pairs (low nibble = even k) +
// w1 scales [2048][24] e8m0, w2 [768][1024] + w2 scales [768][64] (hidden 4096: [4096][384], [4096][24], [768][2048],
// [768][128]) — packed and copied to the device (thread-safe for distinct e)
void moe_expert_put(MoeExperts* E, int e, const uint8_t* w1, const uint8_t* s1, const uint8_t* w2, const uint8_t* s2);
// after the last moe_expert_put: P1200 keeps one scale form a matrix (the compact one when every row fit) and frees the
// other (`what` names the layer in the log); returns bit 0: w1 compact, bit 1: w2 compact
int moe_finish(MoeExperts* E, const char* what);
// all 512 of "<prefix>experts.<e>.w1.weight" / ".w1.weight_scale" / ".w2.weight" / ".w2.weight_scale" (prefix "layers.5.",
// "mtp_layers.0."); tensor table: w1 / w1 scale split d0, w2 / w2 scale split d1 (model/moe_load.cc; world 1: whole —
// the hidden kMoeHidden / W.world()); moe_finish'ed
MoeExperts* moe_upload(const Weights& W, const std::string& prefix);
void moe_free(MoeExperts* E);

// ---- scratch for M ≤ max_rows (one per engine, calls stream-ordered; reserved at start) --------------------------
struct MoeScratch;
// 8192 rows: ~0.44 GB (y fp32 [P][768] 0.25 GB, h MXFP8 [P][2048 + 64] 0.17 GB, P2980's tile list 15 KB, P2728's live
// masks 128 KB — 256 KB at hidden 4096); hidden 4096:
// h [P][4096 + 128] 0.35 GB
size_t moe_scratch_bytes(int max_rows, int hidden = kMoeHiddenR);
MoeScratch* moe_scratch(int max_rows, int hidden = kMoeHiddenR);  // (the experts it serves have the same hidden)
void moe_scratch_free(MoeScratch* s);

// ---- calls -------------------------------------------------------------------------------------------------------
// logits fp32 [M][ldl] (first 512), bias = router_biases fp32 [512] → ids int32 [M][10], w fp32 [M][10] in slot order.
// The fork's _sigmoid_bias_topk_kernel (Triton, bias in score space): σ = 1 / (1 + exp(−l)) as Triton lowers it
// (ex2.approx.f32 of −l · log2 e, div.full.f32), key = σ + bias (NaN → +inf), the 10 largest keys, ties → the lower id,
// slot k = the k-th largest; w_k = σ_k / Σ (div.full; Σ = tl.sum's tree over 16 slots, the last 6 zero: (a_i + a_i+8),
// + 4, + 2, + 1) · 3.16.
void moe_route(const float* logits, int ldl, const float* bias, int M, int* ids, float* w, cudaStream_t s);
// z bf16 [M][ldz] (first 768) and the route → this rank's partial routed latent, part [M][ld] (first 768): bf16 (one
// rounding of the fp32 sum — the step's form before the bf16 all-reduce) or fp32. P2980 moe_pf: M > 64 on lat_a8's
// prefill tiles (pf::run) — same bits.
void moe_experts(const MoeExperts* E, MoeScratch* sc, const bf16* z, int ldz, const int* ids, const float* w, int M,
                 bf16* part, int ld, cudaStream_t s);
void moe_experts_f32(const MoeExperts* E, MoeScratch* sc, const bf16* z, int ldz, const int* ids, const float* w, int M,
                     float* part, int ld, cudaStream_t s);
// RMSNorm768 of the all-reduced r: v = Σ r² (fp32, fixed order) / 768, s = rsqrtf(v + 1e-5), out = bf16(bf16(r · s) · w)
// (vLLM's rms_norm: the normalized row rounded to bf16, then the bf16 weight product rounded)
void moe_latent_norm(const bf16* r, int ldr, const bf16* w, int M, bf16* out, int ldo, cudaStream_t s);
// The last moe_experts call's used experts (the plan's nact) → acc[0] += their count, acc[1] += their bytes on this rank
// (packed w1 + w2 + the scale form each matrix kept, P1200); acc device uint64 [2]. One thread, a plain launch after the
// call, reads nothing the kernels write — the engine's expert-count probe (Engine::expert_count: step_prof --experts, the
// verify step's byte floor; Flash's / DSV4.1's moe_count_used)
void moe_count_used(const MoeExperts* E, const MoeScratch* sc, unsigned long long* acc, cudaStream_t s);

// ---- tests (engine/tests/test_moe.py): the scratch of the last moe_experts call ----------------------------------
struct MoeView {
  const uint8_t *zq, *zs, *hq, *hs;  // [M][768], [M][32 (24 used)], [P][2048], [P][64] (4096: [P][4096], [P][128])
  const float* y;                    // [P][768]
  const int *cnt, *off, *act, *nact, *prow, *pidx;
};
MoeView moe_view(const MoeScratch* s);
// the latent rows' MXFP8 alone (act_rows) into the scratch's zq / zs
void moe_act_rows(MoeScratch* sc, const bf16* z, int ldz, int M, cudaStream_t s);

}  // namespace PLUS_NS
