// load.h — Mistral 5 Nano's weights on this rank: the tensor table's placement (tools/tensor_table.py, TP2) in the
// forms the kernels take (docs/model.md "Precision of the official path"). The engine (model.cc) calls load_model()
// once at start; everything is allocated there and nothing later (plan.md §7: no growth while serving). The page cache
// of the shards is dropped by the caller (weights_done) after its own reads (the vision tower, the drafter).
//   bf16 linears (Lin, kernels/linear lin_upload — this rank's slices concatenated along n, vLLM's local order):
//     GDP input [wq ‖ wk ‖ wv ‖ wo_gate ‖ w_decay ‖ w_beta] (the rank's 12 heads: 1536 + 4608 + 2304 + 768 + 12 + 36 =
//     9264 rows — kernels/gdp's merged row, gdp.h kGdpN), wo (the rank's 768 input columns: a partial); MoE router gate
//     [512] (fp32 output: lin_forward_f32), latent down [768 × 3072] and up [3072 × 768] (replicated); indexer
//     [wk ‖ weights_proj] [132]; lm_head (the rank's 131,072 vocabulary rows, fp32 logits)
//   MXFP8 W8A8 linears (GemmLin kGemmMxfp8A8, kernels/gemm gemm_upload): the checkpoint's BF16 + F32 qscale_weight
//     rounded once at load (gemm_mx8_from_bf16: q = e4m3_rne(clamp(W / s, ±448)), the scale's UE8M0 byte — the official
//     load, F/model.py:152-181): DSA [wq ‖ wk ‖ wv] (every head: 4096 + 256 + 256), wo; indexer wq_b; shared expert w1
//     (the rank's 2048 rows) / w2 (its 2048 columns); dense w1 (6144 rows) / w2 (6144 columns)
//   GDP core (kernels/gdp gdp_upload): conv filters, −exp(A_log), dt_bias, o_norm — one device block a layer
//   routed experts (kernels/moe moe_upload: MXFP4 as stored, this rank's halves of the expert hidden, packed)
//   small tensors: norms bf16, router_biases fp32, the wide residual's scalars (Conn)
// Vision: not here (model/vision.h Vision reads its own; the table places it on rank 0). Embedding: this rank's
// vocabulary half, bf16 rows.
// World 1 (tools/tensor_table.py --world 1: one GPU, every tensor whole): the same forms at the whole widths — GDP 24
// heads (input 18,528 rows, wo 1,536 input columns: the whole sum), experts' hidden 4096, shared 4096, dense 12288,
// embedding and lm_head every vocabulary row (262,144); the replicated tensors as at TP2.
#pragma once
#include <string>
#include <vector>

#include "core/common.h"
#include "core/weights.h"
#include "kernels/cert/cert.h"
#include "kernels/gdp/gdp.h"
#include "kernels/gemm/gemm.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"

namespace PLUS_NS {

// one wide-residual connection's scalars (F/wide_residual.py): the stored logits (fp32, exact from BF16) — what
// kernels/wres wres_step takes (WresRead::rho, WresWrite::omega / kappa: rho(), omega(), kappa()) — and the factors
// made here in fp32 the fork's way (host reference values; the wres kernel makes its own): read f_s = bf16(1 / (1 +
// exp(−ρ_s))) (the bf16 value in fp32), write w_s = 2 · (1 / (1 + exp(−ω_s))), retention r_s = fma(1 / (1 + exp(κ_s)),
// −0.1, 1). One device block [18] = ρ 0–2 ‖ ω 3–5 ‖ κ 6–8 ‖ the factors 9–17 (a reader: ρ only, the rest 0).
struct Conn {
  float logit[9] = {};  // ρ ‖ ω ‖ κ as stored
  float f[9] = {};      // read ‖ write ‖ retention factors
  float* d = nullptr;   // device [18]: logit ‖ f
  const float* rho() const { return d; }
  const float* omega() const { return d + 3; }
  const float* kappa() const { return d + 6; }
};

struct GdpLin {
  Lin in;                 // merged input projection [9264][3072] (gdp.h: q | k | v | z | decay | β columns)
  Lin wo;                 // [3072][768]: the rank's input columns (a partial)
  // P4887 gdp_owo (loaded while the patch is on at load, TP2): the whole wo [3072][1536] (both ranks' input halves, bf16,
  // prompt calls only — its own copy, +4.7 MB a layer, 151 MB a rank)
  Lin wof;
  GdpW core;              // kernels/gdp's block (conv taps, A, dt_bias, o_norm)
};
struct DsaW {
  GemmLin qkv, wo, iq;    // MXFP8 W8A8: [wq 4096 ‖ wk 256 ‖ wv 256], wo [3072][4096], indexer wq_b [512][3072]
  // P4940 dsa_wsplit (TP2; model/rows.h views of qkv / wo, the whole's K split): q's halves (heads 0–7 / 8–15: rows
  // 0 / 2048), [wk ‖ wv] (rows 4096 …), wo's output halves (rows 0 / 1536)
  GemmLin qh[2], kvh, oh[2];
  Lin ikw;                // bf16 [wk 128 ‖ weights_proj 4]
  bf16 *iqn_w = nullptr, *iqn_b = nullptr, *ikn_w = nullptr, *ikn_b = nullptr;
};
struct MoeW {
  Lin router, down, up;   // router: fp32 output (lin_forward_f32)
  Lin rh[2], dh[2];       // P4804 moe_rsplit (TP2; model/rows.h views): router rows 0 / 256, latent down rows 0 / 384
  Lin uh[2];              // P4816 moe_lat_mix (TP2; model/rows.h views): the latent up's output rows 0 / 1536
  float* bias = nullptr;  // router_biases [512]
  bf16* lnorm = nullptr;  // routed_expert_norm [768]
  bf16* sc_norm = nullptr;  // shortcut_moe_pre_norm [3072]
  GemmLin sh1, sh2;       // shared expert, MXFP8 W8A8 (w1: the rank's 2048 rows, w2: its 2048 columns)
  MoeExperts* ex = nullptr;  // the 512 routed experts (kernels/moe; null when LoadOpts::experts is false)
};
struct DenseW {
  GemmLin w1, w2;         // MXFP8 W8A8 (w1: the rank's 6144 rows, w2: its 6144 columns)
};

// one block (docs/model.md "Block order"): a mixer (GDP or DSA) and at most one FFN (dense or MoE)
struct BlockW {
  int mix = -1, fsub = -1;        // sublayers of hybrid_layer_pattern (fsub −1: no FFN)
  bool dsa = false;
  char ffn = 0;                   // 0 · 'd' dense · 'm' MoE
  int gi = -1, di = -1;           // GDP / DSA layer index (0 … 31 / 0 … 7)
  Conn attn, ffnc;                // the mixer's and the FFN's connections
  Conn sc;                        // MoE: the shortcut's reader (read only)
  bf16 *attn_norm = nullptr, *ffn_norm = nullptr;
  GdpLin g;
  DsaW d;
  DenseW f;
  MoeW m;
};

struct ModelW {
  std::vector<BlockW> blocks;     // 40
  bf16* embed = nullptr;          // [131072][3072]: this rank's vocabulary half (rows rank · 131072 …)
  Lin head;                       // lm_head, the same rows
  CertHead cert;                  // P840 cert_head: the head's INT8 screen and bound (kernels/cert; built when the patch is on)
  bf16* norm = nullptr;           // final norm
  Conn readout;                   // final read (read only)
  size_t bytes = 0;               // device bytes this loader allocated (Lin / GemmLin padding included)
};

struct LoadOpts {
  bool experts = true;            // the routed experts (kernels/moe moe_upload; false: tests without them)
};
// (the MTP layer `mtp_*` is the drafter's own load: model/mtp.h Mtp::upload)

ModelW load_model(const Weights& W, const LoadOpts& o);
void free_model(ModelW& M);       // every device allocation of load_model

}  // namespace PLUS_NS
