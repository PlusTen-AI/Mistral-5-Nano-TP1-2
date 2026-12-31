// layer.h — the step's activation buffers of Mistral 5 Nano on this rank and their program buffer ids (model.h has the
// forward; layer.cc the op table on core/program; the weights: model/load.h BlockW).
#pragma once
#include "model/model.h"

namespace PLUS_NS {

constexpr int kSfJoin = kHidden + kMoeLatent;  // SF's row (elements) while P4670 moe_join is on: shared ‖ latent partial
constexpr int kRwp = 96;                        // RWP's row (bytes): ids at 0, weights at 48

// [max_rows][…] each (row bytes in the comments); taps-only buffers are made at the first set_taps. World 1 (model.h):
// the GDP rows at 24 heads, H1 at the dense 12288; CAND2, PART, LSE, PART2, LSE2, LOGH not made (null; ids −1).
struct Engine::Bufs {
  bf16* S;               // the three residual streams [3][3072] 18 KiB (kernels/wres: in place)
  bf16* E;               // the input embedding 6 KiB (vocab half, then the all-reduce)
  bf16* A;               // the mixer read, normed 6 KiB
  uint8_t *AQ, *AQS;     // … its MXFP8 bytes (a DSA block's q / k / v activation): e4m3 3072 · ue8m0 96
  bf16* C;               // the MoE shortcut read, normed 6 KiB (router, latent down)
  uint8_t *FQ, *FQS;     // the FFN read's MXFP8 bytes (dense / shared w1 activation): e4m3 3072 · ue8m0 96
  bf16* U;               // a mixer's output 6 KiB (after its all-reduce)
  // GDP
  bf16* Y;               // the merged projection [9264] 18,528 B (world 1: [18528])
  bf16* CORE;            // the gated-norm output [768] (this rank's 12 heads; world 1: [1536], 24)
  // DSA
  bf16* QKV;             // q 4096 | k 256 | v 256
  bf16* QN;              // the indexer query's LayerNorm₃₀₇₂ 6 KiB
  bf16* IQ;              // indexer q [4][128]
  bf16* KW;              // [wk 128 | weights_proj 4] (bf16 linear)
  uint8_t* Q8;           // indexer q8 [4][128]
  float* WQ;             // indexer head weights [4]
  DsaCand* CAND;         // this rank's lists [2048] 16 KiB
  DsaCand* CAND2;        // both ranks' [2][rows][2048] (a lane's at 2·r0 rows)
  int *IDX, *CNT;        // the merged selection [2048] · its count
  float *PART, *LSE;     // this rank's partial [16][256] fp32 16 KiB · lse [16]
  float *PART2, *LSE2;   // both ranks' [2][4096] · [2][16] (rank order)
  bf16* O;               // the merged attention output [4096] (wo's input; world 1: dsa_attn's own)
  // FFN
  bf16* H1;              // dense / shared w1 output (clamped ReLU²) [6144] / [2048] (world 1: [12288] / [4096])
  bf16* F;               // dense w2 output (after its all-reduce) 6 KiB
  // the MoE's shared w2 output [3072] 6 KiB (after its all-reduce) — P4670 moe_join: [shared 3072 | the experts'
  // latent partial 768] 7,680 B a row, both all-reduced in one call (the buffer's program rows re-typed per step)
  bf16* SF;
  float* RL;             // router logits [512] fp32
  int* RID;              // [10] expert ids (slot order)
  float* RW;             // [10] weights
  // the route's rows as the program moves them (SP steps: the route copies its rows here, the experts take every row
  // back into RID / RW — 40-byte rows are not a gather's 16-byte rows): ids [10] | 8 B | w [10] | 8 B = 96 B
  uint8_t* RWP;
  bf16* Z;               // latent [768]
  // P4804 moe_rsplit (TP2 decode): this rank's router logits [256] fp32 and latent columns [384] (kDecMaxRows rows);
  // U's rows then carry kernels/moe's rx rows after them: U [M][3072] ‖ rx [M][kRxW] in one all-reduce (model.cc)
  float* RLT = nullptr;
  bf16* ZT = nullptr;
  bf16* RP;              // this rank's routed partial [768] (all-reduced in place: the latent)
  bf16* RN;              // RMSNorm₇₆₈ of it
  bf16* RT;              // routed [3072] (up_proj)
  // head
  bf16* HN;              // final hidden 6 KiB (readout read + final norm)
  bf16* HR;              // the logit rows' hidden [logit_rows][3072]
  float *LOGH, *LOG;     // [logit_rows][131072] · [logit_rows][262144]
  // the second drafter's taps (P3301; null without it): [5][3072] 30 KiB a row — the attention-norm reads of DSA blocks
  // 3, 12, 22, 32 (the mixer inputs of sublayers 5, 21, 39, 57) and the final readout HN (model/dflash.h)
  bf16* TAP = nullptr;
  // taps only (made at the first set_taps)
  bf16* FY = nullptr;    // the FFN read's normed rows (the fork's `f`; the step needs only its MXFP8 bytes)
  bf16* GO = nullptr;    // GDP: the delta rule's output before the gated norm [768]
  bf16* OCX = nullptr;   // P4887 gdp_owo (TP2): both ranks' gated-norm outputs of a row [2][768] (the whole wo's input)
  // program buffer ids
  int bS, bE, bA, bAQ, bAQS, bC, bFQ, bFQS, bU, bY, bCORE, bQKV, bQN, bIQ, bKW, bQ8, bWQ, bCAND, bCAND2, bIDX, bPART, bPART2, bO,
      bH1, bF, bSF, bRL, bRID, bRW, bRWP, bZ, bRP, bRN, bRT, bHN, bHEAD, bKV, bKEYS, bGDP, bHSP = -1, bTAP = -1,
      bRLT = -1, bZT = -1;
  // names only, one whole each (P4816 / P4817, layer.cc): the side experts' latent partial (U's latent rows / RP) and
  // moe.route.g's ids / w (P4804's halves gathered in a P4816 step) — what the moved experts' fork and join wait on
  int bLAT = -1, bLRT = -1;
  // P4882 dsa_qp: the step's packed KV rows [rows][528] in PART's bytes (a row-split step writes no partials); P4885
  // dsa_fk: the key stages (model.h fk_stage_, a name)
  int bKVP = -1, bKST = -1;
  int bOCX = -1;  // P4887 gdp_owo
};

}  // namespace PLUS_NS
