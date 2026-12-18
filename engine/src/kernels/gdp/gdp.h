// gdp.h — Gated DeltaProduct mixer core of one GDP layer on this rank (docs/model.md "GDP mixer"; Mistral's vLLM fork
// @16916ca8 F/gdp.py, F/gdp_decode_prep.py): 12 heads a rank (24 / TP2, contiguous halves), q / k 128, v 64, three
// Householder updates a token, conv 4, mamba2 output gate. The input is the merged projection row (below); the output
// is core [M, 768] bf16, the input of wo (row-parallel, all-reduce bf16).
//
// ---- math (per token t, head h; all fp32 unless noted) — the fork's, rounding placement ours ---------------------
//   conv     c = Σ_{i<4} x[t−3+i]·w[i] (x the bf16 pre-conv row, w the bf16 tap: exact fp32 products, fma chain in tap
//            order — F/gdp_decode_prep.py:100-107), y = bf16(c / (1 + e^−c)) for q | k_u | v_u channels
//   l2norm   q̂ = q / sqrt(Σq² + 1e-6) · 128^-½ ; k̂_u = k_u / sqrt(Σk_u² + 1e-6), each key on its own
//   gate     e^g = exp(−exp(A_log)·softplus(d + dt_bias)) (softplus linear above 20; no lower bound in this checkpoint)
//   β        β_u = sigmoid(b_u) fp32 (never rounded to bf16: F/gdp.py:930-936)
//   rule     S ← e^g·S once; for u = 0, 1, 2: δ_u = β_u·(v_u − S·k̂_u), S ← S + δ_u·k̂_uᵀ; o = bf16(S·q̂) (S [64][128])
//            — evaluated in the library's product form (kernels/delta/delta.cuh: one round of row reductions on e^g·S
//            and the Gram scalars k̂_w·k̂_u, q̂·k̂_u; the same rule in exact arithmetic)
//   out      u = o·(z·sigmoid(z)) (o, z bf16), core = bf16((u·rsqrt(Σ_64 u²/64 + 1e-5))·w_h) — RMSNormGated(group 64,
//            norm_before_gate False, silu), one weight row per head (o_norm.weight [24·64])
// Not bit-matched to the fork's kernels (cuDNN Frost / FlashInfer Cake / FLA, their orders and approximations); checked
// against a torch fp32 form of the same math (tests/test_delta.py gdp) and later by the reference gate.
//
// ---- regimes (step-kind flag from the model) ----------------------------------------------------------------------
//   dec      the common delta-rule library's decode / verify / commit (delta.cuh, GdpPolicy in gdp.cu): one CTA pair
//            (cluster) a (head, sequence), each CTA 32 v rows of S in registers, chunks of ≤ 4 rows on chip. Verify
//            records each row (e^g, δ, k̂, pre-conv x), S not written; the next verify replays its kept rows first;
//            gdp_commit applies pending rows without a verify (flush). verify + commit(n) == plain on those n rows.
//   prefill  the library prefill (delta_pf.cuh): the same arithmetic warp-specialised, chunks of 8 rows — core, o, S
//            and conv state bitwise the dec kind's for the same rows (so the step kind never changes a bit, and a
//            prompt split anywhere gives the bits of one call). P2960 gdp_pf_wide: its wide form (delta_pfw.cuh), a
//            head's 64 v rows on kGdpPfNC CTAs (a cluster) instead of two — 48 SMs instead of 24 — with 16 preparing
//            warps a CTA, then the gated norm as a second kernel in place on core: bitwise delta_pf.
// Both: deterministic, batch-invariant (a sequence's rows never depend on the others), graph-capturable (device-indexed
// states / rows), no global scratch.
#pragma once
#include "core/common.h"
#include "kernels/delta/delta.h"

namespace PLUS_NS {

class Weights;

// ---- shape (per rank, TP2; params.json gdp) ---------------------------------------------------------------------------
constexpr int kGdpH = 12;                                // heads a rank (n_qk_heads = n_v_heads = 24)
constexpr int kGdpU = 3;                                 // Householder updates a token (num_householder)
constexpr int kGdpDK = 128, kGdpDV = 64;                 // q / k head dim, v head dim
constexpr int kGdpQ = kGdpH * kGdpDK;                    // 1536 q channels
constexpr int kGdpK = kGdpH * kGdpU * kGdpDK;            // 4608 k channels [h][u][128]
constexpr int kGdpV = kGdpH * kGdpU * kGdpDV;            // 2304 v channels [h][u][64]
constexpr int kGdpQKV = kGdpQ + kGdpK + kGdpV;           // 8448 pre-conv channels q | k | v
constexpr int kGdpCore = kGdpH * kGdpDV;                 // 768: z and core width
// The merged input projection of the layer (one bf16 Lin, x [M, 3072] → y [M, 9264], fp32 accumulate, bf16 out): this
// rank's rows of wq | wk | wv | wo_gate | w_decay | w_beta, each in checkpoint row order (the rank's contiguous half).
// Columns of y: [q | k | v 8448 | z 768 | decay 12 | β 36 ([h][u], column h·3 + u)].
constexpr int kGdpZ0 = kGdpQKV;                          // 8448
constexpr int kGdpD0 = kGdpZ0 + kGdpCore;                // 9216
constexpr int kGdpB0 = kGdpD0 + kGdpH;                   // 9228
constexpr int kGdpN = kGdpB0 + kGdpH * kGdpU;            // 9264 (row 18,528 B: 16-B multiple)
constexpr float kGdpNormEps = 1e-5f, kGdpL2Eps = 1e-6f;
constexpr int kGdpRecRows = 16;  // rows of one sequence in one verify call: the last token + up to 3 MTP drafts, or
                                 // a P168 copy round's 15 copied tokens (server decode.copy_rows 16 — Qwen3.8's GDN form)
constexpr int kGdpPfTC = 8;     // prefill chunk rows
constexpr int kGdpPfNC = 4;     // P2960: CTAs a head of the wide prefill (12 heads × 4 = 48 SMs)

struct GdpW {
  const bf16* conv_w = nullptr;   // [8448][4] q | k | v taps of this rank (q_conv1d | k_conv1d | v_conv1d slices)
  const float* A = nullptr;       // [12] −exp(A_log) (fp32 from the bf16 checkpoint value)
  const float* dt_bias = nullptr; // [12]
  const bf16* norm_w = nullptr;   // [12][64] o_norm.weight slice
};
// Reads layers.<layer>.attention.{q,k,v}_conv1d.weight, decay.A_log, decay.dt_bias, o_norm.weight (this rank's slices:
// the tensor table splits each along dim 0 in halves) into one device block. The projections are the caller's.
GdpW gdp_upload(const Weights& W, int layer);

// Row inputs from the merged projection y (row stride ld ≥ kGdpN elements, ld·2 a 16-B multiple, y 16-B aligned).
using GdpIn = delta::In;
GdpIn gdp_in(const bf16* y, long ld = kGdpN);

// ---- per-sequence state: one blob per (sequence, layer) ------------------------------------------------------------
// S [12][64 (v)][128 (k)] fp32 | conv [3][8448] bf16 (the last 3 pre-conv rows, oldest first). A new sequence starts
// from a zeroed blob. The blob is the prefix-checkpoint unit (core/cache.h state kind: snapshot / restore copy whole
// blobs) — after gdp_commit of any pending verify rows.
using GdpState = delta::State;
size_t gdp_state_bytes();           // 393,216 + 50,688 = 443,904 B (16-B multiple; 32 layers: 13.55 MiB a slot)
GdpState gdp_state_at(void* blob);  // carve S | conv out of one blob (host only)

enum class GdpKind : int { dec = 0, prefill = 1 };

// One layer, all sequences: core [M][768] (row stride 768). states [B] device array (sequence b's state of this layer),
// seq_start [B+1] device. o_tap: if not null, [M][768] bf16 delta-rule output before the gated norm (reference gate).
// dec: P380 dec_pdl at M ≤ 64 (launched as a programmatic dependent). Pending verify rows must be committed first.
void gdp_forward(GdpKind kind, const GdpW& w, const GdpIn& in, bf16* core, GdpState* const* states,
                 const int* seq_start, int B, int M, cudaStream_t s, bf16* o_tap = nullptr);

// ---- speculative verify (dec kind): record the rows, keep the first n later ----------------------------------------
// Record of one sequence, one layer: kGdpRecRows row records of gdp_rec_row_bytes() each (core/cache.h record mode:
// rec_bytes = gdp_rec_row_bytes(), rec_rows = kGdpRecRows), row t = the t-th row of the sequence in the last verify.
// One row record: e^g [12] f32 | δ [12][3][64] f32 | k̂ [12][3][128] f32 (l2-normalised, as used) | x [8448] bf16
// (pre-conv row). The Rec pointers are row 0's fields; row t is gdp_rec_row_bytes() further.
using GdpRec = delta::Rec;
constexpr size_t kGdpRecRowBytes = size_t(kGdpH) * 4 + size_t(kGdpV) * 4 + size_t(kGdpK) * 4 + size_t(kGdpQKV) * 2;
inline size_t gdp_rec_row_bytes() { return kGdpRecRowBytes; }  // 48 + 9,216 + 18,432 + 16,896 = 44,592 B
size_t gdp_rec_bytes();          // kGdpRecRows rows = 713,472 B (32 layers: 21.8 MiB a slot)
GdpRec gdp_rec_at(void* base);   // host only, no allocation

// Verify step: per sequence b, first the pending rows 0 … npend[b]−1 of *pend[b] are applied (S replay + conv shift,
// committed S and conv state written back; npend[b] ≤ 0: none), then the new rows run on that state: core written
// exactly as gdp_forward would, rows recorded into *recs[b], S / conv state not advanced by them (they become the next
// pending rows). Every sequence ≤ kGdpRecRows rows (more fails on the host / traps). recs and pend may be the same
// records (in place) or alternate (double-buffered).
void gdp_verify(const GdpW& w, const GdpIn& in, bf16* core, GdpState* const* states, GdpRec* const* recs,
                GdpRec* const* pend, const int* npend, const int* seq_start, int B, int M, cudaStream_t s);
// Apply pending rows without a new verify (all layers in one launch): pair p = l·B + b advances *states[p] by the first
// n[b] rows of *recs[p]. states, recs [L·B], n [B] device; n[b] ≤ 0: unchanged.
void gdp_commit(GdpState* const* states, GdpRec* const* recs, const int* n, int L, int B, cudaStream_t s);

}  // namespace PLUS_NS
