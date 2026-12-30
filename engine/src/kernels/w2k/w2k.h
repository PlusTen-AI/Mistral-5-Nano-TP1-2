// w2k.h — Mistral 5 Nano's shared / dense FFN w2 (MXFP8 W8A8, kernels/gemm's format) at decode: the clamped ReLU²
// input h (bf16 [M][hidden] from w1's kEpiRelu2) is exactly 0 on many neurons; P4808 w2_skip reads only the weight bytes
// of the neurons some row of the call needs.
//
// Per-neuron copy (w2k_make, load time; the GemmLin's packed copy stays for the prefill kind and the larger calls):
// the e4m3 codes as [npad / 64 blocks b][k neurons][64 B] — one 64-B unit a (64-row block, neuron): GB10's DRAM reads
// 64 B at a time (m5n-w2skip u3, 12-25) — byte 16w + 2g + h of unit (b, k) = row 64b + 16w + g + 8h at column k (w < 4
// the block's 16-row tiles, g < 8, h < 2); the same bytes as the packed copy, the scales the GemmLin's (unchanged:
// the official K-axis 1 × 32 ue8m0 blocks).
// The call (w2k_gemm, M ≤ kW2kMaxRows, kEpiBf16): one launch quantizes h by the call's own rule (gemm_act.cuh ActMxBc —
// gemm_act_quant's bytes) into the GemmWs and writes the live mask (bit k: some row's e4m3 byte of neuron k is not ±0);
// the second (a CTA a 64-row block, 8 warps = its 4 tiles × the weight's 2 K splits) copies only the live neurons'
// units (4 lanes a unit) and builds the base's A operands from them — the dec kind's MMA chains (gemm.h: a split's
// k32 blocks in ascending k from 0, then v = p0 + p1) on the same operands, scales and activation bytes: a dead
// neuron's weight bytes are never read and its operand bytes (zero, or another neuron's finite codes) meet an e4m3 ±0
// in every row: products ±0, the same chain, the same output bits.
//
// (test-only) M5N_PROF_ZSTAT=<file>: per (block, M ≤ 64) of the decode / verify steps' w2 calls, the input's zeros
// — bf16 ±0 and e4m3 ±0 after the call's own MXFP8 quantization (ActMxBc, a 32-neuron group a row) —, the neurons zero
// in every row of the call (union-dead) and the k32 groups whose 32 neurons are all union-dead. Host-mapped counters, a
// thread rewrites <file> every 2 s and <file>.final at exit. Unset: nothing is launched.
#pragma once
#include <cstddef>

#include "core/common.h"
#include "kernels/gemm/gemm.h"

namespace PLUS_NS {

constexpr int kW2kMaxRows = 16;  // w2k_gemm's rows a call at most (token tiles 8 / 16)
constexpr int kW2kShRows = 4;    // P4809: the shared w2's calls up to this (P4815: up to kW2kMaxRows)

// the per-neuron copy of L (mxfp8_a8, K split 2, k % 1024 == 0; else nothing is made: false), used by calls of at most
// `rows` rows (≤ kW2kMaxRows); bytes it holds; the rows a call may have to take it (0: no copy)
bool w2k_make(const GemmLin& L, int rows = kW2kMaxRows);
size_t w2k_bytes(const GemmLin& L);
int w2k_rows(const GemmLin& L);
void w2k_free(const GemmLin& L);
// y [M][ldy] bf16 = bf16(x · Lᵀ) bitwise gemm(kGemmDec, {&L, y, ldy, kEpiBf16}, {x, ldx}, M, ws, s) (M ≤ kW2kMaxRows;
// x bf16 [M][ldx]; ws as that call's: q / qs hold the activation, qs past M · k / 32 the live mask)
void w2k_gemm(const GemmLin& L, const bf16* x, int ldx, int M, bf16* y, int ldy, GemmWs& ws, cudaStream_t s);

// the zero probe: reads the env once (call at load, outside any stream capture: it allocates); true when on
bool w2z_on();
// the probe over h [M][ldh] bf16, n neurons (n % 256 == 0) of block `layer` (M ≤ 64; nothing when off)
void w2z_rows(const bf16* h, int ldh, int M, int n, int layer, cudaStream_t s);

}  // namespace PLUS_NS
