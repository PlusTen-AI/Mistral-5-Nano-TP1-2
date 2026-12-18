// mtp_k.h — the MTP drafter's own glue kernels (model/mtp.{h,cc}; docs/model.md "MTP drafter"). Everything else the
// drafter runs is a library or model family kernel (kernels/gemm MXFP8 W8A8, kernels/linear bf16 / NVFP4, kernels/dsa,
// kernels/moe, kernels/dsk rms_rows / add_norm, kernels/misc, kernels/sample). Rounding points: vLLM's non-fused
// rms_norm — y = bf16(bf16(x · rsqrt(Σx² / n + eps)) · w), fp32 math — and bf16 residual adds (F/mtp.py: the fused
// add + norm rounds the sum first). Deterministic and batch-invariant: one CTA a row, a fixed block sum (warp xor tree,
// then the warps in order — kernels/dsk's norm_row order).
#pragma once
#include "core/common.h"

namespace PLUS_NS {

// out[b] (bf16 [n], row stride n) = this rank's vocabulary part of the embedding: table[ids[b] − off] when off ≤ ids[b]
// < off + rows, else 0 — a bf16 all-reduce of the ranks' rows is then the full lookup, exactly (one rank non-zero).
// over (null, or device [B] pointers): a non-null over[b] replaces the lookup on this rank with that bf16 row [n] (an
// image token's row: the vision tower's output on the rank that holds it; the other rank passes null and its id lies
// outside its part — image ids are low ids, rank 0's part). n % 8 == 0.
void mtp_embed(const bf16* table, int off, int rows, const int* ids, const bf16* const* over, int B, int n, bf16* out,
               cudaStream_t s);
// y[m] (row stride ldy) = rms_vllm(x[m]) for rows given by pointers xs [M] (device; each a bf16 row of n) — the target's
// hidden rows of a step (anywhere in its buffers), a held prompt row, a previous step's output. n % 8 == 0.
void mtp_rms_ptr(const bf16* const* xs, int M, int n, const bf16* w, float eps, bf16* y, long ldy, cudaStream_t s);
// The layer's end (F/mtp.py: ffn_out = routed + shared; model.norm(ffn_out, residual)):
//   g[m] = rms_vllm(bf16(bf16(routed[m] + shared[m]) + r[m]); w)     rows M, n columns, row strides ld*
void mtp_out_norm(const bf16* routed, long ldr, const bf16* shared, long lds, const bf16* r, long ldres, int M, int n,
                  const bf16* w, float eps, bf16* g, long ldg, cudaStream_t s);

// x (bf16, n elements in place, n % 8 == 0) = bf16(relu2c(x)): the clamped squared ReLU c · tanh(x · fl(1/c)), max 0,
// squared — the MXFP8 GEMM's kEpiRelu2 store on a separate pass (the 4-bit drafter's shared w1: kernels/linear has no
// such epilogue). Elementwise: any n, the same bits a value.
void mtp_relu2(bf16* x, long n, float c, cudaStream_t s);

}  // namespace PLUS_NS
