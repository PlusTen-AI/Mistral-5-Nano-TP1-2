// glue.h — Mistral 5 Nano's small step kernels outside the families: the vocabulary-half embedding lookup (the step's
// pre op: each rank looks up the ids in its half, the other half's rows 0, then a bf16 all-reduce — exact, x + 0 = x).
#pragma once
#include "core/common.h"

namespace PLUS_NS {

// e [M][H] bf16: row m = table[ids[m] − lo] when lo ≤ ids[m] < lo + rows, else 0 (H a multiple of 8; ids device [M])
void embed_half(const bf16* table, int lo, int rows, int H, const int* ids, int M, bf16* e, cudaStream_t s);

// ---- P813 spec_tree (model.cc tree steps) ---------------------------------------------------------------------------
// dst row i (dst + i·dst_ld bytes) = src row map[i] for i < *n (a device count: a graph's launch holds nmax blocks),
// width bytes (a multiple of 16, rows 16-B aligned)
void tree_gather(const void* src, long src_ld, const int* map, const int* n, int nmax, void* dst, long dst_ld,
                 int width, cudaStream_t s);
// n copies of bytes each (a multiple of 16, 16-B aligned): dst[i] ← src[i] (device pointer arrays)
void copy_spans(const void* const* src, void* const* dst, size_t bytes, int n, cudaStream_t s);

}  // namespace PLUS_NS
