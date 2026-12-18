// glue.h — Mistral 5 Nano's small step kernels outside the families: the vocabulary-half embedding lookup (the step's
// pre op: each rank looks up the ids in its half, the other half's rows 0, then a bf16 all-reduce — exact, x + 0 = x).
#pragma once
#include "core/common.h"

namespace PLUS_NS {

// e [M][H] bf16: row m = table[ids[m] − lo] when lo ≤ ids[m] < lo + rows, else 0 (H a multiple of 8; ids device [M])
void embed_half(const bf16* table, int lo, int rows, int H, const int* ids, int M, bf16* e, cudaStream_t s);

}  // namespace PLUS_NS
