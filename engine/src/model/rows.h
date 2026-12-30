// rows.h — P4940 dsa_wsplit / P4804 moe_rsplit: a row range of a packed weight as a weight of its own (a view: no
// copy, the whole owns the bytes and frees them). Both packed layouts are tile-major — kernels/gemm (gemm.h GemmLin: w
// [npad/16][k/32][512 B], mxfp8_a8 s [npad/16][k/128][16 rows][4 B]) and kernels/linear (linear.h Lin: bf16 w
// [npad/16][k/32][1024 B], P013's 12-bit pk [npad/16][k/32][768 B] with a base byte a row and a tile's exception list
// pk_x[pk_xo[T] … pk_xo[T + 1]) in absolute indices) — so rows [r0, r0 + n) of whole 16-row tiles are the whole's bytes
// from tile r0 / 16 on. A view keeps the whole's K split (the split rule would pick another for fewer rows): each
// output column's chain over K and its split sums are the whole call's, so a view's output columns are the whole's
// bits (engine/tests/test_wsplit.py). r0 and n multiples of 64 (the kernels' 64-row CTA blocks: npad = n).
#pragma once
#include "core/log.h"
#include "kernels/gemm/gemm.h"
#include "kernels/linear/linear.h"

namespace PLUS_NS {

// mxfp8_a8, no glu / groups
inline GemmLin gemm_rows(const GemmLin& L, int r0, int n) {
  if (L.fmt != kGemmMxfp8A8 || L.glu || L.groups != 1 || r0 % 64 || n % 64 || n <= 0 || r0 + n > L.n)
    qlog::fail("rows", "gemm rows %d + %d of %d (format %d, glu %d, groups %d)", r0, n, L.n, L.fmt, L.glu, L.groups);
  GemmLin V = L;
  V.n = V.npad = n;
  const size_t t0 = size_t(r0) / 16;
  V.w = L.w + t0 * (L.k / 32) * 512;
  V.s = L.s + t0 * (L.k / 128) * 64;
  return V;
}

// bf16 (with or without P013's 12-bit copy), no INT8 copy
inline Lin lin_rows(const Lin& L, int r0, int n) {
  if (L.fmt != WMat::BF16 || L.q8 || r0 % 64 || n % 64 || n <= 0 || r0 + n > L.n)
    qlog::fail("rows", "lin rows %d + %d of %d (format %d)", r0, n, L.n, L.fmt);
  Lin V = L;
  V.n = V.npad = n;
  const size_t t0 = size_t(r0) / 16, kb = size_t(L.k) / 32;
  if (L.w) V.w = static_cast<uint8_t*>(L.w) + t0 * kb * 1024;
  if (L.pk) V.pk = L.pk + t0 * kb * 768, V.pk_base = L.pk_base + r0, V.pk_xo = L.pk_xo + t0;
  return V;
}

}  // namespace PLUS_NS
