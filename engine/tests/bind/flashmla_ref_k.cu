// flashmla_ref_k.cu — FlashMLA's output normalization as its source writes it, built the way the fork builds it
// (--use_fast_math: test_dsa.py --rcp compiles this file alone with it), for P4874 dsa_rcp's bits:
//   phase1  output_scale = __fdividef(1.0f, li + exp2f(attn_sink - mi)) (attn_sink −inf: no sinks in Nano), then o ·
//           output_scale (ku::float2_mul: mul.f32x2, round to nearest) — mickaelseznec/FlashMLA@36bfb491
//           csrc/cuda_kernels/sm100/prefill/sparse/mqa/head64_fp8/phase1.cu:276-279, 352-357
//   combine output_scale = 1.0f / (sum + expf(sink - max_lse)) (sink −inf), bf16(acc · output_scale) — combine.cu:65,
//           100-104; acc here = our rank merge's Σ w_r p_r (core/split.h lse_weights / lse_mix's sum, the same
//           operations) so that only the 1 / den form is compared
#include <cuda_bf16.h>

#include "core/split.h"
#include "kernels/latent/math.cuh"

namespace PLUS_NS {
namespace {
__global__ void k_scale(const float* o, const float* l, const float* sink, int n, float* y) {
  const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float mi = 0.f, attn_sink = sink[0];  // (a runtime −inf: nothing folded)
  const float output_scale = __fdividef(1.0f, l[i] + exp2f(attn_sink - mi));
  y[i] = __fmul_rn(o[i], output_scale);
}
// one (row, head) a block of 64 threads × 4 dims (dsa.cu k_merge's layout): p [M][H·256] fp32, lse [M][H]
__global__ void k_combine(const float* p0, const float* l0, const float* p1, const float* l1, const float* sink, int H,
                          __nv_bfloat16* o) {
  const int t = threadIdx.x, h = blockIdx.x % H, r = blockIdx.x / H;
  const float L[2] = {l0[size_t(r) * H + h], l1[size_t(r) * H + h]};
  float w[2];
  const float den = lse_weights(L, w, latent::Exp2{});
  const float output_scale = 1.0f / (den + expf(sink[0] - lse_max(L)));
  const size_t i = size_t(r) * H * 256 + size_t(h) * 256 + 4 * t;
  for (int k = 0; k < 4; ++k) {
    const float acc = den == 0.f ? 0.f : sp_add(sp_mul(p0[i + k], w[0]), sp_mul(p1[i + k], w[1]));
    o[i + k] = __float2bfloat16_rn(den == 0.f ? 0.f : acc * output_scale);
  }
}
}  // namespace
void flashmla_scale(const float* o, const float* l, const float* sink, int n, float* y, cudaStream_t s) {
  k_scale<<<(n + 255) / 256, 256, 0, s>>>(o, l, sink, n, y);
}
void flashmla_combine(const float* p0, const float* l0, const float* p1, const float* l1, const float* sink, int M,
                      int H, __nv_bfloat16* o, cudaStream_t s) {
  k_combine<<<M * H, 64, 0, s>>>(p0, l0, p1, l1, sink, H, o);
}
}  // namespace PLUS_NS
