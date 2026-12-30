// route_dev.cuh — Mistral 5 Nano's MoE route of one row by one warp from P4804's rx row (device code; contract: moe.h
// moe_route, moe_route_rx, moe_route_crx / _crec). Included by kernels/moe/moe.cu (k_route_c) and kernels/wres/wres.cu
// (P4948: the route in the GDP mixer's fused all-reduce kernel, from the summed rx row in shared memory). The arithmetic
// is moe.cu k_route's — the fork's _sigmoid_bias_topk_kernel: σ = Triton's tl.sigmoid (ex2.approx of −l · log2 e,
// div.full), key σ + bias (NaN → +inf), topk_blocked<16, 10>, the 16-slot tree Σ, w = div.full(σ, Σ) · 3.16. The row
// pointers are generic (shared or global memory written earlier in the same kernel: plain loads, no read-only path).
#pragma once
#include <cstdint>

#include "kernels/moe/moe.h"
#include "kernels/moe_common/route.cuh"

namespace PLUS_NS {
namespace moe_dev {

__device__ __forceinline__ float div_full(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float tl_exp(float x) {
  float r;
  asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(__fmul_rn(x, 1.4426950408889634f)));
  return r;
}
__device__ __forceinline__ float tl_sigmoid(float x) { return div_full(1.0f, __fadd_rn(1.0f, tl_exp(-x))); }
// an rx byte: an integer-valued bf16 (0 … 255) → the integer
__device__ __forceinline__ uint32_t rx_byte(uint16_t h) { return uint32_t(__uint_as_float(uint32_t(h) << 16)); }

// k_route's tail on a lane's 16 slots (experts 16·lane + j): the rounds, the tree Σ, ids / w of the row (lanes < 10)
__device__ __forceinline__ void route_tail(uint32_t (&key)[16], const float (&s)[16], int lane, int* ids, float* w) {
  int id;
  uint32_t kv;
  float sv;
  moe_common::topk_blocked<16, kMoeTopK>(key, s, lane, id, kv, sv);
  float t = lane < kMoeTopK ? sv : 0.f;
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) t = __fadd_rn(t, __shfl_xor_sync(0xffffffffu, t, o));
  if (lane < kMoeTopK) {
    ids[lane] = id;
    w[lane] = __fmul_rn(div_full(sv, t), kMoeRoutedScale);
  }
}

// moe_route_rx's row: rx [kRxW] (P4804's logits form, summed), bias [512] → ids / w [10] (k_route<RX = true>)
__device__ __forceinline__ void route_rx_row(const bf16* rx, const float* bias, int lane, int* ids, float* w) {
  const int e0 = 16 * lane, part = e0 >> 8, i0 = e0 & 255;
  uint32_t u[16] = {};
#pragma unroll
  for (int p = 0; p < 4; p++) {
    const uint4* q = reinterpret_cast<const uint4*>(rx + kRxR + part * 1024 + p * 256 + i0);
    const uint4 a = q[0], b = q[1];
    const uint32_t v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 8; i++) {
      u[2 * i] |= rx_byte(uint16_t(v[i] & 0xFFFFu)) << (8 * p);
      u[2 * i + 1] |= rx_byte(uint16_t(v[i] >> 16)) << (8 * p);
    }
  }
  float s[16];
  uint32_t key[16];
  const float4* bp = reinterpret_cast<const float4*>(bias + 16 * lane);
#pragma unroll
  for (int q = 0; q < 4; q++) {
    const float4 b = __ldg(bp + q);
    const float bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int j = 4 * q + i;
      s[j] = tl_sigmoid(__uint_as_float(u[j]));
      float k = __fadd_rn(s[j], bv[i]);
      if (k != k) k = __int_as_float(0x7f800000);  // NaN → +inf
      key[j] = moe_common::okey(k);
    }
  }
  route_tail(key, s, lane, ids, w);
}

// P4945's row: both ranks' candidate records (moe.h), RX: in the summed rx row [kRcW] (integer bf16 bytes at kRcC + p ·
// 64), else raw (rank p's at byte p · 64) → ids / w [10]: lane c < 20 makes candidate c's σ and key, the 20 placed in
// k_route's lane layout (the other slots key 0, s 0), then k_route's tail
template <bool RX>
__device__ __forceinline__ void route_c_row(const void* row, const float* bias, int lane, int* ids, float* w) {
  uint32_t lb = 0;
  int e = 0;
  if (lane < 2 * kMoeTopK) {
    const int p = lane / kMoeTopK, k = lane % kMoeTopK;
    if constexpr (RX) {
      const uint16_t* x = reinterpret_cast<const uint16_t*>(static_cast<const bf16*>(row) + kRcC + p * kRcRec);
#pragma unroll
      for (int i = 0; i < 4; i++) lb |= rx_byte(x[4 * k + i]) << (8 * i);
      e = int(rx_byte(x[40 + 2 * k]) | rx_byte(x[41 + 2 * k]) << 8);
    } else {
      const uint8_t* x = static_cast<const uint8_t*>(row) + p * kRcRec;
      lb = reinterpret_cast<const uint32_t*>(x)[k];
      e = int(reinterpret_cast<const uint16_t*>(x + 40)[k]);
    }
    e &= kMoeExperts - 1;  // (a valid record holds ids < 512; a stray one stays in range)
  }
  const float sc = tl_sigmoid(__uint_as_float(lb));
  float kk = __fadd_rn(sc, __ldg(bias + e));
  if (kk != kk) kk = __int_as_float(0x7f800000);
  const uint32_t kc = moe_common::okey(kk);
  uint32_t key[16];
  float s[16];
#pragma unroll
  for (int j = 0; j < 16; j++) key[j] = 0, s[j] = 0.f;
#pragma unroll
  for (int c = 0; c < 2 * kMoeTopK; c++) {
    const int ec = __shfl_sync(0xffffffffu, e, c);
    const uint32_t kcc = __shfl_sync(0xffffffffu, kc, c);
    const float scc = __shfl_sync(0xffffffffu, sc, c);
    if ((ec >> 4) == lane) {
#pragma unroll
      for (int j = 0; j < 16; j++)
        if (j == (ec & 15)) key[j] = kcc, s[j] = scc;
    }
  }
  route_tail(key, s, lane, ids, w);
}

}  // namespace moe_dev
}  // namespace PLUS_NS
