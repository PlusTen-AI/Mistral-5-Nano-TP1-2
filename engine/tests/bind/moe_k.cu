// moe_k.cu — reference kernels for tests/test_moe.py (kernels/moe): the straight W4A8 chain from row-major layouts
// (k_ref_chain: fmt_mxfp4_a8 k_ref_a8<true>'s arithmetic, a warp a (16-row weight tile, 8-row tile), no packed layout,
// no staging), the h epilogue alone (lat_a8 k_ref_act_q / k_ref_act), and the routing
// written plainly (a thread a row: 10 argmax rounds over the 512 keys, ties → the lower id, the 16-slot tree sum).
#include <cuda_runtime.h>

#include "core/common.h"
#include "kernels/gemm/gemm_prim.cuh"
#include "kernels/expert/lat_a8.cuh"

namespace PLUS_NS {
namespace {
using Act = expert::lata8::CRelu2Fi<16>;
__device__ __forceinline__ float div_full(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float tl_sigmoid(float x) {
  float e;
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(__fmul_rn(-x, 1.4426950408889634f)));
  return div_full(1.0f, __fadd_rn(1.0f, e));
}
__global__ void k_route_ref(const float* lg, const float* bias, int M, int* ids, float* w) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M) return;
  float key[512];
  bool taken[512];
  for (int e = 0; e < 512; e++) {
    float k = __fadd_rn(tl_sigmoid(lg[size_t(row) * 512 + e]), bias[e]);
    key[e] = k != k ? __int_as_float(0x7f800000) : k;
    taken[e] = false;
  }
  float a[16];
  for (int i = 0; i < 16; i++) a[i] = 0.f;
  int sel[10];
  for (int k = 0; k < 10; k++) {
    int b = -1;
    for (int e = 0; e < 512; e++)
      if (!taken[e] && (b < 0 || key[e] > key[b])) b = e;
    taken[b] = true, sel[k] = b, a[k] = tl_sigmoid(lg[size_t(row) * 512 + b]);
  }
  for (int i = 0; i < 8; i++) a[i] = __fadd_rn(a[i], a[i + 8]);
  for (int i = 0; i < 4; i++) a[i] = __fadd_rn(a[i], a[i + 4]);
  for (int i = 0; i < 2; i++) a[i] = __fadd_rn(a[i], a[i + 2]);
  const float t = __fadd_rn(a[0], a[1]);
  for (int k = 0; k < 10; k++) {
    ids[size_t(row) * 10 + k] = sel[k];
    w[size_t(row) * 10 + k] = __fmul_rn(div_full(tl_sigmoid(lg[size_t(row) * 512 + sel[k]]), t), 3.16f);
  }
}
// y [R][N] = per output one fp32 chain of the K/32 blocks in ascending k from 0: mma(acc, A block, B block, sa, sb)
__global__ void k_ref_chain(const uint8_t* __restrict__ aq, const uint8_t* __restrict__ as, int R,
                            const uint8_t* __restrict__ wq, const uint8_t* __restrict__ ws, int N, int K, float* y) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int tile = blockIdx.x, r0 = blockIdx.y * 8, tok = r0 + g, K2 = K / 2, KB = K / 32;
  const bool live = tok < R;
  const uint8_t* wa = wq + size_t(16 * tile + g) * K2;
  const uint8_t* wb = wa + size_t(8) * K2;
  const uint8_t* sr = ws + size_t(16 * tile + g + 8 * (lane & 1)) * KB;
  const uint8_t* xr = aq + size_t(live ? tok : 0) * K;
  auto half = [](const uint8_t* p) { return uint32_t(p[0]) | uint32_t(p[1]) << 8; };
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int kb = 0; kb < KB; kb++) {
    const uint32_t a0 = gk::e2m1x4_expand(half(wa + 16 * kb + 2 * t)), a1 = gk::e2m1x4_expand(half(wb + 16 * kb + 2 * t));
    const uint32_t a2 = gk::e2m1x4_expand(half(wa + 16 * kb + 8 + 2 * t));
    const uint32_t a3 = gk::e2m1x4_expand(half(wb + 16 * kb + 8 + 2 * t));
    const uint32_t b0 = live ? *reinterpret_cast<const uint32_t*>(xr + 32 * kb + 4 * t) : 0u;
    const uint32_t b1 = live ? *reinterpret_cast<const uint32_t*>(xr + 32 * kb + 16 + 4 * t) : 0u;
    const uint32_t sx = live ? as[size_t(tok) * KB + kb] : 0x7Fu;
    gk::mma_e2m1_e4m3(acc, a0, a1, a2, a3, b0, b1, sr[kb], sx);
  }
  for (int c = 0; c < 2; c++) {
    const int col = r0 + 2 * t + c;
    if (col >= R) continue;
    y[size_t(col) * N + 16 * tile + g] = acc[c];
    y[size_t(col) * N + 16 * tile + g + 8] = acc[2 + c];
  }
}
// sector-read probe (P2728 diagnosis): CTA c reads units [c·per, (c + 1)·per) of 32 B — those with (u % P) < Q — by
// cp.async 2 × 16 B into a shared ring (the read-only pattern of k_down_k's live units), 128 threads, 4 groups in flight
__global__ void __launch_bounds__(128) k_sector(const uint8_t* __restrict__ src, int per, int P, int Q, uint32_t* sink) {
  __shared__ __align__(16) uint8_t ring[4][128 * 32];
  const size_t u0 = size_t(blockIdx.x) * per;
  int it = 0;
  for (int b = 0; b < per; b += 128, it++) {
    const int u = b + threadIdx.x;
    if (u < per && int((u0 + u) % P) < Q) {
      uint8_t* d = ring[it & 3] + threadIdx.x * 32;
      gk::cp16(d, src + (u0 + u) * 32, true), gk::cp16(d + 16, src + (u0 + u) * 32 + 16, true);
    }
    gk::cp_commit();
    gk::cp_wait<3>();
  }
  gk::cp_wait<0>();
  __syncthreads();
  if (threadIdx.x == 0 && ring[0][0] == 0x5A && ring[1][1] == 0xA5) sink[blockIdx.x] = 1;
}
}  // namespace

void moe_test_sector(const uint8_t* src, int ctas, int per, int P, int Q, uint32_t* sink, cudaStream_t s) {
  k_sector<<<ctas, 128, 0, s>>>(src, per, P, Q, sink);
}
void moe_test_route_ref(const float* lg, const float* bias, int M, int* ids, float* w, cudaStream_t s) {
  k_route_ref<<<cdiv(M, 64), 64, 0, s>>>(lg, bias, M, ids, w);
}
// y fp32 [R][N] = the straight chain of aq [R][K] e4m3 (scales as [R][K/32] ue8m0) × wq [N][K/2] e2m1 (ws [N][K/32])
void moe_test_ref_a8(const uint8_t* aq, const uint8_t* as, int R, const uint8_t* wq, const uint8_t* ws, int N, int K,
                     float* y, cudaStream_t s) {
  k_ref_chain<<<dim3(N / 16, cdiv(R, 8)), 32, 0, s>>>(aq, as, R, wq, ws, N, K, y);
}
void moe_test_ref_act_q(const float* u, int R, int I, uint8_t* hq, uint8_t* hs, cudaStream_t s) {
  expert::lata8::k_ref_act_q<Act><<<cdiv(R * (I / 32), 4), 128, 0, s>>>(u, R, I, hq, hs);
}
void moe_test_ref_act(const float* u, size_t n, float* h, cudaStream_t s) {
  expert::lata8::k_ref_act<Act><<<unsigned((n + 255) / 256), 256, 0, s>>>(u, n, h);
}

}  // namespace PLUS_NS
