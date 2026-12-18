// mtp_k.cu — the MTP drafter's glue kernels (contract: mtp_k.h).
#include "kernels/mtp/mtp_k.h"

#include <cuda_bf16.h>

#include <algorithm>

#include "core/log.h"

namespace PLUS_NS {

namespace {

constexpr int kNT = 256;

__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// block sum (fixed order: warp xor tree, then the warps in order — kernels/dsk's); every thread gets the sum
__device__ __forceinline__ float block_sum(float v, float* sm /*[32]*/) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
  __syncthreads();
  if (l == 0) sm[w] = v;
  __syncthreads();
  float a = 0.f;
  for (int i = 0; i < nw; i++) a += sm[i];
  return a;
}
__device__ __forceinline__ void unpack8(uint4 u, float* f) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const float2 x = __bfloat1622float2(p[k]);
    f[2 * k] = x.x, f[2 * k + 1] = x.y;
  }
}
__device__ __forceinline__ uint4 pack8(const float* f) {
  uint4 u;
  __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
  for (int k = 0; k < 4; k++) p[k] = __floats2bfloat162_rn(f[2 * k], f[2 * k + 1]);
  return u;
}
// y = bf16(bf16(x · r) · w), r = rsqrt(Σ x² / n + eps) (x: bf16 values) — vLLM rms_norm
__device__ __forceinline__ void norm_row(const bf16* x, int n, const bf16* w, float eps, bf16* y, float* sm) {
  float ss = 0.f;
  for (int c = threadIdx.x * 8; c < n; c += kNT * 8) {
    float v[8];
    unpack8(*reinterpret_cast<const uint4*>(x + c), v);
#pragma unroll
    for (int e = 0; e < 8; e++) ss = fmaf(v[e], v[e], ss);
  }
  const float r = rsqrtf(block_sum(ss, sm) / float(n) + eps);
  for (int c = threadIdx.x * 8; c < n; c += kNT * 8) {
    float v[8], wv[8], o[8];
    unpack8(*reinterpret_cast<const uint4*>(x + c), v);
    unpack8(*reinterpret_cast<const uint4*>(w + c), wv);
#pragma unroll
    for (int e = 0; e < 8; e++) o[e] = rbf(v[e] * r) * wv[e];
    *reinterpret_cast<uint4*>(y + c) = pack8(o);
  }
}

__global__ void __launch_bounds__(kNT) k_embed(const bf16* __restrict__ table, int off, int rows,
                                               const int* __restrict__ ids, const bf16* const* over, int n, bf16* out) {
  const int b = blockIdx.x;
  const bf16* src = over ? over[b] : nullptr;
  if (!src) {
    const int i = ids[b] - off;
    if (i >= 0 && i < rows) src = table + size_t(i) * n;
  }
  bf16* o = out + size_t(b) * n;
  for (int c = threadIdx.x * 8; c < n; c += kNT * 8)
    *reinterpret_cast<uint4*>(o + c) = src ? *reinterpret_cast<const uint4*>(src + c) : make_uint4(0, 0, 0, 0);
}

__global__ void __launch_bounds__(kNT) k_rms_ptr(const bf16* const* xs, int n, const bf16* __restrict__ w, float eps,
                                                 bf16* y, long ldy) {
  __shared__ float sm[32];
  norm_row(xs[blockIdx.x], n, w, eps, y + blockIdx.x * ldy, sm);
}

// one CTA a row: t = bf16(bf16(a + b) + r) kept in shared memory (n ≤ kMaxN), then its norm
constexpr int kMaxN = 4096;
__global__ void __launch_bounds__(kNT) k_out_norm(const bf16* __restrict__ a, long lda, const bf16* __restrict__ b,
                                                  long ldb, const bf16* __restrict__ r, long ldr, int n,
                                                  const bf16* __restrict__ w, float eps, bf16* g, long ldg) {
  __shared__ float sm[32];
  __shared__ __align__(16) bf16 t[kMaxN];
  const int m = blockIdx.x;
  for (int c = threadIdx.x * 8; c < n; c += kNT * 8) {
    float va[8], vb[8], vr[8], o[8];
    unpack8(*reinterpret_cast<const uint4*>(a + m * lda + c), va);
    unpack8(*reinterpret_cast<const uint4*>(b + m * ldb + c), vb);
    unpack8(*reinterpret_cast<const uint4*>(r + m * ldr + c), vr);
#pragma unroll
    for (int e = 0; e < 8; e++) o[e] = rbf(va[e] + vb[e]) + vr[e];
    *reinterpret_cast<uint4*>(t + c) = pack8(o);
  }
  __syncthreads();  // (each thread reads back its own elements; the barrier only orders the block sum)
  norm_row(t, n, w, eps, g + m * ldg, sm);
}

// the clamped squared ReLU of a bf16 value h: c · tanh(h · ci), max(0, ·) with NaN kept, squared (kernels/gemm
// gemm_fmt.cuh relu2c — the fork's mlp.py:32-35), rounded to bf16
__global__ void k_relu2(bf16* x, long n8, float c, float ci) {
  for (long i = blockIdx.x * long(blockDim.x) + threadIdx.x; i < n8; i += long(gridDim.x) * blockDim.x) {
    float v[8];
    unpack8(reinterpret_cast<const uint4*>(x)[i], v);
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const float cl = __fmul_rn(c, tanhf(__fmul_rn(v[e], ci)));
      const float r = cl != cl ? cl : fmaxf(cl, 0.f);
      v[e] = __fmul_rn(r, r);
    }
    reinterpret_cast<uint4*>(x)[i] = pack8(v);
  }
}

}  // namespace

void mtp_relu2(bf16* x, long n, float c, cudaStream_t s) {
  if (n <= 0) return;
  if (n % 8 || !(c > 0.f)) qlog::fail("mtp", "mtp_relu2: n %ld (a multiple of 8), c %g", n, c);
  const long n8 = n / 8;
  const int blocks = int(std::min<long>((n8 + kNT - 1) / kNT, 96));
  k_relu2<<<blocks, kNT, 0, s>>>(x, n8, c, 1.f / c);
  CUDA_CHECK(cudaGetLastError());
}

void mtp_embed(const bf16* table, int off, int rows, const int* ids, const bf16* const* over, int B, int n, bf16* out,
               cudaStream_t s) {
  if (B <= 0) return;
  k_embed<<<B, kNT, 0, s>>>(table, off, rows, ids, over, n, out);
  CUDA_CHECK(cudaGetLastError());
}

void mtp_rms_ptr(const bf16* const* xs, int M, int n, const bf16* w, float eps, bf16* y, long ldy, cudaStream_t s) {
  if (M <= 0) return;
  k_rms_ptr<<<M, kNT, 0, s>>>(xs, n, w, eps, y, ldy);
  CUDA_CHECK(cudaGetLastError());
}

void mtp_out_norm(const bf16* routed, long ldr, const bf16* shared, long lds, const bf16* r, long ldres, int M, int n,
                  const bf16* w, float eps, bf16* g, long ldg, cudaStream_t s) {
  if (M <= 0) return;
  if (n > kMaxN || n % 8) qlog::fail("mtp", "mtp_out_norm: n %d (≤ %d, a multiple of 8)", n, kMaxN);
  k_out_norm<<<M, kNT, 0, s>>>(routed, ldr, shared, lds, r, ldres, n, w, eps, g, ldg);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS
