// tower.cu — kernels/vision/tower.h (the math, the row maps and the rounding points there). Every op is row-wise or
// per element with a fixed order inside a row: a row's bits never depend on the other rows of the call. Day-1 checklist
// (docs/ladder.md): prefill only (one call a layer over the tower's rows, between steps, no graph); memory-bound
// elementwise / row kernels, one warp a 2048-wide row (8 values a lane-chunk, chunks lane + 32i). Layout after DSV4.1's
// kernels/vision/tower.cu (same skeleton, this tower's shapes and ops).
#include <stdexcept>
#include <string>
#include <cmath>

#include "core/log.h"
#include "kernels/vision/tower.h"

namespace PLUS_NS {
namespace vis {
namespace {

__device__ __forceinline__ void unpack(const uint4& u, float (&f)[8]) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const float2 t = __bfloat1622float2(h[k]);
    f[2 * k] = t.x, f[2 * k + 1] = t.y;
  }
}
__device__ __forceinline__ uint4 pack8(const float (&f)[8]) {
  uint4 u;
  __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
  for (int k = 0; k < 4; k++) h[k] = __floats2bfloat162_rn(f[2 * k], f[2 * k + 1]);
  return u;
}
__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
__device__ __forceinline__ uint4 ld16(const bf16* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ void st16(bf16* p, const uint4& v) { *reinterpret_cast<uint4*>(p) = v; }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// ---- pack --------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(kPatchLd / 8) k_pack(const float* __restrict__ pix, const PatchRow* __restrict__ rows,
                                                       bf16* __restrict__ x) {
  const int p = blockIdx.x, j = threadIdx.x;  // patch row, feature chunk
  const PatchRow pr = rows[p];
  const int ph = pr.pos >> 16, pw = pr.pos & 0xffff;
  float o[8];
#pragma unroll
  for (int e = 0; e < 8; e++) {
    const int f = j * 8 + e;
    if (f >= kPatchFeat) {
      o[e] = 0.f;
      continue;
    }
    const int c = f / (kPatch * kPatch), py = f / kPatch % kPatch, px = f % kPatch;
    o[e] = pix[size_t(pr.pix) + (size_t(c) * pr.H + ph * kPatch + py) * pr.W + pw * kPatch + px];
  }
  st16(x + size_t(p) * kPatchLd + j * 8, pack8(o));
}

// ---- rms ---------------------------------------------------------------------------------------------------------
constexpr int kCh = kDim / 8 / 32;  // 8 chunks of 8 a lane
static_assert(kDim == 2048, "one warp a row: 8 chunks of 8 a lane");
__global__ void __launch_bounds__(256) k_rms(bf16* __restrict__ r, const bf16* __restrict__ a, const bf16* __restrict__ w,
                                             bf16* __restrict__ y, int P) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= P) return;
  bf16* rr = r + size_t(row) * kDim;
  float x[kCh][8];
#pragma unroll
  for (int i = 0; i < kCh; i++) {
    const int off = (lane + 32 * i) * 8;
    unpack(ld16(rr + off), x[i]);
    if (a) {
      float t[8];
      unpack(ld16(a + size_t(row) * kDim + off), t);
#pragma unroll
      for (int e = 0; e < 8; e++) x[i][e] = bf16r(__fadd_rn(x[i][e], t[e]));
      st16(rr + off, pack8(x[i]));
    }
  }
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < kCh; i++)
#pragma unroll
    for (int e = 0; e < 8; e++) s = __fadd_rn(s, __fmul_rn(x[i][e], x[i][e]));
  const float rs = rsqrtf(__fadd_rn(__fdiv_rn(warp_sum(s), float(kDim)), kEps));
  bf16* yr = y + size_t(row) * kDim;
#pragma unroll
  for (int i = 0; i < kCh; i++) {
    const int off = (lane + 32 * i) * 8;
    float wv[8], o[8];
    unpack(ld16(w + off), wv);
#pragma unroll
    for (int e = 0; e < 8; e++) o[e] = __fmul_rn(bf16r(__fmul_rn(x[i][e], rs)), wv[e]);
    st16(yr + off, pack8(o));
  }
}

// ---- rope --------------------------------------------------------------------------------------------------------
// a CTA a row: 2048 pairs (q, k × 16 heads × 64), 8 a thread; a pair = one 32-bit word (dims 2i, 2i + 1)
// heads: the row's heads (16; 8 a rank in the column split — q of its heads, then k, then v), ld = 3 · heads · 128
template <int HEADS>
__global__ void __launch_bounds__(256) k_rope(bf16* qkv, const PatchRow* __restrict__ rows,
                                              const float2* __restrict__ tab) {
  constexpr int kPart = HEADS * kHeadDim, kLd = 3 * kPart;
  const int p = blockIdx.x, pos = rows[p].pos, ph = pos >> 16, pw = pos & 0xffff;
  __nv_bfloat162* row = reinterpret_cast<__nv_bfloat162*>(qkv + size_t(p) * kLd);
#pragma unroll
  for (int k = 0; k < HEADS / 2; k++) {
    const int t = threadIdx.x + 256 * k;  // pair: part (q / k) · head · i
    const int part = t / (HEADS * 64), h = (t >> 6) % HEADS, i = t & 63;
    const float2 cs = tab[(i < 32 ? ph : pw) * kRopePairs + i];
    __nv_bfloat162* hp = row + (part * kPart + h * kHeadDim) / 2 + i;
    const float2 v = __bfloat1622float2(*hp);
    // c10::complex<float> operator*=: real = a * c − b * d, imag = a * d + b * c (as written; nvcc contracts as there)
    const float a = v.x, b = v.y, c = cs.x, d = cs.y;
    const float re = a * c - b * d;
    const float im = a * d + b * c;
    *hp = __floats2bfloat162_rn(re, im);
  }
}

// ---- swiglu ------------------------------------------------------------------------------------------------------
template <int INTER>  // the row's gate ‖ up halves (6144; 3072 a rank in the column split)
__global__ void k_swiglu(const bf16* __restrict__ gu, bf16* __restrict__ h, long n8) {
  const long i = blockIdx.x * long(blockDim.x) + threadIdx.x;  // chunk of 8 outputs
  if (i >= n8) return;
  constexpr int kc = INTER / 8;
  const long m = i / kc, j = (i % kc) * 8;
  float g[8], u[8], o[8];
  unpack(ld16(gu + m * 2 * INTER + j), g);
  unpack(ld16(gu + m * 2 * INTER + INTER + j), u);
#pragma unroll
  for (int e = 0; e < 8; e++) o[e] = __fmul_rn(bf16r(__fdiv_rn(g[e], __fadd_rn(1.f, expf(-g[e])))), u[e]);
  st16(h + m * INTER + j, pack8(o));
}

// ---- merge -------------------------------------------------------------------------------------------------------
// a CTA a merged row: 2048 channels × 4 patches; thread d-chunk writes u[l][d·4 + k] for 2 channels (8 values)
__global__ void __launch_bounds__(256) k_merge(const bf16* __restrict__ n, const int2* __restrict__ blocks,
                                               bf16* __restrict__ u) {
  const int l = blockIdx.x;
  const int2 b = blocks[l];  // top-left patch row, patches a row
  const bf16* src[4] = {n + size_t(b.x) * kDim, n + size_t(b.x + 1) * kDim, n + size_t(b.x + b.y) * kDim,
                        n + size_t(b.x + b.y + 1) * kDim};
  bf16* ur = u + size_t(l) * kMergeIn;
  for (int d = threadIdx.x * 2; d < kDim; d += blockDim.x * 2) {
    float o[8];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src[k] + d));
      o[k] = v.x, o[4 + k] = v.y;  // channel d at d·4 + k, channel d + 1 at (d + 1)·4 + k
    }
    st16(ur + size_t(d) * 4, pack8(o));
  }
}

// ---- gelu (tanh) -------------------------------------------------------------------------------------------------
__global__ void k_gelu_tanh(const bf16* __restrict__ x, bf16* __restrict__ y, long n8) {
  const long i = blockIdx.x * long(blockDim.x) + threadIdx.x;  // chunk of 8
  if (i >= n8) return;
  // torch GeluCUDAKernelImpl, GeluType::Tanh (opmath float), the same expressions
  constexpr float kBeta = M_SQRT2 * M_2_SQRTPI * float(0.5);
  constexpr float kKappa = 0.044715;
  float v[8], o[8];
  unpack(ld16(x + i * 8), v);
#pragma unroll
  for (int e = 0; e < 8; e++) {
    const float xf = v[e];
    const float x_cube = xf * xf * xf;
    const float inner = kBeta * (xf + kKappa * x_cube);
    o[e] = float(0.5) * xf * (float(1) + tanhf(inner));
  }
  st16(y + i * 8, pack8(o));
}

__global__ void __launch_bounds__(256) k_put_rows(bf16* e, int H, const int* __restrict__ rows, const bf16* src,
                                                  bool zero) {
  const int i = blockIdx.x;
  bf16* d = e + size_t(rows[i]) * H;
  for (int c = threadIdx.x * 8; c < H; c += blockDim.x * 8)
    st16(d + c, zero ? uint4{0, 0, 0, 0} : ld16(src + size_t(i) * H + c));
}

}  // namespace

void rope_table(float* tab) {
  // precompute_freqs_cis_2d (dim 128, theta 1e4): freqs = 1 / theta^(arange(0, 128, 2) / 128) in fp32; freqs_h =
  // outer(h, freqs[::2]), freqs_w = outer(w, freqs[1::2]) (fp32 products); polar → (cos, sin) fp32. powf / cosf /
  // sinf of the host's libm in fp32 (volatile: each op rounded on its own).
  float freqs[kRopePairs];
  for (int j = 0; j < kRopePairs; j++) {
    volatile float e = float(2 * j) / float(kHeadDim);
    volatile float pw = powf(kRopeTheta, e);
    freqs[j] = 1.f / pw;
  }
  for (int pos = 0; pos < kMaxSide; pos++)
    for (int i = 0; i < kRopePairs; i++) {
      const float f = i < 32 ? freqs[2 * i] : freqs[2 * (i - 32) + 1];
      volatile float ang = float(pos) * f;
      tab[(size_t(pos) * kRopePairs + i) * 2] = cosf(ang);
      tab[(size_t(pos) * kRopePairs + i) * 2 + 1] = sinf(ang);
    }
}

void pack(const float* pix, const PatchRow* rows, int P, bf16* x, cudaStream_t s) {
  if (P <= 0) return;
  k_pack<<<unsigned(P), kPatchLd / 8, 0, s>>>(pix, rows, x);
  CUDA_CHECK(cudaGetLastError());
}

void rms(bf16* r, const bf16* a, const bf16* w, bf16* y, int P, cudaStream_t s) {
  if (P <= 0) return;
  k_rms<<<unsigned((P + 7) / 8), 256, 0, s>>>(r, a, w, y, P);
  CUDA_CHECK(cudaGetLastError());
}

void rope(bf16* qkv, int P, const PatchRow* rows, const float* tab, cudaStream_t s, int heads) {
  if (P <= 0) return;
  const float2* t = reinterpret_cast<const float2*>(tab);
  if (heads == kHeads) k_rope<kHeads><<<unsigned(P), 256, 0, s>>>(qkv, rows, t);
  else if (heads == kHeads / 2) k_rope<kHeads / 2><<<unsigned(P), 256, 0, s>>>(qkv, rows, t);
  else throw std::invalid_argument("vis::rope: heads " + std::to_string(heads));
  CUDA_CHECK(cudaGetLastError());
}

void swiglu(const bf16* gu, bf16* h, int M, cudaStream_t s, int inter) {
  const long n8 = long(M) * inter / 8;
  if (n8 <= 0) return;
  if (inter == kInter) k_swiglu<kInter><<<unsigned((n8 + 255) / 256), 256, 0, s>>>(gu, h, n8);
  else if (inter == kInter / 2) k_swiglu<kInter / 2><<<unsigned((n8 + 255) / 256), 256, 0, s>>>(gu, h, n8);
  else throw std::invalid_argument("vis::swiglu: inter " + std::to_string(inter));
  CUDA_CHECK(cudaGetLastError());
}

void merge(const bf16* n, const int2* blocks, int L, bf16* u, cudaStream_t s) {
  if (L <= 0) return;
  k_merge<<<unsigned(L), 256, 0, s>>>(n, blocks, u);
  CUDA_CHECK(cudaGetLastError());
}

void gelu_tanh(const bf16* x, bf16* y, int M, cudaStream_t s) {
  const long n8 = long(M) * kOut / 8;
  if (n8 <= 0) return;
  k_gelu_tanh<<<unsigned((n8 + 255) / 256), 256, 0, s>>>(x, y, n8);
  CUDA_CHECK(cudaGetLastError());
}

void put_rows(bf16* e, int H, const int* rows, int n, const bf16* src, bool zero, cudaStream_t s) {
  if (n <= 0) return;
  if (H % 8) qlog::fail("vision", "put_rows: H %d", H);
  k_put_rows<<<unsigned(n), 256, 0, s>>>(e, H, rows, src, zero);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace vis
}  // namespace PLUS_NS
