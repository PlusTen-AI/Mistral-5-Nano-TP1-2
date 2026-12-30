// mtp_k.cu — the MTP drafter's glue kernels (contract: mtp_k.h).
#include "kernels/mtp/mtp_k.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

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

// ---- P3306 / P3307: lr_topsel / lr_rerank / lr_unpack (after Mistral 5 Flash's P3241 kernels) -----------------------
// an fp32 value → a key whose unsigned order is the value's order (−inf lowest; NaN above +inf — the scores are finite)
__device__ __forceinline__ unsigned okey(float v) {
  const unsigned u = __float_as_uint(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
constexpr int kTsT = 512, kTsW = kTsT / 32;
// the block's exclusive prefix sum of v over the threads in order, and the total (warp shuffles, then warp 0 over the
// warp totals); every thread calls it
__device__ __forceinline__ uint2 block_excl(unsigned v, unsigned* sw /*[kTsW + 1]*/) {
  const int t = threadIdx.x, lane = t & 31, w = t >> 5;
  unsigned x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const unsigned y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  if (lane == 31) sw[w] = x;
  __syncthreads();
  if (w == 0) {
    unsigned z = lane < kTsW ? sw[lane] : 0u;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const unsigned y = __shfl_up_sync(0xffffffffu, z, o);
      if (lane >= o) z += y;
    }
    if (lane < kTsW) sw[lane] = z;  // inclusive warp totals
  }
  __syncthreads();
  const unsigned before = (w ? sw[w - 1] : 0u) + x - v, tot = sw[kTsW - 1];
  __syncthreads();
  return make_uint2(before, tot);
}
// one CTA a (slice, row): three radix passes (key bits 31–21, 20–10, 9–0; warp-aggregated shared histograms) find the
// slice's Kc-th largest key T and how many keys == T are taken; then the warps, each over a contiguous run of ids (32
// at a time: coalesced, ballots keep the id order), place every key > T and the first `need` keys == T. kSm: a slice of
// ≤ kTsSm values read once into shared memory, every pass from there (the same keys, the same result)
constexpr int kTsSm = 8192;
template <bool kSm>
__global__ void __launch_bounds__(kTsT) k_topsel(float* __restrict__ sc, int n, int Kc, int* __restrict__ idx, int K,
                                                 bool fill) {
  const int sl = blockIdx.x, b = blockIdx.y, t = threadIdx.x, lane = t & 31, w = t >> 5, ns = n / gridDim.x;
  float* xg = sc + size_t(b) * n + size_t(sl) * ns;
  int* out = idx + size_t(b) * K + size_t(sl) * Kc;
  extern __shared__ float4 ts_dyn[];
  const float* x = xg;
  if constexpr (kSm) {
    float4* d = ts_dyn;
    for (int i = t; i < ns / 4; i += kTsT) d[i] = reinterpret_cast<const float4*>(xg)[i];
    x = reinterpret_cast<const float*>(ts_dyn);
    __syncthreads();
  }
  __shared__ unsigned hist[2048];
  __shared__ unsigned s_pre, s_need, sw[kTsW + 1];
  unsigned pre = 0, need = unsigned(Kc);  // T's key prefix found so far, the ranks still to place at or below it
  const int shifts[3] = {21, 10, 0}, widths[3] = {11, 11, 10};
  for (int p = 0; p < 3; p++) {
    const int sh = shifts[p], nb = 1 << widths[p];
    for (int i = t; i < nb; i += kTsT) hist[i] = 0;
    __syncthreads();
    const unsigned hm = p == 0 ? 0u : (0xffffffffu << shifts[p - 1]);
    for (int i0 = 0; i0 < ns; i0 += kTsT) {  // (uniform trip count: every lane in the match)
      const int i = i0 + t;
      int bin = -1;
      if (i < ns) {
        const unsigned k = okey(x[i]);
        if ((k & hm) == pre) bin = int((k >> sh) & unsigned(nb - 1));
      }
      const unsigned m = __match_any_sync(0xffffffffu, bin);
      if (bin >= 0 && lane == __ffs(m) - 1) atomicAdd(&hist[bin], unsigned(__popc(m)));
    }
    __syncthreads();
    // the bin holding the need-th largest: suffix sums over the bins (thread t: bins nb − 1 − (t·c … t·c + c − 1), the
    // top first)
    const int c = (nb + kTsT - 1) / kTsT;
    unsigned mine = 0;
    for (int j = 0; j < c; j++) {
      const int bn = nb - 1 - (t * c + j);
      if (bn >= 0) mine += hist[bn];
    }
    const uint2 e = block_excl(mine, sw);  // keys in the bins above thread t's
    if (e.x < need && e.x + mine >= need) {
      unsigned cum = e.x;
      for (int j = 0; j < c; j++) {
        const int bn = nb - 1 - (t * c + j);
        if (bn < 0) break;
        if (cum + hist[bn] >= need) {
          s_pre = pre | (unsigned(bn) << sh), s_need = need - cum;
          break;
        }
        cum += hist[bn];
      }
    }
    __syncthreads();
    pre = s_pre, need = s_need;
    __syncthreads();
  }
  const unsigned T = pre;
  // placement: warp w over ids [w·run, (w+1)·run) — counts, the block's scan of them, then the writes
  const int run = ((ns + kTsW - 1) / kTsW + 31) / 32 * 32, i0 = w * run, i1 = min(ns, i0 + run);
  unsigned gt = 0, eq = 0;
  for (int i = i0; i < i0 + run; i += 32) {
    const int ii = i + lane;
    const unsigned k = ii < i1 ? okey(x[ii]) : 0u;
    gt += __popc(__ballot_sync(0xffffffffu, ii < i1 && k > T));
    eq += __popc(__ballot_sync(0xffffffffu, ii < i1 && k == T));
  }
  const uint2 g = block_excl(lane == 0 ? gt : 0u, sw), e = block_excl(lane == 0 ? eq : 0u, sw);
  unsigned pg = __shfl_sync(0xffffffffu, g.x, 0), pe = __shfl_sync(0xffffffffu, e.x, 0);
  const unsigned G = g.y;
  const unsigned lt = (1u << lane) - 1u;
  for (int i = i0; i < i0 + run; i += 32) {
    const int ii = i + lane;
    const unsigned k = ii < i1 ? okey(x[ii]) : 0u;
    const unsigned mg = __ballot_sync(0xffffffffu, ii < i1 && k > T), me = __ballot_sync(0xffffffffu, ii < i1 && k == T);
    if (ii < i1 && k > T) out[pg + __popc(mg & lt)] = sl * ns + ii;
    if (ii < i1 && k == T) {
      const unsigned q = pe + __popc(me & lt);
      if (q < need) out[G + q] = sl * ns + ii;
    }
    pg += __popc(mg), pe += __popc(me);
  }
  if (fill) {
    __syncthreads();  // (every read of the slice done: it may be overwritten)
    const float4 ni = make_float4(__int_as_float(0xff800000), __int_as_float(0xff800000), __int_as_float(0xff800000),
                                  __int_as_float(0xff800000));
    for (int i = t; i < ns / 4; i += kTsT) reinterpret_cast<float4*>(xg)[i] = ni;
  }
}
// a warp a candidate: the row's k / 32 blocks, lane = (block within a step of 8, word t): codes word of k 32kb + 8t … +7
// in nibble order [6, 4, 2, 0, 7, 5, 3, 1] at tile block + (gg·4 + t)·8 + 4h, the e4m3 scale of group j at
// + 16j + 2gg + h (kernels/linear nvfp4_upload)
__global__ void __launch_bounds__(256) k_rerank(const uint8_t* __restrict__ w, const uint8_t* __restrict__ sc,
                                                float gm, int k, const bf16* __restrict__ g, long ldg,
                                                const int* __restrict__ idx, int K, float* __restrict__ lh, long ldh,
                                                int2* __restrict__ pk, int off) {
  const int b = blockIdx.y, j = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (j >= K) return;
  const int r = idx[size_t(b) * K + j];
  const int T = r >> 4, rr = r & 15, gg = rr & 7, h = rr >> 3, KB = k / 32;
  const bf16* gr = g + size_t(b) * ldg;
  constexpr float tab[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
  constexpr int ord[8] = {6, 4, 2, 0, 7, 5, 3, 1};
  float acc = 0.f;
  for (int q = lane; q < KB * 4; q += 32) {  // q = kb · 4 + t, ascending per lane
    const int kb = q >> 2, t = q & 3;
    const size_t blk = size_t(T) * KB + kb;
    const uint32_t word = *reinterpret_cast<const uint32_t*>(w + blk * 256 + (gg * 4 + t) * 8 + 4 * h);
    const int k0 = kb * 32 + 8 * t, grp = t >> 1;
    __nv_fp8_e4m3 e;
    e.__x = sc[blk * 32 + 16 * grp + 2 * gg + h];
    const float s = float(e);
    float part = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) part = fmaf(__bfloat162float(gr[k0 + ord[i]]), tab[(word >> (4 * i)) & 15], part);
    acc = fmaf(part, s, acc);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (lane == 0) {
    const float v = acc * gm;
    if (lh) lh[size_t(b) * ldh + r] = v;
    if (pk) pk[size_t(b) * K + j] = make_int2(r + off, __float_as_int(v));
  }
}
// CTA (c, b): lf row b's ids [c·V/C, (c+1)·V/C) to −inf, then the records of row b that fall there
__global__ void __launch_bounds__(256) k_unpack(const int2* __restrict__ pk, int n, float* __restrict__ lf, int V) {
  const int c = blockIdx.x, b = blockIdx.y, C = gridDim.x, lo = int(long(V) * c / C), hi = int(long(V) * (c + 1) / C);
  float* row = lf + size_t(b) * V;
  for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) row[i] = __int_as_float(0xff800000);
  __syncthreads();
  const int2* p = pk + size_t(b) * n;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const int2 e = p[i];
    if (e.x >= lo && e.x < hi) row[e.x] = __int_as_float(e.y);
  }
}
__global__ void k_gdump(const bf16* __restrict__ g, int B, int n, bf16* __restrict__ ring, unsigned* seen, int every,
                        int cap) {
  __shared__ unsigned base;
  if (threadIdx.x == 0) base = atomicAdd(seen, unsigned(B));
  __syncthreads();
  for (int b = 0; b < B; b++) {
    const unsigned i = base + unsigned(b);
    if (i % unsigned(every) || i / unsigned(every) >= unsigned(cap)) continue;
    const size_t at = size_t(i / unsigned(every));
    for (int e = threadIdx.x; e < n; e += blockDim.x) ring[at * n + e] = g[size_t(b) * n + e];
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

void lr_topsel(float* sc, int B, int n, int K, int S, int* idx, bool fill, cudaStream_t s) {
  if (B <= 0) return;
  if (S < 1 || n <= 0 || n > (1 << 21) || n % (4 * S) || K < 1 || K % S || K / S > n / S)
    qlog::fail("mtp", "lr_topsel: n %d, K %d, slices %d", n, K, S);
  if (n / S <= kTsSm) k_topsel<true><<<dim3(S, B), kTsT, size_t(n / S) * 4, s>>>(sc, n, K / S, idx, K, fill);
  else k_topsel<false><<<dim3(S, B), kTsT, 0, s>>>(sc, n, K / S, idx, K, fill);
  CUDA_CHECK(cudaGetLastError());
}

void lr_rerank(const void* w, const uint8_t* sc, float gs, int k, const bf16* g, long ldg, const int* idx, int K, int B,
               float* lh, long ldh, int2* pk, int off, cudaStream_t s) {
  if (B <= 0) return;
  if (k % 256 || K < 1) qlog::fail("mtp", "lr_rerank: k %d, K %d", k, K);
  k_rerank<<<dim3((K + 7) / 8, B), 256, 0, s>>>(static_cast<const uint8_t*>(w), sc, gs * (1.f / 256.f), k, g, ldg, idx,
                                                K, lh, ldh, pk, off);
  CUDA_CHECK(cudaGetLastError());
}

void lr_unpack(const int2* pk, int n, int B, float* lf, int V, cudaStream_t s) {
  if (B <= 0) return;
  if (n < 1 || V < 1024) qlog::fail("mtp", "lr_unpack: %d records, V %d", n, V);
  k_unpack<<<dim3(32, B), 256, 0, s>>>(pk, n, lf, V);
  CUDA_CHECK(cudaGetLastError());
}

void gdump_rows(const bf16* g, int B, int n, bf16* ring, unsigned* seen, int every, int cap, cudaStream_t s) {
  if (B <= 0) return;
  k_gdump<<<1, 256, 0, s>>>(g, B, n, ring, seen, std::max(1, every), cap);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS
