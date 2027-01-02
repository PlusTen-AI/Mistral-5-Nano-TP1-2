// dsa.cu — Mistral 5 Nano's DSA mixer core (contract, reference and rounding points: dsa.h). The library does the
// work: kernels/idxsel (kwrite.cuh: the key writer and query quantizer; score.cuh: k_score with 4 heads; idxsel.cuh: the
// exact top-2048 paths and the rank merge), kernels/latent (keyfmt.cuh Fp8x128f rows; dec.cuh / pf.cuh with this core's
// policy MqaPol: 16 heads one group, K dims 0 … 255 and V dims 256 … 511 of the expanded [K | V] row), core/split.h (the
// rank merge of normalized partials). Here: the policy, the indexer's query LayerNorm, the KV row store, the rank merge
// kernel and the host paths.
#include "kernels/dsa/dsa.h"

#include <algorithm>
#include <climits>
#include <cstdlib>

#include "core/log.h"
#include "core/split.h"
#include "core/stage.h"
#include "kernels/idxsel/idxsel.cuh"
#include "kernels/idxsel/score.cuh"
#include "kernels/idxsel/kwrite.cuh"
#include "kernels/idxsel/csel2.cuh"
#include "kernels/idxsel/rsplit.cuh"  // P4820 dsa_rsplit: the row's whole list from the two shares
#include "kernels/latent/keyfmt.cuh"
#include "kernels/latent/pf.cuh"
#include "model/patches.h"

namespace PLUS_NS {
namespace {

using latent::pack2;

// ================================================================================================================
// LayerNorm₃₀₇₂ (the indexer's q_input_norm; torch F.layer_norm on bf16: fp32 math, bf16 out). Block per row, 128
// threads × 3 uint4 (8 values each: uint4 t, t + 128, t + 256). Order (ours): Σx the thread's 24 values in load order,
// warp xor 16 … 1, the 4 warps in order; mean = Σ / 3072; Σ(x − mean)² the same way; rstd = rsqrtf(var + eps);
// y = bf16(fma((x − mean)·rstd, w, b)).
// ================================================================================================================
constexpr int kLnT = 128;
__device__ __forceinline__ float blk_sum4(float v, float* red) {  // 4 warps, fixed order; every thread gets the total
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  return __fadd_rn(__fadd_rn(red[0], red[1]), __fadd_rn(red[2], red[3]));
}
__global__ void __launch_bounds__(kLnT) k_qnorm(const bf16* __restrict__ x, long ldx, const bf16* __restrict__ w,
                                                const bf16* __restrict__ b, bf16* __restrict__ y, long ldy) {
  __shared__ float red[4];
  const int r = blockIdx.x, t = threadIdx.x;
  const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)r * ldx);
  float v[24];
#pragma unroll
  for (int i = 0; i < 3; i++) {
    const uint4 u = __ldg(xr + t + kLnT * i);
    const uint32_t q[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int k = 0; k < 4; k++) v[8 * i + 2 * k] = latent::bf_lo(q[k]), v[8 * i + 2 * k + 1] = latent::bf_hi(q[k]);
  }
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 24; i++) s = __fadd_rn(s, v[i]);
  const float mean = __fdiv_rn(blk_sum4(s, red), float(kDsaHid));
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 24; i++) {
    v[i] = __fsub_rn(v[i], mean);
    ss = __fmaf_rn(v[i], v[i], ss);
  }
  const float rstd = rsqrtf(__fadd_rn(__fdiv_rn(blk_sum4(ss, red), float(kDsaHid)), kDsaEps));
  const uint4* wr = reinterpret_cast<const uint4*>(w);
  const uint4* br = reinterpret_cast<const uint4*>(b);
  uint4* yr = reinterpret_cast<uint4*>(y + (size_t)r * ldy);
#pragma unroll
  for (int i = 0; i < 3; i++) {
    const uint4 wu = __ldg(wr + t + kLnT * i), bu = __ldg(br + t + kLnT * i);
    const uint32_t wq[4] = {wu.x, wu.y, wu.z, wu.w}, bq[4] = {bu.x, bu.y, bu.z, bu.w};
    uint32_t o[4];
#pragma unroll
    for (int k = 0; k < 4; k++)
      o[k] = pack2(__fmaf_rn(__fmul_rn(v[8 * i + 2 * k], rstd), latent::bf_lo(wq[k]), latent::bf_lo(bq[k])),
                   __fmaf_rn(__fmul_rn(v[8 * i + 2 * k + 1], rstd), latent::bf_hi(wq[k]), latent::bf_hi(bq[k])));
    yr[t + kLnT * i] = make_uint4(o[0], o[1], o[2], o[3]);
  }
}

// ================================================================================================================
// KV rows (latent/keyfmt.cuh Fp8x128f, floor 0 — the fork's _write_fp8_rows_kernel). Warp per row: lanes 0 … 15 the K
// values 16l …, lanes 16 … 31 the V values 16(l − 16) …
// ================================================================================================================
__device__ __forceinline__ long kv_row(const DsaKv& c, int slot, int t) {  // this rank's row of token t, or −1
  if (t < 0 || dsa_owner(t, c.nrank) != c.rank) return -1;
  const int u = dsa_local(t, c.nrank);
  if (c.table) {
    const int pg = __ldg(c.table + (size_t)slot * c.ld_table + (u >> c.page_shift));
    return (long(pg) << c.page_shift) | (u & ((1 << c.page_shift) - 1));
  }
  return long(slot) * c.slot_rows + u;
}
__global__ void __launch_bounds__(32) k_kv_store(const bf16* __restrict__ k, long ldk, const bf16* __restrict__ v,
                                                 long ldv, const int* __restrict__ slot, const int* __restrict__ pos,
                                                 DsaKv c) {
  const int m = blockIdx.x, l = threadIdx.x;
  const long row = kv_row(c, __ldg(slot + m), __ldg(pos + m));
  if (row < 0) return;  // another rank's token
  const bf16* src = l < 16 ? k + (size_t)m * ldk + 16 * l : v + (size_t)m * ldv + 16 * (l - 16);
  const uint4 a = __ldg(reinterpret_cast<const uint4*>(src)), b = __ldg(reinterpret_cast<const uint4*>(src) + 1);
  const uint32_t q[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  float x[16];
#pragma unroll
  for (int i = 0; i < 8; i++) x[2 * i] = latent::bf_lo(q[i]), x[2 * i + 1] = latent::bf_hi(q[i]);
  latent::kf::fp8x128f_store16(c.kv + row * kDsaRow, l, x, 0.f);
}
// P4882 dsa_qp (Mistral 5 Flash's P4836): packed KV rows (the writer's bytes, row m of the step) → this rank's cache row
// of token pos[m], or — a peer token with a stage (P4820) — the stage at its local index (dsa_kv_peer's view: the row
// dsa_kv_store writes there)
__global__ void __launch_bounds__(32) k_kv_put(const uint8_t* __restrict__ rows, const int* __restrict__ slot,
                                               const int* __restrict__ pos, DsaKv c, uint8_t* __restrict__ stage) {
  const int m = blockIdx.x, l = threadIdx.x, t = __ldg(pos + m);
  const long row = kv_row(c, __ldg(slot + m), t);
  uint8_t* dst;
  if (row >= 0) dst = c.kv + row * kDsaRow;
  else if (stage && t >= 0) dst = stage + size_t(dsa_local(t, c.nrank)) * kDsaRow;
  else return;
  constexpr int kU = kDsaRow / 16;  // 33 uint4
  const uint4* src = reinterpret_cast<const uint4*>(rows + size_t(m) * kDsaRow);
  uint4* d = reinterpret_cast<uint4*>(dst);
  for (int i = l; i < kU; i += 32) d[i] = __ldg(src + i);
}

// ================================================================================================================
// Sparse MQA as a policy of the latent library (dec.cuh: decode / verify, chunks of 128 list entries + fold; pf.cuh:
// prompt chunks, one pass a row). Base-2 scores (· log2 e / 16: the fork's sm_scale · LOG2E as one fp32) over K = dims
// 0 … 255 of the expanded row (two halves of 128 | four quarters of 64: each a chain from +0, the halves = the fork's
// two 128-value scale groups), P·V over V = dims 256 … 511; keys: the indexer's list, the entries this rank owns (an
// FP8 row expanded in place to its exact bf16 values e4m3 · 2^k). Output: o / l → bf16 (nrank 1) or the partial o / l
// and lse = m + log2 l (dsa.h DsaOut).
// ================================================================================================================
constexpr int kMaxCh = kDsaLd / kDsaChunk;  // 16
constexpr int kPieceRows = 23;              // rows that may be cut into pieces (workspace)
constexpr float kC = float(1.4426950408889634 * 0.0625);  // log2 e / 16

struct MqaP {
  const bf16* q;
  long ldq;
  const int* list;
  const int* cnt;
  int ld, nch;
  const int* slot;
  DsaKv c;
  DsaOut out;
  int M, G;
  float* ws;
  const uint8_t* stage = nullptr;  // P4820 dsa_rsplit (MqaPolT RS): the peer's rows by its local index (dsa.h)
  // P4874 dsa_rcp: the output's 1/l as FlashMLA's fast-math build (o · rcp.approx(l), core/split.h sp_rcp) — else IEEE o / l
  bool rcp = false;
};
// P4820: a listed token's code in the row split — this rank's cache row, or the peer's local index with kRsPeer set
constexpr int kRsPeer = int(kRsCacheRows);
__device__ __forceinline__ int rs_code(const MqaP& P, int slot, int t) {
  if (t < 0) return -1;
  if (dsa_owner(t, P.c.nrank) == P.c.rank) return int(kv_row(P.c, slot, t));
  return kRsPeer | dsa_local(t, P.c.nrank);
}
__device__ __forceinline__ void mqa_store2(const MqaP& P, int r, int h, int d, float x0, float x1) {
  const size_t col = (size_t)h * kDsaDim + d;
  if (P.out.part) {
    if (P.out.part_bf16)
      *reinterpret_cast<uint32_t*>(static_cast<bf16*>(P.out.part) + (size_t)r * P.out.ldp + col) = pack2(x0, x1);
    else *reinterpret_cast<float2*>(static_cast<float*>(P.out.part) + (size_t)r * P.out.ldp + col) = make_float2(x0, x1);
    return;
  }
  *reinterpret_cast<uint32_t*>(P.out.o + (size_t)r * P.out.ldo + col) = pack2(x0, x1);
}
__device__ __forceinline__ void mqa_lse(const MqaP& P, int r, int h, float m, float l) {
  if (P.out.lse) P.out.lse[(size_t)r * P.out.ldl + h] = m == -INFINITY ? -INFINITY : __fadd_rn(m, log2f(l));
}

// RS (P4820 dsa_rsplit): every listed token — the codes rs_code's, a peer code's key in the stage; the same arithmetic
template <bool RS = false>
struct MqaPolT {
  using Params = MqaP;
  struct Row {
    int slot, nv;  // the row's sequence slot, its valid list entries
  };
  using Exp = latent::Exp2;
  static constexpr int kQk = kDsaDim, kV = kDsaDim, kVOff = kDsaDim, kHeads = kDsaHeads;
  static constexpr int kChunk = kDsaChunk, kMaxList = kDsaLd, kKeyPad = kDsaLd;
  static constexpr bool kFp8 = true;
  static constexpr int kRowBytes = kDsaRow;
  static constexpr float kScale = kC;
  __device__ __forceinline__ static Row row(const MqaP& P, int r) {
    return {__ldg(P.slot + r), P.cnt ? min(P.ld, __ldg(P.cnt + r)) : P.ld};
  }
  __device__ __forceinline__ static int pairs(const MqaP&) { return 1; }  // one 16-head set
  __device__ __forceinline__ static int chunks(const MqaP& P) { return P.nch; }
  __device__ __forceinline__ static int width(const MqaP& P, const Row&) { return P.ld; }
  __device__ __forceinline__ static int code(const MqaP& P, const Row& rw, int r, int i) {
    const int t = i < rw.nv ? __ldg(P.list + (size_t)r * P.ld + i) : -1;
    if constexpr (RS) return rs_code(P, rw.slot, t);
    return int(kv_row(P.c, rw.slot, t));
  }
  __device__ __forceinline__ static const void* key(const MqaP& P, const Row&, int code) {
    if constexpr (RS)
      if (code & kRsPeer) return P.stage + (size_t)(code & (kRsPeer - 1)) * kDsaRow;
    return P.c.kv + (size_t)code * kDsaRow;
  }
  __device__ __forceinline__ static const void* dummy(const MqaP& P) { return P.q; }
  __device__ __forceinline__ static const bf16* q(const MqaP& P, int r, int head) {
    return P.q + (size_t)r * P.ldq + (size_t)head * kDsaDim;
  }
  __device__ __forceinline__ static void expand(bf16* row, int lane) {
    latent::kf::fp8x128f_expand<(latent::dec::row_stride<MqaPolT>() * 2 - kDsaRow)>(row, lane);
  }
  // decode, G = 1: o / l (no keys: 0) and the lse
  // (P4874 P.rcp: o · rcp(l) — FlashMLA's output_scale = __fdividef(1, l) under --use_fast_math, then o · scale)
  __device__ __forceinline__ static float onorm(const MqaP& P, float v, float l, float rl) {
    return P.rcp ? __fmul_rn(v, rl) : __fdiv_rn(v, l);
  }
  __device__ __forceinline__ static void dec_head(const MqaP& P, int r, int hs, int h, float m, float l, float& a,
                                                  float& b, int& c) {
    a = l, b = P.rcp ? sp_rcp(l) : 0.f, c = m == -INFINITY;
    mqa_lse(P, r, 16 * hs + h, m, l);
  }
  __device__ __forceinline__ static void dec_out2(const MqaP& P, int r, int hs, int h, int d, float v0, float v1,
                                                  float a, float b, int c) {
    mqa_store2(P, r, 16 * hs + h, d, c ? 0.f : onorm(P, v0, a, b), c ? 0.f : onorm(P, v1, a, b));
  }
  __device__ __forceinline__ static void fold_out(const MqaP& P, int r, int hs, int h, int d, float4 v, float m,
                                                  float l, bool first) {
    const bool none = m == -INFINITY;
    const int hh = 16 * hs + h;
    const float rl = P.rcp ? sp_rcp(l) : 0.f;
    if (first) mqa_lse(P, r, hh, m, l);
    mqa_store2(P, r, hh, d, none ? 0.f : onorm(P, v.x, l, rl), none ? 0.f : onorm(P, v.y, l, rl));
    mqa_store2(P, r, hh, d + 2, none ? 0.f : onorm(P, v.z, l, rl), none ? 0.f : onorm(P, v.w, l, rl));
  }
  // prefill: o · (2^(ref − m) / l) a head (no keys: 0), and the lse
  __device__ __forceinline__ static bool listed(const MqaP&) { return true; }
  __device__ __forceinline__ static void window(const MqaP&, const Row&, int& st, int& nk) { st = 0, nk = 0; }
  __device__ __forceinline__ static int pf_code(const MqaP& P, const Row& rw, int r, int i) {
    const int t = i < rw.nv ? __ldcs(P.list + (size_t)r * P.ld + i) : -1;
    if constexpr (RS) return rs_code(P, rw.slot, t);
    return int(kv_row(P.c, rw.slot, t));
  }
  __device__ __forceinline__ static float pf_head(const MqaP& P, int r, int hs, int h, float m, float l, float rp) {
    mqa_lse(P, r, 16 * hs + h, m, l);
    if (m == -INFINITY) return 0.f;
    const float f = latent::ex2(__fsub_rn(rp, m));  // (P4874: f · rcp(l) — FlashMLA's o · rcp(l) where ref = m, f = 1)
    return P.rcp ? __fmul_rn(f, sp_rcp(l)) : __fdiv_rn(f, l);
  }
  __device__ __forceinline__ static void pf_out2(const MqaP& P, int r, int hs, int h, int d, float x0, float x1) {
    mqa_store2(P, r, 16 * hs + h, d, x0, x1);
  }
};
using MqaPol = MqaPolT<false>;
using MqaPolRs = MqaPolT<true>;  // P4820: the prefill forms over every listed token
static_assert(latent::dec::row_stride<MqaPol>() == 2 * kDsaDim + 8 && latent::dec::threads<MqaPol>() == 128,
              "the expanded [K | V] row of 512 values, one 16-head group");
static_assert(latent::dec::row_stride<MqaPol>() * 2 - kDsaRow == 512, "an FP8 row in the slot's upper bytes");

// the rank merge of (row, head): grid M · nh, 64 threads × 4 dims (core/split.h, world 2, rank order)
// RCP (P4874 dsa_rcp): lse_mix's · sp_rcp(den) form (FlashMLA's split combine, acc · (1.0f / Σ) under fast math)
template <bool BF, bool RCP = false>
__global__ void __launch_bounds__(64) k_merge(const void* __restrict__ p0, const float* __restrict__ l0,
                                              const void* __restrict__ p1, const float* __restrict__ l1, long ldp,
                                              long ldl, int h0, int nh, bf16* __restrict__ o, long ldo) {
  const int tid = threadIdx.x, hi = blockIdx.x % nh, r = blockIdx.x / nh, h = h0 + hi;
  const float L[2] = {__ldg(l0 + (size_t)r * ldl + h), __ldg(l1 + (size_t)r * ldl + h)};
  const size_t i = (size_t)r * ldp + (size_t)h * kDsaDim + 4 * tid;
  float a[4], b[4];
  if (BF) {
    const uint2 x = __ldg(reinterpret_cast<const uint2*>(static_cast<const bf16*>(p0) + i));
    const uint2 y = __ldg(reinterpret_cast<const uint2*>(static_cast<const bf16*>(p1) + i));
    a[0] = latent::bf_lo(x.x), a[1] = latent::bf_hi(x.x), a[2] = latent::bf_lo(x.y), a[3] = latent::bf_hi(x.y);
    b[0] = latent::bf_lo(y.x), b[1] = latent::bf_hi(y.x), b[2] = latent::bf_lo(y.y), b[3] = latent::bf_hi(y.y);
  } else {
    const float4 x = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(p0) + i));
    const float4 y = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(p1) + i));
    a[0] = x.x, a[1] = x.y, a[2] = x.z, a[3] = x.w, b[0] = y.x, b[1] = y.y, b[2] = y.z, b[3] = y.w;
  }
  float w[2];
  const float den = lse_weights(L, w, latent::Exp2{});
  float z[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const float ab[2] = {a[k], b[k]};
    z[k] = lse_mix<2, RCP>(ab, w, den);
  }
  *reinterpret_cast<uint2*>(o + (size_t)r * ldo + (size_t)hi * kDsaDim + 4 * tid) =
      make_uint2(pack2(z[0], z[1]), pack2(z[2], z[3]));
}

// ================================================================================================================
// Indexer: the selection paths (all give the exact lists of the rule: kernels/idxsel)
// ================================================================================================================
using R = DsaRule;
constexpr int kMinN = 12288;  // local tokens from which decode takes the prefix levels and prefill the sampled bound
int g_path = -1;              // tests (idx_force_path)
int g_pf_form = -1;           // tests (dsa_pf_form)
// the prefill attention's form: 0 k_pf, 1 k_pfr (P2970 dsa_pfm), 2 k_pfr with P2979 dsa_pfr_bulk's loader — one choice
// for every prefill-kind call (dsa_attn's prefill, dsa_attn_rs), so a row's bits never depend on the step's form
int pf_form() {
  if (g_pf_form >= 0) return g_pf_form;
  if (!patch::on(patch::dsa_pfm)) return 0;
  return patch::on(patch::dsa_pfr_bulk) ? 2 : 1;
}

// P2970 dsa_pfm: k_pfr (pf.cuh) with NB raw tile buffers, MINB CTAs an SM; LD its loader form (0 the cp.async pieces,
// 1 P2979 dsa_pfr_bulk's one bulk copy a row: the same bits)
template <int NB, int MINB, class Pol = MqaPol, int LD = 0>
void pfr_launch(const MqaP& P, int M, cudaStream_t s) {
  constexpr size_t smem = sizeof(latent::pfr::Smem<NB>);
  static bool attr = false;
  auto* k = latent::k_pfr<Pol, NB, MINB, LD>;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
    attr = true;
  }
  k<<<M, latent::pfr::threads(), smem, s>>>(P);
}

int round_up(int a, int b) { return (a + b - 1) / b * b; }
int row_local(int p, int rank, int nrank) { return idxsel::row_local<R>(p, rank, nrank); }
idxsel::Keys keys_of(const DsaKeys& c) { return idxsel::Keys{c.keys, c.slot_blocks, c.rank, c.nrank}; }
// 0 dense, 1 sampled bound, 2 prefix levels
int path_of(int M, int nmax, bool prefill) {
  if (g_path >= 0) return g_path;
  if (nmax < kMinN) return 0;
  return prefill ? (M > 64 ? 1 : 0) : 2;
}
// a positive integer of the environment (a measurement switch, read at each call: pf_timeline's --ab-env arms), or 0
int env_int(const char* name) {
  const char* e = std::getenv(name);
  return e && *e ? std::max(0, std::atoi(e)) : 0;
}
// The sampled bound's page stride. A row's sample is its local 64-entry pages ≡ 0 (mod st): n / st entries scored,
// written and read for T0; its candidates (≥ T0, the sample's 2048th) ≈ K · st entries (iid scores) written and read
// for the exact top K. P2972 idx_pf_st: the stride that balances the two for this rule's K = 2048 — the largest power
// of two ≥ 2 with st² ≤ n / K (local entries n 16K: 2, 32K / 64K: 4, 128K: 8, 512K: 16). Off: idxsel::sample_stride
// (HY4 P2114's, measured for its top 511 pools: 16 above 34,816 local entries — K · 16 = 32,768 candidates, half of
// a 64K row and 94 % of a 35K one, from a 128K context on). M5N_IDX_ST (measurement): this stride. Every stride gives
// the same lists (T0 is a lower bound of the row's 2048th key64; the candidates' top 2048 is exact).
int stride_for(int nmax) {
  if (const int e = env_int(PLUS_ENV("IDX_ST"))) return std::max(2, e);
  if (!patch::on(patch::idx_pf_st)) return idxsel::sample_stride(nmax);
  int st = 2;
  while (4L * st * st * kDsaTop <= long(nmax)) st <<= 1;  // (2 st)² ≤ n / K
  return st;
}
// the select's stages (the synchronized parts of step_prof / group_prof; nothing unless stages synchronize)
#define IDX_CHK(s, what) chk_stage(s, what, 12288 + __LINE__)
// one score pass (kernels/idxsel score.cuh): P2973 idx_score_rp — k_score_rp, two rows a B tile (this rule's 4 heads
// fill the n8 tile k_score pads with 4 zero heads: half the MMAs and w·relu terms; k_score's bits), else the base k_score
template <int kMode, bool kSkip = false>
void iscore(int imax, cudaStream_t s, const uint8_t* q8, const float* wq, const DsaSeq* seqs, int B, int r0, int rows,
            const idxsel::Keys& K, int st, float* L, uint32_t* Lk, int ldl, const uint64_t* T0, int* cnt, uint32_t* ck,
            int* cg, long cand_ld) {
  if (patch::on(patch::idx_score_rp))
    idxsel::score_rp<R, kMode, kSkip>(imax, s, q8, wq, seqs, B, r0, rows, K, st, L, Lk, ldl, T0, cnt, ck, cg, cand_ld);
  else
    idxsel::score<R, kMode, kSkip>(imax, false, false, s, q8, wq, seqs, B, r0, rows, K, st, L, Lk, ldl, T0, cnt, ck, cg,
                                   cand_ld);
}

template <typename K>
void set_smem(K* k, size_t bytes) {
  CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
}

// ================================================================================================================
// P2971 dsa_thr (dsa.h): the threshold exchange's kernels. Integer work only (no arithmetic on scores).
// ================================================================================================================
constexpr int kK = kDsaTop;  // 2048
__device__ __forceinline__ uint64_t k64(uint32_t k, int g) { return (uint64_t(k) << 32) | uint32_t(~uint32_t(g)); }
__device__ __forceinline__ uint64_t shfl_x64(uint64_t v, int m) {
  const uint32_t lo = __shfl_xor_sync(0xffffffffu, uint32_t(v), m);
  const uint32_t hi = __shfl_xor_sync(0xffffffffu, uint32_t(v >> 32), m);
  return (uint64_t(hi) << 32) | lo;
}

// a row's list → its sort permutation (entry indices by key64 descending: uint16 [2048], unused entries last) + the
// record. The sort key okey << 32 | ~entry orders as key64 (the list is in token order: the entry index orders as the
// token); the fences take their token from the entry. 256 threads, element i = 8·tid + r; a bitonic network (stages
// j ≤ 4 in registers, 8 … 128 by shuffles, ≥ 256 through shared memory with an XOR swizzle)
__global__ void __launch_bounds__(256) k_thr_fence(const DsaCand* __restrict__ cand, uint8_t* __restrict__ x,
                                                   long ldx) {
  __shared__ uint64_t sm[kK];
  __shared__ int wn[8];
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
  const DsaCand* crow = cand + (size_t)row * kDsaLd;
  const uint4* src = reinterpret_cast<const uint4*>(crow + 8 * tid);
  uint64_t v[8];
  int n = 0;
#pragma unroll
  for (int q = 0; q < 4; q++) {
    const uint4 e = __ldg(src + q);
    v[2 * q] = int(e.y) == INT_MAX ? 0 : k64(e.x, 8 * tid + 2 * q);
    v[2 * q + 1] = int(e.w) == INT_MAX ? 0 : k64(e.z, 8 * tid + 2 * q + 1);
    n += (int(e.y) != INT_MAX) + (int(e.w) != INT_MAX);
  }
  const int sw = (tid >> 1) & 7;  // the swizzle of this thread's 8 slots (the same for every partner of a stage ≥ 256)
#pragma unroll
  for (int k = 2; k <= kK; k <<= 1) {
#pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      if (j >= 256) {
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 8; r++) sm[8 * tid + (r ^ sw)] = v[r];
        __syncthreads();
        const int tp = tid ^ (j >> 3);
#pragma unroll
        for (int r = 0; r < 8; r++) {
          const int i = 8 * tid + r;
          const uint64_t o = sm[8 * tp + (r ^ sw)];
          const bool keepmax = ((i & j) == 0) == ((i & k) == 0);
          v[r] = keepmax ? (v[r] > o ? v[r] : o) : (v[r] < o ? v[r] : o);
        }
      } else if (j >= 8) {
#pragma unroll
        for (int r = 0; r < 8; r++) {
          const int i = 8 * tid + r;
          const uint64_t o = shfl_x64(v[r], j >> 3);
          const bool keepmax = ((i & j) == 0) == ((i & k) == 0);
          v[r] = keepmax ? (v[r] > o ? v[r] : o) : (v[r] < o ? v[r] : o);
        }
      } else {
#pragma unroll
        for (int r = 0; r < 8; r++) {
          if (r & j) continue;
          const int l = r | j, i = 8 * tid + r;
          const bool desc = (i & k) == 0;
          if (desc ? v[r] < v[l] : v[r] > v[l]) {
            const uint64_t tmp = v[r];
            v[r] = v[l], v[l] = tmp;
          }
        }
      }
    }
  }
  uint8_t* xr = x + (size_t)row * ldx;
  uint32_t pk[4];  // the entry indices (16 bits each) of this thread's 8 positions
#pragma unroll
  for (int q = 0; q < 4; q++)
    pk[q] = (~uint32_t(v[2 * q]) & 0xFFFFu) | ((~uint32_t(v[2 * q + 1]) & 0xFFFFu) << 16);
  reinterpret_cast<uint4*>(xr + kThrSort)[tid] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
  // the record: n, the fences (position 32j − 1 = 8·tid + 7 for tid ≡ 3 mod 4: j = (tid + 1) / 4) as key64
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) n += __shfl_xor_sync(0xffffffffu, n, o);
  if (lane == 0) wn[tid >> 5] = n;
  uint8_t* rec = xr + kThrFx;
  if ((tid & 3) == 3) {
    const uint64_t f = v[7];
    reinterpret_cast<uint64_t*>(rec + 16)[(tid + 1) / 4 - 1] =
        f ? k64(uint32_t(f >> 32), crow[~uint32_t(f) & 0xFFFFu].g) : 0;
  }
  __syncthreads();
  if (tid == 0) {
    int t = 0;
    for (int w = 0; w < 8; w++) t += wn[w];
    *reinterpret_cast<int4*>(rec) = make_int4(t, 0, 0, 0);
  }
}

// both records → L ≤ k0 ≤ U (dsa.h; every lane of the warp gets them). P(k) for A's fence k = 32j: #{B > A[k − 1]} is
// within [32c, min(32c + 31, nb)], c = B's fences above it; certain true → k0 ≥ k, certain false → k0 ≤ k − 1. B's
// fence m = 32j the same way for k1 = 2048 − k0. lo = max(0, 2048 − nb), hi = min(na, 2048) bound it first.
__device__ __forceinline__ int fences_above(const uint64_t* F, int nf, uint64_t x) {  // F descending: #{F[i] > x}
  int lo = 0, hi = nf;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (F[mid] > x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}
__device__ __forceinline__ void thr_bracket(const uint8_t* xr, int lane, int& L, int& U, int& na, int& nb) {
  const uint8_t* ra = xr + kThrFx2;
  const uint8_t* rb = ra + kThrRec;
  na = *reinterpret_cast<const int*>(ra), nb = *reinterpret_cast<const int*>(rb);
  const uint64_t* FA = reinterpret_cast<const uint64_t*>(ra + 16);
  const uint64_t* FB = reinterpret_cast<const uint64_t*>(rb + 16);
  const int nfa = min(64, na >> 5), nfb = min(64, nb >> 5);  // fences that exist (position 32j − 1 < n)
  int l = max(0, kK - nb), u = min(na, kK);
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int j = lane + 32 * h + 1;  // fence j: position 32j − 1
    if (j <= nfa) {
      const int k = 32 * j, c = fences_above(FB, nfb, FA[j - 1]);
      const int clo = 32 * c, chi = min(32 * c + 31, nb);
      if (chi <= kK - k) l = max(l, k);
      else if (clo > kK - k) u = min(u, k - 1);
    }
    if (j <= nfb) {
      const int m = 32 * j, c = fences_above(FA, nfa, FB[j - 1]);
      const int clo = 32 * c, chi = min(32 * c + 31, na);
      if (chi <= kK - m) u = min(u, kK - m);
      else if (clo > kK - m) l = max(l, kK - m + 1);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    l = max(l, __shfl_xor_sync(0xffffffffu, l, o));
    u = min(u, __shfl_xor_sync(0xffffffffu, u, o));
  }
  L = l, U = u;
}
// the windows (dsa.h): A from position a0 = max(0, L − 1), B from b0 = max(0, 2048 − U − 1), 64 keys each (0 past the
// list) — the comparisons P(k), k ∈ (L, U], read A[L … U − 1] and B[2048 − U … 2048 − L − 1], the threshold of rank 0
// A[k0 − 1], of rank 1 B[2047 − k0]: all inside (U − L ≤ 63)
__device__ __forceinline__ int win_a0(int L) { return max(0, L - 1); }
__device__ __forceinline__ int win_b0(int U) { return max(0, kK - U - 1); }
// warp per row: this rank's window (its keys at those sorted positions: entry = the permutation's, key64 from the
// list) and (L, U) for the pick
__global__ void __launch_bounds__(128) k_thr_win(const DsaCand* __restrict__ cand, uint8_t* __restrict__ x, long ldx,
                                                 int M, int rank) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= M) return;
  uint8_t* xr = x + (size_t)row * ldx;
  int L, U, na, nb;
  thr_bracket(xr, lane, L, U, na, nb);
  const int n = rank == 0 ? na : nb, s0 = rank == 0 ? win_a0(L) : win_b0(U);
  const uint16_t* perm = reinterpret_cast<const uint16_t*>(xr + kThrSort);
  const DsaCand* crow = cand + (size_t)row * kDsaLd;
  uint64_t* win = reinterpret_cast<uint64_t*>(xr + kThrWx);
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int i = lane + 32 * h, ps = s0 + i;
    uint64_t k = 0;
    if (ps < n) {
      const DsaCand e = crow[perm[ps]];
      k = k64(e.key, e.g);
    }
    win[i] = k;
  }
  if (lane == 0) *reinterpret_cast<int2*>(xr + kThrLU) = make_int2(L, U);
}
// CTA per row (256 threads): k0 = L + #{k ∈ (L, U] : P(k)}, this rank's share k_r and threshold T (its k_r-th largest
// key, in its window), its list's entries ≥ T in token order. REC (P4820 dsa_rsplit): also that share as this rank's
// record at the row's kRsSrc (rsplit.cuh; dense rows: the count — k_rs_merge makes those rows itself)
template <bool REC = false>
__global__ void __launch_bounds__(256) k_thr_pick(const DsaCand* __restrict__ cand, const uint8_t* __restrict__ x,
                                                  long ldx, const DsaSeq* __restrict__ seqs, int B, int rank,
                                                  int nrank, int* __restrict__ idx, int* __restrict__ cnt) {
  __shared__ int wc[8];
  __shared__ int s_lo;  // (REC: the share's entries with a local index below 2^16 — rsplit.cuh HI, P4886)
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  int* orow = idx + (size_t)row * kDsaLd;
  uint8_t* rec = REC ? const_cast<uint8_t*>(x) + (size_t)row * ldx + kRsSrc : nullptr;
  const int p = idxsel::row_pos(seqs, B, row);
  if (p < 0) {
    if (tid == 0) cnt[row] = 0;
    if (REC && tid == 0) idxsel::rs::rec_count(rec, 0), idxsel::rs::rec_low(rec, 0);
    return;
  }
  if (p + 1 <= kK) {  // dense: this rank's tokens of 0 … p
    const int own = idxsel::local_count<DsaRule>(p + 1, rank, nrank);
    for (int u = tid; u < own; u += 256) orow[u] = idxsel::global<DsaRule>(u, rank, nrank);
    if (tid == 0) cnt[row] = own;
    if (REC && tid == 0) idxsel::rs::rec_count(rec, own), idxsel::rs::rec_low(rec, own);
    return;
  }
  if (REC && tid == 0) s_lo = 0;  // (before the __syncthreads_count below)
  const uint8_t* xr = x + (size_t)row * ldx;
  const int2 lu = *reinterpret_cast<const int2*>(xr + kThrLU);
  const int L = lu.x, U = lu.y, nb = *reinterpret_cast<const int*>(xr + kThrFx2 + kThrRec);
  const int a0 = win_a0(L), b0 = win_b0(U);
  const uint64_t* WA = reinterpret_cast<const uint64_t*>(xr + kThrWx2);
  const uint64_t* WB = WA + kThrWin / 8;
  bool ok = false;
  if (tid < 64) {
    const int k = L + 1 + tid;
    ok = k <= U && (kK - k >= nb || WB[kK - k - b0] < WA[k - 1 - a0]);
  }
  const int k0 = L + __syncthreads_count(ok);
  const int kr = rank == 0 ? k0 : kK - k0;
  const uint64_t T = kr <= 0 ? 0 : rank == 0 ? WA[k0 - 1 - a0] : WB[kr - 1 - b0];
  // this rank's list (token order): entries 8·tid … 8·tid + 7 with key64 ≥ T
  const uint4* src = reinterpret_cast<const uint4*>(cand + (size_t)row * kDsaLd + 8 * tid);
  int gs[8], c = 0;
#pragma unroll
  for (int q = 0; q < 4; q++) {
    const uint4 e = __ldg(src + q);
    const bool s0 = kr > 0 && int(e.y) != INT_MAX && k64(e.x, int(e.y)) >= T;
    const bool s1 = kr > 0 && int(e.w) != INT_MAX && k64(e.z, int(e.w)) >= T;
    gs[2 * q] = s0 ? int(e.y) : -1, gs[2 * q + 1] = s1 ? int(e.w) : -1;
    c += s0 + s1;
  }
  int inc = c;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int u = __shfl_up_sync(0xffffffffu, inc, o);
    if (lane >= o) inc += u;
  }
  if (lane == 31) wc[w] = inc;
  __syncthreads();
  int pre = inc - c;
  for (int v = 0; v < w; v++) pre += wc[v];
  int lo = 0;
#pragma unroll
  for (int r = 0; r < 8; r++)
    if (gs[r] >= 0) {
      if constexpr (REC) {
        const int lg = dsa_local(gs[r], nrank);
        idxsel::rs::rec_put(rec, pre, lg);
        lo += lg < 0x10000;
      }
      orow[pre++] = gs[r];
    }
  if (tid == 0) cnt[row] = kr;
  if constexpr (REC) {
    if (lo) atomicAdd(&s_lo, lo);  // (an integer sum: the same count in any order)
    __syncthreads();
    if (tid == 0) idxsel::rs::rec_count(rec, max(kr, 0)), idxsel::rs::rec_low(rec, s_lo);
  }
}

}  // namespace

// ---- host ----------------------------------------------------------------------------------------------------------
void dsa_qnorm(const bf16* x, long ldx, IdxNorm n, int M, bf16* y, long ldy, cudaStream_t s) {
  if (M <= 0) return;
  if (ldx % 8 || ldy % 8) qlog::fail("dsa", "qnorm: ld %ld %ld", ldx, ldy);
  k_qnorm<<<M, kLnT, 0, s>>>(x, ldx, n.w, n.b, y, ldy);
}

void dsa_kv_store(const bf16* k, long ldk, const bf16* v, long ldv, const int* slot, const int* pos, int M, DsaKv c,
                  cudaStream_t s) {
  if (M <= 0) return;
  if (ldk % 8 || ldv % 8) qlog::fail("dsa", "kv_store: ld %ld %ld", ldk, ldv);
  k_kv_store<<<M, 32, 0, s>>>(k, ldk, v, ldv, slot, pos, c);
}

void dsa_kv_put(const uint8_t* rows, const int* slot, const int* pos, int M, DsaKv c, uint8_t* stage, cudaStream_t s) {
  if (M <= 0) return;
  static_assert(kDsaRow % 16 == 0, "kv_put: whole uint4 a row");
  k_kv_put<<<M, 32, 0, s>>>(rows, slot, pos, c, stage);
}

void idx_kstore(const bf16* ik, long ldk, IdxNorm kn, const int* slot, const int* pos, int M, DsaKeys c,
                cudaStream_t s) {
  if (M <= 0) return;
  if (ldk % 4) qlog::fail("dsa", "kstore: ld %ld", ldk);
  idxsel::k_kstore<R><<<cdiv(M, 4), 128, 0, s>>>(ik, ldk, kn.w, kn.b, kDsaEps, 0.f, slot, pos, M, keys_of(c));
}

void idx_query(const bf16* iq, long ldq, const bf16* w, long ldw, int M, uint8_t* q8, float* wq, cudaStream_t s) {
  if (M <= 0) return;
  if (ldq % 4) qlog::fail("dsa", "query: ld %ld", ldq);
  constexpr float ws = float(0.08838834764831845 * 0.5);  // the fork's weights_scale: 128^-½ · 4^-½ (one fp32)
  idxsel::k_query<kIdxHeads><<<cdiv(M * kIdxHeads, 4), 128, 0, s>>>(iq, ldq, w, ldw, M, ws, 0.f, q8, wq);
}

int idx_score_ld(int max_pos, int rank, int nrank) {
  return round_up(std::max(1, row_local(max_pos, rank, nrank)), idxsel::kCG);
}

void idx_score(const uint8_t* q8, const float* wq, const DsaSeq* seqs, int B, int r0, int rows, int max_pos,
               DsaKeys c, float* L, int ldl, cudaStream_t s) {
  const int ul = row_local(max_pos, c.rank, c.nrank);
  if (rows <= 0 || ul <= 0) return;
  iscore<0>(ul, s, q8, wq, seqs, B, r0, rows, keys_of(c), 1, L, nullptr, ldl, nullptr, nullptr, nullptr, nullptr, 0);
}

size_t idx_ws_bytes(int rows, int max_pos, int nrank, bool prefill) {
  size_t m = 0;
  for (int r = 0; r < nrank; r++) {
    const int nmax = std::max(1, row_local(max_pos, r, nrank));
    // (every path's layout — the tests force paths — and the sampled one at the smallest stride: P2972's 2)
    const idxsel::Plan d = idxsel::plan_of<R>(nmax, false, 0), sp = idxsel::plan_of<R>(nmax, true,
                                                                                         idxsel::sample_stride(nmax));
    const idxsel::Plan s2 = idxsel::plan_of<R>(nmax, true, 2);
    (void)prefill;
    m = std::max({m, d.per_row, sp.per_row, s2.per_row, size_t(round_up(nmax, 4)) * 4});
  }
  return m * size_t(std::max(rows, 1));
}

// ---- P813 spec_tree (dsa.h DsaTree) ----------------------------------------------------------------------------------
__device__ __forceinline__ bool tree_seen(const int* path, int tok) {  // tok is one of the row's path positions
#pragma unroll
  for (int k = 0; k < kDsaTreePath; k++)
    if (path[k] == tok) return true;
  return false;
}
// a scored pass's rows r0 … r0 + rows − 1: each tree row's unseen tokens in [p0, self) this rank owns → the lowest key
// at their local index (L fp32: −inf; Lk okeys: 0)
__global__ void __launch_bounds__(32) k_tree_mask(DsaTree t, int r0, float* __restrict__ L, uint32_t* __restrict__ Lk,
                                                  long ld, int rank, int nrank) {
  const int m = r0 + blockIdx.x, p0 = t.p0[m];
  if (p0 < 0) return;
  const int self = t.self[m];
  int path[kDsaTreePath];
#pragma unroll
  for (int k = 0; k < kDsaTreePath; k++) path[k] = t.path[size_t(m) * kDsaTreePath + k];
  for (int tok = p0 + int(threadIdx.x); tok < self; tok += 32) {
    if (dsa_owner(tok, nrank) != rank || tree_seen(path, tok)) continue;
    const size_t o = size_t(blockIdx.x) * ld + dsa_local(tok, nrank);
    if (L) L[o] = -INFINITY;
    else Lk[o] = 0u;
  }
}
static void tree_mask(const DsaTree& t, int r0, int rows, float* L, uint32_t* Lk, long ld, int rank, int nrank,
                      cudaStream_t s) {
  if (rows <= 0) return;
  k_tree_mask<<<rows, 32, 0, s>>>(t, r0, L, Lk, ld, rank, nrank);
  CUDA_CHECK(cudaGetLastError());
}
// one thread a row: the list's tokens ≥ p0 (its tail: the step's rows and the positions between them) kept only when
// on the row's path, compacted; −1 after; the count
__global__ void __launch_bounds__(32) k_tree_filter(int* __restrict__ idx, int* __restrict__ cnt, int M, DsaTree t) {
  const int m = blockIdx.x * 32 + threadIdx.x;
  if (m >= M) return;
  const int p0 = t.p0[m];
  if (p0 < 0) return;
  const int* path = t.path + size_t(m) * kDsaTreePath;
  int* row = idx + size_t(m) * kDsaLd;
  const int n = cnt[m];
  int e = n;
  while (e > 0 && row[e - 1] >= p0) e--;
  int w = e;
  for (int i = e; i < n; i++) {
    const int tok = row[i];
    if (tree_seen(path, tok)) row[w++] = tok;
  }
  for (int i = w; i < n; i++) row[i] = -1;
  cnt[m] = w;
}
// a thread block a move: every layer's KV row (528 B: 33 × 16) and index key (128 B + its 4-B scale) — the rank that
// owns the move's token copies them from the side rows
__global__ void __launch_bounds__(64) k_tree_move(DsaTreeSide d, const int* __restrict__ mv) {
  const int i = blockIdx.x, slot = mv[3 * i], m = mv[3 * i + 1], t = mv[3 * i + 2];
  for (int l = 0; l < d.layers; l++) {
    const DsaKv& kv = d.kv[l];
    const long row = kv_row(kv, slot, t);
    if (row < 0) continue;  // another rank's token (and its keys: the same owner rule)
    const uint4* s = reinterpret_cast<const uint4*>(d.skv + (size_t(l) * d.rows + m) * kDsaRow);
    uint4* dst = reinterpret_cast<uint4*>(kv.kv + row * kDsaRow);
    for (int v = threadIdx.x; v < kDsaRow / 16; v += blockDim.x) dst[v] = s[v];
    const DsaKeys& K = d.keys[l];
    const int lg = dsa_local(t, K.nrank);
    uint8_t* blk = K.keys + ((size_t)slot * K.slot_blocks + (lg >> 6)) * idxsel::kKeyBlock;
    const uint8_t* sb = d.skeys + (size_t(l) * (d.rows / 64) + (m >> 6)) * idxsel::kKeyBlock;
    const uint4* ks = reinterpret_cast<const uint4*>(sb + (m & 63) * idxsel::kKeyBytes);
    uint4* kd = reinterpret_cast<uint4*>(blk + (lg & 63) * idxsel::kKeyBytes);
    if (threadIdx.x < idxsel::kKeyBytes / 16) kd[threadIdx.x] = ks[threadIdx.x];
    if (threadIdx.x == 0)
      reinterpret_cast<float*>(blk + idxsel::kBlkEnt * idxsel::kKeyBytes)[lg & 63] =
          reinterpret_cast<const float*>(sb + idxsel::kBlkEnt * idxsel::kKeyBytes)[m & 63];
  }
}

void idx_select(const uint8_t* q8, const float* wq, const DsaSeq* seqs, int B, int M, int max_pos, bool prefill,
                DsaKeys c, DsaCand* cand, void* ws, size_t ws_bytes, cudaStream_t s, const DsaTree* tree) {
  if (M <= 0) return;
  constexpr int LL = idxsel::list_len<R>();
  const int nmax = std::max(1, row_local(max_pos, c.rank, c.nrank));
  const int path = path_of(M, nmax, prefill);
  char* w = static_cast<char*>(ws);
  const idxsel::Keys K = keys_of(c);
  if (path == 2) {  // okeys at the local index, then a CTA a row (k_dsel)
    const int ldk = round_up(nmax, 4);
    const size_t per_row = size_t(ldk) * 4;
    const int P = int(std::min<size_t>(M, ws_bytes / per_row));
    if (P < 1) qlog::fail("dsa", "select: workspace %zu B < one row (%zu B)", ws_bytes, per_row);
    uint32_t* Lk = reinterpret_cast<uint32_t*>(w);
    for (int r0 = 0; r0 < M; r0 += P) {
      const int rows = std::min(P, M - r0);
      iscore<1>(nmax, s, q8, wq, seqs, B, r0, rows, K, 1, nullptr, Lk, ldk, nullptr, nullptr, nullptr, nullptr, 0);
      if (tree) tree_mask(*tree, r0, rows, nullptr, Lk, ldk, c.rank, c.nrank, s);  // (P813: the unseen at key 0)
      idxsel::k_dsel<R><<<rows, idxsel::kDselThreads, 0, s>>>(Lk, ldk, seqs, B, r0, c.rank, c.nrank,
                                                              cand + (size_t)r0 * LL, idxsel::dsel_cap<R>(), nullptr);
    }
    return;
  }
  const idxsel::Plan p = idxsel::plan_of<R>(nmax, path == 1, path == 1 ? stride_for(nmax) : 0);
  const int P = int(std::min<size_t>(M, ws_bytes / p.per_row));
  if (P < 1) qlog::fail("dsa", "select: workspace %zu B < one row (%zu B)", ws_bytes, p.per_row);
  if (tree && p.sampled) qlog::fail("dsa", "select: a tree step on the sampled bound (prompt chunks only)");
  if (p.sampled) {  // the sampled bound: T0 from a page-strided sample, the candidates ≥ T0, their exact top 2048
    // GLM-5.3-Flash's prefill form: P2110 idx_sample_once — the sample's keys ≥ T0 appended by the T0 kernel, the
    // full pass scores only the pages outside the sample; P2113 idx_pf_hist — T0 and the candidates' top K by exact
    // 11-bit prefix counts (k_t0s / k_csels) instead of the radix over 8-bit key64 digits (k_t0 / k_csel). The same
    // candidate set ⊇ the row's top K, the same lists. P2975 idx_pf_csel2 (with P2113; Flash's, common csel2.cuh):
    // k_t0x / k_csel2 — the first histogram over the row's own key range, the same lists.
    const bool app = patch::on(patch::idx_sample_once) && p.st > 1;
    const bool hist = patch::on(patch::idx_pf_hist);
    const bool cs2 = hist && patch::on(patch::idx_pf_csel2);
    uint64_t* T0 = reinterpret_cast<uint64_t*>(w);
    int* cnt = reinterpret_cast<int*>(w + size_t(P) * 8);
    uint32_t* smx = reinterpret_cast<uint32_t*>(w + size_t(P) * 12);  // (P2975: the 4 spare bytes a row of the plan)
    uint32_t* ck = reinterpret_cast<uint32_t*>(w + size_t(P) * 16);
    int* cg = reinterpret_cast<int*>(ck + size_t(P) * p.ldc);
    uint32_t* Lk = reinterpret_cast<uint32_t*>(cg + size_t(P) * p.ldc);
    const int ns = idxsel::sample_count(p.nmax, p.st);
    for (int r0 = 0; r0 < M; r0 += P) {
      const int rows = std::min(P, M - r0);
      iscore<1>(ns, s, q8, wq, seqs, B, r0, rows, K, p.st, nullptr, Lk, p.ldk, nullptr, nullptr, nullptr, nullptr, 0);
      IDX_CHK(s, "idx.sample");
      if (cs2)
        idxsel::k_t0x<R><<<rows, idxsel::kLvThreads, 0, s>>>(Lk, p.ldk, seqs, B, r0, c.rank, c.nrank, p.st, T0, cnt,
                                                              ck, cg, p.ldc, app ? 1 : 0, smx);
      else if (hist)
        idxsel::k_t0s<R><<<rows, idxsel::kLvThreads, 0, s>>>(Lk, p.ldk, seqs, B, r0, c.rank, c.nrank, p.st, T0, cnt,
                                                              ck, cg, p.ldc, app ? 1 : 0);
      else
        idxsel::k_t0<R><<<rows, 256, 0, s>>>(Lk, p.ldk, seqs, B, r0, c.rank, c.nrank, p.st, T0, cnt, ck, cg, p.ldc,
                                              app ? 1 : 0);
      IDX_CHK(s, "idx.t0");
      if (app)
        iscore<2, true>(idxsel::ns_count(p.nmax, p.st), s, q8, wq, seqs, B, r0, rows, K, p.st, nullptr, nullptr, 0, T0,
                        cnt, ck, cg, p.ldc);
      else
        iscore<2>(p.nmax, s, q8, wq, seqs, B, r0, rows, K, p.st, nullptr, nullptr, 0, T0, cnt, ck, cg, p.ldc);
      IDX_CHK(s, "idx.cands");
      if (cs2)
        idxsel::k_csel2<R><<<rows, idxsel::kLvThreads, 0, s>>>(ck, cg, p.ldc, cnt, T0, smx, seqs, B, r0, c.rank,
                                                                c.nrank, cand + (size_t)r0 * LL);
      else if (hist)
        idxsel::k_csels<R><<<rows, idxsel::kLvThreads, 0, s>>>(ck, cg, p.ldc, cnt, seqs, B, r0, c.rank, c.nrank,
                                                                cand + (size_t)r0 * LL);
      else
        idxsel::k_csel<R><<<rows, 256, 0, s>>>(ck, cg, p.ldc, cnt, seqs, B, r0, c.rank, c.nrank,
                                               cand + (size_t)r0 * LL);
      IDX_CHK(s, "idx.csel");
    }
    return;
  }
  float* L = reinterpret_cast<float*>(w);  // dense: fp32 scores, then each 8192-token chunk's top 2048, merge tree
  DsaCand* la = reinterpret_cast<DsaCand*>(w + size_t(P) * p.ldl * 4);
  DsaCand* lb = la + size_t(P) * p.nch * LL;
  for (int r0 = 0; r0 < M; r0 += P) {
    const int rows = std::min(P, M - r0);
    iscore<0>(p.nmax, s, q8, wq, seqs, B, r0, rows, K, 1, L, nullptr, p.ldl, nullptr, nullptr, nullptr, nullptr, 0);
    if (tree) tree_mask(*tree, r0, rows, L, nullptr, p.ldl, c.rank, c.nrank, s);  // (P813: the unseen at −inf)
    IDX_CHK(s, "idx.score");
    idxsel::select_dense<R>(L, p.ldl, seqs, B, r0, rows, c.rank, c.nrank, p.nch, la, lb, cand + (size_t)r0 * LL, false,
                            s);
    IDX_CHK(s, "idx.dense");
  }
}

void idx_merge(const DsaCand* cand, int nrank, const DsaSeq* seqs, int B, int M, int* idx, int* cnt, cudaStream_t s) {
  if (M <= 0) return;
  idxsel::merge_final<R>(cand, nrank, seqs, B, M, idx, cnt, false, s);
}

void idx_tree_filter(int* idx, int* cnt, int M, DsaTree t, cudaStream_t s) {
  if (M <= 0) return;
  k_tree_filter<<<cdiv(M, 32), 32, 0, s>>>(idx, cnt, M, t);
  CUDA_CHECK(cudaGetLastError());
}

void dsa_tree_move(const DsaTreeSide& d, const int* mv, int n, cudaStream_t s) {
  if (n <= 0) return;
  if (d.layers > kTreeLayers || d.rows % 64) qlog::fail("dsa", "tree move: %d layers, %d rows", d.layers, d.rows);
  k_tree_move<<<n, 64, 0, s>>>(d, mv);
  CUDA_CHECK(cudaGetLastError());
}

void idx_force_path(int path) { g_path = path; }
void dsa_pf_form(int form) { g_pf_form = form; }

void idx_thr_fence(const DsaCand* cand, int M, uint8_t* x, long ldx, cudaStream_t s) {
  if (M <= 0) return;
  if (ldx % 16) qlog::fail("dsa", "thr_fence: ld %ld", ldx);
  k_thr_fence<<<M, 256, 0, s>>>(cand, x, ldx);
}
void idx_thr_window(const DsaCand* cand, uint8_t* x, long ldx, int M, int rank, cudaStream_t s) {
  if (M <= 0) return;
  k_thr_win<<<cdiv(M, 4), 128, 0, s>>>(cand, x, ldx, M, rank);
}
void idx_thr_pick(const DsaCand* cand, const uint8_t* x, long ldx, const DsaSeq* seqs, int B, int M, int rank,
                  int nrank, int* idx, int* cnt, cudaStream_t s, bool rec) {
  if (M <= 0) return;
  if (nrank != 2) qlog::fail("dsa", "thr_pick: two ranks (%d)", nrank);
  if (rec) k_thr_pick<true><<<M, 256, 0, s>>>(cand, x, ldx, seqs, B, rank, nrank, idx, cnt);
  else k_thr_pick<false><<<M, 256, 0, s>>>(cand, x, ldx, seqs, B, rank, nrank, idx, cnt);
}

// ---- P4885 dsa_fk (Mistral 5 Flash's P1448, dsa.h) -----------------------------------------------------------------
// one rank list a row that already is the row's top 2048 (idx_select over every key) → its final list — k_mergew's
// final form at one list (total ≤ K: every entry selected, at its index) without the merge's radix and prefix passes:
// the dense rows, the entries' tokens, final_tail — idx_merge(cand, 1, …)'s bytes
namespace {
__global__ void __launch_bounds__(256) k_fk_list(const DsaCand* __restrict__ cand, const DsaSeq* __restrict__ seqs,
                                                 int* __restrict__ idx, int* __restrict__ cnt) {
  const int row = blockIdx.x;
  const int p = idxsel::row_pos(seqs, 1, row);
  if (idxsel::dense_row<R, 256>(p, row, idx, cnt)) return;
  const DsaCand* a = cand + (size_t)row * kDsaLd;
  const int K = min(R::kTop, idxsel::list_count<R>(a));
  int* orow = idx + (size_t)row * R::kLd;
  for (int i = threadIdx.x; i < K; i += 256) orow[i] = a[i].g;
  idxsel::final_tail<R, 256>(orow, K, p, row, cnt);
}
}  // namespace
void dsa_fk_list(const DsaCand* cand, const DsaSeq* seqs, int M, int* idx, int* cnt, cudaStream_t s) {
  if (M <= 0) return;
  static_assert(DsaRule::kPool == 1 && idxsel::list_len<R>() == kDsaLd, "one token an entry, lists of kLd");
  k_fk_list<<<M, 256, 0, s>>>(cand, seqs, idx, cnt);
}

// ---- P4820 dsa_rsplit (dsa.h) ----------------------------------------------------------------------------------------
void dsa_rs_merge(int* idx, int* cnt, const uint8_t* x, long ldx, const DsaSeq* seqs, int B, int r0, int rows, int rank,
                  cudaStream_t s) {
  static_assert(kRsRec == idxsel::rs::rec_bytes<DsaRule>(), "dsa.h's record = rsplit.cuh's");
  // (HI records: P4886 dsa_rs_long's positions to kRsMaxPosHi; below 2^17 the low count is the whole share — the same
  // list)
  idxsel::rs::merge<DsaRule, true>(idx, cnt, x + kRsDst + size_t(1 - rank) * kRsRec, ldx, seqs, B, r0, rows, rank, s);
}

void dsa_attn_rs(const bf16* q, long ldq, const int* idx, const int* cnt, const int* slot, int M, DsaKv c,
                 const uint8_t* stage, bf16* o, long ldo, cudaStream_t s) {
  if (M <= 0) return;
  if (ldq % 8 || !o || !stage || c.nrank != 2) qlog::fail("dsa", "attn_rs: ldq %ld, o %p, stage %p, %d ranks", ldq, (void*)o,
                                                          (const void*)stage, c.nrank);
  MqaP P;
  P.q = q, P.ldq = ldq, P.list = idx, P.cnt = cnt, P.ld = kDsaLd, P.nch = kMaxCh, P.slot = slot, P.c = c;
  P.out = DsaOut{}, P.out.o = o, P.out.ldo = ldo, P.M = M, P.G = 1, P.ws = nullptr, P.stage = stage;
  P.rcp = patch::on(patch::dsa_rcp);
  // dsa_attn's prefill forms (the same choice) on the RS policy
  switch (pf_form()) {
    case 1: return pfr_launch<2, 4, MqaPolRs>(P, M, s);
    case 2: return pfr_launch<2, 4, MqaPolRs, 1>(P, M, s);
    default: break;
  }
  constexpr size_t smem = sizeof(latent::pf::Smem<MqaPolRs, false>);
  const bool cpa = patch::on(patch::lat_pf_cpa);
  static bool attr[2] = {false, false};
  auto* k = cpa ? latent::k_pf<MqaPolRs, false, true> : latent::k_pf<MqaPolRs, false, false>;
  if (!attr[cpa]) set_smem(k, smem), attr[cpa] = true;
  k<<<M, latent::pf::threads<MqaPolRs>(), smem, s>>>(P);
}

size_t dsa_ws_bytes() { return latent::dec::ws_bytes(kPieceRows, kMaxCh); }

void dsa_attn(const bf16* q, long ldq, const int* idx, const int* cnt, const int* slot, int M, DsaKv c, DsaOut out,
              void* ws, bool prefill, cudaStream_t s) {
  if (M <= 0) return;
  if (ldq % 8) qlog::fail("dsa", "attn: ldq %ld", ldq);
  if (c.nrank > 1 && (!out.part || !out.lse)) qlog::fail("dsa", "attn: the position split gives partials + lse");
  if (c.nrank == 1 && !out.o) qlog::fail("dsa", "attn: no output");
  MqaP P;
  P.q = q, P.ldq = ldq, P.list = idx, P.cnt = cnt, P.ld = kDsaLd, P.nch = kMaxCh, P.slot = slot, P.c = c;
  P.out = out, P.M = M, P.ws = static_cast<float*>(ws), P.rcp = patch::on(patch::dsa_rcp);
  if (c.nrank == 1) P.out.part = nullptr;
  if (prefill) {  // one pass a row (pf.cuh): P2970 dsa_pfm k_pfr (the same bits; 2 raw tile buffers, 4 CTAs an SM),
                  // else k_pf (P2034 lat_pf_cpa: the key rows by cp.async pieces, the same bits)
    P.G = 1;
    switch (pf_form()) {
      case 1: return pfr_launch<2, 4>(P, M, s);
      case 2: return pfr_launch<2, 4, MqaPol, 1>(P, M, s);
#ifdef PLUS_PFR_KO  // (timing probes only: pf.cuh k_pfr's knockout forms)
      case 8: return pfr_launch<2, 4, MqaPol, 8>(P, M, s);
      case 9: return pfr_launch<2, 4, MqaPol, 9>(P, M, s);
      case 10: return pfr_launch<2, 4, MqaPol, 10>(P, M, s);
      case 11: return pfr_launch<3, 3, MqaPol, 1>(P, M, s);
#endif
      default: break;
    }
    constexpr size_t smem = sizeof(latent::pf::Smem<MqaPol, false>);
    const bool cpa = patch::on(patch::lat_pf_cpa);
    static bool attr[2] = {false, false};
    auto* k = cpa ? latent::k_pf<MqaPol, false, true> : latent::k_pf<MqaPol, false, false>;
    if (!attr[cpa]) set_smem(k, smem), attr[cpa] = true;
    k<<<M, latent::pf::threads<MqaPol>(), smem, s>>>(P);
    return;
  }
  // pieces a row: one wave of CTAs up to kPieceRows rows, ≤ the chunks; 1 above (GLM's / HY4 P2026's rule)
  static const int sms = [] {
    int d = 0, v = 0;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d));
    return std::max(1, v);
  }();
  P.G = M > kPieceRows ? 1 : std::max(1, std::min(P.nch, sms / M));
  if (P.G > 1 && !ws) qlog::fail("dsa", "attn: no workspace");
  constexpr size_t smem = sizeof(latent::dec::Smem<MqaPol, false>);
  static bool attr = false;
  if (!attr) set_smem(latent::k_dec<MqaPol, false>, smem), attr = true;
  latent::k_dec<MqaPol, false><<<M * P.G, latent::dec::threads<MqaPol>(), smem, s>>>(P, P.G, P.ws);
  if (P.G > 1) latent::k_dec_fold<MqaPol><<<M * kDsaHeads, 128, 0, s>>>(P, P.ws);
}

void dsa_merge(const void* p0, const float* l0, const void* p1, const float* l1, long ldp, long ldl, bool part_bf16,
               int M, int h0, int nh, bf16* o, long ldo, cudaStream_t s) {
  if (M <= 0 || nh <= 0) return;
  if (h0 < 0 || h0 + nh > kDsaHeads || ldp % 4 || ldo % 4) qlog::fail("dsa", "merge: heads %d+%d, ld %ld %ld", h0, nh, ldp, ldo);
  if (patch::on(patch::dsa_rcp)) {  // (P4874)
    if (part_bf16) k_merge<true, true><<<M * nh, 64, 0, s>>>(p0, l0, p1, l1, ldp, ldl, h0, nh, o, ldo);
    else k_merge<false, true><<<M * nh, 64, 0, s>>>(p0, l0, p1, l1, ldp, ldl, h0, nh, o, ldo);
  } else if (part_bf16) k_merge<true><<<M * nh, 64, 0, s>>>(p0, l0, p1, l1, ldp, ldl, h0, nh, o, ldo);
  else k_merge<false><<<M * nh, 64, 0, s>>>(p0, l0, p1, l1, ldp, ldl, h0, nh, o, ldo);
}

// tests (test_dsa.py --rcp): one output element o · (1/l) in the decode fold's form (rcp: P4874's, else IEEE)
__global__ void k_test_onorm(const float* o, const float* l, int n, bool rcp, float* y) {
  const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  MqaP P{};
  P.rcp = rcp;
  y[i] = MqaPol::onorm(P, o[i], l[i], rcp ? sp_rcp(l[i]) : 0.f);
}
void dsa_test_onorm(const float* o, const float* l, int n, bool rcp, float* y, cudaStream_t s) {
  if (n > 0) k_test_onorm<<<(n + 255) / 256, 256, 0, s>>>(o, l, n, rcp, y);
}

}  // namespace PLUS_NS
