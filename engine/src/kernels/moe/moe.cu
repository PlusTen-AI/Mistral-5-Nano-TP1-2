// moe.cu — Mistral 5 Nano's routed latent MoE (contract: moe.h): the routing (the fork's Triton routing kernel's
// arithmetic on moe_common's topk_blocked<16, 10>), the experts (kernels/expert/lat_a8.cuh: Shape<512, 10, 768, 2048>,
// CRelu2Fi<16>; P2980 its prefill tiles, P2981 their down + combine, P2913 both GEMMs + the combine in one persistent
// kernel with h on chip (lat_a8_fu.cuh), P1200 its compact scales, P2728 w2 per neuron — the decode down reads only the
// neurons live on some pair of its expert) and the latent RMSNorm.
// World 1: the experts at Shape<512, 10, 768, 4096> (S1: the whole hidden; the same templates) — an expert set and a
// scratch carry their hidden, every call takes the shape it was made with (the device layouts' pointers are the same
// struct: whole_t() views them).
#include "kernels/moe/moe.h"

#include <atomic>
#include <vector>

#include "core/log.h"
#include "kernels/comm/rdma_ar_dev.cuh"
#include "kernels/expert/lat_a8.cuh"
#include "kernels/expert/lat_a8_fu.cuh"
#include "kernels/gemm/gemm_prim.cuh"
#include "kernels/misc/p380_pdl.cuh"
#include "kernels/moe/route_dev.cuh"
#include "kernels/moe_common/route.cuh"
#include "model/patches.h"

namespace PLUS_NS {

namespace {
using S = expert::lata8::Shape<kMoeExperts, kMoeTopK, kMoeLatent, kMoeHiddenR>;
using S1 = expert::lata8::Shape<kMoeExperts, kMoeTopK, kMoeLatent, kMoeHidden>;  // world 1: the whole expert hidden
using Act = expert::lata8::CRelu2Fi<16>;  // squared_relu_tanh_clamp_scale 16
static_assert(S1::L == S::L && S1::kLs == S::kLs, "act_rows: the same latent rows at either hidden");
void chk_hidden(int h, const char* what) {
  if (h != kMoeHiddenR && h != kMoeHidden) qlog::fail("moe", "%s: expert hidden %d (%d TP2, %d one rank)", what, h,
                                                    kMoeHiddenR, kMoeHidden);
}
}  // namespace

struct MoeExperts {
  expert::lata8::Experts<S> d;  // (hidden kMoeHidden: S1's layouts behind the same pointers — whole_t())
  int hidden = kMoeHiddenR;
  bool cs = false;  // P1200 at moe_alloc: both forms written until moe_finish keeps one a matrix
  std::atomic<int> wide_up{0}, wide_dn{0};  // w1 / w2 rows whose scales span more than 3 values (that matrix keeps bytes)
};
struct MoeScratch {
  expert::lata8::Scratch<S> sc;
  expert::lata8::pf::Scratch<S> ps;      // P2980: the tile list
  expert::lata8::pf::DnScratch<S> ds;    // P2981: pair slots, running sums, chain states
  expert::lata8::KScratch<S> ks;         // P2728: the used experts' live masks
  expert::lata8::fu::Scratch<S> fs;      // P2913: the fused kernel's tile list (32 pairs a tile) and work counter
  expert::lata8::Scratch<S1> sc1;        // (hidden kMoeHidden: these five instead)
  expert::lata8::pf::Scratch<S1> ps1;
  expert::lata8::pf::DnScratch<S1> ds1;
  expert::lata8::KScratch<S1> ks1;
  expert::lata8::fu::Scratch<S1> fs1;
  uint8_t *zq = nullptr, *zs = nullptr;  // [max_rows][768], [max_rows][kLs]
  void* base = nullptr;
  int max_rows = 0, last_m = 0, hidden = kMoeHiddenR;
};

namespace {
expert::lata8::Experts<S1> whole_t(const expert::lata8::Experts<S>& d) {  // the same device arrays, S1's shape
  expert::lata8::Experts<S1> e;
  e.up = d.up, e.ups = d.ups, e.dn = d.dn, e.dns = d.dns, e.upc = d.upc, e.dnc = d.dnc, e.dk = d.dk;
  return e;
}
template <class SS>
size_t bytes_t() {
  const size_t sc = (patch::on(patch::moe_scale4) ? SS::kUpCs : SS::kUpScales) + SS::kDnScales;
  return size_t(kMoeExperts) * (8 * (SS::kUpWords + SS::kDnWords) + sc);
}
template <class SS>
void alloc_t(MoeExperts* E) {
  CUDA_CHECK(cudaMalloc(&E->d.up, size_t(kMoeExperts) * SS::kUpWords * 8));
  CUDA_CHECK(cudaMalloc(&E->d.dn, size_t(kMoeExperts) * SS::kDnWords * 8));
  CUDA_CHECK(cudaMalloc(&E->d.ups, size_t(kMoeExperts) * SS::kUpScales));
  CUDA_CHECK(cudaMalloc(&E->d.dns, size_t(kMoeExperts) * SS::kDnScales));
  if (E->cs) {
    CUDA_CHECK(cudaMalloc(&E->d.upc, size_t(kMoeExperts) * SS::kUpCs));
    CUDA_CHECK(cudaMalloc(&E->d.dnc, size_t(kMoeExperts) * SS::kDnCs));
  }
}
template <class SS>
void put_t(MoeExperts* E, int e, const uint8_t* w1, const uint8_t* s1, const uint8_t* w2, const uint8_t* s2) {
  std::vector<uint2> up(SS::kUpWords), dn(SS::kDnWords);
  std::vector<uint8_t> ups(SS::kUpScales), dns(SS::kDnScales);
  expert::lata8::pack_expert<SS>(w1, s1, w2, s2, up.data(), ups.data(), dn.data(), dns.data());
  if (E->d.dk) expert::lata8::pack_dn_k<SS>(w2, reinterpret_cast<uint8_t*>(dn.data()));  // P2728: w2 per neuron
  CUDA_CHECK(cudaMemcpy(E->d.up + size_t(e) * SS::kUpWords, up.data(), SS::kUpWords * 8, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(E->d.dn + size_t(e) * SS::kDnWords, dn.data(), SS::kDnWords * 8, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(E->d.ups + size_t(e) * SS::kUpScales, ups.data(), SS::kUpScales, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(E->d.dns + size_t(e) * SS::kDnScales, dns.data(), SS::kDnScales, cudaMemcpyHostToDevice));
  if (E->cs) {
    std::vector<uint8_t> upc(SS::kUpCs), dnc(SS::kDnCs);
    E->wide_up += expert::lata8::cs_pack(ups.data(), SS::kUpKB, SS::I / 16, upc.data());
    E->wide_dn += expert::lata8::cs_pack(dns.data(), SS::kDnKB, SS::L / 16, dnc.data());
    CUDA_CHECK(cudaMemcpy(E->d.upc + size_t(e) * SS::kUpCs, upc.data(), SS::kUpCs, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(E->d.dnc + size_t(e) * SS::kDnCs, dnc.data(), SS::kDnCs, cudaMemcpyHostToDevice));
  }
}
}  // namespace

// ---------------------------------------------------------------------------------------------------------- weights
// (P1200: w1 compact — the rule on this checkpoint's layer 5; w2 rows span up to 31 values)
size_t moe_expert_bytes(int hidden) {
  chk_hidden(hidden, "moe_expert_bytes");
  return hidden == kMoeHidden ? bytes_t<S1>() : bytes_t<S>();
}

MoeExperts* moe_alloc(int hidden) {
  chk_hidden(hidden, "moe_alloc");
  auto* E = new MoeExperts;
  E->hidden = hidden;
  E->cs = patch::on(patch::moe_scale4);
  E->d.dk = patch::on(patch::moe_w2_skip);  // P2728: w2's layout (load time)
  if (hidden == kMoeHidden) alloc_t<S1>(E);
  else alloc_t<S>(E);
  return E;
}

void moe_expert_put(MoeExperts* E, int e, const uint8_t* w1, const uint8_t* s1, const uint8_t* w2, const uint8_t* s2) {
  if (e < 0 || e >= kMoeExperts) qlog::fail("moe", "expert %d", e);
  if (E->hidden == kMoeHidden) put_t<S1>(E, e, w1, s1, w2, s2);
  else put_t<S>(E, e, w1, s1, w2, s2);
}

int moe_finish(MoeExperts* E, const char* what) {
  if (!E->cs) return 0;
  E->cs = false;
  // a matrix whose rows all fit keeps the compact form (its byte form goes), else the bytes
  auto keep = [](int wide, uint8_t*& bytes, uint8_t*& compact) {
    CUDA_CHECK(cudaFree(wide == 0 ? bytes : compact));
    (wide == 0 ? bytes : compact) = nullptr;
    return wide == 0;
  };
  const int wu = E->wide_up.load(), wd = E->wide_dn.load();
  const bool u = keep(wu, E->d.ups, E->d.upc), d = keep(wd, E->d.dns, E->d.dnc);
  if (!u)  // (w2 keeping bytes is this checkpoint's rule — moe.h — and not logged)
    qlog::info("moe", "P1200: %s w1: %d rows span more than 3 scale values — byte scales (w2 %s)", what, wu,
               d ? "compact" : "bytes");
  return (u ? 1 : 0) | (d ? 2 : 0);
}

void moe_free(MoeExperts* E) {
  if (!E) return;
  cudaFree(E->d.up), cudaFree(E->d.dn), cudaFree(E->d.ups), cudaFree(E->d.dns), cudaFree(E->d.upc), cudaFree(E->d.dnc);
  delete E;
}

// ---------------------------------------------------------------------------------------------------------- scratch
namespace {
template <class SS>
size_t scratch_bytes_t(int max_rows) {
  return expert::lata8::Scratch<SS>::bytes(max_rows) + expert::lata8::pf::Scratch<SS>::bytes(max_rows) +
         expert::lata8::pf::DnScratch<SS>::bytes(max_rows) + expert::lata8::KScratch<SS>::bytes() +
         expert::lata8::fu::Scratch<SS>::bytes(max_rows) + size_t(max_rows) * (SS::L + SS::kLs) + 64;
}
template <class SS>
void carve_t(MoeScratch* s, expert::lata8::Scratch<SS>& sc, expert::lata8::pf::Scratch<SS>& ps,
             expert::lata8::pf::DnScratch<SS>& ds, expert::lata8::KScratch<SS>& ks, expert::lata8::fu::Scratch<SS>& fs) {
  const int max_rows = s->max_rows;
  sc.carve(s->base, max_rows);
  auto* p = static_cast<uint8_t*>(s->base) + expert::lata8::Scratch<SS>::bytes(max_rows);
  ps.carve(p, max_rows);
  p += expert::lata8::pf::Scratch<SS>::bytes(max_rows);
  ds.carve(p, max_rows);  // (P2981's chain states start at 0: zeroed once here, every call leaves them 0)
  CUDA_CHECK(cudaMemset(ds.cst, 0, expert::lata8::pf::DnScratch<SS>::cst_bytes(max_rows)));
  p += expert::lata8::pf::DnScratch<SS>::bytes(max_rows);
  ks.carve(p);  // (P2728: a used expert's words written by the decode up before its down reads them)
  p += expert::lata8::KScratch<SS>::bytes();
  fs.carve(p, max_rows);  // (P2913: the plan writes the list, its count and the counter's 0 every call)
  p += expert::lata8::fu::Scratch<SS>::bytes(max_rows);
  s->zq = p;
  s->zs = p + size_t(max_rows) * SS::L;  // L = 768: 16-B aligned rows and planes
}
template <class SS>
MoeView view_t(const MoeScratch* s, const expert::lata8::Scratch<SS>& c) {
  return MoeView{s->zq, s->zs, c.hq, c.hs, c.y, c.cnt, c.off, c.act, c.nact, c.prow, c.pidx};
}
}  // namespace
size_t moe_scratch_bytes(int max_rows, int hidden) {
  chk_hidden(hidden, "moe_scratch_bytes");
  return hidden == kMoeHidden ? scratch_bytes_t<S1>(max_rows) : scratch_bytes_t<S>(max_rows);
}
MoeScratch* moe_scratch(int max_rows, int hidden) {
  chk_hidden(hidden, "moe_scratch");
  auto* s = new MoeScratch;
  s->max_rows = max_rows, s->hidden = hidden;
  CUDA_CHECK(cudaMalloc(&s->base, moe_scratch_bytes(max_rows, hidden)));
  if (hidden == kMoeHidden) carve_t<S1>(s, s->sc1, s->ps1, s->ds1, s->ks1, s->fs1);
  else carve_t<S>(s, s->sc, s->ps, s->ds, s->ks, s->fs);
  return s;
}
void moe_scratch_free(MoeScratch* s) {
  if (!s) return;
  cudaFree(s->base);
  delete s;
}
MoeView moe_view(const MoeScratch* s) { return s->hidden == kMoeHidden ? view_t<S1>(s, s->sc1) : view_t<S>(s, s->sc); }

// ---------------------------------------------------------------------------------------------------------- routing
namespace {
// Triton's fp32 lowering: `/` = div.full.f32, tl.exp = ex2.approx.f32 of x · log2 e (one fp32 multiply first)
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
// tl.sigmoid(x) = 1 / (1 + exp(−x))
__device__ __forceinline__ float tl_sigmoid(float x) { return div_full(1.0f, __fadd_rn(1.0f, tl_exp(-x))); }

// P4804 moe_rx_pack's form (moe.h): logit e of a row at plane p of its rank's part — the byte (bits 8p … 8p + 7) as an
// integer-valued bf16 (exact: ≤ 255) at rx + kRxR + (e / 256) · 1024 + p · 256 + e % 256; v the integer read back
__device__ __forceinline__ uint32_t rx_byte(uint16_t h) { return uint32_t(__uint_as_float(uint32_t(h) << 16)); }
// a lane's 16 logits (experts 16·lane + j) from the rx form: 4 planes × 32 B
__device__ __forceinline__ void rx_logits(const bf16* __restrict__ rx, int lane, float* l) {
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
#pragma unroll
  for (int j = 0; j < 16; j++) l[j] = __uint_as_float(u[j]);
}

// a warp a row; lane holds experts 16·lane + j (j < 16, four 16-B loads). RX (P4804): the logits from the rx form
// (ldl: the rx row's elements) — the same fp32 values, so everything after the load is the same arithmetic
template <bool RX = false, bool PDL = false>
__global__ void __launch_bounds__(128) k_route(const float* __restrict__ lg, int ldl, const float* __restrict__ bias,
                                               int M, int* ids, float* w) {
  if constexpr (PDL) p380::enter();
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= M) return;
  float s[16];
  uint32_t key[16];
  float lr[16];
  if constexpr (RX) rx_logits(reinterpret_cast<const bf16*>(lg) + size_t(row) * ldl, lane, lr);
  const float4* lp = reinterpret_cast<const float4*>(lg + size_t(row) * ldl + 16 * lane);
  const float4* bp = reinterpret_cast<const float4*>(bias + 16 * lane);
#pragma unroll
  for (int q = 0; q < 4; q++) {
    const float4 l = RX ? make_float4(lr[4 * q], lr[4 * q + 1], lr[4 * q + 2], lr[4 * q + 3]) : __ldg(lp + q);
    const float4 b = __ldg(bp + q);
    const float lv[4] = {l.x, l.y, l.z, l.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int j = 4 * q + i;
      s[j] = tl_sigmoid(lv[i]);
      float k = __fadd_rn(s[j], bv[i]);
      if (k != k) k = __int_as_float(0x7f800000);  // NaN → +inf
      key[j] = moe_common::okey(k);
    }
  }
  int id;
  uint32_t kv;
  float sv;
  moe_common::topk_blocked<16, kMoeTopK>(key, s, lane, id, kv, sv);
  // tl.sum over the 16 slots (lanes ≥ 10 hold 0): xor 8, 4, 2, 1 — the tree (a_i + a_i+8), + 4, + 2, + 1 on every lane
  float t = lane < kMoeTopK ? sv : 0.f;
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) t = __fadd_rn(t, __shfl_xor_sync(0xffffffffu, t, o));
  if (lane < kMoeTopK) {
    ids[size_t(row) * kMoeTopK + lane] = id;
    w[size_t(row) * kMoeTopK + lane] = __fmul_rn(div_full(sv, t), kMoeRoutedScale);
  }
}

// RMSNorm768: a warp a row, lane l holds columns 256i + 8l … + 7 (i < 3)
__global__ void __launch_bounds__(128) k_latent_norm(const bf16* __restrict__ r, int ldr, const bf16* __restrict__ wt,
                                                     int M, bf16* out, int ldo) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= M) return;
  float x[24];
#pragma unroll
  for (int i = 0; i < 3; i++) {
    const uint4 v = *reinterpret_cast<const uint4*>(r + size_t(row) * ldr + 256 * i + 8 * lane);
    const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 4; j++) x[8 * i + 2 * j] = gk::bf16_lo(u[j]), x[8 * i + 2 * j + 1] = gk::bf16_hi(u[j]);
  }
  float a = 0.f;
#pragma unroll
  for (int i = 0; i < 24; i++) a = __fmaf_rn(x[i], x[i], a);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, o));
  const float sc = rsqrtf(__fadd_rn(__fdiv_rn(a, float(kMoeLatent)), kMoeNormEps));
#pragma unroll
  for (int i = 0; i < 3; i++) {
    const uint4 wv = *reinterpret_cast<const uint4*>(wt + 256 * i + 8 * lane);
    const uint32_t u[4] = {wv.x, wv.y, wv.z, wv.w};
    uint32_t o[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float y0 = __fmul_rn(gk::bf16r(__fmul_rn(x[8 * i + 2 * j], sc)), gk::bf16_lo(u[j]));
      const float y1 = __fmul_rn(gk::bf16r(__fmul_rn(x[8 * i + 2 * j + 1], sc)), gk::bf16_hi(u[j]));
      o[j] = gk::pack_bf16x2(y0, y1);
    }
    *reinterpret_cast<uint4*>(out + size_t(row) * ldo + 256 * i + 8 * lane) = make_uint4(o[0], o[1], o[2], o[3]);
  }
}
// P4816 moe_lat_mix (moe_latent_norm_x): k_latent_norm's row on r — or, r2 non-null, on bf16(float(r) + float(r2)) per
// element (rdma_ar_dev.cuh add2: the all-reduce's sum of the two ranks' partials) — and, z non-null, nz elements of the
// row at z set to −0.0 first (0x8000 each). The loads, the Σ order, rsqrtf and the two roundings are k_latent_norm's
__global__ void __launch_bounds__(128) k_latent_norm_x(const bf16* __restrict__ r, int ldr, const bf16* __restrict__ r2,
                                                       int ldr2, const bf16* __restrict__ wt, int M,
                                                       bf16* __restrict__ out, int ldo, bf16* __restrict__ z, int ldz,
                                                       int nz) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= M) return;
  if (z)
    for (int c = 8 * lane; c < nz; c += 256)
      *reinterpret_cast<uint4*>(z + size_t(row) * ldz + c) =
          make_uint4(0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u);
  float x[24];
#pragma unroll
  for (int i = 0; i < 3; i++) {
    const uint4 v = *reinterpret_cast<const uint4*>(r + size_t(row) * ldr + 256 * i + 8 * lane);
    const uint32_t u[4] = {v.x, v.y, v.z, v.w};
    if (r2) {
      const uint4 v2 = *reinterpret_cast<const uint4*>(r2 + size_t(row) * ldr2 + 256 * i + 8 * lane);
      const uint32_t u2[4] = {v2.x, v2.y, v2.z, v2.w};
#pragma unroll
      for (int j = 0; j < 4; j++) {
        x[8 * i + 2 * j] = gk::bf16r(__fadd_rn(gk::bf16_lo(u[j]), gk::bf16_lo(u2[j])));
        x[8 * i + 2 * j + 1] = gk::bf16r(__fadd_rn(gk::bf16_hi(u[j]), gk::bf16_hi(u2[j])));
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; j++) x[8 * i + 2 * j] = gk::bf16_lo(u[j]), x[8 * i + 2 * j + 1] = gk::bf16_hi(u[j]);
    }
  }
  float a = 0.f;
#pragma unroll
  for (int i = 0; i < 24; i++) a = __fmaf_rn(x[i], x[i], a);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, o));
  const float sc = rsqrtf(__fadd_rn(__fdiv_rn(a, float(kMoeLatent)), kMoeNormEps));
#pragma unroll
  for (int i = 0; i < 3; i++) {
    const uint4 wv = *reinterpret_cast<const uint4*>(wt + 256 * i + 8 * lane);
    const uint32_t u[4] = {wv.x, wv.y, wv.z, wv.w};
    uint32_t o[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float y0 = __fmul_rn(gk::bf16r(__fmul_rn(x[8 * i + 2 * j], sc)), gk::bf16_lo(u[j]));
      const float y1 = __fmul_rn(gk::bf16r(__fmul_rn(x[8 * i + 2 * j + 1], sc)), gk::bf16_hi(u[j]));
      o[j] = gk::pack_bf16x2(y0, y1);
    }
    *reinterpret_cast<uint4*>(out + size_t(row) * ldo + 256 * i + 8 * lane) = make_uint4(o[0], o[1], o[2], o[3]);
  }
}
}  // namespace

void moe_route(const float* logits, int ldl, const float* bias, int M, int* ids, float* w, cudaStream_t s) {
  if (M <= 0) return;
  k_route<false, false><<<cdiv(M, 4), 128, 0, s>>>(logits, ldl, bias, M, ids, w);
  CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------------- P4804 moe_rsplit: the rx form
namespace {
// a thread per 8 output elements of a row (kRxW / 8 = 352 a row): z part p ∈ {0, 1} (48 a part), router part p (128 a
// part: plane = idx / 32, 8 logits from i0 = (idx % 32) · 8) — this rank's part from its halves, the peer's −0
__global__ void __launch_bounds__(128) k_rx_pack(const float* __restrict__ rl, int ldr, const bf16* __restrict__ z,
                                                 int ldz, int rank, int M, bf16* __restrict__ rx, int ldx) {
  const int t = blockIdx.x * 128 + threadIdx.x, row = t / (kRxW / 8), c = t % (kRxW / 8);
  if (row >= M) return;
  uint4 o = make_uint4(0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u);  // −0 (bf16 0x8000) × 8
  int col;
  if (c < 96) {  // z: [z0 384 | z1 384]
    const int part = c / 48, j = (c % 48) * 8;
    col = kRxZ + part * 384 + j;
    if (part == rank) o = *reinterpret_cast<const uint4*>(z + size_t(row) * ldz + j);
  } else {  // r: [r0 4 × 256 | r1 4 × 256]
    const int q = c - 96, part = q / 128, plane = (q % 128) / 32, i0 = (q % 32) * 8;
    col = kRxR + part * 1024 + plane * 256 + i0;
    if (part == rank) {
      const float4* lp = reinterpret_cast<const float4*>(rl + size_t(row) * ldr + i0);
      const float4 a = lp[0], b = lp[1];
      const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
      uint32_t h[8];
#pragma unroll
      for (int i = 0; i < 8; i++) {  // the byte as a float, exactly its bf16 (an integer ≤ 255: 8 significant bits)
        const float f = float((__float_as_uint(v[i]) >> (8 * plane)) & 0xFFu);
        h[i] = __float_as_uint(f) >> 16;
      }
      o = make_uint4(h[0] | h[1] << 16, h[2] | h[3] << 16, h[4] | h[5] << 16, h[6] | h[7] << 16);
    }
  }
  *reinterpret_cast<uint4*>(rx + size_t(row) * ldx + col) = o;
}
// DSA blocks (P4940's gather carries the halves): this rank's router half → its RL columns, its latent half → its z
// columns (16-B pieces: 64 a router row, 48 a z row)
__global__ void __launch_bounds__(128) k_rx_own(const float* __restrict__ rl, const bf16* __restrict__ zh, int rank,
                                                int M, float* __restrict__ RL, int ldl, bf16* __restrict__ Z, int ldz) {
  const int t = blockIdx.x * 128 + threadIdx.x, row = t / 112, c = t % 112;
  if (row >= M) return;
  if (c < 64) {
    reinterpret_cast<uint4*>(RL + size_t(row) * ldl + rank * 256)[c] = reinterpret_cast<const uint4*>(rl + size_t(row) * 256)[c];
  } else {
    reinterpret_cast<uint4*>(Z + size_t(row) * ldz + rank * 384)[c - 64] =
        reinterpret_cast<const uint4*>(zh + size_t(row) * 384)[c - 64];
  }
}
}  // namespace

void moe_rx_own(const float* rl, const bf16* zh, int rank, int M, float* RL, int ldl, bf16* Z, int ldz, cudaStream_t s) {
  if (M <= 0) return;
  if (rank < 0 || rank > 1 || ldl % 4 || ldz % 8) qlog::fail("moe", "rx_own: rank %d, ld %d / %d", rank, ldl, ldz);
  k_rx_own<<<cdiv(M * 112, 128), 128, 0, s>>>(rl, zh, rank, M, RL, ldl, Z, ldz);
  CUDA_CHECK(cudaGetLastError());
}

void moe_rx_pack(const float* rl, int ldr, const bf16* z, int ldz, int rank, int M, bf16* rx, int ldx, cudaStream_t s) {
  if (M <= 0) return;
  if (rank < 0 || rank > 1 || ldx < kRxW || ldx % 8 || ldr % 4 || ldz % 8)
    qlog::fail("moe", "rx_pack: rank %d, ld %d / %d / %d", rank, ldr, ldz, ldx);
  k_rx_pack<<<cdiv(M * (kRxW / 8), 128), 128, 0, s>>>(rl, ldr, z, ldz, rank, M, rx, ldx);
  CUDA_CHECK(cudaGetLastError());
}

void moe_route_rx(const bf16* rx, int ldx, const float* bias, int M, int* ids, float* w, cudaStream_t s) {
  if (M <= 0) return;
  if (ldx < kRxW || ldx % 8) qlog::fail("moe", "route_rx: ld %d", ldx);
  const float* lg = reinterpret_cast<const float*>(rx);
  if (p380::on(M)) p380::launch(k_route<true, true>, dim3(cdiv(M, 4)), dim3(128), 0, s, lg, ldx, bias, M, ids, w);
  else k_route<true, false><<<cdiv(M, 4), 128, 0, s>>>(lg, ldx, bias, M, ids, w);
  CUDA_CHECK(cudaGetLastError());
}

// ------------------------------------------------------------------------- P4945 moe_rcand: the candidates' form
namespace {
// a rank's ten (moe.h): a warp a row, lane holds its local experts 8·lane + j (two 16-B loads); k_route's key on each,
// topk_blocked<8, 10> carrying the logits (lane k: round k's logit and local id) → the record in shared memory: words
// 0 … 9 the logits' bits, 10 … 14 two u16 ids each (slot 2k low), 15 zero. RX: the GDP rx row (z parts, record bytes as
// integer bf16, the peer's places −0); else the record at rec + rank · 64 and the z half into Z's own columns
template <bool RX>
__global__ void __launch_bounds__(128) k_cand(const float* __restrict__ rl, int ldr, const float* __restrict__ bias,
                                              const bf16* __restrict__ z, int ldz, int rank, int M, void* out, long ld,
                                              bf16* __restrict__ Z, int ldZ) {
  __shared__ __align__(16) uint32_t rs[4][16];
  const int warp = threadIdx.x >> 5, row = blockIdx.x * 4 + warp, lane = threadIdx.x & 31;
  if (row >= M) return;  // (a whole warp: no block-wide sync below)
  const float4* lp = reinterpret_cast<const float4*>(rl + size_t(row) * ldr + 8 * lane);
  const float4* bp = reinterpret_cast<const float4*>(bias + rank * 256 + 8 * lane);
  float lv[8];
  uint32_t key[8];
#pragma unroll
  for (int q = 0; q < 2; q++) {
    const float4 l = lp[q];
    const float4 b = __ldg(bp + q);
    const float la[4] = {l.x, l.y, l.z, l.w}, ba[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int j = 4 * q + i;
      lv[j] = la[i];
      float k = __fadd_rn(tl_sigmoid(la[i]), ba[i]);
      if (k != k) k = __int_as_float(0x7f800000);  // NaN → +inf (k_route's)
      key[j] = moe_common::okey(k);
    }
  }
  int id;
  uint32_t kv;
  float lsel;
  moe_common::topk_blocked<8, kMoeTopK>(key, lv, lane, id, kv, lsel);
  uint32_t* r = rs[warp];
  const int gid = rank * 256 + id;
  const int ia = __shfl_sync(0xffffffffu, gid, (2 * lane) & 31), ib = __shfl_sync(0xffffffffu, gid, (2 * lane + 1) & 31);
  if (lane < kMoeTopK) r[lane] = __float_as_uint(lsel);
  if (lane < kMoeTopK / 2) r[10 + lane] = (uint32_t(ia) & 0xFFFFu) | (uint32_t(ib) << 16);
  if (lane == 15) r[15] = 0;
  __syncwarp();
  if constexpr (RX) {
    bf16* x = static_cast<bf16*>(out) + size_t(row) * ld;
    for (int u = lane; u < kRcW / 8; u += 32) {  // 112 uint4: z 96 (48 a part), records 16 (8 a part)
      uint4 o = make_uint4(0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u);  // −0 × 8
      if (u < 96) {
        const int part = u / 48, j = (u % 48) * 8;
        if (part == rank) o = *reinterpret_cast<const uint4*>(z + size_t(row) * ldz + j);
      } else {
        const int q = u - 96, part = q / 8, w0 = (q % 8) * 2;  // bytes 8·(q % 8) … + 7: words w0, w0 + 1
        if (part == rank) {
          const uint32_t wv[2] = {r[w0], r[w0 + 1]};
          uint32_t h[8];
#pragma unroll
          for (int i = 0; i < 8; i++)  // the byte as a float, exactly its bf16 (an integer ≤ 255)
            h[i] = __float_as_uint(float((wv[i >> 2] >> (8 * (i & 3))) & 0xFFu)) >> 16;
          o = make_uint4(h[0] | h[1] << 16, h[2] | h[3] << 16, h[4] | h[5] << 16, h[6] | h[7] << 16);
        }
      }
      *reinterpret_cast<uint4*>(x + size_t(u) * 8) = o;
    }
  } else {
    uint8_t* x = static_cast<uint8_t*>(out) + size_t(row) * ld + rank * kRcRec;
    if (lane < 4) reinterpret_cast<uint4*>(x)[lane] = reinterpret_cast<const uint4*>(r)[lane];
    for (int u = lane; u < 48; u += 32)
      reinterpret_cast<uint4*>(Z + size_t(row) * ldZ + rank * 384)[u] =
          reinterpret_cast<const uint4*>(z + size_t(row) * ldz)[u];
  }
}

// the route from both ranks' records (kernels/moe/route_dev.cuh route_c_row: k_route's σ, keys, rounds and weights over
// the 20 candidates). RX: the records' bytes from the all-reduced rx row (integer bf16 → byte); else raw (ld bytes a row)
template <bool RX, bool PDL>
__global__ void __launch_bounds__(128) k_route_c(const void* in, long ld, const float* __restrict__ bias, int M,
                                                 int* ids, float* w) {
  if constexpr (PDL) p380::enter();
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= M) return;
  const void* r = RX ? static_cast<const void*>(static_cast<const bf16*>(in) + size_t(row) * ld)
                     : static_cast<const void*>(static_cast<const uint8_t*>(in) + size_t(row) * ld);
  moe_dev::route_c_row<RX>(r, bias, lane, ids + size_t(row) * kMoeTopK, w + size_t(row) * kMoeTopK);
}
}  // namespace

void moe_cand_pack(const float* rl, int ldr, const float* bias, const bf16* z, int ldz, int rank, int M, bf16* rx,
                   int ldx, cudaStream_t s) {
  if (M <= 0) return;
  if (rank < 0 || rank > 1 || ldx < kRcW || ldx % 8 || ldr % 4 || ldz % 8)
    qlog::fail("moe", "cand_pack: rank %d, ld %d / %d / %d", rank, ldr, ldz, ldx);
  k_cand<true><<<cdiv(M, 4), 128, 0, s>>>(rl, ldr, bias, z, ldz, rank, M, rx, ldx, nullptr, 0);
  CUDA_CHECK(cudaGetLastError());
}
void moe_cand_own(const float* rl, int ldr, const float* bias, const bf16* zh, int rank, int M, uint8_t* rec,
                  long ldrec, bf16* Z, int ldz, cudaStream_t s) {
  if (M <= 0) return;
  if (rank < 0 || rank > 1 || ldrec < 2 * kRcRec || ldrec % 16 || ldr % 4 || ldz % 8)
    qlog::fail("moe", "cand_own: rank %d, ld %d / %ld / %d", rank, ldr, ldrec, ldz);
  k_cand<false><<<cdiv(M, 4), 128, 0, s>>>(rl, ldr, bias, zh, 384, rank, M, rec, ldrec, Z, ldz);
  CUDA_CHECK(cudaGetLastError());
}
void moe_route_crx(const bf16* rx, int ldx, const float* bias, int M, int* ids, float* w, cudaStream_t s) {
  if (M <= 0) return;
  if (ldx < kRcW || ldx % 8) qlog::fail("moe", "route_crx: ld %d", ldx);
  if (p380::on(M))
    p380::launch(k_route_c<true, true>, dim3(cdiv(M, 4)), dim3(128), 0, s, static_cast<const void*>(rx), long(ldx), bias,
                 M, ids, w);
  else k_route_c<true, false><<<cdiv(M, 4), 128, 0, s>>>(rx, ldx, bias, M, ids, w);
  CUDA_CHECK(cudaGetLastError());
}
void moe_route_crec(const uint8_t* rec, long ldrec, const float* bias, int M, int* ids, float* w, cudaStream_t s) {
  if (M <= 0) return;
  if (ldrec < 2 * kRcRec || ldrec % 16) qlog::fail("moe", "route_crec: ld %ld", ldrec);
  if (p380::on(M))
    p380::launch(k_route_c<false, true>, dim3(cdiv(M, 4)), dim3(128), 0, s, static_cast<const void*>(rec), ldrec, bias,
                 M, ids, w);
  else k_route_c<false, false><<<cdiv(M, 4), 128, 0, s>>>(rec, ldrec, bias, M, ids, w);
  CUDA_CHECK(cudaGetLastError());
}

void moe_act_rows(MoeScratch* sc, const bf16* z, int ldz, int M, cudaStream_t s) {
  if (M > sc->max_rows) qlog::fail("moe", "M %d > scratch %d", M, sc->max_rows);
  expert::lata8::act_rows<S>(z, ldz, M, sc->zq, sc->zs, s);
  CUDA_CHECK(cudaGetLastError());
}

namespace {
template <class SS, class OutT>
void run_shape(const expert::lata8::Experts<SS>& d, const expert::lata8::Scratch<SS>& c,
               const expert::lata8::pf::Scratch<SS>& ps, const expert::lata8::pf::DnScratch<SS>& ds,
               const expert::lata8::KScratch<SS>& ks, const expert::lata8::fu::Scratch<SS>& fs, const MoeScratch* sc,
               const int* ids, const float* w, int M, OutT* part, int ld, cudaStream_t s) {
  if (M > 64 && patch::on(patch::moe_pf) && patch::on(patch::moe_pf_dn) && patch::on(patch::moe_pf_fu))
    expert::lata8::fu::run<SS, Act>(d, c, fs, ds, sc->zq, sc->zs, ids, w, M, part, ld, s,
                                     patch::on(patch::moe_pf_fw));
  else if (M > 64 && patch::on(patch::moe_pf) && patch::on(patch::moe_pf_dn))
    expert::lata8::pf::run_dn<SS, Act>(d, c, ps, ds, sc->zq, sc->zs, ids, w, M, part, ld, s);
  else if (M > 64 && patch::on(patch::moe_pf))
    expert::lata8::pf::run<SS, Act>(d, c, ps, sc->zq, sc->zs, ids, w, M, part, ld, s);
  else if (d.dk)  // P2728: w2 per neuron (the layout the experts were uploaded in)
    expert::lata8::run_k<SS, Act>(d, c, ks, sc->zq, sc->zs, ids, w, M, part, ld, s);
  else
    expert::lata8::run<SS, Act>(d, c, sc->zq, sc->zs, ids, w, M, part, ld, s);
}
// P4873 moe_y_bf16: the official y and finalize (lat_a8.cuh Ybf: FlashInfer 0.7.6.post1's bf16 GEMM2 output, the
// deterministic moe_unpermute — slot 0 multiplied, fma in slot order) at every M; off: fp32 y, the fma chain from +0
template <class SS, class OutT>
void ybf_shape(const expert::lata8::Experts<SS>& d, const expert::lata8::Scratch<SS>& c,
               const expert::lata8::pf::Scratch<SS>& ps, const expert::lata8::pf::DnScratch<SS>& ds,
               const expert::lata8::KScratch<SS>& ks, const expert::lata8::fu::Scratch<SS>& fs, const MoeScratch* sc,
               const int* ids, const float* w, int M, OutT* part, int ld, cudaStream_t s) {
  if (patch::on(patch::moe_y_bf16))
    run_shape<SS>(d, c, ps, ds, ks, fs, sc, ids, w, M, reinterpret_cast<expert::lata8::Ybf<OutT>*>(part), ld, s);
  else run_shape<SS>(d, c, ps, ds, ks, fs, sc, ids, w, M, part, ld, s);
}
template <class OutT>
void experts(const MoeExperts* E, MoeScratch* sc, const bf16* z, int ldz, const int* ids, const float* w, int M,
             OutT* part, int ld, cudaStream_t s) {
  if (M <= 0) return;
  if (E->hidden != sc->hidden) qlog::fail("moe", "experts of hidden %d, scratch of %d", E->hidden, sc->hidden);
  moe_act_rows(sc, z, ldz, M, s);
  if (E->hidden == kMoeHidden)
    ybf_shape<S1>(whole_t(E->d), sc->sc1, sc->ps1, sc->ds1, sc->ks1, sc->fs1, sc, ids, w, M, part, ld, s);
  else
    ybf_shape<S>(E->d, sc->sc, sc->ps, sc->ds, sc->ks, sc->fs, sc, ids, w, M, part, ld, s);
  CUDA_CHECK(cudaGetLastError());
  sc->last_m = M;
}
}  // namespace

void moe_experts(const MoeExperts* E, MoeScratch* sc, const bf16* z, int ldz, const int* ids, const float* w, int M,
                 bf16* part, int ld, cudaStream_t s) {
  experts(E, sc, z, ldz, ids, w, M, part, ld, s);
}
void moe_experts_f32(const MoeExperts* E, MoeScratch* sc, const bf16* z, int ldz, const int* ids, const float* w, int M,
                     float* part, int ld, cudaStream_t s) {
  experts(E, sc, z, ldz, ids, w, M, part, ld, s);
}

namespace {
// the plan's used experts (nact: experts with a row, moe_common/plan.cuh total) → acc[0] += count, acc[1] += count ·
// an expert's bytes on this rank (moe_count_used)
__global__ void k_count(const int* __restrict__ nact, unsigned long long eb, unsigned long long* __restrict__ acc) {
  const unsigned long long c = unsigned(*nact);
  acc[0] += c, acc[1] += c * eb;
}
template <class SS>
unsigned long long ebytes_t(const MoeExperts* E) {  // packed w1 + w2 and the scale form each matrix kept (P1200)
  return 8ull * (SS::kUpWords + SS::kDnWords) + (E->d.upc ? SS::kUpCs : SS::kUpScales) +
         (E->d.dnc ? SS::kDnCs : SS::kDnScales);
}
}  // namespace

void moe_count_used(const MoeExperts* E, const MoeScratch* sc, unsigned long long* acc, cudaStream_t s) {
  const bool w = E->hidden == kMoeHidden;
  k_count<<<1, 1, 0, s>>>(w ? sc->sc1.nact : sc->sc.nact, w ? ebytes_t<S1>(E) : ebytes_t<S>(E), acc);
  CUDA_CHECK(cudaGetLastError());
}

void moe_latent_norm(const bf16* r, int ldr, const bf16* w, int M, bf16* out, int ldo, cudaStream_t s) {
  if (M <= 0) return;
  k_latent_norm<<<cdiv(M, 4), 128, 0, s>>>(r, ldr, w, M, out, ldo);
  CUDA_CHECK(cudaGetLastError());
}
void moe_latent_norm_x(const bf16* r, int ldr, const bf16* r2, int ldr2, const bf16* w, int M, bf16* out, int ldo,
                       bf16* z, int ldz, int nz, cudaStream_t s) {
  if (M <= 0) return;
  if (ldr % 8 || ldo % 8 || (r2 && ldr2 % 8) || (z && (ldz % 8 || nz % 8 || nz <= 0)))
    qlog::fail("moe", "latent norm x: ldr %d, ldo %d, ldr2 %d, ldz %d, nz %d", ldr, ldo, ldr2, ldz, nz);
  k_latent_norm_x<<<cdiv(M, 4), 128, 0, s>>>(r, ldr, r2, ldr2, w, M, out, ldo, z, ldz, z ? nz : 0);
  CUDA_CHECK(cudaGetLastError());
}

// ------------------------------------------------------------------- P4947 ar_lnorm: the all-reduce + latent norm
namespace {
// CTA m = row m of d's rows (ld / 8 threads, a uint4 each): the norm weights of warp 0 (k_latent_norm's 3 uint4 a
// lane) before the wait; the row to the staging, the chunk's doorbell, the peer's flag, the sums stored back; the
// latent's 96 uint4 into shared memory, then warp 0 runs k_latent_norm's row (its loads, Σ order, rsqrtf, the two
// roundings) on them — the same values in the same lanes: the same bits
__global__ void __launch_bounds__(1024) k_ar_lnorm(rdma_dev::RowsCall d, int lat0, const bf16* __restrict__ wt,
                                                   bf16* __restrict__ out, int ldo) {
  __shared__ __align__(16) uint4 lat[kMoeLatent / 8];
  const int tid = threadIdx.x, lane = tid & 31;
  uint4 wv[3] = {};
  if (tid < 32) {
#pragma unroll
    for (int i = 0; i < 3; i++) wv[i] = *reinterpret_cast<const uint4*>(wt + 256 * i + 8 * lane);
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const size_t row = blockIdx.x;
  const unsigned long long seq = rdma_dev::rows_begin(d);
  uint4* buf = reinterpret_cast<uint4*>(d.a.buf + row * size_t(d.ld));
  uint4* snd = reinterpret_cast<uint4*>(rdma_dev::rows_send(d, seq, row));
  uint4 v = __ldcs(buf + tid);
  __stcs(snd + tid, v);
  rdma_dev::rows_wait(d, seq, int(row));
  const uint4* rcv = reinterpret_cast<const uint4*>(rdma_dev::rows_recv(d, seq, row));
  v = rdma_dev::add8<false>(v, __ldcs(rcv + tid)), buf[tid] = v;
  const int li = tid - lat0 / 8;
  if (li >= 0 && li < kMoeLatent / 8) lat[li] = v;
  __syncthreads();
  if (tid < 32) {  // k_latent_norm's row, verbatim, on lat
    const bf16* r = reinterpret_cast<const bf16*>(lat);
    float x[24];
#pragma unroll
    for (int i = 0; i < 3; i++) {
      const uint4 q = *reinterpret_cast<const uint4*>(r + 256 * i + 8 * lane);
      const uint32_t u[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int j = 0; j < 4; j++) x[8 * i + 2 * j] = gk::bf16_lo(u[j]), x[8 * i + 2 * j + 1] = gk::bf16_hi(u[j]);
    }
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 24; i++) a = __fmaf_rn(x[i], x[i], a);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float sc = rsqrtf(__fadd_rn(__fdiv_rn(a, float(kMoeLatent)), kMoeNormEps));
#pragma unroll
    for (int i = 0; i < 3; i++) {
      const uint32_t u[4] = {wv[i].x, wv[i].y, wv[i].z, wv[i].w};
      uint32_t o[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const float y0 = __fmul_rn(gk::bf16r(__fmul_rn(x[8 * i + 2 * j], sc)), gk::bf16_lo(u[j]));
        const float y1 = __fmul_rn(gk::bf16r(__fmul_rn(x[8 * i + 2 * j + 1], sc)), gk::bf16_hi(u[j]));
        o[j] = gk::pack_bf16x2(y0, y1);
      }
      *reinterpret_cast<uint4*>(out + row * size_t(ldo) + 256 * i + 8 * lane) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
  rdma_dev::rows_end(d, seq);
}
}  // namespace

void moe_ar_latent_norm(const ArRowsDesc& d, int lat0, const bf16* w, bf16* out, int ldo, cudaStream_t s) {
  const int T = d.c.rows, ld = d.c.ld;
  if (T <= 0 || ld % 8 || d.c.wl != ld || ld / 8 > 1024 || lat0 % 8 || lat0 < 0 || lat0 + kMoeLatent > ld || ldo % 8)
    qlog::fail("moe", "ar_latent_norm: rows %d, ld %d, wire %d, latent at %d, ldo %d", T, ld, d.c.wl, lat0, ldo);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(T), cfg.blockDim = dim3(ld / 8), cfg.dynamicSmemBytes = 0, cfg.stream = s;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at, cfg.numAttrs = d.pdl ? 1 : 0;
  rdma_dev::RowsCall c = d.c;
  void* args[] = {&c, &lat0, &w, &out, &ldo};
  CUDA_CHECK(cudaLaunchKernelExC(&cfg, reinterpret_cast<const void*>(k_ar_lnorm), args));
}

}  // namespace PLUS_NS
