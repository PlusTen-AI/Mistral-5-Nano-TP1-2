// moe.cu — Mistral 5 Nano's routed latent MoE (contract: moe.h): the routing (the fork's Triton routing kernel's
// arithmetic on moe_common's topk_blocked<16, 10>), the experts (kernels/expert/lat_a8.cuh: Shape<512, 10, 768, 2048>,
// CRelu2Fi<16>; P2980 its prefill tiles, P1200 its compact scales) and the latent RMSNorm.
#include "kernels/moe/moe.h"

#include <atomic>
#include <vector>

#include "core/log.h"
#include "kernels/expert/lat_a8.cuh"
#include "kernels/gemm/gemm_prim.cuh"
#include "kernels/moe_common/route.cuh"
#include "model/patches.h"

namespace PLUS_NS {

namespace {
using S = expert::lata8::Shape<kMoeExperts, kMoeTopK, kMoeLatent, kMoeHiddenR>;
using Act = expert::lata8::CRelu2Fi<16>;  // squared_relu_tanh_clamp_scale 16
}  // namespace

struct MoeExperts {
  expert::lata8::Experts<S> d;
  bool cs = false;  // P1200 at moe_alloc: both forms written until moe_finish keeps one a matrix
  std::atomic<int> wide_up{0}, wide_dn{0};  // w1 / w2 rows whose scales span more than 3 values (that matrix keeps bytes)
};
struct MoeScratch {
  expert::lata8::Scratch<S> sc;
  expert::lata8::pf::Scratch<S> ps;      // P2980: the tile list
  uint8_t *zq = nullptr, *zs = nullptr;  // [max_rows][768], [max_rows][kLs]
  void* base = nullptr;
  int max_rows = 0, last_m = 0;
};

// ---------------------------------------------------------------------------------------------------------- weights
size_t moe_expert_bytes() {  // (P1200: w1 compact — the rule on this checkpoint's layer 5; w2 rows span up to 31 values)
  const size_t sc = (patch::on(patch::moe_scale4) ? S::kUpCs : S::kUpScales) + S::kDnScales;
  return size_t(kMoeExperts) * (8 * (S::kUpWords + S::kDnWords) + sc);
}

MoeExperts* moe_alloc() {
  auto* E = new MoeExperts;
  E->cs = patch::on(patch::moe_scale4);
  CUDA_CHECK(cudaMalloc(&E->d.up, size_t(kMoeExperts) * S::kUpWords * 8));
  CUDA_CHECK(cudaMalloc(&E->d.dn, size_t(kMoeExperts) * S::kDnWords * 8));
  CUDA_CHECK(cudaMalloc(&E->d.ups, size_t(kMoeExperts) * S::kUpScales));
  CUDA_CHECK(cudaMalloc(&E->d.dns, size_t(kMoeExperts) * S::kDnScales));
  if (E->cs) {
    CUDA_CHECK(cudaMalloc(&E->d.upc, size_t(kMoeExperts) * S::kUpCs));
    CUDA_CHECK(cudaMalloc(&E->d.dnc, size_t(kMoeExperts) * S::kDnCs));
  }
  return E;
}

void moe_expert_put(MoeExperts* E, int e, const uint8_t* w1, const uint8_t* s1, const uint8_t* w2, const uint8_t* s2) {
  if (e < 0 || e >= kMoeExperts) qlog::fail("moe", "expert %d", e);
  std::vector<uint2> up(S::kUpWords), dn(S::kDnWords);
  std::vector<uint8_t> ups(S::kUpScales), dns(S::kDnScales);
  expert::lata8::pack_expert<S>(w1, s1, w2, s2, up.data(), ups.data(), dn.data(), dns.data());
  CUDA_CHECK(cudaMemcpy(E->d.up + size_t(e) * S::kUpWords, up.data(), S::kUpWords * 8, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(E->d.dn + size_t(e) * S::kDnWords, dn.data(), S::kDnWords * 8, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(E->d.ups + size_t(e) * S::kUpScales, ups.data(), S::kUpScales, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(E->d.dns + size_t(e) * S::kDnScales, dns.data(), S::kDnScales, cudaMemcpyHostToDevice));
  if (E->cs) {
    std::vector<uint8_t> upc(S::kUpCs), dnc(S::kDnCs);
    E->wide_up += expert::lata8::cs_pack(ups.data(), S::kUpKB, S::I / 16, upc.data());
    E->wide_dn += expert::lata8::cs_pack(dns.data(), S::kDnKB, S::L / 16, dnc.data());
    CUDA_CHECK(cudaMemcpy(E->d.upc + size_t(e) * S::kUpCs, upc.data(), S::kUpCs, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(E->d.dnc + size_t(e) * S::kDnCs, dnc.data(), S::kDnCs, cudaMemcpyHostToDevice));
  }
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
size_t moe_scratch_bytes(int max_rows) {
  return expert::lata8::Scratch<S>::bytes(max_rows) + expert::lata8::pf::Scratch<S>::bytes(max_rows) +
         size_t(max_rows) * (S::L + S::kLs) + 64;
}
MoeScratch* moe_scratch(int max_rows) {
  auto* s = new MoeScratch;
  s->max_rows = max_rows;
  CUDA_CHECK(cudaMalloc(&s->base, moe_scratch_bytes(max_rows)));
  s->sc.carve(s->base, max_rows);
  auto* p = static_cast<uint8_t*>(s->base) + expert::lata8::Scratch<S>::bytes(max_rows);
  s->ps.carve(p, max_rows);
  p += expert::lata8::pf::Scratch<S>::bytes(max_rows);
  s->zq = p;
  s->zs = p + size_t(max_rows) * S::L;  // L = 768: 16-B aligned rows and planes
  return s;
}
void moe_scratch_free(MoeScratch* s) {
  if (!s) return;
  cudaFree(s->base);
  delete s;
}
MoeView moe_view(const MoeScratch* s) {
  const auto& c = s->sc;
  return MoeView{s->zq, s->zs, c.hq, c.hs, c.y, c.cnt, c.off, c.act, c.nact, c.prow, c.pidx};
}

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

// a warp a row; lane holds experts 16·lane + j (j < 16, four 16-B loads)
__global__ void __launch_bounds__(128) k_route(const float* __restrict__ lg, int ldl, const float* __restrict__ bias,
                                               int M, int* ids, float* w) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= M) return;
  float s[16];
  uint32_t key[16];
  const float4* lp = reinterpret_cast<const float4*>(lg + size_t(row) * ldl + 16 * lane);
  const float4* bp = reinterpret_cast<const float4*>(bias + 16 * lane);
#pragma unroll
  for (int q = 0; q < 4; q++) {
    const float4 l = __ldg(lp + q), b = __ldg(bp + q);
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
}  // namespace

void moe_route(const float* logits, int ldl, const float* bias, int M, int* ids, float* w, cudaStream_t s) {
  if (M <= 0) return;
  k_route<<<cdiv(M, 4), 128, 0, s>>>(logits, ldl, bias, M, ids, w);
  CUDA_CHECK(cudaGetLastError());
}

void moe_act_rows(MoeScratch* sc, const bf16* z, int ldz, int M, cudaStream_t s) {
  if (M > sc->max_rows) qlog::fail("moe", "M %d > scratch %d", M, sc->max_rows);
  expert::lata8::act_rows<S>(z, ldz, M, sc->zq, sc->zs, s);
  CUDA_CHECK(cudaGetLastError());
}

namespace {
template <class OutT>
void experts(const MoeExperts* E, MoeScratch* sc, const bf16* z, int ldz, const int* ids, const float* w, int M,
             OutT* part, int ld, cudaStream_t s) {
  if (M <= 0) return;
  moe_act_rows(sc, z, ldz, M, s);
  if (M > 64 && patch::on(patch::moe_pf))
    expert::lata8::pf::run<S, Act>(E->d, sc->sc, sc->ps, sc->zq, sc->zs, ids, w, M, part, ld, s);
  else
    expert::lata8::run<S, Act>(E->d, sc->sc, sc->zq, sc->zs, ids, w, M, part, ld, s);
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

void moe_latent_norm(const bf16* r, int ldr, const bf16* w, int M, bf16* out, int ldo, cudaStream_t s) {
  if (M <= 0) return;
  k_latent_norm<<<cdiv(M, 4), 128, 0, s>>>(r, ldr, w, M, out, ldo);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS
