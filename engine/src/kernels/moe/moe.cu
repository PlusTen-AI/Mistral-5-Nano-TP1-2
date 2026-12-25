// moe.cu — Mistral 5 Nano's routed latent MoE (contract: moe.h): the routing (the fork's Triton routing kernel's
// arithmetic on moe_common's topk_blocked<16, 10>), the experts (kernels/expert/lat_a8.cuh: Shape<512, 10, 768, 2048>,
// CRelu2Fi<16>; P2980 its prefill tiles, P2981 their down + combine, P1200 its compact scales, P2728 w2 per neuron —
// the decode down reads only the neurons live on some pair of its expert) and the latent RMSNorm.
// World 1: the experts at Shape<512, 10, 768, 4096> (S1: the whole hidden; the same templates) — an expert set and a
// scratch carry their hidden, every call takes the shape it was made with (the device layouts' pointers are the same
// struct: whole_t() views them).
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
  expert::lata8::Scratch<S1> sc1;        // (hidden kMoeHidden: these four instead)
  expert::lata8::pf::Scratch<S1> ps1;
  expert::lata8::pf::DnScratch<S1> ds1;
  expert::lata8::KScratch<S1> ks1;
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
         size_t(max_rows) * (SS::L + SS::kLs) + 64;
}
template <class SS>
void carve_t(MoeScratch* s, expert::lata8::Scratch<SS>& sc, expert::lata8::pf::Scratch<SS>& ps,
             expert::lata8::pf::DnScratch<SS>& ds, expert::lata8::KScratch<SS>& ks) {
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
  if (hidden == kMoeHidden) carve_t<S1>(s, s->sc1, s->ps1, s->ds1, s->ks1);
  else carve_t<S>(s, s->sc, s->ps, s->ds, s->ks);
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
template <class SS, class OutT>
void run_shape(const expert::lata8::Experts<SS>& d, const expert::lata8::Scratch<SS>& c,
               const expert::lata8::pf::Scratch<SS>& ps, const expert::lata8::pf::DnScratch<SS>& ds,
               const expert::lata8::KScratch<SS>& ks, const MoeScratch* sc, const int* ids, const float* w, int M,
               OutT* part, int ld, cudaStream_t s) {
  if (M > 64 && patch::on(patch::moe_pf) && patch::on(patch::moe_pf_dn))
    expert::lata8::pf::run_dn<SS, Act>(d, c, ps, ds, sc->zq, sc->zs, ids, w, M, part, ld, s);
  else if (M > 64 && patch::on(patch::moe_pf))
    expert::lata8::pf::run<SS, Act>(d, c, ps, sc->zq, sc->zs, ids, w, M, part, ld, s);
  else if (d.dk)  // P2728: w2 per neuron (the layout the experts were uploaded in)
    expert::lata8::run_k<SS, Act>(d, c, ks, sc->zq, sc->zs, ids, w, M, part, ld, s);
  else
    expert::lata8::run<SS, Act>(d, c, sc->zq, sc->zs, ids, w, M, part, ld, s);
}
template <class OutT>
void experts(const MoeExperts* E, MoeScratch* sc, const bf16* z, int ldz, const int* ids, const float* w, int M,
             OutT* part, int ld, cudaStream_t s) {
  if (M <= 0) return;
  if (E->hidden != sc->hidden) qlog::fail("moe", "experts of hidden %d, scratch of %d", E->hidden, sc->hidden);
  moe_act_rows(sc, z, ldz, M, s);
  if (E->hidden == kMoeHidden)
    run_shape<S1>(whole_t(E->d), sc->sc1, sc->ps1, sc->ds1, sc->ks1, sc, ids, w, M, part, ld, s);
  else
    run_shape<S>(E->d, sc->sc, sc->ps, sc->ds, sc->ks, sc, ids, w, M, part, ld, s);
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

}  // namespace PLUS_NS
