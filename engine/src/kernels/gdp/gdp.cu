// gdp.cu — Gated DeltaProduct core (math, regimes and contracts: gdp.h): GDP's policy of the common delta-rule library
// (kernels/delta/delta.cuh: dec / verify / commit; kernels/delta/delta_pf.cuh: prefill, delta_pfw.cuh: P2960's wide
// prefill, delta_pfc.cuh: P2966's chunked prefill — cuDNN Frost's arithmetic) and the layer's upload.
//
// Library policy (GdpPolicy): 12 heads 1:1 (cluster = the head's two V-slices of 32 rows; P2960's prefill: four of 16),
// three updates a token (product form), v 64, chunks of 4 rows on chip (prefill 8), e^g one per head =
// exp(A·softplus(d + dt_bias)) with IEEE expf / logf, β and the output gate by IEEE sigmoid, conv taps bf16 in an fp32
// fma chain (the fork's exact fp32 products), l2norm x / sqrt(Σx² + 1e-6), mamba2 gate before the norm with a weight
// row a head, PDL entry when P380 asks; records row after row (gdp.h). P4876 gdp_dec_cake (decode / verify) and P4877
// gdp_pf_safe (P2966's prefill): the official kernels' gate forms instead (DecCake / PfcSafe below). World 1: GdpPolicy24 — the same policy at 24
// heads (its record strides at 24 heads); every call picks the policy by its head count (GdpW::heads, `heads`).
#include "kernels/gdp/gdp.h"

#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "core/log.h"
#include "core/weights.h"
#include "kernels/delta/delta.cuh"
#include "kernels/delta/delta_pf.cuh"
#include "kernels/delta/delta_pfw.cuh"
#include "kernels/delta/delta_pfc.cuh"
#include "kernels/misc/p380_pdl.cuh"
#include "model/patches.h"

namespace PLUS_NS {
namespace {

constexpr size_t kSBytes = size_t(kGdpH) * kGdpDV * kGdpDK * sizeof(float);  // 384 KiB
constexpr size_t kConvBytes = size_t(3) * kGdpQKV * sizeof(bf16);            // 49.5 KiB
constexpr long kRecF = long(kGdpRecRowBytes / 4), kRecXs = long(kGdpRecRowBytes / 2);  // row record stride

struct GdpPolicy {
  static constexpr int kH = kGdpH, kHK = kGdpH, kTC = 4, kMinBlocks = 2, kRecRows = kGdpRecRows;
  static constexpr long kRecEg = kRecF, kRecDl = kRecF, kRecK = kRecF, kRecX = kRecXs;
  using ConvW = bf16;
  static constexpr delta::Conv kConv = delta::Conv::fma;
  static constexpr bool kGateCh = false;
  static constexpr delta::Gate kGate = delta::Gate::softplus;
  static constexpr float kGateLB = 0.f;
  static constexpr delta::L2 kL2 = delta::L2::div;
  static constexpr float kL2Eps = kGdpL2Eps;
  static constexpr delta::Sig kSig = delta::Sig::ieee;
  static constexpr float kNormEps = kGdpNormEps;
  static constexpr bool kPdlAlways = false;
  // product form, v 64, mamba2 gate
  static constexpr int kUpd = kGdpU, kDV = kGdpDV, kNC = 2, kPfTC = kGdpPfTC;
  static constexpr delta::OGate kOGate = delta::OGate::silu_before;
  static constexpr bool kNormPerHead = true;
};
using GK = delta::Shape<GdpPolicy>;
static_assert(GK::QKV == kGdpQKV && GK::R == 32 && GK::CH == 4 * 128 + 3 * 32 && GK::NSC == 9, "GDP shape");
static_assert(kGdpRecRowBytes % 16 == 0 && kRecF % 4 == 0, "record row: 16-B multiple");
static_assert(kSBytes + kConvBytes == 443904, "the TP2 state blob (gdp_state_bytes(12))");

// world 1 (one rank holds all 24 heads): GdpPolicy at H 24 — the record row's strides at 24 heads (gdp_shape)
constexpr GdpShape kG24 = gdp_shape(kGdpHeads);
struct GdpPolicy24 : GdpPolicy {
  static constexpr int kH = kGdpHeads, kHK = kGdpHeads;
  static constexpr long kRecEg = long(kG24.rec_row / 4), kRecDl = kRecEg, kRecK = kRecEg, kRecX = long(kG24.rec_row / 2);
};
using GK24 = delta::Shape<GdpPolicy24>;
static_assert(GK24::H == kGdpHeads && GK24::QKV == kG24.qkv && GK24::R == 32 && GK24::CH == GK::CH && GK24::NSC == 9,
              "GDP shape at 24 heads");
static_assert(kG24.rec_row % 16 == 0 && GdpPolicy24::kRecEg % 4 == 0, "record row at 24 heads: 16-B multiple");

// P4876 gdp_dec_cake: the decode / verify launches' policy with the official decode's gate forms — FlashInfer
// 0.7.6.post1's Cake GDP kernel, which the fork takes for this checkpoint (no decay lower bound: F/gdp.py
// _cake_supports_windows; widths 1 and 1 + 3 drafts): e^g = __expf(−__expf(A_log) · softplus) with softplus
// lg2.approx.ftz(1 + __expf(x)) · ln 2 below 21, β = rcp.approx.ftz(1 + __expf(−b)), q̂ = q · (rsqrt · 128^-½) — delta.cuh
// kGateCake / kBetaRcp / L2::cake (Consts::a = A_log). The same shape and records (commit replays them: either policy)
template <class B>
struct DecCake : B {
  static constexpr bool kGateCake = true, kBetaRcp = true;
  static constexpr delta::L2 kL2 = delta::L2::cake;
};
// P4877 gdp_pf_safe: P2966's chunk prefill with cuDNN Frost's in-kernel gate (the fork passes A_log / dt_bias to Frost
// when there is no decay bound: F/gdp.py gated_delta_net_prefill_cudnn_in_pool in_kernel_decay) — the scan's log2 decay
// sp · (−ex2(A_log · log2 e) · log2 e) with fastmath exp / log (delta.cuh kPfcSafeGate; Consts::a = A_log)
template <class B>
struct PfcSafe : B {
  static constexpr bool kPfcSafeGate = true;
};
template <class P>
delta::Consts<P> gdp_consts(const GdpW& w) {
  constexpr bool alog = delta::OptCake<P>::v || delta::OptPfcSafe<P>::v;  // (these policies read A_log, not A)
  return {w.conv_w, alog ? w.A_log : w.A, w.dt_bias, w.norm_w};
}
void chk_heads(int h, const char* what) {
  if (h != kGdpH && h != kGdpHeads) qlog::fail("gdp", "%s: %d heads (12: TP2, 24: one rank)", what, h);
}

template <class P>
void forward_t(GdpKind kind, const GdpW& w, const GdpIn& in, bf16* core, GdpState* const* states,
               const int* seq_start, int B, int M, cudaStream_t s, bf16* o_tap, const int* pos) {
  if (kind == GdpKind::prefill) {
    if (patch::on(patch::gdp_pf_chunk)) {  // P2966: cuDNN Frost's chunked form (delta_pfc.cuh), a head on 48 / H CTAs
      constexpr int NC = P::kH == kGdpH ? kGdpPcNC : 2;
      if (patch::on(patch::gdp_pf_safe))  // P4877: Frost's in-kernel gate
        delta::launch_pfc<PfcSafe<P>, NC>(gdp_consts<PfcSafe<P>>(w), in, core, o_tap, states, seq_start, pos, B, M, s);
      else delta::launch_pfc<P, NC>(gdp_consts<P>(w), in, core, o_tap, states, seq_start, pos, B, M, s);
    } else if (patch::on(patch::gdp_pf_wide))  // P2960: a head on kGdpPfNC CTAs + the norm kernel (delta_pfw.cuh)
      delta::launch_pfw<P, kGdpPfNC>(gdp_consts<P>(w), in, core, o_tap, states, seq_start, B, M, s,
                                     patch::on(patch::gdp_pf_cv2) ? delta::kPfwConv2 : 0);  // P2964: conv pairs
    else
      delta::launch_pf<P>(gdp_consts<P>(w), in, core, o_tap, states, seq_start, B, s);
    return;
  }
  if (patch::on(patch::gdp_dec_cake))  // P4876: Cake's gate forms
    delta::launch_dec<DecCake<P>, false, false>(gdp_consts<DecCake<P>>(w), in, core, o_tap, states, nullptr, nullptr,
                                                nullptr, seq_start, B, p380::on(M), s);
  else
    delta::launch_dec<P, false, false>(gdp_consts<P>(w), in, core, o_tap, states, nullptr, nullptr, nullptr, seq_start, B,
                                       p380::on(M), s);
}
template <class P>
void verify_t(const GdpW& w, const GdpIn& in, bf16* core, GdpState* const* states, GdpRec* const* recs,
              GdpRec* const* pend, const int* npend, const int* seq_start, int B, int M, cudaStream_t s) {
  if (patch::on(patch::gdp_dec_cake))  // P4876 (the plain decode's policy: the same forms)
    delta::launch_dec<DecCake<P>, true, true>(gdp_consts<DecCake<P>>(w), in, core, nullptr, states, recs, pend, npend,
                                              seq_start, B, p380::on(M), s);
  else
    delta::launch_dec<P, true, true>(gdp_consts<P>(w), in, core, nullptr, states, recs, pend, npend, seq_start, B,
                                     p380::on(M), s);
}

float bf16_host(const uint8_t* p) {
  uint16_t u;
  std::memcpy(&u, p, 2);
  const uint32_t x = uint32_t(u) << 16;
  float f;
  std::memcpy(&f, &x, 4);
  return f;
}

}  // namespace

GdpIn gdp_in(const bf16* y, long ld, int heads) {
  chk_heads(heads, "gdp_in");
  const GdpShape g = gdp_shape(heads);  // (12: kGdpZ0 / kGdpD0 / kGdpB0)
  GdpIn in;
  in.qkv = y, in.ld_qkv = ld;
  in.z = y + g.z0, in.ld_z = ld;
  in.g = y + g.d0, in.ld_g = ld;
  in.beta = y + g.b0, in.ld_beta = ld;
  return in;
}

GdpW gdp_upload(const Weights& W, int layer) {
  const std::string p = "layers." + std::to_string(layer) + ".attention.";
  auto get = [&](const std::string& n, size_t numel) {
    std::vector<int64_t> sh;
    auto b = W.slice(p + n, &sh);
    size_t e = 1;
    for (auto d : sh) e *= size_t(d);
    if (e != numel || W.info(p + n).dtype != "BF16")
      qlog::fail("gdp", "%s%s: %zu elements (want %zu), dtype %s", p.c_str(), n.c_str(), e, numel,
                 W.info(p + n).dtype.c_str());
    return b;
  };
  // the heads this rank holds: the table's halves (TP2: 12) or every one (world 1: 24)
  if (W.world() != 1 && W.world() != 2) qlog::fail("gdp", "world %d (1 or 2)", W.world());
  const int H = kGdpHeads / W.world();
  const GdpShape gs = gdp_shape(H);
  const auto cq = get("q_conv1d.weight", size_t(gs.q) * 4), ck = get("k_conv1d.weight", size_t(gs.k) * 4);
  const auto cv = get("v_conv1d.weight", size_t(gs.v) * 4), nw = get("o_norm.weight", gs.core);
  const auto al = get("decay.A_log", H), dt = get("decay.dt_bias", H);
  std::vector<float> A(H), D(H), L(H);  // L: A_log itself (fp32 from bf16, exact) — P4876 / P4877's policies read it
  for (int h = 0; h < H; h++)
    L[h] = bf16_host(al.data() + 2 * h), A[h] = -std::exp(L[h]), D[h] = bf16_host(dt.data() + 2 * h);
  // one block: conv_w [8448][4] bf16 (q | k | v) | norm_w [768] bf16 | A [12] f32 | dt_bias [12] f32 | A_log [12] f32
  // (16-B offsets; 24 heads: [16896][4], [1536], [24], [24], [24] — A, dt_bias and A_log 96 B each in 128)
  const size_t ab = H * 4 <= 64 ? 64 : 128;  // (12 heads: 64 as before)
  const size_t oc = 0, on = oc + cq.size() + ck.size() + cv.size(), oa = on + nw.size(), od = oa + ab, ol = od + ab,
               tot = ol + ab;
  std::vector<uint8_t> h(tot, 0);
  std::memcpy(h.data() + oc, cq.data(), cq.size());
  std::memcpy(h.data() + oc + cq.size(), ck.data(), ck.size());
  std::memcpy(h.data() + oc + cq.size() + ck.size(), cv.data(), cv.size());
  std::memcpy(h.data() + on, nw.data(), nw.size());
  std::memcpy(h.data() + oa, A.data(), A.size() * 4);
  std::memcpy(h.data() + od, D.data(), D.size() * 4);
  std::memcpy(h.data() + ol, L.data(), L.size() * 4);
  uint8_t* d = nullptr;
  CUDA_CHECK(cudaMalloc(&d, tot));
  CUDA_CHECK(cudaMemcpy(d, h.data(), tot, cudaMemcpyHostToDevice));
  GdpW g;
  g.conv_w = reinterpret_cast<const bf16*>(d + oc);
  g.norm_w = reinterpret_cast<const bf16*>(d + on);
  g.A = reinterpret_cast<const float*>(d + oa);
  g.dt_bias = reinterpret_cast<const float*>(d + od);
  g.A_log = reinterpret_cast<const float*>(d + ol);
  g.heads = H;
  return g;
}

size_t gdp_state_bytes(int heads) {  // (12: kSBytes + kConvBytes)
  chk_heads(heads, "gdp_state_bytes");
  return size_t(heads) * kGdpDV * kGdpDK * sizeof(float) + size_t(3) * gdp_shape(heads).qkv * sizeof(bf16);
}

GdpState gdp_state_at(void* blob, int heads) {
  chk_heads(heads, "gdp_state_at");
  GdpState s;
  s.S = static_cast<float*>(blob);
  s.conv = reinterpret_cast<bf16*>(static_cast<uint8_t*>(blob) + size_t(heads) * kGdpDV * kGdpDK * sizeof(float));
  return s;
}

size_t gdp_rec_bytes(int heads) { return size_t(kGdpRecRows) * gdp_rec_row_bytes(heads); }

// row 0: eg [12] | dl [12][3][64] | k [12][3][128] | x [8448] bf16 (16-B offsets; 24 heads: [24], [24][3][64], …)
GdpRec gdp_rec_at(void* base, int heads) {
  chk_heads(heads, "gdp_rec_at");
  const GdpShape g = gdp_shape(heads);
  GdpRec r;
  r.eg = static_cast<float*>(base);
  r.dl = r.eg + heads;
  r.k = r.dl + g.v;
  r.x = reinterpret_cast<bf16*>(r.k + g.k);
  return r;
}

void gdp_forward(GdpKind kind, const GdpW& w, const GdpIn& in, bf16* core, GdpState* const* states,
                 const int* seq_start, int B, int M, cudaStream_t s, bf16* o_tap, const int* pos) {
  if (B <= 0) return;
  if (w.heads == kGdpHeads) return forward_t<GdpPolicy24>(kind, w, in, core, states, seq_start, B, M, s, o_tap, pos);
  chk_heads(w.heads, "gdp_forward");
  forward_t<GdpPolicy>(kind, w, in, core, states, seq_start, B, M, s, o_tap, pos);
}

void gdp_verify(const GdpW& w, const GdpIn& in, bf16* core, GdpState* const* states, GdpRec* const* recs,
                GdpRec* const* pend, const int* npend, const int* seq_start, int B, int M, cudaStream_t s) {
  if (B <= 0) return;
  if (M > B * kGdpRecRows) qlog::fail("gdp", "gdp_verify: %d rows > %d sequences × %d", M, B, kGdpRecRows);
  if (w.heads == kGdpHeads) return verify_t<GdpPolicy24>(w, in, core, states, recs, pend, npend, seq_start, B, M, s);
  chk_heads(w.heads, "gdp_verify");
  verify_t<GdpPolicy>(w, in, core, states, recs, pend, npend, seq_start, B, M, s);
}

// ---- tests (engine/tests/test_gdp_forms.py): the gate forms elementwise ----------------------------------------------
namespace {
// the official kernels' statements, copied as written (the references): Cake = FlashInfer 0.7.6.post1
// flashinfer/cake_gdp_backend/csrc/cake_gdp_*_kernel.cu (every variant: the same three statements), built -O3 without
// fast math as this file is; Frost = cudnn-frontend v1.35.1 python/cudnn/linear_attention/frost/kernel/gdn_prefill_f16.py
// safe_gate + frost/tile_dsl/pointwise.py softplus2 — its fastmath exp / log / exp2 as CUDA's fast forms (__expf, __logf,
// exp2 → ex2.approx.ftz)
__device__ __forceinline__ float ref_cake_alpha(float a, float dtb, float alog) {
  float x = a + dtb;
  float softplus_x = x;
  if (x <= 20.0f) {
    float _exp_8 = __expf(x);
    float _log2_7;
    asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(_log2_7) : "f"(1.0f + _exp_8));
    softplus_x = _log2_7 * 0.6931472f;
  }
  float _exp_9 = __expf(alog);
  float g_log = -_exp_9 * softplus_x;
  return __expf(g_log);
}
__device__ __forceinline__ float ref_cake_beta(float b) {
  float _exp_4 = __expf(-b), y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(1.0f + _exp_4));
  return y;
}
__device__ __forceinline__ float ref_frost_g2(float g, float bias, float alog) {
  constexpr float RCP_LN2 = 1.4426950408889634f;
  float e2;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e2) : "f"(alog * RCP_LN2));
  const float a = -e2 * RCP_LN2;
  const float biased = g + bias;
  const float sp = biased < 20.0f ? __logf(__expf(biased) + 1.0f) : biased;
  return sp * a;
}
// form: 0 ours today (GdpPolicy: e^g, β), 1 ours P4876 (DecCake), 2 the Cake reference; 3 ours today's prefill log2 gate
// (P2966: (A · softplus) · log2 e), 4 ours P4877 (PfcSafe), 5 the Frost reference — eg / beta per element (beta: forms
// 0 … 2); x = Σq², b[n + i] = q: q̂ (6 today's L2::div (q / sqrt) · s, 7 P4876's L2::cake q · (r · s), 8 Cake's)
__global__ void k_test_gates(const float* x, const float* dtb, const float* alog, const float* b, int n, int form,
                             float* eg, float* beta) {
  const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  switch (form) {
    case 0: eg[i] = delta::decay<GdpPolicy>(x[i], dtb[i], b[2 * n + i]), beta[i] = delta::beta_of<GdpPolicy>(b[i]); break;
    case 1:
      eg[i] = delta::decay<DecCake<GdpPolicy>>(x[i], dtb[i], alog[i]), beta[i] = delta::beta_of<DecCake<GdpPolicy>>(b[i]);
      break;
    case 2: eg[i] = ref_cake_alpha(x[i], dtb[i], alog[i]), beta[i] = ref_cake_beta(b[i]); break;
    case 3: eg[i] = __fmul_rn(delta::pfc_logdecay<GdpPolicy>(x[i], dtb[i], b[2 * n + i]), delta::kLog2e); break;
    case 4: eg[i] = delta::pfc_safe_g2(x[i], dtb[i], delta::pfc_safe_a<PfcSafe<GdpPolicy>>(alog[i])); break;
    case 5: eg[i] = ref_frost_g2(x[i], dtb[i], alog[i]); break;
    case 6: {
      float4 v = make_float4(b[n + i], 0.f, 0.f, 0.f);
      delta::l2_apply<GdpPolicy>(v, x[i], true);  // (GdpPolicy is L2::div: ss = x² sums → today's q̂)
      eg[i] = v.x;
      break;
    }
    case 7: {
      float4 v = make_float4(b[n + i], 0.f, 0.f, 0.f);
      delta::l2_apply<DecCake<GdpPolicy>>(v, x[i], true);
      eg[i] = v.x;
      break;
    }
    case 8: {
      const float q_norm = rsqrtf(x[i] + 1e-06f) * delta::kQScale;  // Cake: q_norm = rsqrt · scale; q · q_norm
      eg[i] = b[n + i] * q_norm;
      break;
    }
    default: break;
  }
}
}  // namespace

void gdp_test_gates(const float* x, const float* dtb, const float* alog, const float* b, int n, int form, float* eg,
                    float* beta, cudaStream_t s) {
  if (n > 0) k_test_gates<<<(n + 255) / 256, 256, 0, s>>>(x, dtb, alog, b, n, form, eg, beta);
}

void gdp_commit(GdpState* const* states, GdpRec* const* recs, const int* n, int L, int B, cudaStream_t s, int heads) {
  if (heads == kGdpHeads) return delta::launch_commit<GdpPolicy24>(states, recs, n, L, B, s);
  chk_heads(heads, "gdp_commit");
  delta::launch_commit<GdpPolicy>(states, recs, n, L, B, s);
}

}  // namespace PLUS_NS
