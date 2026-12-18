// gdp.cu — Gated DeltaProduct core (math, regimes and contracts: gdp.h): GDP's policy of the common delta-rule library
// (kernels/delta/delta.cuh: dec / verify / commit; kernels/delta/delta_pf.cuh: prefill, delta_pfw.cuh: P2960's wide
// prefill) and the layer's upload.
//
// Library policy (GdpPolicy): 12 heads 1:1 (cluster = the head's two V-slices of 32 rows; P2960's prefill: four of 16),
// three updates a token (product form), v 64, chunks of 4 rows on chip (prefill 8), e^g one per head =
// exp(A·softplus(d + dt_bias)) with IEEE expf / logf, β and the output gate by IEEE sigmoid, conv taps bf16 in an fp32
// fma chain (the fork's exact fp32 products), l2norm x / sqrt(Σx² + 1e-6), mamba2 gate before the norm with a weight
// row a head, PDL entry when P380 asks; records row after row (gdp.h).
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

delta::Consts<GdpPolicy> gdp_consts(const GdpW& w) { return {w.conv_w, w.A, w.dt_bias, w.norm_w}; }

float bf16_host(const uint8_t* p) {
  uint16_t u;
  std::memcpy(&u, p, 2);
  const uint32_t x = uint32_t(u) << 16;
  float f;
  std::memcpy(&f, &x, 4);
  return f;
}

}  // namespace

GdpIn gdp_in(const bf16* y, long ld) {
  GdpIn in;
  in.qkv = y, in.ld_qkv = ld;
  in.z = y + kGdpZ0, in.ld_z = ld;
  in.g = y + kGdpD0, in.ld_g = ld;
  in.beta = y + kGdpB0, in.ld_beta = ld;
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
  const auto cq = get("q_conv1d.weight", size_t(kGdpQ) * 4), ck = get("k_conv1d.weight", size_t(kGdpK) * 4);
  const auto cv = get("v_conv1d.weight", size_t(kGdpV) * 4), nw = get("o_norm.weight", kGdpCore);
  const auto al = get("decay.A_log", kGdpH), dt = get("decay.dt_bias", kGdpH);
  std::vector<float> A(kGdpH), D(kGdpH);
  for (int h = 0; h < kGdpH; h++) A[h] = -std::exp(bf16_host(al.data() + 2 * h)), D[h] = bf16_host(dt.data() + 2 * h);
  // one block: conv_w [8448][4] bf16 (q | k | v) | norm_w [768] bf16 | A [12] f32 | dt_bias [12] f32 (16-B offsets)
  const size_t oc = 0, on = oc + cq.size() + ck.size() + cv.size(), oa = on + nw.size(), od = oa + 64, tot = od + 64;
  std::vector<uint8_t> h(tot, 0);
  std::memcpy(h.data() + oc, cq.data(), cq.size());
  std::memcpy(h.data() + oc + cq.size(), ck.data(), ck.size());
  std::memcpy(h.data() + oc + cq.size() + ck.size(), cv.data(), cv.size());
  std::memcpy(h.data() + on, nw.data(), nw.size());
  std::memcpy(h.data() + oa, A.data(), A.size() * 4);
  std::memcpy(h.data() + od, D.data(), D.size() * 4);
  uint8_t* d = nullptr;
  CUDA_CHECK(cudaMalloc(&d, tot));
  CUDA_CHECK(cudaMemcpy(d, h.data(), tot, cudaMemcpyHostToDevice));
  GdpW g;
  g.conv_w = reinterpret_cast<const bf16*>(d + oc);
  g.norm_w = reinterpret_cast<const bf16*>(d + on);
  g.A = reinterpret_cast<const float*>(d + oa);
  g.dt_bias = reinterpret_cast<const float*>(d + od);
  return g;
}

size_t gdp_state_bytes() { return kSBytes + kConvBytes; }

GdpState gdp_state_at(void* blob) {
  GdpState s;
  s.S = static_cast<float*>(blob);
  s.conv = reinterpret_cast<bf16*>(static_cast<uint8_t*>(blob) + kSBytes);
  return s;
}

size_t gdp_rec_bytes() { return size_t(kGdpRecRows) * kGdpRecRowBytes; }

GdpRec gdp_rec_at(void* base) {  // row 0: eg [12] | dl [12][3][64] | k [12][3][128] | x [8448] bf16 (16-B offsets)
  GdpRec r;
  r.eg = static_cast<float*>(base);
  r.dl = r.eg + kGdpH;
  r.k = r.dl + kGdpV;
  r.x = reinterpret_cast<bf16*>(r.k + kGdpK);
  return r;
}

void gdp_forward(GdpKind kind, const GdpW& w, const GdpIn& in, bf16* core, GdpState* const* states,
                 const int* seq_start, int B, int M, cudaStream_t s, bf16* o_tap) {
  if (B <= 0) return;
  if (kind == GdpKind::prefill) {
    if (patch::on(patch::gdp_pf_wide))  // P2960: a head on kGdpPfNC CTAs + the norm kernel (delta_pfw.cuh)
      delta::launch_pfw<GdpPolicy, kGdpPfNC>(gdp_consts(w), in, core, o_tap, states, seq_start, B, M, s);
    else
      delta::launch_pf<GdpPolicy>(gdp_consts(w), in, core, o_tap, states, seq_start, B, s);
    return;
  }
  delta::launch_dec<GdpPolicy, false, false>(gdp_consts(w), in, core, o_tap, states, nullptr, nullptr, nullptr,
                                             seq_start, B, p380::on(M), s);
}

void gdp_verify(const GdpW& w, const GdpIn& in, bf16* core, GdpState* const* states, GdpRec* const* recs,
                GdpRec* const* pend, const int* npend, const int* seq_start, int B, int M, cudaStream_t s) {
  if (B <= 0) return;
  if (M > B * kGdpRecRows) qlog::fail("gdp", "gdp_verify: %d rows > %d sequences × %d", M, B, kGdpRecRows);
  delta::launch_dec<GdpPolicy, true, true>(gdp_consts(w), in, core, nullptr, states, recs, pend, npend, seq_start, B,
                                           p380::on(M), s);
}

void gdp_commit(GdpState* const* states, GdpRec* const* recs, const int* n, int L, int B, cudaStream_t s) {
  delta::launch_commit<GdpPolicy>(states, recs, n, L, B, s);
}

}  // namespace PLUS_NS
