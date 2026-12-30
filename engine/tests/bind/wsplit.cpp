// Test binding for P4940 dsa_wsplit / P4804 moe_rsplit (tests/test_wsplit.py): MXFP8 W8A8 GemmLins (kernels/gemm, the
// official load's rounding gemm_mx8_from_bf16) and bf16 Lins (kernels/linear, P013's 12-bit copy as the engine loads
// them) from host bytes, their row views (model/rows.h — the engine's own code), calls as layer.cc makes them, the rx
// kernels (kernels/moe), and µs per call (CUDA events around back-to-back calls rotating over weight copies: cold).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <vector>

#include "kernels/gemm/gemm.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"
#include "model/patches.h"
#include "model/rows.h"

namespace {
using namespace PLUS_NS;
std::vector<GemmLin> g_gl;
std::vector<Lin> g_ll;
std::vector<char> g_own_g, g_own_l;  // a whole (owns its bytes) or a view
GemmWs g_ws;
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
GemmWs& ws() {
  if (!g_ws.q) g_ws = gemm_ws_alloc(128, 8192, 8192);
  return g_ws;
}

// w bf16 bits int16 [n, k] (cpu), qs fp32 [n, k/32] (cpu) → MXFP8 W8A8 (split 0: the shape's rule)
int gemm_mx8(torch::Tensor w, torch::Tensor qs, int split) {
  TORCH_CHECK(w.device().is_cpu() && w.dtype() == torch::kInt16 && w.dim() == 2 && w.is_contiguous());
  TORCH_CHECK(qs.device().is_cpu() && qs.dtype() == torch::kFloat32 && qs.is_contiguous());
  const int n = int(w.size(0)), k = int(w.size(1));
  TORCH_CHECK(qs.size(0) == n && qs.size(1) * 32 == k);
  std::vector<uint8_t> q(size_t(n) * k), e(size_t(n) * k / 32);
  gemm_mx8_from_bf16(reinterpret_cast<const uint16_t*>(w.data_ptr()), qs.data_ptr<float>(), n, k, q.data(), e.data());
  g_gl.push_back(gemm_make(kGemmMxfp8A8, n, k, q.data(), {e.data()}, {n}, 0, split));
  g_own_g.push_back(1);
  return int(g_gl.size()) - 1;
}
int gemm_view(int h, int r0, int n) {
  const GemmLin V = gemm_rows(g_gl.at(h), r0, n);
  g_gl.push_back(V), g_own_g.push_back(0);
  return int(g_gl.size()) - 1;
}
std::vector<int64_t> gemm_info(int h) {
  const GemmLin& L = g_gl.at(h);
  return {L.n, L.k, L.npad, L.split};
}
void gemm_release(int h) {
  if (g_own_g.at(h)) gemm_free(g_gl[h]), g_own_g[h] = 0;
}
// the activation's MXFP8 bytes (the model's rule, as the wres boundary writes them for dsa.qkv): x bf16 [M, k] →
// q uint8 [M, k], qs uint8 [M, k / 32]
std::vector<torch::Tensor> act_quant(torch::Tensor x) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
  const int M = int(x.size(0)), k = int(x.size(1));
  auto q = torch::empty({M, k}, x.options().dtype(torch::kUInt8)), qs = torch::empty({M, k / 32}, q.options());
  gemm_act_quant(kGemmMxfp8A8, reinterpret_cast<const bf16*>(x.data_ptr()), k, M, k, q.data_ptr<uint8_t>(), k,
                 qs.data_ptr<uint8_t>(), cur());
  return {q, qs};
}
// one gemm() call of weights hs on one activation (q / qs quantized, or x bf16 when q is empty), output j into y's
// columns [cols[j], cols[j] + n_j) (y bf16 [M, ldy], 0xFF first)
GemmAct act_of(const torch::Tensor& x, const torch::Tensor& q, const torch::Tensor& qs) {
  if (q.numel()) return gemm_aq(q.data_ptr<uint8_t>(), qs.data_ptr<uint8_t>(), int(q.size(1)));
  return GemmAct{reinterpret_cast<const bf16*>(x.data_ptr()), int(x.size(1))};
}
void gemm_call(const std::vector<int64_t>& hs, const std::vector<int64_t>& cols, const GemmAct& a, bf16* y, int ldy, int M,
               cudaStream_t s) {
  GemmOut o[kGemmMaxParts];
  TORCH_CHECK(hs.size() == cols.size() && int(hs.size()) <= kGemmMaxParts);
  for (size_t j = 0; j < hs.size(); j++) o[j] = GemmOut{&g_gl.at(hs[j]), y + cols[j], ldy, kEpiBf16};
  gemm(kGemmDec, o, int(hs.size()), a, M, ws(), s);
}
torch::Tensor gemm_run(std::vector<int64_t> hs, std::vector<int64_t> cols, int ldy, torch::Tensor x, torch::Tensor q,
                       torch::Tensor qs, int M) {
  auto y = torch::empty({M, ldy}, x.options().dtype(torch::kBFloat16));
  C10_CUDA_CHECK(cudaMemsetAsync(y.data_ptr(), 0xFF, y.numel() * 2, cur()));
  gemm_call(hs, cols, act_of(x, q, qs), reinterpret_cast<bf16*>(y.data_ptr()), ldy, M, cur());
  return y;
}

// w bf16 bits int16 [n, k] (cpu) → a bf16 Lin with the engine's copies (pack12: kPack12Both + dec12, as load.cc's
// decode Lins with P4680; 0: the bf16 copy alone)
int lin_bf16(torch::Tensor w, int pack12) {
  TORCH_CHECK(w.device().is_cpu() && w.dtype() == torch::kInt16 && w.dim() == 2 && w.is_contiguous());
  Lin L = lin_make(WMat::BF16, int(w.size(0)), int(w.size(1)), reinterpret_cast<const uint8_t*>(w.data_ptr()), nullptr,
                   0, pack12 ? kPack12Both : kPack12None);
  L.dec12 = pack12 != 0;
  g_ll.push_back(L), g_own_l.push_back(1);
  return int(g_ll.size()) - 1;
}
int lin_view(int h, int r0, int n) {
  const Lin V = lin_rows(g_ll.at(h), r0, n);
  g_ll.push_back(V), g_own_l.push_back(0);
  return int(g_ll.size()) - 1;
}
std::vector<int64_t> lin_info(int h) {
  const Lin& L = g_ll.at(h);
  return {L.n, L.k, L.npad, L.split, L.w ? 1 : 0, L.pk ? 1 : 0, L.pk_nx};
}
void lin_release(int h) {
  if (g_own_l.at(h)) lin_free(g_ll[h]), g_own_l[h] = 0;
}
void lin_call(int h, const bf16* x, void* y, int M, bool f32, cudaStream_t s) {
  if (f32) lin_forward_f32(g_ll.at(h), x, static_cast<float*>(y), M, s);
  else lin_forward(g_ll.at(h), x, static_cast<bf16*>(y), M, s);
}
torch::Tensor lin_run(int h, torch::Tensor x, int M, bool f32) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
  auto y = torch::empty({M, g_ll.at(h).n}, x.options().dtype(f32 ? torch::kFloat32 : torch::kBFloat16));
  C10_CUDA_CHECK(cudaMemsetAsync(y.data_ptr(), 0xFF, y.numel() * y.element_size(), cur()));
  lin_call(h, reinterpret_cast<const bf16*>(x.data_ptr()), y.data_ptr(), M, f32, cur());
  return y;
}

// kernels/moe: the rx form and its route
torch::Tensor rx_pack(torch::Tensor rl, torch::Tensor z, int rank) {
  TORCH_CHECK(rl.is_cuda() && rl.dtype() == torch::kFloat32 && rl.is_contiguous() && rl.size(1) == 256);
  TORCH_CHECK(z.is_cuda() && z.dtype() == torch::kBFloat16 && z.is_contiguous() && z.size(1) == 384);
  const int M = int(rl.size(0));
  auto rx = torch::empty({M, kRxW}, z.options());
  C10_CUDA_CHECK(cudaMemsetAsync(rx.data_ptr(), 0x5A, rx.numel() * 2, cur()));
  moe_rx_pack(rl.data_ptr<float>(), 256, reinterpret_cast<const bf16*>(z.data_ptr()), 384, rank, M,
              reinterpret_cast<bf16*>(rx.data_ptr()), kRxW, cur());
  return rx;
}
std::vector<torch::Tensor> route(torch::Tensor lg, torch::Tensor bias) {
  TORCH_CHECK(lg.is_cuda() && lg.dtype() == torch::kFloat32 && lg.is_contiguous() && lg.size(1) == 512);
  const int M = int(lg.size(0));
  auto ids = torch::full({M, kMoeTopK}, -7, lg.options().dtype(torch::kInt32));
  auto w = torch::full({M, kMoeTopK}, -7.f, lg.options());
  moe_route(lg.data_ptr<float>(), 512, bias.data_ptr<float>(), M, ids.data_ptr<int>(), w.data_ptr<float>(), cur());
  return {ids, w};
}
std::vector<torch::Tensor> route_rx(torch::Tensor rx, torch::Tensor bias) {
  TORCH_CHECK(rx.is_cuda() && rx.dtype() == torch::kBFloat16 && rx.is_contiguous() && rx.size(1) == kRxW);
  const int M = int(rx.size(0));
  auto ids = torch::full({M, kMoeTopK}, -7, rx.options().dtype(torch::kInt32));
  auto w = torch::full({M, kMoeTopK}, -7.f, rx.options().dtype(torch::kFloat32));
  moe_route_rx(reinterpret_cast<const bf16*>(rx.data_ptr()), kRxW, bias.data_ptr<float>(), M, ids.data_ptr<int>(),
               w.data_ptr<float>(), cur());
  return {ids, w};
}
// moe_rx_own into copies of RL [M, 512] / Z [M, 768]
std::vector<torch::Tensor> rx_own(torch::Tensor rl, torch::Tensor zh, int rank, torch::Tensor RL, torch::Tensor Z) {
  auto R = RL.clone(), ZZ = Z.clone();
  moe_rx_own(rl.data_ptr<float>(), reinterpret_cast<const bf16*>(zh.data_ptr()), rank, int(rl.size(0)),
             R.data_ptr<float>(), 512, reinterpret_cast<bf16*>(ZZ.data_ptr()), 768, cur());
  return {R, ZZ};
}
// P4945 moe_rcand: the candidates' form — rl fp32 [M, 256] (a rank's logits), bias fp32 [512], z bf16 [M, 384]
torch::Tensor cand_pack(torch::Tensor rl, torch::Tensor bias, torch::Tensor z, int rank) {
  TORCH_CHECK(rl.is_cuda() && rl.dtype() == torch::kFloat32 && rl.is_contiguous() && rl.size(1) == 256);
  TORCH_CHECK(z.is_cuda() && z.dtype() == torch::kBFloat16 && z.is_contiguous() && z.size(1) == 384);
  const int M = int(rl.size(0));
  auto rx = torch::empty({M, kRcW}, z.options());
  C10_CUDA_CHECK(cudaMemsetAsync(rx.data_ptr(), 0x5A, rx.numel() * 2, cur()));
  moe_cand_pack(rl.data_ptr<float>(), 256, bias.data_ptr<float>(), reinterpret_cast<const bf16*>(z.data_ptr()), 384,
                rank, M, reinterpret_cast<bf16*>(rx.data_ptr()), kRcW, cur());
  return rx;
}
// moe_cand_own into copies of REC uint8 [M, 2048] (RL's rows as bytes) / Z bf16 [M, 768]
std::vector<torch::Tensor> cand_own(torch::Tensor rl, torch::Tensor bias, torch::Tensor zh, int rank, torch::Tensor REC,
                                    torch::Tensor Z) {
  TORCH_CHECK(REC.dtype() == torch::kUInt8 && REC.size(1) == 2048 && Z.size(1) == 768);
  auto R = REC.clone(), ZZ = Z.clone();
  moe_cand_own(rl.data_ptr<float>(), 256, bias.data_ptr<float>(), reinterpret_cast<const bf16*>(zh.data_ptr()), rank,
               int(rl.size(0)), R.data_ptr<uint8_t>(), 2048, reinterpret_cast<bf16*>(ZZ.data_ptr()), 768, cur());
  return {R, ZZ};
}
std::vector<torch::Tensor> route_crx(torch::Tensor rx, torch::Tensor bias) {
  TORCH_CHECK(rx.is_cuda() && rx.dtype() == torch::kBFloat16 && rx.is_contiguous() && rx.size(1) == kRcW);
  const int M = int(rx.size(0));
  auto ids = torch::full({M, kMoeTopK}, -7, rx.options().dtype(torch::kInt32));
  auto w = torch::full({M, kMoeTopK}, -7.f, rx.options().dtype(torch::kFloat32));
  moe_route_crx(reinterpret_cast<const bf16*>(rx.data_ptr()), kRcW, bias.data_ptr<float>(), M, ids.data_ptr<int>(),
                w.data_ptr<float>(), cur());
  return {ids, w};
}
std::vector<torch::Tensor> route_crec(torch::Tensor rec, torch::Tensor bias) {
  TORCH_CHECK(rec.is_cuda() && rec.dtype() == torch::kUInt8 && rec.is_contiguous() && rec.size(1) == 2048);
  const int M = int(rec.size(0));
  auto ids = torch::full({M, kMoeTopK}, -7, rec.options().dtype(torch::kInt32));
  auto w = torch::full({M, kMoeTopK}, -7.f, rec.options().dtype(torch::kFloat32));
  moe_route_crec(rec.data_ptr<uint8_t>(), 2048, bias.data_ptr<float>(), M, ids.data_ptr<int>(), w.data_ptr<float>(),
                 cur());
  return {ids, w};
}
// P4816 moe_lat_mix: moe_latent_norm_x of r [M][ldr] — its columns [0, 768), and with off2 > 0 the second partial at
// columns [off2, off2 + 768) of the same rows (a DSA block's two RP slots: off2 768, ldr 1536) — with the norm weight w
// bf16 [768] → out [M][768], and z [M][ldz] (empty: none) with its first nz elements a row set to −0.0; plain: the
// plain moe_latent_norm of r's first 768 columns instead (the reference)
void lat_norm(torch::Tensor r, int off2, torch::Tensor w, torch::Tensor out, torch::Tensor z, int nz, bool plain) {
  TORCH_CHECK(r.is_cuda() && r.dtype() == torch::kBFloat16 && r.is_contiguous() && out.size(1) == 768);
  const int M = int(r.size(0)), ld = int(r.size(1));
  bf16* rp = reinterpret_cast<bf16*>(r.data_ptr());
  bf16* op = reinterpret_cast<bf16*>(out.data_ptr());
  const bf16* wp = reinterpret_cast<const bf16*>(w.data_ptr());
  if (plain) {
    moe_latent_norm(rp, ld, wp, M, op, 768, cur());
    return;
  }
  bf16* zp = z.numel() ? reinterpret_cast<bf16*>(z.data_ptr()) : nullptr;
  moe_latent_norm_x(rp, ld, off2 > 0 ? rp + off2 : nullptr, ld, wp, M, op, 768, zp, zp ? int(z.size(1)) : 0, nz, cur());
}
void patch_set(const std::string& name, bool on) { patch::set(name, on); }
void p114_warps(int w) { lin_p114_warps(w); }  // (tests: P115's warps a CTA forced, 0 = the rule)

// µs a call: `iters` back-to-back calls between two events, call i on group i % groups (each group one call's weights:
// cold when the groups exceed L2). kind 0: gemm (hs one call, cols, ldy; q / qs or x), 1: lin bf16 out, 2: lin fp32 out
double bench(int kind, std::vector<std::vector<int64_t>> groups, std::vector<int64_t> cols, int ldy, torch::Tensor x,
             torch::Tensor q, torch::Tensor qs, int M, int iters) {
  auto s = cur();
  const bool f32 = kind == 2;
  const int64_t n0 = kind == 0 ? ldy : g_ll.at(groups.at(0).at(0)).n;
  auto y = torch::empty({M, n0}, x.options().dtype(f32 ? torch::kFloat32 : torch::kBFloat16));
  const GemmAct a = kind == 0 ? act_of(x, q, qs) : GemmAct{};
  const bf16* xp = reinterpret_cast<const bf16*>(x.data_ptr());
  auto one = [&](int i) {
    const auto& g = groups[i % groups.size()];
    if (kind == 0) gemm_call(g, cols, a, reinterpret_cast<bf16*>(y.data_ptr()), ldy, M, s);
    else lin_call(int(g[0]), xp, y.data_ptr(), M, f32, s);
  };
  for (int i = 0; i < int(std::max<size_t>(groups.size(), 3)); i++) one(i);
  cudaEvent_t e0, e1;
  C10_CUDA_CHECK(cudaEventCreate(&e0));
  C10_CUDA_CHECK(cudaEventCreate(&e1));
  C10_CUDA_CHECK(cudaEventRecord(e0, s));
  for (int i = 0; i < iters; i++) one(i);
  C10_CUDA_CHECK(cudaEventRecord(e1, s));
  C10_CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0;
  C10_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  cudaEventDestroy(e0), cudaEventDestroy(e1);
  return double(ms) * 1000.0 / iters;
}
// µs a call of the rx kernels (warm): 0 moe_route (RL), 1 moe_rx_pack, 2 moe_route_rx, 3 moe_rx_own
double bench_rx(int what, torch::Tensor rl, torch::Tensor z, torch::Tensor rx, torch::Tensor lg, torch::Tensor bias, int M,
                int iters) {
  auto s = cur();
  auto ids = torch::empty({M, kMoeTopK}, lg.options().dtype(torch::kInt32)), w = torch::empty({M, kMoeTopK}, lg.options());
  auto RL = torch::empty({M, 512}, lg.options());
  auto Z = torch::empty({M, 768}, z.options());
  auto one = [&] {
    if (what == 0) moe_route(lg.data_ptr<float>(), 512, bias.data_ptr<float>(), M, ids.data_ptr<int>(), w.data_ptr<float>(), s);
    else if (what == 1)
      moe_rx_pack(rl.data_ptr<float>(), 256, reinterpret_cast<const bf16*>(z.data_ptr()), 384, 0, M,
                  reinterpret_cast<bf16*>(rx.data_ptr()), kRxW, s);
    else if (what == 2)
      moe_route_rx(reinterpret_cast<const bf16*>(rx.data_ptr()), kRxW, bias.data_ptr<float>(), M, ids.data_ptr<int>(),
                   w.data_ptr<float>(), s);
    else
      moe_rx_own(rl.data_ptr<float>(), reinterpret_cast<const bf16*>(z.data_ptr()), 0, M, RL.data_ptr<float>(), 512,
                 reinterpret_cast<bf16*>(Z.data_ptr()), 768, s);
  };
  for (int i = 0; i < 3; i++) one();
  cudaEvent_t e0, e1;
  C10_CUDA_CHECK(cudaEventCreate(&e0));
  C10_CUDA_CHECK(cudaEventCreate(&e1));
  C10_CUDA_CHECK(cudaEventRecord(e0, s));
  for (int i = 0; i < iters; i++) one();
  C10_CUDA_CHECK(cudaEventRecord(e1, s));
  C10_CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0;
  C10_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  cudaEventDestroy(e0), cudaEventDestroy(e1);
  return double(ms) * 1000.0 / iters;
}
// µs a call of P4945's kernels (warm): 0 moe_cand_pack, 1 moe_route_crx, 2 moe_cand_own, 3 moe_route_crec
double bench_rc(int what, torch::Tensor rl, torch::Tensor z, torch::Tensor rxc, torch::Tensor rec, torch::Tensor bias,
                int M, int iters) {
  auto s = cur();
  auto ids = torch::empty({M, kMoeTopK}, rl.options().dtype(torch::kInt32)), w = torch::empty({M, kMoeTopK}, rl.options());
  auto Z = torch::empty({M, 768}, z.options());
  auto one = [&] {
    if (what == 0)
      moe_cand_pack(rl.data_ptr<float>(), 256, bias.data_ptr<float>(), reinterpret_cast<const bf16*>(z.data_ptr()), 384,
                    0, M, reinterpret_cast<bf16*>(rxc.data_ptr()), kRcW, s);
    else if (what == 1)
      moe_route_crx(reinterpret_cast<const bf16*>(rxc.data_ptr()), kRcW, bias.data_ptr<float>(), M, ids.data_ptr<int>(),
                    w.data_ptr<float>(), s);
    else if (what == 2)
      moe_cand_own(rl.data_ptr<float>(), 256, bias.data_ptr<float>(), reinterpret_cast<const bf16*>(z.data_ptr()), 0, M,
                   rec.data_ptr<uint8_t>(), 2048, reinterpret_cast<bf16*>(Z.data_ptr()), 768, s);
    else
      moe_route_crec(rec.data_ptr<uint8_t>(), 2048, bias.data_ptr<float>(), M, ids.data_ptr<int>(), w.data_ptr<float>(),
                     s);
  };
  for (int i = 0; i < 3; i++) one();
  cudaEvent_t e0, e1;
  C10_CUDA_CHECK(cudaEventCreate(&e0));
  C10_CUDA_CHECK(cudaEventCreate(&e1));
  C10_CUDA_CHECK(cudaEventRecord(e0, s));
  for (int i = 0; i < iters; i++) one();
  C10_CUDA_CHECK(cudaEventRecord(e1, s));
  C10_CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0;
  C10_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  cudaEventDestroy(e0), cudaEventDestroy(e1);
  return double(ms) * 1000.0 / iters;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("cand_pack", &cand_pack);
  m.def("cand_own", &cand_own);
  m.def("route_crx", &route_crx);
  m.def("route_crec", &route_crec);
  m.def("bench_rc", &bench_rc);
  m.def("gemm_mx8", &gemm_mx8);
  m.def("gemm_view", &gemm_view);
  m.def("gemm_info", &gemm_info);
  m.def("gemm_release", &gemm_release);
  m.def("act_quant", &act_quant);
  m.def("gemm_run", &gemm_run);
  m.def("lin_bf16", &lin_bf16);
  m.def("lin_view", &lin_view);
  m.def("lin_info", &lin_info);
  m.def("lin_release", &lin_release);
  m.def("lin_run", &lin_run);
  m.def("rx_pack", &rx_pack);
  m.def("route", &route);
  m.def("route_rx", &route_rx);
  m.def("rx_own", &rx_own);
  m.def("lat_norm", &lat_norm);
  m.def("patch_set", &patch_set);
  m.def("p114_warps", &p114_warps);
  m.def("bench", &bench);
  m.def("bench_rx", &bench_rx);
}
