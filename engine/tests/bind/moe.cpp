// Test binding for kernels/moe (tests/test_moe.py; references: tests/bind/moe_k.cu). Experts and scratch are handles
// (int64); every call on the current stream.
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <vector>

#include "kernels/moe/moe.h"
#include "model/patches.h"

namespace PLUS_NS {
void moe_test_route_ref(const float* lg, const float* bias, int M, int* ids, float* w, cudaStream_t s);
void moe_test_ref_a8(const uint8_t* aq, const uint8_t* as, int R, const uint8_t* wq, const uint8_t* ws, int N, int K,
                     float* y, cudaStream_t s);
void moe_test_ref_act_q(const float* u, int R, int I, uint8_t* hq, uint8_t* hs, cudaStream_t s);
void moe_test_ref_act(const float* u, size_t n, float* h, cudaStream_t s);
void moe_test_sector(const uint8_t* src, int ctas, int per, int P, int Q, uint32_t* sink, cudaStream_t s);
}  // namespace PLUS_NS

namespace {
namespace n = PLUS_NS;
cudaStream_t st() { return c10::cuda::getCurrentCUDAStream().stream(); }
void chk(const torch::Tensor& t, at::ScalarType d, bool cuda = true) {
  TORCH_CHECK(t.is_cuda() == cuda && t.is_contiguous() && t.scalar_type() == d, "tensor: device, contiguous, dtype");
}
template <class T>
T* hp(int64_t h) { return reinterpret_cast<T*>(h); }

int64_t experts_new(int hidden) { return reinterpret_cast<int64_t>(n::moe_alloc(hidden)); }  // P1200 / P2728 now
void experts_free(int64_t h) { n::moe_free(hp<n::MoeExperts>(h)); }
int64_t experts_finish(int64_t h) { return n::moe_finish(hp<n::MoeExperts>(h), "test"); }  // bit 0 / 1: w1 / w2 compact
void patch_set(const std::string& name, bool on) { n::patch::set(name, on); }
bool patch_on(const std::string& name) { return n::patch::on(name); }
// this rank's slices (CPU uint8): w1 [2048, 384], s1 [2048, 24], w2 [768, 1024], s2 [768, 64] (the experts' hidden 4096,
// world 1: w1 [4096, 384], s1 [4096, 24], w2 [768, 2048], s2 [768, 128])
void expert_put(int64_t h, int e, torch::Tensor w1, torch::Tensor s1, torch::Tensor w2, torch::Tensor s2) {
  for (auto* t : {&w1, &s1, &w2, &s2}) chk(*t, torch::kUInt8, false);
  const int64_t hid = w1.size(0);
  TORCH_CHECK((hid == n::kMoeHiddenR || hid == n::kMoeHidden) && w1.size(1) == n::kMoeLatent / 2 &&
                  s1.size(0) == hid && s1.size(1) == n::kMoeLatent / 32 && w2.size(0) == n::kMoeLatent &&
                  w2.size(1) == hid / 2 && s2.size(1) == hid / 32,
              "slice shapes");
  n::moe_expert_put(hp<n::MoeExperts>(h), e, w1.data_ptr<uint8_t>(), s1.data_ptr<uint8_t>(), w2.data_ptr<uint8_t>(),
                    s2.data_ptr<uint8_t>());
}
int64_t scratch_new(int rows, int hidden) { return reinterpret_cast<int64_t>(n::moe_scratch(rows, hidden)); }
void scratch_free(int64_t h) { n::moe_scratch_free(hp<n::MoeScratch>(h)); }
int64_t scratch_bytes(int rows) { return int64_t(n::moe_scratch_bytes(rows)); }

std::vector<torch::Tensor> route(torch::Tensor lg, torch::Tensor bias) {
  chk(lg, torch::kFloat32), chk(bias, torch::kFloat32);
  const int M = int(lg.size(0));
  auto ids = torch::empty({M, n::kMoeTopK}, lg.options().dtype(torch::kInt32));
  auto w = torch::empty({M, n::kMoeTopK}, lg.options());
  n::moe_route(lg.data_ptr<float>(), int(lg.size(1)), bias.data_ptr<float>(), M, ids.data_ptr<int>(),
               w.data_ptr<float>(), st());
  return {ids, w};
}
std::vector<torch::Tensor> route_ref(torch::Tensor lg, torch::Tensor bias) {
  chk(lg, torch::kFloat32), chk(bias, torch::kFloat32);
  TORCH_CHECK(lg.size(1) == 512, "[M, 512]");
  const int M = int(lg.size(0));
  auto ids = torch::empty({M, 10}, lg.options().dtype(torch::kInt32));
  auto w = torch::empty({M, 10}, lg.options());
  n::moe_test_route_ref(lg.data_ptr<float>(), bias.data_ptr<float>(), M, ids.data_ptr<int>(), w.data_ptr<float>(), st());
  return {ids, w};
}
// z bf16 [M, 768] → part [M, 768] (fp32 or bf16)
torch::Tensor experts(int64_t he, int64_t hs, torch::Tensor z, torch::Tensor ids, torch::Tensor w, bool f32) {
  chk(z, torch::kBFloat16), chk(ids, torch::kInt32), chk(w, torch::kFloat32);
  const int M = int(z.size(0));
  auto out = torch::empty({M, n::kMoeLatent}, z.options().dtype(f32 ? torch::kFloat32 : torch::kBFloat16));
  auto* z_ = reinterpret_cast<const n::bf16*>(z.data_ptr());
  if (f32)
    n::moe_experts_f32(hp<n::MoeExperts>(he), hp<n::MoeScratch>(hs), z_, int(z.size(1)), ids.data_ptr<int>(),
                       w.data_ptr<float>(), M, out.data_ptr<float>(), n::kMoeLatent, st());
  else
    n::moe_experts(hp<n::MoeExperts>(he), hp<n::MoeScratch>(hs), z_, int(z.size(1)), ids.data_ptr<int>(),
                   w.data_ptr<float>(), M, reinterpret_cast<n::bf16*>(out.data_ptr()), n::kMoeLatent, st());
  return out;
}
void act_rows(int64_t hs, torch::Tensor z) {
  chk(z, torch::kBFloat16);
  n::moe_act_rows(hp<n::MoeScratch>(hs), reinterpret_cast<const n::bf16*>(z.data_ptr()), int(z.size(1)),
                  int(z.size(0)), st());
}
// copies of the scratch after a call over M rows: zq, zs, hq, hs, y, cnt, off, nact, prow, pidx
std::vector<torch::Tensor> view(int64_t hs, int M) {
  const n::MoeView v = n::moe_view(hp<n::MoeScratch>(hs));
  const int64_t P = int64_t(M) * n::kMoeTopK;
  auto o8 = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
  auto oi = o8.dtype(torch::kInt32);
  auto cp = [&](const void* src, std::vector<int64_t> shape, torch::TensorOptions o, size_t esz) {
    auto t = torch::empty(shape, o);
    cudaMemcpyAsync(t.data_ptr(), src, size_t(t.numel()) * esz, cudaMemcpyDeviceToDevice, st());
    return t;
  };
  return {cp(v.zq, {M, 768}, o8, 1),          cp(v.zs, {M, 32}, o8, 1),       cp(v.hq, {P, 2048}, o8, 1),
          cp(v.hs, {P, 64}, o8, 1),           cp(v.y, {P, 768}, o8.dtype(torch::kFloat32), 4),
          cp(v.cnt, {512}, oi, 4),            cp(v.off, {512}, oi, 4),        cp(v.nact, {1}, oi, 4),
          cp(v.prow, {P}, oi, 4),             cp(v.pidx, {P}, oi, 4)};
}
// aq u8 [R, K], as u8 [R, K/32], wq u8 [N, K/2], ws u8 [N, K/32] → fp32 [R, N]
torch::Tensor ref_a8(torch::Tensor aq, torch::Tensor as, torch::Tensor wq, torch::Tensor ws) {
  for (auto* t : {&aq, &as, &wq, &ws}) chk(*t, torch::kUInt8);
  const int R = int(aq.size(0)), K = int(aq.size(1)), N = int(wq.size(0));
  auto y = torch::empty({R, N}, aq.options().dtype(torch::kFloat32));
  if (R) n::moe_test_ref_a8(aq.data_ptr<uint8_t>(), as.data_ptr<uint8_t>(), R, wq.data_ptr<uint8_t>(),
                            ws.data_ptr<uint8_t>(), N, K, y.data_ptr<float>(), st());
  return y;
}
std::vector<torch::Tensor> ref_act_q(torch::Tensor u) {
  chk(u, torch::kFloat32);
  const int R = int(u.size(0)), I = int(u.size(1));
  auto hq = torch::empty({R, I}, u.options().dtype(torch::kUInt8));
  auto hs = torch::empty({R, I / 32}, u.options().dtype(torch::kUInt8));
  if (R) n::moe_test_ref_act_q(u.data_ptr<float>(), R, I, hq.data_ptr<uint8_t>(), hs.data_ptr<uint8_t>(), st());
  return {hq, hs};
}
torch::Tensor ref_act(torch::Tensor u) {
  chk(u, torch::kFloat32);
  auto h = torch::empty_like(u);
  n::moe_test_ref_act(u.data_ptr<float>(), size_t(u.numel()), h.data_ptr<float>(), st());
  return h;
}
// P2728 diagnosis: the sector-read probe over buf (uint8, ctas · per · 32 bytes); fetch granularity limit (0: leave)
void sector(torch::Tensor buf, int ctas, int per, int P, int Q, torch::Tensor sink) {
  n::moe_test_sector(buf.data_ptr<uint8_t>(), ctas, per, P, Q, reinterpret_cast<uint32_t*>(sink.data_ptr()), st());
}
int64_t fetch_gran(int64_t v) {
  size_t cur = 0;
  cudaDeviceGetLimit(&cur, cudaLimitMaxL2FetchGranularity);
  if (v > 0) cudaDeviceSetLimit(cudaLimitMaxL2FetchGranularity, size_t(v));
  return int64_t(cur);
}
torch::Tensor latent_norm(torch::Tensor r, torch::Tensor w) {
  chk(r, torch::kBFloat16), chk(w, torch::kBFloat16);
  auto out = torch::empty_like(r);
  n::moe_latent_norm(reinterpret_cast<const n::bf16*>(r.data_ptr()), int(r.size(1)),
                     reinterpret_cast<const n::bf16*>(w.data_ptr()), int(r.size(0)),
                     reinterpret_cast<n::bf16*>(out.data_ptr()), int(out.size(1)), st());
  return out;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("experts_new", &experts_new, py::arg("hidden") = int(n::kMoeHiddenR));
  m.def("experts_free", &experts_free);
  m.def("experts_finish", &experts_finish);
  m.def("patch_set", &patch_set);
  m.def("patch_on", &patch_on);
  m.def("expert_put", &expert_put);
  m.def("scratch_new", &scratch_new, py::arg("rows"), py::arg("hidden") = int(n::kMoeHiddenR));
  m.def("scratch_free", &scratch_free);
  m.def("scratch_bytes", &scratch_bytes);
  m.def("route", &route);
  m.def("route_ref", &route_ref);
  m.def("experts", &experts);
  m.def("act_rows", &act_rows);
  m.def("view", &view);
  m.def("ref_a8", &ref_a8);
  m.def("ref_act_q", &ref_act_q);
  m.def("ref_act", &ref_act);
  m.def("latent_norm", &latent_norm);
  m.def("sector", &sector);
  m.def("fetch_gran", &fetch_gran);
}
