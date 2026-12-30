// Test binding for kernels/w2k (P4808 w2_skip) beside the base dec-kind GEMM of the same weight (kernels/gemm, Nano's
// gemm_model: ActMxBc, relu2_c 16): an MXFP8 W8A8 weight from BF16 + qscale (the load's gemm_mx8_from_bf16 +
// gemm_make), its per-neuron copy, the two calls, the activation bytes and live mask w2k_gemm leaves in the GemmWs, and µs
// a call (CUDA events, a 64 MiB write before each call so the weights come from DRAM as in a step).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <vector>

#include "kernels/gemm/gemm.h"
#include "kernels/w2k/w2k.h"

namespace {
using namespace PLUS_NS;
std::vector<GemmLin> g_lin;
GemmWs g_ws;
uint8_t* g_flush = nullptr;
constexpr size_t kFlush = size_t(64) << 20;

GemmWs& ws() {
  if (!g_ws.q) g_ws = gemm_ws_alloc(64, 12288, 0);
  return g_ws;
}
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }

// w int16 [n, k] bf16 bits (cpu), qs fp32 [n, k/32] (cpu) → a handle; mk: also the per-neuron copy (returns −1 if
// w2k_make refuses the shape)
int make(torch::Tensor w, torch::Tensor qs, bool mk) {
  TORCH_CHECK(w.device().is_cpu() && w.dtype() == torch::kInt16 && w.dim() == 2 && qs.dtype() == torch::kFloat32);
  w = w.contiguous(), qs = qs.contiguous();
  const int n = int(w.size(0)), k = int(w.size(1));
  std::vector<uint8_t> q(size_t(n) * k), e(size_t(n) * (k / 32));
  gemm_mx8_from_bf16(reinterpret_cast<const uint16_t*>(w.data_ptr<int16_t>()), qs.data_ptr<float>(), n, k, q.data(),
                     e.data());
  g_lin.push_back(gemm_make(kGemmMxfp8A8, n, k, q.data(), {e.data()}, {n}));
  if (mk && !w2k_make(g_lin.back())) return -1;
  return int(g_lin.size()) - 1;
}
std::vector<int64_t> info(int h) {
  const auto& L = g_lin.at(h);
  return {L.n, L.k, L.npad, L.split, int64_t(w2k_bytes(L))};
}
void release(int h) {
  w2k_free(g_lin.at(h));
  gemm_free(g_lin.at(h));
}
// x bf16 [M, k] (cuda), y bf16 [M, ldy] (cuda): which 0 the base gemm (dec kind), 1 w2k_gemm
void call(int h, int which, torch::Tensor x, torch::Tensor y) {
  const auto& L = g_lin.at(h);
  const int M = int(x.size(0));
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.size(1) == L.k && y.size(0) == M && y.size(1) >= L.n);
  auto* xp = reinterpret_cast<const bf16*>(x.data_ptr());
  auto* yp = reinterpret_cast<bf16*>(y.data_ptr());
  if (which == 0)
    gemm(kGemmDec, GemmOut{&L, yp, int(y.stride(0)), kEpiBf16}, GemmAct{xp, int(x.stride(0))}, M, ws(), cur());
  else
    w2k_gemm(L, xp, int(x.stride(0)), M, yp, int(y.stride(0)), ws(), cur());
  C10_CUDA_CHECK(cudaGetLastError());
}
// after a w2k_gemm call of M rows on k: (q [M, k] uint8, qs [M, k/32] uint8, mask [k/32] int32) from the GemmWs
std::vector<torch::Tensor> scratch(int M, int k) {
  auto o = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
  auto q = torch::empty({M, k}, o), qs = torch::empty({M, k / 32}, o);
  auto mk = torch::empty({k / 32}, o.dtype(torch::kInt32));
  C10_CUDA_CHECK(cudaMemcpyAsync(q.data_ptr(), ws().q, size_t(M) * k, cudaMemcpyDeviceToDevice, cur()));
  C10_CUDA_CHECK(cudaMemcpyAsync(qs.data_ptr(), ws().qs, size_t(M) * (k / 32), cudaMemcpyDeviceToDevice, cur()));
  C10_CUDA_CHECK(cudaMemcpyAsync(mk.data_ptr(), static_cast<uint8_t*>(ws().qs) + size_t(kW2kMaxRows) * (k / 32),
                                 size_t(k / 32) * 4, cudaMemcpyDeviceToDevice, cur()));
  return {q, qs, mk};
}
// the base's activation bytes (gemm_act_quant under the model's rule)
std::vector<torch::Tensor> act_quant(torch::Tensor x) {
  const int M = int(x.size(0)), k = int(x.size(1));
  auto o = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
  auto q = torch::empty({M, k}, o), qs = torch::empty({M, k / 32}, o);
  gemm_act_quant(kGemmMxfp8A8, reinterpret_cast<const bf16*>(x.data_ptr()), int(x.stride(0)), M, k, q.data_ptr<uint8_t>(),
                 k, qs.data_ptr(), cur());
  return {q, qs};
}
// µs a call: the median of reps timed calls (2 warm), a 64 MiB write before each
double time_us(int h, int which, torch::Tensor x, torch::Tensor y, int reps) {
  if (!g_flush) C10_CUDA_CHECK(cudaMalloc(&g_flush, kFlush));
  cudaEvent_t a, b;
  C10_CUDA_CHECK(cudaEventCreate(&a));
  C10_CUDA_CHECK(cudaEventCreate(&b));
  std::vector<float> v;
  for (int i = 0; i < reps + 2; i++) {
    C10_CUDA_CHECK(cudaMemsetAsync(g_flush, i & 0xff, kFlush, cur()));
    C10_CUDA_CHECK(cudaEventRecord(a, cur()));
    call(h, which, x, y);
    C10_CUDA_CHECK(cudaEventRecord(b, cur()));
    C10_CUDA_CHECK(cudaEventSynchronize(b));
    float ms = 0.f;
    C10_CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    if (i >= 2) v.push_back(ms * 1000.f);
  }
  cudaEventDestroy(a), cudaEventDestroy(b);
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
// the base and w2k alternating, reps timed pairs (2 warm): (median µs base, median µs w2k)
std::vector<double> time_ab(int h, torch::Tensor x, torch::Tensor y, int reps) {
  if (!g_flush) C10_CUDA_CHECK(cudaMalloc(&g_flush, kFlush));
  cudaEvent_t a, b;
  C10_CUDA_CHECK(cudaEventCreate(&a));
  C10_CUDA_CHECK(cudaEventCreate(&b));
  std::vector<float> v[2];
  for (int i = 0; i < 2 * (reps + 2); i++) {
    const int which = i & 1;
    C10_CUDA_CHECK(cudaMemsetAsync(g_flush, i & 0xff, kFlush, cur()));
    C10_CUDA_CHECK(cudaEventRecord(a, cur()));
    call(h, which, x, y);
    C10_CUDA_CHECK(cudaEventRecord(b, cur()));
    C10_CUDA_CHECK(cudaEventSynchronize(b));
    float ms = 0.f;
    C10_CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    if (i >= 4) v[which].push_back(ms * 1000.f);
  }
  cudaEventDestroy(a), cudaEventDestroy(b);
  std::vector<double> r;
  for (auto& u : v) std::sort(u.begin(), u.end()), r.push_back(u[u.size() / 2]);
  return r;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("make", &make);
  m.def("info", &info);
  m.def("release", &release);
  m.def("call", &call);
  m.def("scratch", &scratch);
  m.def("act_quant", &act_quant);
  m.def("time_us", &time_us);
  m.def("time_ab", &time_ab);
}
