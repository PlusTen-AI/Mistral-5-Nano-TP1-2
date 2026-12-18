// Test binding (vision_test: model/vision.cc would clash with a vision.o) for the vision tower (engine/src/model/
// vision.{h,cc}, kernels/vision): the tower on this GPU from a table of the vision tensors, an encode (the processor's
// fp32 CHW images → the output rows), the stage taps, the rope table, the staging copy and the put_rows hook.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <memory>
#include <tuple>
#include <vector>

#include "core/log.h"
#include "core/weights.h"
#include "model/vision.h"

namespace {
using namespace PLUS_NS;
std::unique_ptr<Weights> g_w;
std::unique_ptr<Vision> g_v;
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }

double init(const std::string& model_dir, const std::string& table, int stage_rows) {
  g_v.reset(), g_w.reset();
  g_w = std::make_unique<Weights>(model_dir, table, 0);
  TORCH_CHECK(Vision::present(*g_w), "the table places no vision_encoder.* on rank 0");
  Vision::Init in;
  in.w = g_w.get(), in.s = cur(), in.stage_rows = stage_rows;
  g_v = std::make_unique<Vision>(in);
  return double(g_v->own_bytes()) / double(1 << 30);
}
void release() { g_v.reset(), g_w.reset(); }

// images: cpu fp32 [3, H, W] contiguous → (out rows [Σ L_i, 3072] bf16 (a device copy), each image's first row)
std::tuple<torch::Tensor, std::vector<int>> encode(std::vector<torch::Tensor> imgs, bool taps) {
  std::vector<VisImage> v;
  for (auto& t : imgs) {
    TORCH_CHECK(t.device().is_cpu() && t.dtype() == torch::kFloat32 && t.dim() == 3 && t.size(0) == 3 &&
                    t.is_contiguous(),
                "images: fp32 [3, H, W] contiguous on the cpu");
    v.push_back({t.data_ptr<float>(), int(t.size(1)), int(t.size(2))});
  }
  g_v->set_taps(taps);
  g_v->encode(v);
  auto out = torch::empty({g_v->out_rows(), vis::kOut}, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpy(out.data_ptr(), g_v->out(), out.numel() * 2, cudaMemcpyDeviceToDevice));
  std::vector<int> off;
  for (int i = 0; i < int(v.size()); i++) off.push_back(g_v->out_offset(i));
  return {out, off};
}

std::vector<std::tuple<std::string, torch::Tensor>> taps() {
  std::vector<std::tuple<std::string, torch::Tensor>> v;
  for (auto& [n, p] : g_v->taps()) {
    auto t = torch::empty({p.second[0], p.second[1]}, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
    CUDA_CHECK(cudaMemcpy(t.data_ptr(), p.first, t.numel() * 2, cudaMemcpyDeviceToDevice));
    v.push_back({n, t});
  }
  return v;
}

// the rope table [110, 64, 2] fp32 (cpu)
torch::Tensor rope_table() {
  const auto& h = g_v->rope_host();
  return torch::from_blob(const_cast<float*>(h.data()), {vis::kMaxSide, vis::kRopePairs, 2}, torch::kFloat32).clone();
}

// staging: out rows [r0, r0 + n) → staging rows [d0, d0 + n), then the first m staging rows (a device copy)
torch::Tensor stage(int r0, int n, int d0, int m) {
  g_v->stage(r0, n, d0);
  auto t = torch::empty({m, vis::kOut}, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpyAsync(t.data_ptr(), g_v->staging(), t.numel() * 2, cudaMemcpyDeviceToDevice, cur()));
  CUDA_CHECK(cudaStreamSynchronize(cur()));
  return t;
}

// e [M, H] bf16 (device, in place): e[rows[i]] = zero ? 0 : src[i] (vis::put_rows, the engine hook)
void put_rows(torch::Tensor e, torch::Tensor rows, torch::Tensor src, bool zero) {
  TORCH_CHECK(e.is_cuda() && rows.is_cuda() && src.is_cuda() && rows.dtype() == torch::kInt32);
  vis::put_rows(reinterpret_cast<bf16*>(e.data_ptr()), int(e.size(1)), rows.data_ptr<int>(), int(rows.size(0)),
                reinterpret_cast<const bf16*>(src.data_ptr()), zero, cur());
  CUDA_CHECK(cudaStreamSynchronize(cur()));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init", &init);
  m.def("close", &release);
  m.def("encode", &encode);
  m.def("taps", &taps);
  m.def("rope_table", &rope_table);
  m.def("stage", &stage);
  m.def("put_rows", &put_rows);
}
