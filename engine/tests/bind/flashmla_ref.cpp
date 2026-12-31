// flashmla_ref.cpp — binding of flashmla_ref_k.cu (FlashMLA's output normalization, a --use_fast_math build) for
// test_dsa.py --rcp
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

namespace PLUS_NS {
void flashmla_scale(const float* o, const float* l, const float* sink, int n, float* y, cudaStream_t s);
void flashmla_combine(const float* p0, const float* l0, const float* p1, const float* l1, const float* sink, int M,
                      int H, __nv_bfloat16* o, cudaStream_t s);
}
namespace {
cudaStream_t st() { return at::cuda::getCurrentCUDAStream().stream(); }
torch::Tensor sink_inf(const torch::Tensor& like) {
  return torch::full({1}, -std::numeric_limits<float>::infinity(), like.options().dtype(torch::kFloat32));
}
// o · FlashMLA's output_scale(l), elementwise (fp32, one shape)
torch::Tensor scale(torch::Tensor o, torch::Tensor l) {
  auto y = torch::empty_like(o);
  auto sk = sink_inf(o);
  PLUS_NS::flashmla_scale(o.data_ptr<float>(), l.data_ptr<float>(), sk.data_ptr<float>(), int(o.numel()),
                          y.data_ptr<float>(), st());
  return y;
}
// the rank merge with FlashMLA's combine scale: p [M][H·256] fp32, lse [M][H] → bf16 [M][H·256]
torch::Tensor combine(torch::Tensor p0, torch::Tensor l0, torch::Tensor p1, torch::Tensor l1) {
  const int M = int(p0.size(0)), H = int(l0.size(1));
  auto o = torch::empty({M, H * 256}, p0.options().dtype(torch::kBFloat16));
  auto sk = sink_inf(p0);
  PLUS_NS::flashmla_combine(p0.data_ptr<float>(), l0.data_ptr<float>(), p1.data_ptr<float>(), l1.data_ptr<float>(),
                            sk.data_ptr<float>(), M, H, reinterpret_cast<__nv_bfloat16*>(o.data_ptr()), st());
  return o;
}
}  // namespace
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("scale", &scale);
  m.def("combine", &combine);
}
