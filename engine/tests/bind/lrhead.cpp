// Binding for tests/test_lrhead.py (P3306 mtp_lrhead / P3307 dfl_lrhead): the draft head's NVFP4 copy and the factor's
// Lins (kernels/linear lin_make_nvfp4 / lin_make bf16) and the shortlist kernels (kernels/mtp lr_topsel / lr_rerank /
// lr_unpack) on torch tensors, on the current stream.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <vector>

#include "kernels/linear/linear.h"
#include "kernels/mtp/mtp_k.h"

namespace {
using namespace PLUS_NS;
std::vector<Lin> g_lin;
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }

// w bf16 [n, k] (cpu) → a Lin: nvfp4 = lin_make_nvfp4 (split from the shape when split0, else 1 — the MTP head copy's),
// else bf16 (lin_make, split from the shape)
int make(torch::Tensor w, bool nvfp4, bool split0) {
  TORCH_CHECK(w.device().is_cpu() && w.dtype() == torch::kBFloat16 && w.dim() == 2);
  w = w.contiguous();
  const int n = int(w.size(0)), k = int(w.size(1));
  if (nvfp4) g_lin.push_back(lin_make_nvfp4(n, k, reinterpret_cast<const bf16*>(w.data_ptr()), split0 ? 0 : 1));
  else g_lin.push_back(lin_make(WMat::BF16, n, k, static_cast<const uint8_t*>(w.data_ptr()), nullptr));
  return int(g_lin.size()) - 1;
}
void drop(int h) { lin_free(g_lin.at(h)); }
// y [M, n] = x [M, k] (cuda bf16) through Lin h: fp32 or bf16 out
torch::Tensor fwd(int h, torch::Tensor x, bool f32) {
  const Lin& L = g_lin.at(h);
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.size(1) == L.k && x.is_contiguous());
  auto y = torch::empty({x.size(0), L.n}, x.options().dtype(f32 ? torch::kFloat32 : torch::kBFloat16));
  if (f32) lin_forward_f32(L, reinterpret_cast<const bf16*>(x.data_ptr()), y.data_ptr<float>(), int(x.size(0)), cur());
  else lin_forward(L, reinterpret_cast<const bf16*>(x.data_ptr()), reinterpret_cast<bf16*>(y.data_ptr()),
                   int(x.size(0)), cur());
  return y;
}
// the same into a given y (timing: no allocation)
void fwd_into(int h, torch::Tensor x, torch::Tensor y) {
  const Lin& L = g_lin.at(h);
  if (y.dtype() == torch::kFloat32)
    lin_forward_f32(L, reinterpret_cast<const bf16*>(x.data_ptr()), y.data_ptr<float>(), int(x.size(0)), cur());
  else lin_forward(L, reinterpret_cast<const bf16*>(x.data_ptr()), reinterpret_cast<bf16*>(y.data_ptr()),
                   int(x.size(0)), cur());
}
// sc [B, n] fp32 cuda (filled with −inf in place when fill) → idx [B, K] int32
void topsel(torch::Tensor sc, int K, int S, torch::Tensor idx, bool fill) {
  TORCH_CHECK(sc.is_cuda() && sc.dtype() == torch::kFloat32 && sc.dim() == 2 && sc.is_contiguous());
  TORCH_CHECK(idx.is_cuda() && idx.dtype() == torch::kInt32 && idx.size(0) == sc.size(0) && idx.size(1) == K);
  lr_topsel(sc.data_ptr<float>(), int(sc.size(0)), int(sc.size(1)), K, S, idx.data_ptr<int>(), fill, cur());
}
// the NVFP4 Lin h's own logits of g [B, k] at idx [B, K]: into lh [B, n] (a tensor or an empty one: none) and pk
// [B, K, 2] int32 (or empty: none), record ids + off
void rerank(int h, torch::Tensor g, torch::Tensor idx, torch::Tensor lh, torch::Tensor pk, int off) {
  const Lin& L = g_lin.at(h);
  TORCH_CHECK(L.fmt == WMat::NVFP4 && g.is_cuda() && g.dtype() == torch::kBFloat16 && g.size(1) == L.k);
  const int B = int(g.size(0)), K = int(idx.size(1));
  lr_rerank(L.w, L.s, L.gs, L.k, reinterpret_cast<const bf16*>(g.data_ptr()), L.k, idx.data_ptr<int>(), K, B,
            lh.numel() ? lh.data_ptr<float>() : nullptr, lh.numel() ? lh.size(1) : 0,
            pk.numel() ? reinterpret_cast<int2*>(pk.data_ptr<int>()) : nullptr, off, cur());
}
// pk [B, n, 2] int32 → lf [B, V]
void unpack(torch::Tensor pk, torch::Tensor lf) {
  lr_unpack(reinterpret_cast<const int2*>(pk.data_ptr<int>()), int(pk.size(1)), int(pk.size(0)), lf.data_ptr<float>(),
            int(lf.size(1)), cur());
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("make", &make);
  m.def("drop", &drop);
  m.def("fwd", &fwd);
  m.def("fwd_into", &fwd_into);
  m.def("topsel", &topsel);
  m.def("rerank", &rerank);
  m.def("unpack", &unpack);
}
