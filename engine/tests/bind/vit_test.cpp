// Test binding (vit_test) for the common kernels/vision/vit.h attention alone: one call on given qkv rows and sequences.
// Built against this tree's vit.cu and, for the old-path comparison, against another revision's (test_vision.py --old:
// its folder first on the include path) — so it only names what both revisions have; head_dim is set where the
// revision's AttnShape has it (else 64 only).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <vector>

#include "core/log.h"
#include "kernels/vision/vit.h"

namespace {
using namespace PLUS_NS;

template <class S>
auto set_hd(S& s, int hd, int) -> decltype(s.head_dim = hd, void()) {
  s.head_dim = hd;
}
template <class S>
void set_hd(S&, int hd, long) {
  TORCH_CHECK(hd == 64, "this revision's vit has head dim 64 only");
}

// qkv [rows][ld_qkv] bf16 (cuda) → o [rows][ld_o] bf16; form 0 base, 1 p32 (P901), 2 p16 (P902)
torch::Tensor attn(torch::Tensor qkv, std::vector<int> seqs, int heads, long off_k, long off_v, long ld_o, int hd,
                   int form) {
  TORCH_CHECK(qkv.is_cuda() && qkv.dtype() == torch::kBFloat16 && qkv.dim() == 2 && qkv.is_contiguous());
  vit::AttnShape sh;
  sh.heads = heads, sh.ld_qkv = qkv.size(1), sh.off_k = off_k, sh.off_v = off_v, sh.ld_o = ld_o;
  sh.p32 = form == 1, sh.p16 = form == 2;
  set_hd(sh, hd, 0);
  const int cap = int(qkv.size(0)) / vit::kQTile + int(seqs.size()) + 1;
  std::vector<int> tiles(size_t(cap) * 4);
  const int nt = vit::attn_tiles(seqs.data(), int(seqs.size()), tiles.data(), cap);
  auto dt = torch::from_blob(tiles.data(), {nt * 4}, torch::kInt32).to(qkv.device());
  auto o = torch::zeros({qkv.size(0), ld_o}, qkv.options());
  vit::attn(sh, reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(o.data_ptr()),
            dt.data_ptr<int>(), nt, c10::cuda::getCurrentCUDAStream().stream());
  CUDA_CHECK(cudaStreamSynchronize(c10::cuda::getCurrentCUDAStream().stream()));
  return o;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("attn", &attn); }
