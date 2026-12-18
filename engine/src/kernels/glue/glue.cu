// glue.cu — contract: glue.h (the lookup as GLM-5.3-Flash's kernels/glue embed_half).
#include "kernels/glue/glue.h"

#include "core/log.h"

namespace PLUS_NS {
namespace {

__global__ void __launch_bounds__(256) k_embed(const bf16* __restrict__ table, int lo, int rows, int H,
                                               const int* __restrict__ ids, bf16* __restrict__ e) {
  const int m = blockIdx.x, id = ids[m] - lo;
  uint4* d = reinterpret_cast<uint4*>(e + size_t(m) * H);
  const bool in = id >= 0 && id < rows;
  const uint4* s = in ? reinterpret_cast<const uint4*>(table + size_t(id) * H) : nullptr;
  for (int v = threadIdx.x; v < H / 8; v += blockDim.x) d[v] = in ? s[v] : make_uint4(0, 0, 0, 0);
}

}  // namespace

void embed_half(const bf16* table, int lo, int rows, int H, const int* ids, int M, bf16* e, cudaStream_t s) {
  if (M <= 0) return;
  if (H % 8) qlog::fail("glue", "embed_half: H %d", H);
  k_embed<<<M, 256, 0, s>>>(table, lo, rows, H, ids, e);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS
