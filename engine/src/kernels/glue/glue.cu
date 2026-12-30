// glue.cu — contract: glue.h (the lookup as GLM-5.3-Flash's kernels/glue embed_half).
#include "kernels/glue/glue.h"

#include <algorithm>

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

__global__ void __launch_bounds__(256) k_tree_gather(const char* __restrict__ src, long sld, const int* __restrict__ map,
                                                     const int* __restrict__ n, char* __restrict__ dst, long dld,
                                                     int width) {
  const int i = blockIdx.x;
  if (i >= *n) return;
  const uint4* s = reinterpret_cast<const uint4*>(src + size_t(map[i]) * sld);
  uint4* d = reinterpret_cast<uint4*>(dst + size_t(i) * dld);
  for (int v = threadIdx.x; v < width / 16; v += blockDim.x) d[v] = s[v];
}

__global__ void __launch_bounds__(256) k_copy_spans(const void* const* __restrict__ src, void* const* __restrict__ dst,
                                                    size_t n16) {
  const uint4* s = static_cast<const uint4*>(src[blockIdx.y]);
  uint4* d = static_cast<uint4*>(dst[blockIdx.y]);
  for (size_t v = size_t(blockIdx.x) * blockDim.x + threadIdx.x; v < n16; v += size_t(gridDim.x) * blockDim.x) d[v] = s[v];
}

}  // namespace

void tree_gather(const void* src, long src_ld, const int* map, const int* n, int nmax, void* dst, long dst_ld,
                 int width, cudaStream_t s) {
  if (nmax <= 0) return;
  if (width % 16 || src_ld % 16 || dst_ld % 16) qlog::fail("glue", "tree_gather: width %d, ld %ld / %ld", width, src_ld, dst_ld);
  k_tree_gather<<<nmax, 256, 0, s>>>(static_cast<const char*>(src), src_ld, map, n, static_cast<char*>(dst), dst_ld,
                                     width);
  CUDA_CHECK(cudaGetLastError());
}

void copy_spans(const void* const* src, void* const* dst, size_t bytes, int n, cudaStream_t s) {
  if (n <= 0 || !bytes) return;
  if (bytes % 16) qlog::fail("glue", "copy_spans: %zu bytes", bytes);
  const size_t n16 = bytes / 16;
  const int gx = int(std::min<size_t>((n16 + 255) / 256, 64));
  k_copy_spans<<<dim3(gx, n), 256, 0, s>>>(src, dst, n16);
  CUDA_CHECK(cudaGetLastError());
}

void embed_half(const bf16* table, int lo, int rows, int H, const int* ids, int M, bf16* e, cudaStream_t s) {
  if (M <= 0) return;
  if (H % 8) qlog::fail("glue", "embed_half: H %d", H);
  k_embed<<<M, 256, 0, s>>>(table, lo, rows, H, ids, e);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS
