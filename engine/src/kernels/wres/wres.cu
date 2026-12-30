// wres.cu — Mistral 5 Nano's build of the wide-residual library (common kernels/wres, contract wres.h): hidden 3072,
// three streams (params.json dim, residual.wide_residual.num_residuals).
#define PLUS_WRES_H 3072
#define PLUS_WRES_NS 3
#include "kernels/wres/wres_impl.cuh"

// ---- P4946 ar_wres: the GDP mixer's fused all-reduce with P4804's rx rows (wres_x.h) ------------------------------
#include "kernels/moe/route_dev.cuh"
#include "kernels/wres/wres_x.h"

namespace PLUS_NS {
namespace wres {
// k_ar_wres (two 0) with the row in two places: thread t holds U's uint4 t (NT = H / 8 of them) and rx's uint4 t
// (t < ldx / 8); the wire row [U | rx]
// P4948 (ro.ids set): the summed rx row also into shared memory, and after the step warp 0 routes it
template <int NR>
__global__ void __launch_bounds__(NT) k_ar_wres_x(rdma_dev::RowsCall d, Args a, bf16* rx, int ldx, WresRoute ro) {
  __shared__ __align__(16) uint4 xs[kRxW / 8];
  Pre<NR> P;
  const int tid = threadIdx.x;
  pre<NR>(a, tid * 8, P);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const size_t row = blockIdx.x;
  const unsigned long long seq = rdma_dev::rows_begin(d);
  uint4* bu = reinterpret_cast<uint4*>(d.a.buf + row * size_t(H));
  uint4* bx = reinterpret_cast<uint4*>(rx + row * size_t(ldx));
  uint4* snd = reinterpret_cast<uint4*>(rdma_dev::rows_send(d, seq, row));
  const bool hx = tid < ldx / 8;
  uint4 v0 = __ldcs(bu + tid), v1 = make_uint4(0, 0, 0, 0);
  if (hx) v1 = __ldcs(bx + tid);
  __stcs(snd + tid, v0);
  if (hx) __stcs(snd + NT + tid, v1);
  rdma_dev::rows_wait(d, seq, int(row));
  const uint4* rcv = reinterpret_cast<const uint4*>(rdma_dev::rows_recv(d, seq, row));
  v0 = rdma_dev::add8<false>(v0, __ldcs(rcv + tid)), bu[tid] = v0;
  if (hx) {
    v1 = rdma_dev::add8<false>(v1, __ldcs(rcv + NT + tid)), bx[tid] = v1;
    if (ro.ids) xs[tid] = v1;
  }
  float u[8];
  unpack8(v0, u);
  body<NR, true>(a, row, P, u);
  if (ro.ids) {
    __syncthreads();
    if (tid < 32) {
      const bf16* xr = reinterpret_cast<const bf16*>(xs);
      int* id = ro.ids + row * kMoeTopK;
      float* w = ro.w + row * kMoeTopK;
      if (ro.cand) moe_dev::route_c_row<true>(xr, ro.bias, tid, id, w);
      else moe_dev::route_rx_row(xr, ro.bias, tid, id, w);
    }
  }
  rdma_dev::rows_end(d, seq);
}
// ---- P4816 moe_lat_mix: an MoE block's FFN update from the shared w2's rows and the latent up's two halves (wres_x.h)
// k_wres's step with the update u = fl(up) + fl(shared) (k_wres's fadd of its u — the routed — and u2 — the shared —
// in that order) where the up's column c of row m is in half c / (H / 2) of the halves region: thread t holds columns
// 8t … 8t + 7 — half t / NH, its uint4 t % NH there
constexpr int NH = NT / 2;
static_assert(NT % 2 == 0 && (H / 2) % 8 == 0, "wres u: the halves in whole uint4s");
template <int NR>
__global__ void __launch_bounds__(NT) k_wres_u(Args a, const bf16* __restrict__ sh, const bf16* __restrict__ up) {
  Pre<NR> P;
  const int tid = threadIdx.x;
  pre<NR>(a, tid * 8, P);
  gk::pdl_wait();
  gk::pdl_launch();
  const size_t row = blockIdx.x;
  const int h = tid / NH, j = tid % NH;
  float u[8], v[8];
  unpack8(*reinterpret_cast<const uint4*>(up + (size_t(h) * size_t(a.T) + row) * size_t(H / 2) + 8 * j), u);
  unpack8(*reinterpret_cast<const uint4*>(sh + row * size_t(H) + 8 * tid), v);
#pragma unroll
  for (int k = 0; k < 8; k++) u[k] = __fadd_rn(u[k], v[k]);
  body<NR, true>(a, row, P, u);
}
// the fused form: d's buf = the shared rows (H a row), the wire row [the shared row (H) | this rank's up half of the
// row (H / 2)] — the shared summed (add8, stored back), the peer's half received and stored at its place in the halves
// region (the bytes the plain all-reduce of the region leaves there: x + (−0) = x; a NaN keeps its bits here), then the
// step from the shared sums and the row's two halves (common k_ar_wres's two-2 form with the halves elsewhere)
template <int NR>
__global__ void __launch_bounds__(NT) k_ar_wres_u(rdma_dev::RowsCall d, Args a, bf16* up) {
  Pre<NR> P;
  const int tid = threadIdx.x;
  pre<NR>(a, tid * 8, P);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const size_t row = blockIdx.x, T = size_t(d.rows);
  const unsigned long long seq = rdma_dev::rows_begin(d);
  uint4* bs = reinterpret_cast<uint4*>(d.a.buf + row * size_t(H));
  uint4* own = reinterpret_cast<uint4*>(up + (size_t(d.rank) * T + row) * size_t(H / 2));
  uint4* peer = reinterpret_cast<uint4*>(up + (size_t(1 - d.rank) * T + row) * size_t(H / 2));
  uint4* snd = reinterpret_cast<uint4*>(rdma_dev::rows_send(d, seq, row));
  uint4 v0 = __ldcs(bs + tid);
  __stcs(snd + tid, v0);
  if (tid < NH) __stcs(snd + NT + tid, own[tid]);
  rdma_dev::rows_wait(d, seq, int(row));
  const uint4* rcv = reinterpret_cast<const uint4*>(rdma_dev::rows_recv(d, seq, row));
  v0 = rdma_dev::add8<false>(v0, __ldcs(rcv + tid)), bs[tid] = v0;
  if (tid < NH) peer[tid] = __ldcs(rcv + NT + tid);
  __syncthreads();
  const int h = tid / NH, j = tid % NH;
  const uint4 v1 = (h == d.rank ? own : peer)[j];
  float u[8], u2[8];
  unpack8(v0, u);
  unpack8(v1, u2);
#pragma unroll
  for (int k = 0; k < 8; k++) u[k] = __fadd_rn(u2[k], u[k]);
  body<NR, true>(a, row, P, u);
  rdma_dev::rows_end(d, seq);
}
Args args_u(bf16* S, int lds, int T, const WresWrite* wr, const WresRead* r, int nr, const char* what) {
  if (nr < 0 || nr > 2 || (nr && !r) || !wr || !wr->omega || !wr->kappa || lds < NS * H || lds % 8 || T <= 0)
    qlog::fail("wres", "%s: %d reads, lds %d, rows %d", what, nr, lds, T);
  Args a{};
  a.S = S, a.lds = lds, a.T = T, a.nr = nr, a.write = 1, a.wr = *wr;
  a.wr.u = nullptr, a.wr.u2 = nullptr, a.wr.ldu = a.wr.ldu2 = 0;  // (the update: the shared rows and the halves)
  for (int i = 0; i < nr; i++) {
    a.r[i] = r[i];
    if (!r[i].rho || !r[i].w || (!r[i].y && !r[i].q) || (r[i].y && r[i].ldy % 8) ||
        (r[i].q && (!r[i].qs || r[i].ldq % 32 || r[i].ldq < H)))
      qlog::fail("wres", "%s read %d: logits, weight, an output, strides", what, i);
  }
  return a;
}
template <class K>
void launch_u(K* const* fn, int nr, int T, bool pdl, void** args, cudaStream_t s) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(T), cfg.blockDim = dim3(NT), cfg.dynamicSmemBytes = 0, cfg.stream = s;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at, cfg.numAttrs = pdl ? 1 : 0;
  CUDA_CHECK(cudaLaunchKernelExC(&cfg, reinterpret_cast<const void*>(fn[nr]), args));
}
}  // namespace wres

void wres_step_u(bf16* S, int lds, int T, const bf16* sh, const bf16* up, const WresWrite* wr, const WresRead* r,
                 int nr, cudaStream_t s) {
  using namespace wres;
  if (T <= 0) return;
  if (!sh || !up || (reinterpret_cast<uintptr_t>(sh) & 15) || (reinterpret_cast<uintptr_t>(up) & 15))
    qlog::fail("wres", "step u: the shared rows / the halves (16-byte aligned)");
  Args a = args_u(S, lds, T, wr, r, nr, "step u");
  using K = void(Args, const bf16*, const bf16*);
  K* const fn[3] = {k_wres_u<0>, k_wres_u<1>, k_wres_u<2>};
  void* args[] = {&a, &sh, &up};
  launch_u(fn, nr, T, true, args, s);  // (k_wres's launch: a programmatic dependent)
}
void wres_ar_step_u(const ArRowsDesc& d, bf16* up, bf16* S, int lds, const WresWrite* wr, const WresRead* r, int nr,
                    cudaStream_t s) {
  using namespace wres;
  const int T = d.c.rows;
  if (d.c.ld != 2 * H || d.c.wl != H + H / 2 || !up || (reinterpret_cast<uintptr_t>(up) & 15))
    qlog::fail("wres", "ar step u: ld %d, wire %d (want %d, %d), the halves", d.c.ld, d.c.wl, 2 * H, H + H / 2);
  Args a = args_u(S, lds, T, wr, r, nr, "ar step u");
  using K = void(rdma_dev::RowsCall, Args, bf16*);
  K* const fn[3] = {k_ar_wres_u<0>, k_ar_wres_u<1>, k_ar_wres_u<2>};
  rdma_dev::RowsCall c = d.c;
  void* args[] = {&c, &a, &up};
  launch_u(fn, nr, T, d.pdl, args, s);
}

void wres_ar_step_x(const ArRowsDesc& d, bf16* rx, int ldx, bf16* S, int lds, const WresWrite* wr, const WresRead* r,
                    int nr, cudaStream_t s, const WresRoute* ro) {
  using namespace wres;
  const int T = d.c.rows;
  if (nr < 0 || nr > 2 || (nr && !r) || !wr || !wr->omega || !wr->kappa || lds < NS * H || lds % 8 || ldx < 8 ||
      ldx % 8 || ldx > H || d.c.ld != H + ldx || d.c.wl != H + ldx || !rx || (reinterpret_cast<uintptr_t>(rx) & 15))
    qlog::fail("wres", "ar step x: %d reads, lds %d, ldx %d, ld %d, wire %d", nr, lds, ldx, d.c.ld, d.c.wl);
  WresRoute rt = ro ? *ro : WresRoute{};
  if (rt.ids && (!rt.bias || !rt.w || ldx != (rt.cand ? kRcW : kRxW)))
    qlog::fail("wres", "ar step x route: bias / w, ldx %d for the %s form", ldx, rt.cand ? "candidates'" : "logits'");
  Args a{};
  a.S = S, a.lds = lds, a.T = T, a.nr = nr, a.write = 1, a.wr = *wr;
  a.wr.u = nullptr, a.wr.u2 = nullptr, a.wr.ldu = a.wr.ldu2 = 0;  // (the update: the call's sums)
  for (int i = 0; i < nr; i++) {
    a.r[i] = r[i];
    if (!r[i].rho || !r[i].w || (!r[i].y && !r[i].q) || (r[i].y && r[i].ldy % 8) ||
        (r[i].q && (!r[i].qs || r[i].ldq % 32 || r[i].ldq < H)))
      qlog::fail("wres", "ar step x read %d: logits, weight, an output, strides", i);
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(T), cfg.blockDim = dim3(NT), cfg.dynamicSmemBytes = 0, cfg.stream = s;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at, cfg.numAttrs = d.pdl ? 1 : 0;
  rdma_dev::RowsCall c = d.c;
  void* args[] = {&c, &a, &rx, &ldx, &rt};
  const void* fn = nr == 0 ? reinterpret_cast<const void*>(k_ar_wres_x<0>)
                   : nr == 1 ? reinterpret_cast<const void*>(k_ar_wres_x<1>)
                             : reinterpret_cast<const void*>(k_ar_wres_x<2>);
  CUDA_CHECK(cudaLaunchKernelExC(&cfg, fn, args));
}

}  // namespace PLUS_NS
