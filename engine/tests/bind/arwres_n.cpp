// Test binding for test_arwres_n.py (P4946 ar_wres / P4947 ar_lnorm / P4816's FFN region at Mistral 5 Nano's widths,
// TP2): the fused all-reduce + boundary step (common kernels/wres wres_ar_step; kernels/wres/wres_x.h wres_ar_step_x
// with P4804's rx rows or P4816's latent rows after U's, wres_ar_step_u / wres_step_u for P4816's FFN region) and the
// fused all-reduce + latent norm (kernels/moe moe_ar_latent_norm) against the all-reduce
// (Comm::all_reduce_bf16) followed by wres_step / moe_latent_norm, on both ranks; µs a call back-to-back. Calls on
// torch's current stream. (Mirrors common tests/bind/arwres.cpp; Nano's wres.cu is the H 3072 build.)
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <memory>
#include <vector>

#include "core/comm.h"
#include "kernels/comm/rdma_ar.h"
#include "kernels/moe/moe.h"
#include "kernels/wres/wres.h"
#include "kernels/wres/wres_x.h"
#include "model/patches.h"

namespace {
namespace P = PLUS_NS;
std::unique_ptr<P::Comm> C;
cudaEvent_t E0, E1;
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
void init(int rank, const std::string& ip, int port) {
  C = std::make_unique<P::Comm>(rank, ip, port);
  CUDA_CHECK(cudaEventCreate(&E0));
  CUDA_CHECK(cudaEventCreate(&E1));
}
void close_all() {
  CUDA_CHECK(cudaDeviceSynchronize());
  C.reset();
}
void set_patch(const std::string& n, bool on) { P::patch::set(n, on); }
void tune_rows(int kb) { C->rdma_ar()->tune_rows(kb); }
int hidden() { return P::wres_hidden(); }
P::bf16* bp(const torch::Tensor& t) { return reinterpret_cast<P::bf16*>(t.data_ptr()); }

// one boundary: UB [M·(H + lx)] (this rank's partial: U [M][H] then the rx rows [M][lx], summed in place), S [M][3·H],
// logits lg fp32 [3 (rho0) | 3 (rho1) | 3 (omega) | 3 (kappa)], norm weights w0 / w1 bf16 [H]; read 0 → y0 bf16 [M][H]
// (+ its MXFP8 bytes q0 [M][H] / qs0 [M][H / 32] when q is set), read 1 (nr 2) → q1 / qs1 alone (the engine's DSA
// mixer read: wr.* writes A's bf16 and AQ's bytes, or the FFN read's bytes alone)
struct Case {
  P::WresWrite w;
  P::WresRead r[2];
  int nr, M, lx;
  P::bf16 *U, *S;
  P::WresRoute ro;  // P4948 (ids null: none)
};
Case mk(torch::Tensor UB, int M, int lx, torch::Tensor S, torch::Tensor lg, torch::Tensor w0, torch::Tensor w1,
        torch::Tensor y0, torch::Tensor q0, torch::Tensor qs0, torch::Tensor q1, torch::Tensor qs1, int nr, bool q) {
  Case c{};
  const int H = P::wres_hidden();
  c.M = M, c.lx = lx, c.nr = nr, c.U = bp(UB), c.S = bp(S);
  const float* l = lg.data_ptr<float>();
  c.w.omega = l + 6, c.w.kappa = l + 9, c.w.max_forget = 0.1f;
  c.w.u = c.U, c.w.ldu = H;
  c.r[0].rho = l, c.r[0].w = bp(w0), c.r[0].y = bp(y0), c.r[0].ldy = H, c.r[0].eps = 1e-5f;
  if (q) c.r[0].q = q0.data_ptr<uint8_t>(), c.r[0].qs = qs0.data_ptr<uint8_t>(), c.r[0].ldq = H;
  c.r[1].rho = l + 3, c.r[1].w = bp(w1), c.r[1].eps = 1e-5f;
  c.r[1].q = q1.data_ptr<uint8_t>(), c.r[1].qs = qs1.data_ptr<uint8_t>(), c.r[1].ldq = H;
  return c;
}
void ref_call(const Case& c, cudaStream_t s) {  // the base: one all-reduce of [U | rx], then wres_step on U (+ moe.route.x)
  const int H = P::wres_hidden();
  C->all_reduce_bf16(c.U, size_t(c.M) * (H + c.lx), s);
  P::wres_step(c.S, 3 * H, c.M, nullptr, 0, &c.w, c.r, c.nr, s);
  if (c.ro.ids) {
    const P::bf16* rx = c.U + size_t(c.M) * H;
    if (c.ro.cand) P::moe_route_crx(rx, c.lx, c.ro.bias, c.M, c.ro.ids, c.ro.w, s);
    else P::moe_route_rx(rx, c.lx, c.ro.bias, c.M, c.ro.ids, c.ro.w, s);
  }
}
bool fused_call(const Case& c, cudaStream_t s) {
  const int H = P::wres_hidden();
  if (!c.lx)
    return C->ar_rows(c.U, c.M, H, H, s, [&](const P::ArRowsDesc& d, cudaStream_t x) {
      P::wres_ar_step(d, 0, c.S, 3 * H, &c.w, c.r, c.nr, x);
    });
  P::bf16* rx = c.U + size_t(c.M) * H;
  return C->ar_rows(c.U, c.M, H + c.lx, H + c.lx, s, [&](const P::ArRowsDesc& d, cudaStream_t x) {
    P::wres_ar_step_x(d, rx, c.lx, c.S, 3 * H, &c.w, c.r, c.nr, x, c.ro.ids ? &c.ro : nullptr);
  });
}
// fused 0: the reference; 1: the fused call (false when it would not take the fused path — nothing issued)
bool step(torch::Tensor UB, int M, int lx, torch::Tensor S, torch::Tensor lg, torch::Tensor w0, torch::Tensor w1,
          torch::Tensor y0, torch::Tensor q0, torch::Tensor qs0, torch::Tensor q1, torch::Tensor qs1, int nr, bool q,
          bool fused, torch::Tensor bias, torch::Tensor ids, torch::Tensor w) {
  Case c = mk(UB, M, lx, S, lg, w0, w1, y0, q0, qs0, q1, qs1, nr, q);
  if (bias.numel()) {  // P4948: the route of the summed rx rows (lx: kRxW the logits' form, kRcW the candidates')
    TORCH_CHECK(lx == P::kRxW || lx == P::kRcW, "route: rx width");
    c.ro.bias = bias.data_ptr<float>(), c.ro.ids = ids.data_ptr<int>(), c.ro.w = w.data_ptr<float>();
    c.ro.cand = lx == P::kRcW;
  }
  if (!fused) return ref_call(c, cur()), true;
  return fused_call(c, cur());
}
// this rank's rx part of UB (after U's M rows): moe_rx_pack (lx kRxW) or moe_cand_pack (kRcW) of its logits rl fp32
// [M][256] and latent half z bf16 [M][384] — the engine's moe.pack
void rx_part(torch::Tensor UB, int M, int lx, torch::Tensor rl, torch::Tensor z, torch::Tensor bias, int rank) {
  P::bf16* rx = bp(UB) + size_t(M) * P::wres_hidden();
  const P::bf16* zp = bp(z);
  if (lx == P::kRxW) P::moe_rx_pack(rl.data_ptr<float>(), 256, zp, 384, rank, M, rx, lx, cur());
  else P::moe_cand_pack(rl.data_ptr<float>(), 256, bias.data_ptr<float>(), zp, 384, rank, M, rx, lx, cur());
}
// P4947: SF [M][ld] (shared ‖ latent at lat0), the norm weight lw bf16 [768] → RN [M][768]
void lat_ref(torch::Tensor SF, int lat0, torch::Tensor lw, torch::Tensor RN, cudaStream_t s) {
  const int M = int(SF.size(0)), ld = int(SF.size(1));
  C->all_reduce_bf16(bp(SF), size_t(M) * ld, s);
  P::moe_latent_norm(bp(SF) + lat0, ld, bp(lw), M, bp(RN), 768, s);
}
bool lat_fused(torch::Tensor SF, int lat0, torch::Tensor lw, torch::Tensor RN, cudaStream_t s) {
  const int M = int(SF.size(0)), ld = int(SF.size(1));
  P::bf16* rn = bp(RN);
  const P::bf16* w = bp(lw);
  return C->ar_rows(bp(SF), M, ld, ld, s, [&](const P::ArRowsDesc& d, cudaStream_t x) {
    P::moe_ar_latent_norm(d, lat0, w, rn, 768, x);
  });
}
bool lat_step(torch::Tensor SF, int lat0, torch::Tensor lw, torch::Tensor RN, bool fused) {
  if (!fused) return lat_ref(SF, lat0, lw, RN, cur()), true;
  return lat_fused(SF, lat0, lw, RN, cur());
}
// P4816 moe_lat_mix: an MoE block's FFN region (layer.cc ar.lat / wr.ffn in its steps) — R [M·2H]: the shared w2's
// partial rows [M][H] then the latent up's halves [2][M][H/2] (this rank's half its values, the peer's −0.0 as the
// latent norm leaves it). mode 0: the base's form — the region's all-reduce, the whole up assembled from the halves
// into RT [M][H] (two strided copies: the base's moe.up output), wres_step(u = RT, u2 = the shared rows); 1: the
// region's all-reduce then wres_step_u (the engine's unfused form); 2: wres_ar_step_u (fused; false when off the fused
// path — nothing issued). The case's read outputs as step's
struct UCase {
  Case c;
  P::bf16 *R, *RT;
};
UCase umk(torch::Tensor R, torch::Tensor RT, int M, torch::Tensor S, torch::Tensor lg, torch::Tensor w0,
          torch::Tensor w1, torch::Tensor y0, torch::Tensor q0, torch::Tensor qs0, torch::Tensor q1, torch::Tensor qs1,
          int nr, bool q) {
  UCase u;
  u.c = mk(R, M, 0, S, lg, w0, w1, y0, q0, qs0, q1, qs1, nr, q);
  u.R = bp(R), u.RT = bp(RT);
  return u;
}
bool u_call(const UCase& u, int mode, cudaStream_t s) {
  const int H = P::wres_hidden(), M = u.c.M, Hh = H / 2;
  P::bf16* up = u.R + size_t(M) * H;
  if (mode == 2)
    return C->ar_rows(u.R, M, 2 * H, H + Hh, s, [&](const P::ArRowsDesc& d, cudaStream_t x) {
      P::wres_ar_step_u(d, up, u.c.S, 3 * H, &u.c.w, u.c.r, u.c.nr, x);
    });
  C->all_reduce_bf16(u.R, size_t(M) * 2 * H, s);
  if (mode == 1) {
    P::wres_step_u(u.c.S, 3 * H, M, u.R, up, &u.c.w, u.c.r, u.c.nr, s);
    return true;
  }
  for (int h = 0; h < 2; h++)
    CUDA_CHECK(cudaMemcpy2DAsync(u.RT + h * Hh, size_t(H) * 2, up + size_t(h) * M * Hh, size_t(Hh) * 2, size_t(Hh) * 2,
                                 size_t(M), cudaMemcpyDeviceToDevice, s));
  P::WresWrite w = u.c.w;
  w.u = u.RT, w.ldu = H, w.u2 = u.R, w.ldu2 = H;
  P::wres_step(u.c.S, 3 * H, M, nullptr, 0, &w, u.c.r, u.c.nr, s);
  return true;
}
bool u_step(torch::Tensor R, torch::Tensor RT, int M, torch::Tensor S, torch::Tensor lg, torch::Tensor w0,
            torch::Tensor w1, torch::Tensor y0, torch::Tensor q0, torch::Tensor qs0, torch::Tensor q1,
            torch::Tensor qs1, int nr, bool q, int mode) {
  TORCH_CHECK(R.numel() == int64_t(M) * 2 * P::wres_hidden() && RT.numel() == int64_t(M) * P::wres_hidden());
  return u_call(umk(R, RT, M, S, lg, w0, w1, y0, q0, qs0, q1, qs1, nr, q), mode, cur());
}
// µs a call as timed() (mode as u_step's; 0 and 1 both the all-reduce + one step — 0 with the copies)
std::vector<double> u_timed(torch::Tensor R, torch::Tensor RT, int M, torch::Tensor S, torch::Tensor lg,
                            torch::Tensor w0, torch::Tensor w1, torch::Tensor y0, torch::Tensor q0, torch::Tensor qs0,
                            torch::Tensor q1, torch::Tensor qs1, int nr, int mode, int iters, int reps) {
  const UCase u = umk(R, RT, M, S, lg, w0, w1, y0, q0, qs0, q1, qs1, nr, true);
  const cudaStream_t s = cur();
  std::vector<double> ts;
  for (int rep = 0; rep < reps + 1; rep++) {
    C->barrier(s);
    CUDA_CHECK(cudaEventRecord(E0, s));
    for (int i = 0; i < iters; i++) TORCH_CHECK(u_call(u, mode, s), "not on the fused path");
    CUDA_CHECK(cudaEventRecord(E1, s));
    CUDA_CHECK(cudaEventSynchronize(E1));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, E0, E1));
    if (rep) ts.push_back(ms * 1000.0 / iters);
  }
  std::sort(ts.begin(), ts.end());
  return {ts[ts.size() / 2], ts.front()};
}
// µs a call (median, min of reps after one warm rep), back-to-back calls; what 0: the boundary (step's case), 1: the latent
std::vector<double> timed(int what, torch::Tensor UB, int M, int lx, torch::Tensor S, torch::Tensor lg, torch::Tensor w0,
                          torch::Tensor w1, torch::Tensor y0, torch::Tensor q0, torch::Tensor qs0, torch::Tensor q1,
                          torch::Tensor qs1, int nr, bool fused, int iters, int reps, int lat0, torch::Tensor bias,
                          torch::Tensor ids, torch::Tensor w) {
  Case c = mk(UB, M, lx, S, lg, w0, w1, y0, q0, qs0, q1, qs1, nr, true);
  if (bias.numel()) {  // (P4948's route)
    c.ro.bias = bias.data_ptr<float>(), c.ro.ids = ids.data_ptr<int>(), c.ro.w = w.data_ptr<float>();
    c.ro.cand = lx == P::kRcW;
  }
  const cudaStream_t s = cur();
  std::vector<double> ts;
  for (int rep = 0; rep < reps + 1; rep++) {
    C->barrier(s);
    CUDA_CHECK(cudaEventRecord(E0, s));
    for (int i = 0; i < iters; i++) {
      if (what == 0) {
        if (fused) {
          TORCH_CHECK(fused_call(c, s), "not on the fused path");
        } else {
          ref_call(c, s);
        }
      } else {  // (UB as SF [M][ld], w0's first 768 as the norm weight, y0 as RN)
        const int ld = int(UB.numel() / M);
        torch::Tensor SF = UB.view({M, ld});
        if (fused) {
          TORCH_CHECK(lat_fused(SF, lat0, w0, y0, s), "not on the fused path");
        } else {
          lat_ref(SF, lat0, w0, y0, s);
        }
      }
    }
    CUDA_CHECK(cudaEventRecord(E1, s));
    CUDA_CHECK(cudaEventSynchronize(E1));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, E0, E1));
    if (rep) ts.push_back(ms * 1000.0 / iters);
  }
  std::sort(ts.begin(), ts.end());
  return {ts[ts.size() / 2], ts.front()};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init", &init);
  m.def("close", &close_all);
  m.def("set_patch", &set_patch);
  m.def("tune_rows", &tune_rows);
  m.def("hidden", &hidden);
  m.def("step", &step);
  m.def("lat_step", &lat_step);
  m.def("rx_part", &rx_part);
  m.def("timed", &timed);
  m.def("u_step", &u_step);
  m.def("u_timed", &u_timed);
}
