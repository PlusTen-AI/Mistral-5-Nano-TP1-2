// Test binding for the GDP core (engine/src/kernels/gdp/gdp.cu): weights from torch tensors, the merged projection row
// y [M, 9264] as input, state blobs and records as uint8 tensors [slots, bytes], one call per entry point.
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

#include "core/log.h"
#include "kernels/gdp/gdp.h"
#include "model/patches.h"

namespace {
using PLUS_NS::bf16;
namespace N = PLUS_NS;
N::GdpW W;
// the head count (12: TP2's rank; M5N_GDP_HEADS=24 at import: world 1's — every array and row at 24 heads, and shape()
// exported for test_delta's gdp_shape)
int g_h = N::kGdpH;
N::GdpShape shp() { return N::gdp_shape(g_h); }
torch::Tensor w_conv, w_A, w_dt, w_norm, w_L;  // owners of W's arrays (w_L: A_log, P4876 / P4877's policies)

struct Ptrs {  // device arrays for one call (graph-free tests: refilled per call)
  N::GdpState* st = nullptr;
  N::GdpState** sp = nullptr;
  N::GdpRec* rc = nullptr;
  N::GdpRec** rp = nullptr;
  N::GdpRec* pc = nullptr;
  N::GdpRec** pp = nullptr;
  int* seq = nullptr;
  int* np = nullptr;
  int* pos = nullptr;  // [rows] absolute positions (P2966's chunk grid)
  int cap = 0, pcap = 0;
  int* positions(const std::vector<int>& seq_start, const std::vector<int>& pos0, cudaStream_t s) {
    const int B = int(seq_start.size()) - 1, M = seq_start[B];
    if (pos0.empty()) return nullptr;
    TORCH_CHECK(pos0.size() == size_t(B), "pos0: one a sequence");
    if (M > pcap) {
      CUDA_CHECK(cudaDeviceSynchronize());
      cudaFree(pos);
      pcap = std::max(M, 8192);
      CUDA_CHECK(cudaMalloc(&pos, pcap * sizeof(int)));
    }
    std::vector<int> h(M);
    for (int b = 0; b < B; b++)
      for (int r = seq_start[b]; r < seq_start[b + 1]; r++) h[r] = pos0[b] + (r - seq_start[b]);
    CUDA_CHECK(cudaMemcpyAsync(pos, h.data(), M * sizeof(int), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaStreamSynchronize(s));  // (h is a host temporary)
    return pos;
  }
  void ensure(int n) {
    if (n <= cap) return;
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(st), cudaFree(sp), cudaFree(rc), cudaFree(rp), cudaFree(pc), cudaFree(pp), cudaFree(seq), cudaFree(np);
    cap = std::max(n, 64);
    CUDA_CHECK(cudaMalloc(&st, cap * sizeof(N::GdpState)));
    CUDA_CHECK(cudaMalloc(&sp, cap * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&rc, cap * sizeof(N::GdpRec)));
    CUDA_CHECK(cudaMalloc(&rp, cap * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&pc, cap * sizeof(N::GdpRec)));
    CUDA_CHECK(cudaMalloc(&pp, cap * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&seq, (cap + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&np, cap * sizeof(int)));
  }
} D;

uint8_t* row(const torch::Tensor& t, int i, int64_t bytes) {
  TORCH_CHECK(t.is_cuda() && t.dtype() == torch::kUInt8 && t.is_contiguous() && t.size(1) == bytes, "blob tensor");
  TORCH_CHECK(i >= 0 && i < t.size(0), "slot ", i);
  return t.data_ptr<uint8_t>() + size_t(i) * bytes;
}
int64_t sbytes() { return int64_t(N::gdp_state_bytes(g_h)); }
int64_t rbytes() { return int64_t(N::gdp_rec_bytes()); }

void put_states(const torch::Tensor& blobs, const std::vector<int>& idx, N::GdpState* dst, N::GdpState** ptrs,
                cudaStream_t s) {
  const int n = int(idx.size());
  std::vector<N::GdpState> h(n);
  std::vector<N::GdpState*> p(n);
  for (int i = 0; i < n; i++) h[i] = N::gdp_state_at(row(blobs, idx[i], sbytes()), g_h), p[i] = dst + i;
  CUDA_CHECK(cudaMemcpyAsync(dst, h.data(), n * sizeof(h[0]), cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(ptrs, p.data(), n * sizeof(void*), cudaMemcpyHostToDevice, s));
}
void put_recs(const torch::Tensor& rec, const std::vector<int>& idx, N::GdpRec* dst, N::GdpRec** ptrs,
              cudaStream_t s) {
  const int n = int(idx.size());
  std::vector<N::GdpRec> h(n);
  std::vector<N::GdpRec*> p(n);
  for (int i = 0; i < n; i++) h[i] = N::gdp_rec_at(row(rec, idx[i], rbytes())), p[i] = dst + i;
  CUDA_CHECK(cudaMemcpyAsync(dst, h.data(), n * sizeof(h[0]), cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(ptrs, p.data(), n * sizeof(void*), cudaMemcpyHostToDevice, s));
}
N::GdpIn make_in(const torch::Tensor& y) {
  TORCH_CHECK(y.is_cuda() && y.dtype() == torch::kBFloat16 && y.stride(1) == 1 && y.size(1) == shp().n &&
                  (y.stride(0) * 2) % 16 == 0,
              "y: bf16 [M, the shape's n] row-major");
  return N::gdp_in(reinterpret_cast<const bf16*>(y.data_ptr()), y.stride(0), g_h);
}
bf16* B16(const torch::Tensor& t) {
  TORCH_CHECK(t.is_cuda() && t.dtype() == torch::kBFloat16 && t.is_contiguous() && t.size(1) == shp().core, "core");
  return reinterpret_cast<bf16*>(t.data_ptr());
}

// conv_w [8448,4] bf16, A_log [12] f32, dt_bias [12] f32, norm_w [768] bf16 (device); A = −exp(A_log) on the host like
// gdp_upload
void set_weights(torch::Tensor conv_w, torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor norm_w) {
  w_conv = conv_w.contiguous(), w_dt = dt_bias.to(torch::kFloat32).contiguous(), w_norm = norm_w.contiguous();
  TORCH_CHECK(w_conv.dtype() == torch::kBFloat16 && w_conv.numel() == shp().qkv * 4, "conv_w");
  TORCH_CHECK(w_norm.dtype() == torch::kBFloat16 && w_norm.numel() == shp().core, "norm_w");
  auto al = A_log.to(torch::kCPU, torch::kFloat32).contiguous();
  auto a = torch::empty_like(al);
  for (int i = 0; i < al.numel(); i++) a.data_ptr<float>()[i] = -std::exp(al.data_ptr<float>()[i]);
  w_A = a.to(conv_w.device());
  w_L = al.to(conv_w.device());
  W.conv_w = reinterpret_cast<const bf16*>(w_conv.data_ptr());
  W.A = w_A.data_ptr<float>(), W.dt_bias = w_dt.data_ptr<float>(), W.A_log = w_L.data_ptr<float>();
  W.norm_w = reinterpret_cast<const bf16*>(w_norm.data_ptr());
  W.heads = g_h;
}

// kind 0 dec, 1 prefill; blobs [N, state_bytes] uint8; sequence b uses slot slots[b]; seq_start host [B+1]; pos0: each
// sequence's absolute first position (empty: 0 — the chunk grid of P2966 from the call's first row)
void run(int kind, torch::Tensor y, torch::Tensor blobs, std::vector<int> slots, std::vector<int> seq_start,
         torch::Tensor core, c10::optional<torch::Tensor> o, std::vector<int> pos0) {
  const int B = int(slots.size()), M = int(y.size(0));
  TORCH_CHECK(seq_start.size() == size_t(B + 1) && seq_start[B] == M && core.size(0) == M, "seq_start / core");
  auto s = at::cuda::getCurrentCUDAStream().stream();
  D.ensure(B + 1);
  put_states(blobs, slots, D.st, D.sp, s);
  CUDA_CHECK(cudaMemcpyAsync(D.seq, seq_start.data(), (B + 1) * sizeof(int), cudaMemcpyHostToDevice, s));
  const int* pos = D.positions(seq_start, pos0, s);
  N::gdp_forward(kind ? N::GdpKind::prefill : N::GdpKind::dec, W, make_in(y), B16(core), D.sp, D.seq, B, M, s,
                 o ? B16(*o) : nullptr, pos);
  CUDA_CHECK(cudaStreamSynchronize(s));
}

// µs of a prefill call (gdp_forward, the patch switches as set): `iters` calls after 2 warm-up calls between CUDA events
// (the states advance call to call; random rows keep them bounded)
double bench(torch::Tensor y, torch::Tensor blobs, std::vector<int> slots, std::vector<int> seq_start,
             torch::Tensor core, int iters) {
  const int B = int(slots.size()), M = int(y.size(0));
  TORCH_CHECK(seq_start.size() == size_t(B + 1) && seq_start[B] == M && core.size(0) == M && iters > 0, "bench");
  auto s = at::cuda::getCurrentCUDAStream().stream();
  D.ensure(B + 1);
  put_states(blobs, slots, D.st, D.sp, s);
  CUDA_CHECK(cudaMemcpyAsync(D.seq, seq_start.data(), (B + 1) * sizeof(int), cudaMemcpyHostToDevice, s));
  const N::GdpIn in = make_in(y);
  auto call = [&] { N::gdp_forward(N::GdpKind::prefill, W, in, B16(core), D.sp, D.seq, B, M, s); };
  call(), call();
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  CUDA_CHECK(cudaEventRecord(e0, s));
  for (int i = 0; i < iters; i++) call();
  CUDA_CHECK(cudaEventRecord(e1, s));
  CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  cudaEventDestroy(e0), cudaEventDestroy(e1);
  return double(ms) * 1e3 / iters;
}

// gdp_verify: sequence b uses state slot slots[b], writes record row new_idx[b], first applies npend[b] rows of record
// row pend_idx[b]
void verify(torch::Tensor y, torch::Tensor blobs, torch::Tensor rec, std::vector<int> slots, std::vector<int> new_idx,
            std::vector<int> pend_idx, std::vector<int> npend, std::vector<int> seq_start, torch::Tensor core) {
  const int B = int(slots.size()), M = int(y.size(0));
  TORCH_CHECK(seq_start.size() == size_t(B + 1) && seq_start[B] == M && new_idx.size() == size_t(B) &&
                  pend_idx.size() == size_t(B) && npend.size() == size_t(B) && core.size(0) == M,
              "seq_start / idx");
  auto s = at::cuda::getCurrentCUDAStream().stream();
  D.ensure(B + 1);
  put_states(blobs, slots, D.st, D.sp, s);
  put_recs(rec, new_idx, D.rc, D.rp, s);
  put_recs(rec, pend_idx, D.pc, D.pp, s);
  CUDA_CHECK(cudaMemcpyAsync(D.seq, seq_start.data(), (B + 1) * sizeof(int), cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(D.np, npend.data(), B * sizeof(int), cudaMemcpyHostToDevice, s));
  N::gdp_verify(W, make_in(y), B16(core), D.sp, D.rp, D.pp, D.np, D.seq, B, M, s);
  CUDA_CHECK(cudaStreamSynchronize(s));
}

// gdp_commit over L·B pairs: pair p uses state slot st_idx[p], record row rec_idx[p], n[p % B] rows
void commit(torch::Tensor blobs, torch::Tensor rec, std::vector<int> st_idx, std::vector<int> rec_idx,
            std::vector<int> n) {
  const int B = int(n.size()), P = int(st_idx.size());
  TORCH_CHECK(B > 0 && P % B == 0 && rec_idx.size() == size_t(P), "commit");
  auto s = at::cuda::getCurrentCUDAStream().stream();
  D.ensure(P);
  put_states(blobs, st_idx, D.st, D.sp, s);
  put_recs(rec, rec_idx, D.rc, D.rp, s);
  CUDA_CHECK(cudaMemcpyAsync(D.np, n.data(), B * sizeof(int), cudaMemcpyHostToDevice, s));
  N::gdp_commit(D.sp, D.rp, D.np, P / B, B, s);
  CUDA_CHECK(cudaStreamSynchronize(s));
}

// the gate forms elementwise (kernels/gdp gdp_test_gates): x, dtb, alog [n] fp32, b [3n] fp32 → (eg [n], beta [n])
std::vector<torch::Tensor> gates(torch::Tensor x, torch::Tensor dtb, torch::Tensor alog, torch::Tensor b, int form) {
  const int n = int(x.numel());
  for (auto* t : {&x, &dtb, &alog, &b})
    TORCH_CHECK(t->is_cuda() && t->is_contiguous() && t->scalar_type() == torch::kFloat32, "gates: fp32 cuda tensors");
  TORCH_CHECK(dtb.numel() == n && alog.numel() == n && b.numel() == 3 * n, "gates: shapes");
  auto eg = torch::zeros_like(x), be = torch::zeros_like(x);
  N::gdp_test_gates(x.data_ptr<float>(), dtb.data_ptr<float>(), alog.data_ptr<float>(), b.data_ptr<float>(), n, form,
                    eg.data_ptr<float>(), be.data_ptr<float>(), at::cuda::getCurrentCUDAStream().stream());
  CUDA_CHECK(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream().stream()));
  return {eg, be};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  if (const char* e = std::getenv("M5N_GDP_HEADS"); e && std::atoi(e) == N::kGdpHeads) {
    g_h = N::kGdpHeads, W.heads = g_h;
    m.def("shape", [] {
      const N::GdpShape d = shp();
      py::dict r;
      r["H"] = d.h, r["QKV"] = d.qkv, r["Z0"] = d.z0, r["D0"] = d.d0, r["B0"] = d.b0, r["N"] = d.n;
      r["LB"] = -INFINITY, r["REC_ROWS"] = N::kGdpRecRows, r["REC_ROW"] = int64_t(d.rec_row);
      return r;
    });
  }
  m.def("state_bytes", &sbytes);
  m.def("rec_bytes", &rbytes);
  m.def("set_weights", &set_weights);
  m.def("run", &run, py::arg("kind"), py::arg("y"), py::arg("blobs"), py::arg("slots"), py::arg("seq_start"),
        py::arg("core"), py::arg("o") = py::none(), py::arg("pos0") = std::vector<int>{});
  m.def("verify", &verify);
  m.def("commit", &commit);
  m.def("set_patch", [](const std::string& n, bool on) { N::patch::set(n, on); });
  m.def("patch_on", [](const std::string& n) { return N::patch::on(n); });
  m.def("bench", &bench);
  m.def("gates", &gates);
  m.def("dec_forms", [] { return std::vector<std::string>{"gdp_dec_cake", "gdp_pf_safe"}; });
}
