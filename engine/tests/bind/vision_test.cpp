// Test binding (vision_test: model/vision.cc would clash with a vision.o) for the vision tower (engine/src/model/
// vision.{h,cc}, kernels/vision): the tower on this GPU from a table of the vision tensors, an encode (the processor's
// fp32 CHW images → the output rows), the stage taps, the rope table, the staging copy and the put_rows hook; the split
// tower (split_*: P4818 vis_csplit's rank 0 and rank 1 column halves from a table placed for two ranks, both on this
// GPU, in two threads).
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <memory>
#include <tuple>
#include <vector>

#include "core/log.h"
#include "core/transport.h"
#include "core/weights.h"
#include "model/patches.h"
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

// the column split: rank 0's and rank 1's parts (Weights rank r of 2) of `table` on this GPU, each in a thread of its
// own with a stream of its own; their gathers meet at a host barrier and each copies its half into both ranks' rows
// (the engine's all_gather_rows moves the same bytes). Only the bits mean anything here (the two share one GPU).
std::unique_ptr<Weights> g_sw[2];
std::unique_ptr<Vision> g_sv[2];
cudaStream_t g_st[2] = {nullptr, nullptr};
struct Meet {
  std::mutex m;
  std::condition_variable cv;
  int n = 0, gen = 0;
  void wait() {
    std::unique_lock<std::mutex> l(m);
    const int g = gen;
    if (++n == 2) n = 0, gen++, cv.notify_all();
    else cv.wait(l, [&] { return gen != g; });
  }
} g_meet;
AgPiece g_pc[2];
void fake_gather(int r, const AgPiece* p, int np, int M) {
  TORCH_CHECK(np == 1, "fake gather: one piece");
  CUDA_CHECK(cudaStreamSynchronize(g_st[r]));
  g_pc[r] = *p;
  g_meet.wait();
  for (int d = 0; d < 2; d++)
    CUDA_CHECK(cudaMemcpy2DAsync(static_cast<char*>(g_pc[d].dst) + p->off + r * p->stride, size_t(p->dst_ld), p->src,
                                 size_t(p->src_ld), size_t(p->width), size_t(M), cudaMemcpyDeviceToDevice, g_st[r]));
  CUDA_CHECK(cudaStreamSynchronize(g_st[r]));
  g_meet.wait();
}
template <class F>
void both(F f) {  // f(r) in two threads
  std::exception_ptr e[2];
  std::thread t([&] {
    try { f(1); } catch (...) { e[1] = std::current_exception(); }
  });
  try { f(0); } catch (...) { e[0] = std::current_exception(); }
  t.join();
  for (auto& x : e)
    if (x) std::rethrow_exception(x);
}
void split_release() {
  g_sv[0].reset(), g_sv[1].reset(), g_sw[0].reset(), g_sw[1].reset();
  for (auto& s : g_st)
    if (s) cudaStreamDestroy(s), s = nullptr;
}
std::vector<int> split_init(const std::string& model_dir, const std::string& table, int stage_rows) {
  split_release();
  for (int r = 0; r < 2; r++) {
    CUDA_CHECK(cudaStreamCreateWithFlags(&g_st[r], cudaStreamNonBlocking));
    g_sw[r] = std::make_unique<Weights>(model_dir, table, r, 2);
    TORCH_CHECK(Vision::present(*g_sw[r]), "split table: no tower part on rank ", r);
  }
  both([&](int r) {
    CUDA_CHECK(cudaSetDevice(0));
    Vision::Init in;
    in.w = g_sw[r].get(), in.s = g_st[r], in.stage_rows = stage_rows, in.rank = r;
    in.gather = [r](const AgPiece* p, int np, int M) { fake_gather(r, p, np, M); };
    in.gather_async = [r](const AgPiece* p, int np, int M) { return fake_gather(r, p, np, M), 0; };
    in.join = [](int) {};
    g_sv[r] = std::make_unique<Vision>(in);
  });
  std::vector<int> v;
  for (int r = 0; r < 2; r++) v.insert(v.end(), {g_sv[r]->split(), int(g_sv[r]->has_out())});
  return v;
}
// images as encode() → (rank 0's out rows (a device copy), rank 0's ms, rank 1's ms — wall, concurrent on one GPU)
std::tuple<torch::Tensor, double, double> split_encode(std::vector<torch::Tensor> imgs, bool taps) {
  std::vector<VisImage> v;
  for (auto& t : imgs) v.push_back({t.data_ptr<float>(), int(t.size(1)), int(t.size(2))});
  double ms[2];
  both([&](int r) {
    CUDA_CHECK(cudaSetDevice(0));
    g_sv[r]->set_taps(taps);
    const auto t0 = std::chrono::steady_clock::now();
    g_sv[r]->encode(v);
    ms[r] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  });
  TORCH_CHECK(g_sv[1]->out_rows() == 0, "rank 1 holds output rows");
  auto out = torch::empty({g_sv[0]->out_rows(), vis::kOut}, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpy(out.data_ptr(), g_sv[0]->out(), out.numel() * 2, cudaMemcpyDeviceToDevice));
  return {out, ms[0], ms[1]};
}
std::vector<std::tuple<std::string, torch::Tensor>> split_taps(int r) {
  std::vector<std::tuple<std::string, torch::Tensor>> v;
  for (auto& [n, p] : g_sv[r]->taps()) {
    auto t = torch::empty({p.second[0], p.second[1]}, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
    CUDA_CHECK(cudaMemcpy(t.data_ptr(), p.first, t.numel() * 2, cudaMemcpyDeviceToDevice));
    v.push_back({n, t});
  }
  return v;
}
// the whole tower's encode, timed as split_encode (out rows, ms)
std::tuple<torch::Tensor, double> timed_encode(std::vector<torch::Tensor> imgs) {
  std::vector<VisImage> v;
  for (auto& t : imgs) v.push_back({t.data_ptr<float>(), int(t.size(1)), int(t.size(2))});
  g_v->set_taps(false);
  CUDA_CHECK(cudaStreamSynchronize(cur()));
  const auto t0 = std::chrono::steady_clock::now();
  g_v->encode(v);
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  auto out = torch::empty({g_v->out_rows(), vis::kOut}, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpy(out.data_ptr(), g_v->out(), out.numel() * 2, cudaMemcpyDeviceToDevice));
  return {out, ms};
}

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

void set_patch(const std::string& name, bool on) { patch::set(name, on); }

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init", &init);
  m.def("close", &release);
  m.def("encode", &encode);
  m.def("taps", &taps);
  m.def("rope_table", &rope_table);
  m.def("stage", &stage);
  m.def("put_rows", &put_rows);
  m.def("split_init", &split_init);
  m.def("split_close", &split_release);
  m.def("split_encode", &split_encode);
  m.def("split_taps", &split_taps);
  m.def("timed_encode", &timed_encode);
  m.def("set_patch", &set_patch);
}
