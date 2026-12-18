// mtp_test.cpp — tests/test_mtp.py: the MTP drafter (model/mtp.{h,cc}, kernels/mtp) on the checkpoint's `mtp_*`
// weights, both TP2 ranks on one GPU (GLM-5.3-Flash's pair form): two Mtp objects (rank 0 / 1 slices), two threads that
// take turns (one runs host code at a time); a collective is done by the second rank to reach it: an all-reduce =
// bf16(a + b) into both buffers (the bf16 all-reduce's one rounding of the two partials), a row gather = both parts into
// both destinations (the bytes the RDMA transport leaves). Eager (no graphs).
#include <torch/extension.h>

#include <cuda_runtime.h>

#include <cmath>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "core/cache.h"
#include "core/log.h"
#include "core/program.h"
#include "core/spec.h"
#include "core/weights.h"
#include "kernels/linear/linear.h"
#include "kernels/misc/misc.h"
#include "model/mtp.h"
#include "model/patches.h"

using namespace PLUS_NS;

namespace {

constexpr int kV = 262144, kVH = 131072, kH = kMtpHidden;

// ---- two ranks on one GPU: turns + collectives --------------------------------------------------------------------
struct Hub {
  std::mutex m;
  std::condition_variable cv;
  int turn = 0;
  bool done[2] = {false, false};
  struct Post {
    int kind = 0;  // 1 all-reduce bf16, 2 gather rows
    bf16* buf = nullptr;
    size_t n = 0;
    std::vector<AgPiece> p;
    int M = 0;
    cudaStream_t s = nullptr;
  } post[2];
  bool posted[2] = {false, false};
  cudaEvent_t ev[2], fin[2];
  bf16* tmp = nullptr;
  size_t tmp_n = 0;
  Hub() {
    for (int r = 0; r < 2; r++) {
      CUDA_CHECK(cudaEventCreateWithFlags(&ev[r], cudaEventDisableTiming));
      CUDA_CHECK(cudaEventCreateWithFlags(&fin[r], cudaEventDisableTiming));
    }
    tmp_n = size_t(1024) * kH;
    CUDA_CHECK(cudaMalloc(&tmp, tmp_n * 2));
  }
  ~Hub() {
    cudaFree(tmp);
    for (int r = 0; r < 2; r++) cudaEventDestroy(ev[r]), cudaEventDestroy(fin[r]);
  }
  void reset() {
    std::lock_guard<std::mutex> l(m);
    turn = 0, done[0] = done[1] = false, posted[0] = posted[1] = false;
  }
  void start(int r) {
    std::unique_lock<std::mutex> l(m);
    cv.wait(l, [&] { return turn == r; });
  }
  void finish(int r) {
    std::lock_guard<std::mutex> l(m);
    done[r] = true, turn = 1 - r;
    cv.notify_all();
  }
  void run(int r) {  // the second arriver: both posts present
    const int o = 1 - r;
    Post &a = post[r], &b = post[o];
    if (a.kind != b.kind || a.n != b.n || a.M != b.M || a.p.size() != b.p.size())
      qlog::fail("hub", "mismatched collectives (kind %d/%d, n %zu/%zu, M %d/%d)", a.kind, b.kind, a.n, b.n, a.M, b.M);
    cudaStream_t s = a.s;
    CUDA_CHECK(cudaStreamWaitEvent(s, ev[o], 0));
    if (a.kind == 1) {
      if (a.n > tmp_n) qlog::fail("hub", "all-reduce of %zu > %zu", a.n, tmp_n);
      const Post& p0 = r == 0 ? a : b;  // rank order: bf16(p0 + p1)
      const Post& p1 = r == 0 ? b : a;
      add_bf16(p0.buf, p1.buf, a.n, tmp, s);
      CUDA_CHECK(cudaMemcpyAsync(a.buf, tmp, a.n * 2, cudaMemcpyDeviceToDevice, s));
      CUDA_CHECK(cudaMemcpyAsync(b.buf, tmp, a.n * 2, cudaMemcpyDeviceToDevice, s));
    } else {
      const Post* P[2] = {r == 0 ? &a : &b, r == 0 ? &b : &a};  // by rank
      for (size_t i = 0; i < a.p.size(); i++)
        for (int d = 0; d < 2; d++)
          for (int q = 0; q < 2; q++) {
            const AgPiece &pd = P[d]->p[i], &pq = P[q]->p[i];
            CUDA_CHECK(cudaMemcpy2DAsync(static_cast<uint8_t*>(pd.dst) + pd.off + q * pd.stride, pd.dst_ld, pq.src,
                                         pq.src_ld, pq.width, a.M, cudaMemcpyDeviceToDevice, s));
          }
    }
    CUDA_CHECK(cudaEventRecord(fin[r], s));
    CUDA_CHECK(cudaStreamWaitEvent(b.s, fin[r], 0));
  }
  void coll(int r, Post p) {
    std::unique_lock<std::mutex> l(m);
    const int o = 1 - r;
    CUDA_CHECK(cudaEventRecord(ev[r], p.s));
    post[r] = std::move(p), posted[r] = true;
    if (!posted[o]) {
      if (done[o]) qlog::fail("hub", "rank %d: collective after the peer finished", r);
      turn = o;
      cv.notify_all();
      cv.wait(l, [&] { return !posted[r] && turn == r; });
      return;
    }
    run(r);
    posted[0] = posted[1] = false;
    turn = o;
    cv.notify_all();
    cv.wait(l, [&] { return turn == r; });
  }
};

class PairComm final : public PComm {
 public:
  PairComm(Hub* h, int r) : h_(h), r_(r) {}
  int rank() const override { return r_; }
  int world() const override { return 2; }
  int all_reduce(void* buf, size_t n, bool f32, cudaStream_t s, bool) override {
    if (f32) qlog::fail("pair", "fp32 all-reduce not used by the drafter");
    Hub::Post p;
    p.kind = 1, p.buf = static_cast<bf16*>(buf), p.n = n, p.s = s;
    h_->coll(r_, std::move(p));
    return -1;
  }
  int reduce_scatter(bf16*, size_t, cudaStream_t, bool) override { qlog::fail("pair", "reduce_scatter"); }
  int gather_rows(const AgPiece* pc, int np, int M, cudaStream_t s, bool) override {
    Hub::Post p;
    p.kind = 2, p.p.assign(pc, pc + np), p.M = M, p.s = s;
    h_->coll(r_, std::move(p));
    return -1;
  }
  void join(int, cudaStream_t) override {}

 private:
  Hub* h_;
  int r_;
};

// ---- one rank ---------------------------------------------------------------------------------------------------------
struct Rank {
  int r = 0;
  cudaStream_t s = nullptr;
  std::unique_ptr<Weights> W;
  bf16* embed = nullptr;
  Lin head;
  std::unique_ptr<PComm> pc;
  std::unique_ptr<Caches> cache;
  std::unique_ptr<Mtp> mtp;
  std::unique_ptr<Spec> spec;
  ~Rank() {
    mtp.reset();
    spec.reset();
    cache.reset();
    lin_free(head);
    if (embed) cudaFree(embed);
    if (s) cudaStreamDestroy(s);
  }
};

std::unique_ptr<Hub> g_hub;
std::vector<std::unique_ptr<Rank>> g_r;
constexpr int kND = kMtpMaxDraft;

void setup(const std::string& model, const std::string& table, int slots, long max_pos) {
  g_r.clear();
  g_hub = std::make_unique<Hub>();
  for (int r = 0; r < 2; r++) {
    auto R = std::make_unique<Rank>();
    R->r = r;
    CUDA_CHECK(cudaStreamCreateWithFlags(&R->s, cudaStreamNonBlocking));
    R->W = std::make_unique<Weights>(model, table, r);
    std::vector<int64_t> sh;
    auto e = R->W->slice("tok_embeddings.weight", &sh);
    if (sh.size() != 2 || sh[0] != kVH || sh[1] != kH) qlog::fail("mtp-test", "embed slice");
    CUDA_CHECK(cudaMalloc(&R->embed, e.size()));
    CUDA_CHECK(cudaMemcpy(R->embed, e.data(), e.size(), cudaMemcpyHostToDevice));
    R->head = lin_upload(*R->W, {"output.weight"});
    R->pc = std::make_unique<PairComm>(g_hub.get(), r);
    MtpCfg c;
    c.rank = r, c.tp = 2, c.slots = slots, c.max_pos = max_pos, c.slack = 256, c.ndraft = kND;
    c.head = kMtpHeadNvfp4, c.t_all = true, c.graphs = false;
    MtpShared m;
    m.embed = R->embed, m.vocab_off = r * kVH, m.vocab_rows = kVH, m.vocab = kV, m.head = &R->head;
    m.comm = R->pc.get(), m.s = R->s;
    R->mtp = std::make_unique<Mtp>(c, m);
    R->cache = std::make_unique<Caches>(slots, max_pos, 256, nullptr, r, 2);
    R->mtp->declare(*R->cache);
    R->cache->ready(R->s);
    R->mtp->bind(*R->cache);
    R->mtp->upload(*R->W);
    R->mtp->t_eager(true);
    R->spec = std::make_unique<Spec>(slots, 128, kND, kV, R->s, 2);
    qlog::info("mtp-test", "rank %d ready: drafter %.2f GiB weights, %.0f MiB work", r,
               double(R->mtp->weight_bytes()) / (1 << 30), double(R->mtp->work_bytes()) / (1 << 20));
    g_r.push_back(std::move(R));
  }
  CUDA_CHECK(cudaDeviceSynchronize());
}

void close_all() {
  CUDA_CHECK(cudaDeviceSynchronize());
  g_r.clear();
  g_hub.reset();
}

torch::Tensor dev_copy(const void* p, size_t bytes, std::vector<int64_t> shape, torch::Dtype dt, cudaStream_t s) {
  auto t = torch::empty(shape, torch::TensorOptions().dtype(dt).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpyAsync(t.data_ptr(), p, bytes, cudaMemcpyDeviceToDevice, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  return t;
}

// The reference's rounds (tools/ref/m5n_ref.py run(): draft_round): round 0 — the prompt's rows 0 … T − 1 (hidden hp
// [T][3072], next[i] the token after row i, the last −1: held) fed, then the drafts at q.pos = T, q.last = gen[0];
// round i ≥ 1 — one new row at position T + i − 1 (hidden gh[i − 1], its next token gen[i] = q.last), q.pos = T + i.
// Both ranks; returns per round every rank's drafts and q probabilities, rank 0's logit rows [rounds][ndraft][V] and
// whether rank 1's are bitwise the same, and the first round's taps (u, att, r, g: [ndraft][3072]).
py::dict rounds(torch::Tensor hp, std::vector<int> next, std::vector<int> gen, torch::Tensor gh, int nround, int head,
                int kov, float temp, uint64_t seed) {
  const int T = int(hp.size(0));
  if (int(next.size()) != T || hp.scalar_type() != torch::kBFloat16 || !hp.is_cuda() || !hp.is_contiguous() ||
      gh.scalar_type() != torch::kBFloat16 || !gh.is_contiguous() || int(gen.size()) < nround || gh.size(0) < nround - 1)
    qlog::fail("mtp-test", "rounds: hp [T][3072] bf16 cuda, T next tokens, gen ≥ rounds, gh ≥ rounds − 1 rows");
  const bf16* h0 = reinterpret_cast<const bf16*>(hp.data_ptr());
  const bf16* g0 = reinterpret_cast<const bf16*>(gh.data_ptr());
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<std::vector<std::vector<int>>> drafts(2, std::vector<std::vector<int>>(nround));
  std::vector<std::vector<std::vector<float>>> qps(2, std::vector<std::vector<float>>(nround));
  std::vector<torch::Tensor> lg0, taps;
  bool same = true, qs_ok = true;
  for (int i = 0; i < nround; i++) {
    std::vector<torch::Tensor> l1;
    auto work = [&](int r) {
      Rank& R = *g_r[r];
      g_hub->start(r);
      R.mtp->t_head(head);
      SpecSeq q;
      q.slot = 0, q.pos = T + i, q.last = gen[i], q.temp = temp, q.seed = seed;
      if (i == 0) {
        R.mtp->reset(0);
        R.mtp->feed(h0, kH, {MtpRows{0, 0, T, 0, next, {}}}, true);
        R.mtp->draft({&q}, h0, kH, {MtpRows{0, 0, 0, 0, {}, {}}}, *R.spec, kov);
      } else {
        R.mtp->draft({&q}, g0, kH, {MtpRows{0, T + i - 1, 1, i - 1, {}, {}}}, *R.spec, kov);
      }
      drafts[r][i] = q.drafts, qps[r][i] = q.qp;
      g_hub->finish(r);
    };
    g_hub->reset();
    std::thread t0(work, 0), t1(work, 1);
    t0.join(), t1.join();
    CUDA_CHECK(cudaDeviceSynchronize());
    const int nd = int(drafts[0][i].size());
    for (int r = 0; r < 2; r++) {
      Rank& R = *g_r[r];
      std::vector<torch::Tensor> l;
      for (int k = 0; k < kND; k++)
        l.push_back(k < nd ? dev_copy(R.mtp->t_logits(k), size_t(kV) * 4, {kV}, torch::kFloat32, R.s)
                           : torch::full({kV}, NAN, torch::TensorOptions().device(torch::kCUDA)));
      auto L = torch::stack(l);
      if (r == 0) lg0.push_back(L);
      else same = same && bool(torch::equal(L.narrow(0, 0, nd), lg0.back().narrow(0, 0, nd)));
      if (r == 0 && temp > 0.f && nd) {  // core/spec's q rows of slot 0 = the draft logit rows
        auto qs = dev_copy(R.spec->qs, size_t(nd) * kV * 4, {nd, kV}, torch::kFloat32, R.s);
        qs_ok = qs_ok && bool(torch::equal(qs, L.narrow(0, 0, nd)));
      }
    }
    if (i == 0) {
      Rank& R = *g_r[0];
      for (auto f : {&Mtp::t_u, &Mtp::t_att, &Mtp::t_r, &Mtp::t_g}) {
        std::vector<torch::Tensor> v;
        for (int k = 0; k < kND; k++) v.push_back(dev_copy((R.mtp.get()->*f)(k), size_t(kH) * 2, {kH}, torch::kBFloat16, R.s));
        taps.push_back(torch::stack(v));
      }
    }
  }
  py::dict d;
  d["drafts0"] = drafts[0], d["drafts1"] = drafts[1], d["qp0"] = qps[0];
  d["logits"] = torch::stack(lg0), d["ranks_same"] = same && drafts[0] == drafts[1], d["qs_ok"] = qs_ok;
  d["u"] = taps[0], d["att"] = taps[1], d["r"] = taps[2], d["g"] = taps[3];
  return d;
}

// lengths(): the verify lengths a cost table gives for the given drafts' q probabilities (host rule, rank 0's drafter)
std::vector<int> lengths(std::vector<std::vector<float>> qp, std::vector<float> ms, int rmax, std::vector<float> rate) {
  MtpCost c;
  c.ms = ms, c.rmax = rmax;
  for (size_t j = 0; j < rate.size() && j < size_t(kMtpLenMax); j++) c.rate[j + 1] = rate[j];
  g_r[0]->mtp->set_cost(c);
  std::vector<SpecSeq> q(qp.size());
  std::vector<SpecSeq*> p;
  for (size_t b = 0; b < qp.size(); b++) {
    q[b].qp = qp[b], q[b].drafts.assign(qp[b].size(), 0), q[b].temp = 1.f;
    p.push_back(&q[b]);
  }
  auto k = g_r[0]->mtp->lengths(p);
  g_r[0]->mtp->set_cost(MtpCost{});
  return k;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("setup", &setup, "model dir, table tsv, slots, max_pos");
  m.def("close", &close_all);
  m.def("rounds", &rounds);
  m.def("lengths", &lengths);
  m.def("patch", [](const std::string& n, bool on) { patch::set(n, on); });
}
