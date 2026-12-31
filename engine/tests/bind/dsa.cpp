// Test binding of kernels/dsa (engine/tests/test_dsa.py): each step op on caller-owned tensors. seqs: int32 [B, 4]
// (slot, pos0, row0, n); lists: int32 [rows, 2048, 2] (okey bits, token); caches: uint8 tensors of this rank.
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include "core/stage.h"
#include "kernels/dsa/dsa.h"
#include "model/patches.h"

namespace {
namespace n = PLUS_NS;
cudaStream_t st() { return c10::cuda::getCurrentCUDAStream().stream(); }
void chk(const torch::Tensor& t, at::ScalarType d) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == d && t.stride(-1) == 1, "tensor: cuda, dtype, unit last stride");
}
const n::bf16* bp(const torch::Tensor& t) { return reinterpret_cast<const n::bf16*>(t.data_ptr()); }
n::DsaKv kv_of(torch::Tensor kv, long slot_rows, int rank, int nrank) {
  chk(kv, torch::kUInt8);
  n::DsaKv c;
  c.kv = kv.data_ptr<uint8_t>(), c.slot_rows = slot_rows, c.rank = rank, c.nrank = nrank;
  return c;
}
n::DsaKeys keys_of(torch::Tensor keys, long slot_blocks, int rank, int nrank) {
  chk(keys, torch::kUInt8);
  n::DsaKeys c;
  c.keys = keys.data_ptr<uint8_t>(), c.slot_blocks = slot_blocks, c.rank = rank, c.nrank = nrank;
  return c;
}

torch::Tensor qnorm(torch::Tensor x, torch::Tensor w, torch::Tensor b) {
  chk(x, torch::kBFloat16), chk(w, torch::kBFloat16), chk(b, torch::kBFloat16);
  auto y = torch::empty_like(x);
  n::dsa_qnorm(bp(x), x.stride(0), {bp(w), bp(b)}, int(x.size(0)), reinterpret_cast<n::bf16*>(y.data_ptr()),
               y.stride(0), st());
  return y;
}
void kv_store(torch::Tensor k, torch::Tensor v, torch::Tensor slot, torch::Tensor pos, torch::Tensor kv,
              long slot_rows, int rank, int nrank) {
  chk(k, torch::kBFloat16), chk(v, torch::kBFloat16), chk(slot, torch::kInt32), chk(pos, torch::kInt32);
  n::dsa_kv_store(bp(k), k.stride(0), bp(v), v.stride(0), slot.data_ptr<int>(), pos.data_ptr<int>(), int(k.size(0)),
                  kv_of(kv, slot_rows, rank, nrank), st());
}
void kstore(torch::Tensor ik, torch::Tensor w, torch::Tensor b, torch::Tensor slot, torch::Tensor pos,
            torch::Tensor keys, long slot_blocks, int rank, int nrank) {
  chk(ik, torch::kBFloat16), chk(slot, torch::kInt32), chk(pos, torch::kInt32);
  n::idx_kstore(bp(ik), ik.stride(0), {bp(w), bp(b)}, slot.data_ptr<int>(), pos.data_ptr<int>(), int(ik.size(0)),
                keys_of(keys, slot_blocks, rank, nrank), st());
}
std::vector<torch::Tensor> query(torch::Tensor iq, torch::Tensor w) {
  chk(iq, torch::kBFloat16), chk(w, torch::kBFloat16);
  const int M = int(iq.size(0));
  auto q8 = torch::empty({M, n::kIdxHeads, n::kIdxDim}, iq.options().dtype(torch::kUInt8));
  auto wq = torch::empty({M, n::kIdxHeads}, iq.options().dtype(torch::kFloat32));
  n::idx_query(bp(iq), iq.stride(0), bp(w), w.stride(0), M, q8.data_ptr<uint8_t>(), wq.data_ptr<float>(), st());
  return {q8, wq};
}
torch::Tensor score(torch::Tensor q8, torch::Tensor wq, torch::Tensor seqs, int max_pos, torch::Tensor keys,
                    long slot_blocks, int rank, int nrank) {
  chk(seqs, torch::kInt32);
  const int M = int(q8.size(0)), ld = n::idx_score_ld(max_pos, rank, nrank);
  auto L = torch::full({M, ld}, std::nanf(""), wq.options());
  n::idx_score(q8.data_ptr<uint8_t>(), wq.data_ptr<float>(), (const n::DsaSeq*)seqs.data_ptr(), int(seqs.size(0)), 0,
               M, max_pos, keys_of(keys, slot_blocks, rank, nrank), L.data_ptr<float>(), ld, st());
  return L;
}
torch::Tensor select_lists(torch::Tensor q8, torch::Tensor wq, torch::Tensor seqs, int max_pos, bool prefill,
                     torch::Tensor keys, long slot_blocks, int rank, int nrank, int path, long ws_rows) {
  chk(seqs, torch::kInt32);
  const int M = int(q8.size(0));
  n::idx_force_path(path);
  const size_t wsb = n::idx_ws_bytes(int(ws_rows), max_pos, nrank, prefill);
  auto ws = torch::empty({long(wsb)}, q8.options());
  auto cand = torch::empty({M, n::kDsaTop, 2}, q8.options().dtype(torch::kInt32));
  n::idx_select(q8.data_ptr<uint8_t>(), wq.data_ptr<float>(), (const n::DsaSeq*)seqs.data_ptr(), int(seqs.size(0)), M,
                max_pos, prefill, keys_of(keys, slot_blocks, rank, nrank), (n::DsaCand*)cand.data_ptr(),
                ws.data_ptr(), wsb, st());
  n::idx_force_path(-1);
  return cand;
}
std::vector<torch::Tensor> merge(torch::Tensor cand, torch::Tensor seqs, int M) {
  chk(cand, torch::kInt32), chk(seqs, torch::kInt32);
  auto idx = torch::empty({M, n::kDsaLd}, cand.options());
  auto cnt = torch::empty({M}, cand.options());
  n::idx_merge((const n::DsaCand*)cand.data_ptr(), int(cand.size(0)), (const n::DsaSeq*)seqs.data_ptr(),
               int(seqs.size(0)), M, idx.data_ptr<int>(), cnt.data_ptr<int>(), st());
  return {idx, cnt};
}
// nrank 1: o [M][4096] bf16; else part [M][4096] (fp32 | bf16) + lse [M][16]
std::vector<torch::Tensor> attn(torch::Tensor q, torch::Tensor idx, torch::Tensor cnt, torch::Tensor slot,
                                torch::Tensor kv, long slot_rows, int rank, int nrank, bool prefill, bool part_bf16) {
  chk(q, torch::kBFloat16), chk(idx, torch::kInt32), chk(cnt, torch::kInt32), chk(slot, torch::kInt32);
  const int M = int(q.size(0)), W = n::kDsaHeads * n::kDsaDim;
  auto ws = torch::empty({long(n::dsa_ws_bytes())}, q.options().dtype(torch::kUInt8));
  n::DsaOut out;
  torch::Tensor o, lse;
  if (nrank == 1) {
    o = torch::empty({M, W}, q.options());
    out.o = reinterpret_cast<n::bf16*>(o.data_ptr()), out.ldo = W;
    lse = torch::empty({M, n::kDsaHeads}, q.options().dtype(torch::kFloat32));
  } else {
    o = torch::empty({M, W}, q.options().dtype(part_bf16 ? torch::kBFloat16 : torch::kFloat32));
    lse = torch::empty({M, n::kDsaHeads}, q.options().dtype(torch::kFloat32));
    out.part = o.data_ptr(), out.part_bf16 = part_bf16, out.ldp = W;
    out.lse = lse.data_ptr<float>(), out.ldl = n::kDsaHeads;
  }
  n::dsa_attn(bp(q), q.stride(0), idx.data_ptr<int>(), cnt.data_ptr<int>(), slot.data_ptr<int>(), M,
              kv_of(kv, slot_rows, rank, nrank), out, ws.data_ptr(), prefill, st());
  return {o, lse};
}
torch::Tensor merge_parts(torch::Tensor p0, torch::Tensor l0, torch::Tensor p1, torch::Tensor l1, int h0, int nh) {
  const int M = int(p0.size(0));
  auto o = torch::empty({M, long(nh) * n::kDsaDim}, l0.options().dtype(torch::kBFloat16));
  n::dsa_merge(p0.data_ptr(), l0.data_ptr<float>(), p1.data_ptr(), l1.data_ptr<float>(), p0.stride(0), l0.stride(0),
               p0.scalar_type() == torch::kBFloat16, M, h0, nh, reinterpret_cast<n::bf16*>(o.data_ptr()), o.stride(0),
               st());
  return o;
}
// tests: the prefill attention's form (dsa.h dsa_pf_form)
void pf_form(int form) { n::dsa_pf_form(form); }
// P2971: cand [M, 2048, 2] → x [M, kThrRow] (the sorted list + this rank's record)
void thr_fence(torch::Tensor cand, torch::Tensor x) {
  chk(cand, torch::kInt32), chk(x, torch::kUInt8);
  TORCH_CHECK(x.size(0) == cand.size(0) && x.size(1) == n::kThrRow, "x [M, kThrRow]");
  n::idx_thr_fence((const n::DsaCand*)cand.data_ptr(), int(cand.size(0)), x.data_ptr<uint8_t>(), n::kThrRow, st());
}
// P4874 (test_dsa.py --rcp): MqaPol's output normalization of the values o, l (fp32, one shape)
torch::Tensor test_onorm(torch::Tensor o, torch::Tensor l, bool rcp) {
  chk(o, torch::kFloat32), chk(l, torch::kFloat32);
  auto y = torch::empty_like(o);
  n::dsa_test_onorm(o.data_ptr<float>(), l.data_ptr<float>(), int(o.numel()), rcp, y.data_ptr<float>(), st());
  return y;
}
void set_patch(std::string name, bool on) { PLUS_NS::patch::set(name, on); }
bool patch_on(std::string name) { return PLUS_NS::patch::on(name); }
void thr_window(torch::Tensor cand, torch::Tensor x, int rank) {
  chk(cand, torch::kInt32), chk(x, torch::kUInt8);
  n::idx_thr_window((const n::DsaCand*)cand.data_ptr(), x.data_ptr<uint8_t>(), n::kThrRow, int(x.size(0)), rank, st());
}
std::vector<torch::Tensor> thr_pick(torch::Tensor cand, torch::Tensor x, torch::Tensor seqs, int rank) {
  chk(cand, torch::kInt32), chk(x, torch::kUInt8), chk(seqs, torch::kInt32);
  const int M = int(cand.size(0));
  auto idx = torch::empty({M, n::kDsaLd}, cand.options());
  auto cnt = torch::empty({M}, cand.options());
  n::idx_thr_pick((const n::DsaCand*)cand.data_ptr(), x.data_ptr<uint8_t>(), n::kThrRow,
                  (const n::DsaSeq*)seqs.data_ptr(), int(seqs.size(0)), M, rank, 2, idx.data_ptr<int>(),
                  cnt.data_ptr<int>(), st());
  return {idx, cnt};
}
std::vector<long> thr_layout() {
  return {n::kThrRow, n::kThrSort, n::kThrRec, n::kThrFx2, n::kThrFx, n::kThrWin, n::kThrWx2, n::kThrWx};
}
// idx_ws_bytes for `rows` rows at max_pos (two ranks, prefill)
long ws_bytes(int rows, int max_pos) { return long(n::idx_ws_bytes(rows, max_pos, 2, true)); }
// the select's stages (core/stage.h, sync mode 2): staged(true) clears the table and starts the clock on this stream;
// staged(false) → [(stage, ms)] since, and the stages stop synchronizing
std::vector<std::pair<std::string, double>> staged(bool start) {
  std::vector<std::pair<std::string, double>> out;
  if (start) {
    n::set_sync_mode(2);
    n::prof_take();
    n::chk_begin(st());
    return out;
  }
  for (const auto& l : n::prof_take()) out.emplace_back(l.what, l.ms);
  n::set_sync_mode(0);
  return out;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("qnorm", &qnorm);
  m.def("kv_store", &kv_store);
  m.def("kstore", &kstore);
  m.def("query", &query);
  m.def("score", &score);
  m.def("select", &select_lists);
  m.def("merge", &merge);
  m.def("attn", &attn);
  m.def("merge_parts", &merge_parts);
  m.def("pf_form", &pf_form);
  m.def("thr_fence", &thr_fence);
  m.def("set_patch", &set_patch);
  m.def("test_onorm", &test_onorm);
  m.def("patch_on", &patch_on);
  m.def("thr_window", &thr_window);
  m.def("thr_pick", &thr_pick);
  m.def("thr_layout", &thr_layout);
  m.def("staged", &staged);
  m.def("ws_bytes", &ws_bytes);
}
