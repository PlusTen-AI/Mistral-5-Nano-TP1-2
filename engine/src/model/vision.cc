// vision.cc — Mistral 5 Nano's vision tower on this rank (vision.h has the forward and its source; the ops' float
// operations in kernels/vision/tower.h). Skeleton after DSV4.1's model/vision.cc (donor buffers, taps, staging).
#include "model/vision.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "core/log.h"

namespace PLUS_NS {

namespace {
const std::string V = "vision_encoder.", T = "vision_encoder.transformer.layers.";
constexpr size_t kAlign = 256;
size_t up(size_t b) { return (b + kAlign - 1) / kAlign * kAlign; }
constexpr int kTileCap = Vision::kMaxPatches / vit::kQTile + Vision::kMaxImages;
constexpr int kStep = vis::kPatch * vis::kMerge;  // 28 px: an output row's side
}  // namespace

bool Vision::present(const Weights& w) {
  const std::string n = V + "patch_conv.weight";
  return w.has(n) && w.local_bytes(n) > 0;
}

void* Vision::own(size_t bytes) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(bytes, 16)));
  allocs_.push_back(p);
  obytes_ += bytes;
  return p;
}

const bf16* Vision::vec(const Weights& W, const std::string& name, size_t elems) {
  if (!W.has(name)) qlog::fail("vision", "%s: not in the tensor table", name.c_str());
  const auto& ti = W.info(name);
  if (ti.dtype != "BF16") qlog::fail("vision", "%s: dtype %s (bf16 expected)", name.c_str(), ti.dtype.c_str());
  const auto b = W.slice(name);
  if (b.size() != elems * 2)
    qlog::fail("vision", "%s: %zu bytes on this rank, expected %zu (whole)", name.c_str(), b.size(), elems * 2);
  void* d = nullptr;
  CUDA_CHECK(cudaMalloc(&d, b.size()));
  allocs_.push_back(d);
  wbytes_ += b.size();
  CUDA_CHECK(cudaMemcpy(d, b.data(), b.size(), cudaMemcpyHostToDevice));
  return static_cast<const bf16*>(d);
}

Lin Vision::plain(const Weights& W, const std::vector<std::string>& names, int n, int k) {
  int rows = 0;
  for (const auto& name : names) {
    if (!W.has(name)) qlog::fail("vision", "%s: not in the tensor table", name.c_str());
    const auto sh = W.local_shape(name);
    if (W.info(name).dtype != "BF16" || sh.size() != 2 || sh[1] != k)
      qlog::fail("vision", "%s: shape / dtype (bf16 [·, %d] expected, whole on this rank)", name.c_str(), k);
    rows += int(sh[0]);
  }
  if (rows != n) qlog::fail("vision", "%s…: %d rows, expected %d", names[0].c_str(), rows, n);
  Lin L = lin_upload(W, names);
  lins_.push_back(L);
  wbytes_ += size_t(L.npad) * L.k * 2;
  return L;
}

Vision::Vision(const Init& in) : s_(in.s), stage_rows_(in.stage_rows) {
  const Weights& W = *in.w;
  if (!present(W)) qlog::fail("vision", "the tensor table does not place vision_encoder.* on this rank");
  if (stage_rows_ <= 0) qlog::fail("vision", "init: stage rows %d", stage_rows_);
  {  // patch_conv [2048, 3, 14, 14] = [2048][588] (c, py, px: pack's column order), zeros to K 640
    const std::string n = V + "patch_conv.weight";
    std::vector<int64_t> sh;
    const auto w = W.slice(n, &sh);
    if (W.info(n).dtype != "BF16" || sh != std::vector<int64_t>{vis::kDim, 3, vis::kPatch, vis::kPatch})
      qlog::fail("vision", "%s: shape / dtype (bf16 [2048, 3, 14, 14] expected, whole)", n.c_str());
    std::vector<uint16_t> host(size_t(vis::kDim) * vis::kPatchLd, 0);
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(w.data());
    for (int i = 0; i < vis::kDim; i++)
      std::memcpy(host.data() + size_t(i) * vis::kPatchLd, wp + size_t(i) * vis::kPatchFeat, vis::kPatchFeat * 2);
    patch_ = lin_make(WMat::BF16, vis::kDim, vis::kPatchLd, reinterpret_cast<const uint8_t*>(host.data()), nullptr);
    lins_.push_back(patch_);
    wbytes_ += size_t(patch_.npad) * patch_.k * 2;
  }
  ln_pre_ = vec(W, V + "ln_pre.weight", vis::kDim);
  B_.resize(vis::kDepth);
  for (int i = 0; i < vis::kDepth; i++) {
    const std::string p = T + std::to_string(i) + ".";
    Block& b = B_[i];
    b.qkv = plain(W, {p + "attention.wq.weight", p + "attention.wk.weight", p + "attention.wv.weight"}, vis::kQkv,
                  vis::kDim);
    b.o = plain(W, {p + "attention.wo.weight"}, vis::kDim, vis::kDim);
    b.w13 = plain(W, {p + "feed_forward.w1.weight", p + "feed_forward.w3.weight"}, vis::kGateUp, vis::kDim);
    b.w2 = plain(W, {p + "feed_forward.w2.weight"}, vis::kDim, vis::kInter);
    b.n1 = vec(W, p + "attention_norm.weight", vis::kDim);
    b.n2 = vec(W, p + "ffn_norm.weight", vis::kDim);
  }
  if (W.has(T + std::to_string(vis::kDepth) + ".attention_norm.weight"))
    qlog::fail("vision", "more than %d tower layers in the table", vis::kDepth);
  pre_mm_ = vec(W, "pre_mm_projector_norm.weight", vis::kDim);
  merge_ = plain(W, {"patch_merger.merging_layer.weight"}, vis::kDim, vis::kMergeIn);
  win_ = plain(W, {"vision_language_adapter.w_in.weight"}, vis::kOut, vis::kDim);
  wout_ = plain(W, {"vision_language_adapter.w_out.weight"}, vis::kOut, vis::kOut);

  // the call's buffers: donors first (largest first, first fit), the rest of its own. Aliases: the patch rows [P][640]
  // and the attention output in N, the merger's input [L][8192] in Q3, its output in A, w_in's in G, the GELU in H.
  const size_t P = kMaxPatches;
  struct Need {
    void** p;
    size_t bytes;
  };
  std::vector<Need> need = {{reinterpret_cast<void**>(&pix_), P * vis::kPatchFeat * 4},
                            {reinterpret_cast<void**>(&R_), P * vis::kDim * 2},
                            {reinterpret_cast<void**>(&A_), P * vis::kDim * 2},
                            {reinterpret_cast<void**>(&N_), P * vis::kDim * 2},
                            {reinterpret_cast<void**>(&Q3_), P * vis::kQkv * 2},
                            {reinterpret_cast<void**>(&G_), size_t(kMlpRows) * vis::kGateUp * 2},
                            {reinterpret_cast<void**>(&H_), size_t(kMlpRows) * vis::kInter * 2}};
  static_assert(vis::kPatchLd <= vis::kDim, "patch rows in N");
  static_assert(size_t(kMaxPatches) * vis::kQkv >= size_t(kMaxOut) * vis::kMergeIn, "merger input in Q3");
  static_assert(size_t(kMlpRows) * vis::kGateUp >= size_t(kMaxOut) * vis::kOut, "w_in out in G");
  static_assert(size_t(kMlpRows) * vis::kInter >= size_t(kMaxOut) * vis::kOut, "GELU rows in H");
  std::sort(need.begin(), need.end(), [](const Need& a, const Need& b) { return a.bytes > b.bytes; });
  std::vector<std::pair<char*, size_t>> dn;
  for (auto& [p, b] : in.donors) {
    char* a = reinterpret_cast<char*>((reinterpret_cast<uintptr_t>(p) + kAlign - 1) / kAlign * kAlign);
    const size_t skip = size_t(a - static_cast<char*>(p));
    if (p && b > skip) dn.push_back({a, b - skip});
  }
  std::sort(dn.begin(), dn.end(), [](auto& a, auto& b) { return a.second > b.second; });
  size_t in_donors = 0, own_calls = 0;
  for (auto& x : need) {
    bool placed = false;
    for (auto& d : dn)
      if (d.second >= x.bytes) {
        *x.p = d.first;
        const size_t u = std::min(d.second, up(x.bytes));
        d.first += u, d.second -= u, in_donors += x.bytes, placed = true;
        break;
      }
    if (!placed) *x.p = own(x.bytes), own_calls += x.bytes;
  }
  // persistent: the row maps, the tiles, the output, the staging rows, the rope table
  rows_ = static_cast<vis::PatchRow*>(own(P * sizeof(vis::PatchRow)));
  blocks_ = static_cast<int2*>(own(size_t(kMaxOut) * sizeof(int2)));
  tiles_ = static_cast<int*>(own(size_t(kTileCap) * 16));
  out_ = static_cast<bf16*>(own(size_t(kMaxOut) * vis::kOut * 2));
  stage_ = static_cast<bf16*>(own(size_t(stage_rows_) * vis::kOut * 2));
  rope_h_.assign(size_t(vis::kMaxSide) * vis::kRopePairs * 2, 0.f);
  vis::rope_table(rope_h_.data());
  rope_ = static_cast<float*>(own(rope_h_.size() * 4));
  CUDA_CHECK(cudaMemcpy(rope_, rope_h_.data(), rope_h_.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  const double G = 1073741824.0;
  qlog::ok("vision", "Pixtral tower %d layers + merger + adapter · weights %.3f GiB · own buffers %.3f GiB (out, staging "
           "%d rows%s) · %.3f GiB of the call's buffers in the prefill activations", vis::kDepth, wbytes_ / G,
           obytes_ / G, stage_rows_,
           own_calls ? (", " + std::to_string(own_calls >> 20) + " MiB of the call's").c_str() : "", in_donors / G);
}

Vision::~Vision() {
  cudaDeviceSynchronize();
  for (auto& L : lins_) lin_free(L);
  for (void* p : allocs_) cudaFree(p);
  for (auto& [n, t] : taps_v_)
    if (t.d) cudaFree(t.d);
}

void Vision::lin(const Lin& L, const bf16* x, bf16* y, int M) {
  for (int m0 = 0; m0 < M; m0 += kMaxRows)
    lin_forward(L, x + size_t(m0) * L.k, y + size_t(m0) * L.n, std::min(kMaxRows, M - m0), s_, LinCopy::kBf16);
}

void Vision::tap(const std::string& name, const bf16* src, long rows, long cols) {
  if (!taps_on_) return;
  Tap* t = nullptr;
  for (auto& [n, x] : taps_v_)
    if (n == name) t = &x;
  if (!t) taps_v_.push_back({name, Tap{}}), t = &taps_v_.back().second;
  const size_t bytes = size_t(rows) * cols * 2;
  if (t->cap < bytes) {
    if (t->d) CUDA_CHECK(cudaFree(t->d));
    CUDA_CHECK(cudaMalloc(&t->d, bytes));
    t->cap = bytes;
  }
  t->shape = {rows, cols};
  CUDA_CHECK(cudaMemcpyAsync(t->d, src, bytes, cudaMemcpyDeviceToDevice, s_));
}

std::vector<std::pair<std::string, std::pair<const bf16*, std::vector<long>>>> Vision::taps() const {
  std::vector<std::pair<std::string, std::pair<const bf16*, std::vector<long>>>> v;
  for (auto& [n, t] : taps_v_) v.push_back({n, {t.d, t.shape}});
  return v;
}

void Vision::encode(const std::vector<VisImage>& imgs) {
  out_n_ = 0;
  off_.clear();
  if (imgs.empty() || int(imgs.size()) > kMaxImages)
    throw std::invalid_argument("vision: " + std::to_string(imgs.size()) + " images a call (1 … " +
                                std::to_string(kMaxImages) + ")");
  // the row maps (host): every patch row, every 2 × 2 block, every image's attention sequence
  std::vector<vis::PatchRow> rows;
  std::vector<int2> blocks;
  std::vector<int> seq;
  long px = 0;
  for (const auto& im : imgs) {
    if (!im.chw || im.H < kStep || im.W < kStep || im.H % kStep || im.W % kStep || im.H > kMaxPx || im.W > kMaxPx)
      throw std::invalid_argument("vision: image " + std::to_string(im.W) + "x" + std::to_string(im.H) +
                                  " px (multiples of 28 each way, ≤ 1540: the processor's resized image)");
    const int hp = im.H / vis::kPatch, wp = im.W / vis::kPatch, p0 = int(rows.size());
    if (p0 + hp * wp > kMaxPatches)
      throw std::invalid_argument("vision: " + std::to_string(p0 + hp * wp) + " patches a call (at most " +
                                  std::to_string(kMaxPatches) + ")");
    off_.push_back(int(blocks.size()));
    for (int ph = 0; ph < hp; ph++)
      for (int pw = 0; pw < wp; pw++) rows.push_back({int(px), im.W, im.H, (ph << 16) | pw});
    for (int bi = 0; bi < hp / 2; bi++)
      for (int bj = 0; bj < wp / 2; bj++) blocks.push_back(make_int2(p0 + 2 * bi * wp + 2 * bj, wp));
    seq.push_back(hp * wp);
    px += 3L * im.H * im.W;
  }
  const int P = int(rows.size()), L = int(blocks.size());
  std::vector<int> tiles(size_t(kTileCap) * 4);
  const int nt = vit::attn_tiles(seq.data(), int(seq.size()), tiles.data(), kTileCap);
  CUDA_CHECK(cudaMemcpyAsync(rows_, rows.data(), size_t(P) * sizeof(vis::PatchRow), cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(blocks_, blocks.data(), size_t(L) * sizeof(int2), cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(tiles_, tiles.data(), size_t(nt) * 16, cudaMemcpyHostToDevice, s_));
  {
    long o = 0;
    for (const auto& im : imgs) {
      const size_t n = 3ul * im.H * im.W;
      CUDA_CHECK(cudaMemcpyAsync(pix_ + o, im.chw, n * 4, cudaMemcpyHostToDevice, s_));
      o += long(n);
    }
  }
  // patches (in N, rows of kPatchLd) → the patch embedding (A) → ln_pre → r
  vis::pack(pix_, rows_, P, N_, s_);
  lin(patch_, N_, A_, P);
  tap("patch", A_, P, vis::kDim);
  vis::rms(A_, nullptr, ln_pre_, R_, P, s_);
  tap("embed", R_, P, vis::kDim);
  vit::AttnShape sh{vis::kHeads, vis::kQkv, vis::kDim, 2 * vis::kDim, vis::kDim};
  sh.head_dim = vis::kHeadDim;
  vis::rms(R_, nullptr, B_[0].n1, N_, P, s_);
  for (int i = 0; i < vis::kDepth; i++) {
    const Block& b = B_[i];
    const bool last = i + 1 == vis::kDepth;
    lin(b.qkv, N_, Q3_, P);
    vis::rope(Q3_, P, rows_, rope_, s_);
    vit::attn(sh, Q3_, N_, tiles_, nt, s_);  // (n is consumed by qkv: the attention output takes its place)
    lin(b.o, N_, A_, P);
    vis::rms(R_, A_, b.n2, N_, P, s_);
    for (int r0 = 0; r0 < P; r0 += kMlpRows) {  // the MLP in passes (the gate ‖ up buffer)
      const int m = std::min(kMlpRows, P - r0);
      lin(b.w13, N_ + size_t(r0) * vis::kDim, G_, m);
      vis::swiglu(G_, H_, m, s_);
      lin(b.w2, H_, A_ + size_t(r0) * vis::kDim, m);
    }
    // r += the MLP, then the next layer's attention_norm or pre_mm_projector_norm
    vis::rms(R_, A_, last ? pre_mm_ : B_[i + 1].n1, N_, P, s_);
    if (taps_on_) tap("block" + std::to_string(i), R_, P, vis::kDim);
  }
  tap("pre_mm", N_, P, vis::kDim);
  // the patch merger and the adapter (buffers of the tower's: vision.h)
  vis::merge(N_, blocks_, L, Q3_, s_);
  lin(merge_, Q3_, A_, L);
  tap("merged", A_, L, vis::kDim);
  lin(win_, A_, G_, L);
  vis::gelu_tanh(G_, H_, L, s_);
  lin(wout_, H_, out_, L);
  tap("out", out_, L, vis::kOut);
  out_n_ = L;
  CUDA_CHECK(cudaStreamSynchronize(s_));  // (the caller's pixels, the host maps above)
}

void Vision::stage(int r0, int n, int d0) {
  if (r0 < 0 || n < 0 || r0 + n > out_n_ || d0 < 0 || d0 + n > stage_rows_)
    throw std::invalid_argument("vision: stage rows [" + std::to_string(r0) + ", +" + std::to_string(n) + ") → " +
                                std::to_string(d0) + " (out " + std::to_string(out_n_) + " rows, staging " +
                                std::to_string(stage_rows_) + ")");
  if (n)
    CUDA_CHECK(cudaMemcpyAsync(stage_ + size_t(d0) * vis::kOut, out_ + size_t(r0) * vis::kOut,
                               size_t(n) * vis::kOut * 2, cudaMemcpyDeviceToDevice, s_));
}

}  // namespace PLUS_NS
