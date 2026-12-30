// vision.cc — Mistral 5 Nano's vision tower on this rank (vision.h has the forward, the split and its source; the ops'
// float operations in kernels/vision/tower.h). Skeleton after DSV4.1's model/vision.cc (donor buffers, taps, staging);
// the column split, its chunked gathers and the stage profile are Mistral 5 Flash's model/vision.cc (12-24 m5fvis) at
// Nano's widths, with the adapter on rank 0.
#include "model/vision.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "core/log.h"
#include "model/patches.h"

namespace PLUS_NS {

namespace {
const std::string V = "vision_encoder.", T = "vision_encoder.transformer.layers.";
constexpr size_t kAlign = 256;
size_t up(size_t b) { return (b + kAlign - 1) / kAlign * kAlign; }
constexpr int kTileCap = Vision::kMaxPatches / vit::kQTile + Vision::kMaxImages;
constexpr int kStep = vis::kPatch * vis::kMerge;  // 28 px: an output row's side
bool local(const Weights& w, const std::string& n) { return w.has(n) && w.local_bytes(n) > 0; }
}  // namespace

int Vision::split_of(const Weights& w) {
  if (!local(w, V + "patch_conv.weight")) return 0;  // (the table places no part of the tower here)
  const std::string q = T + "0.attention.wq.weight";
  const auto sh = w.has(q) ? w.local_shape(q) : std::vector<int64_t>{};
  if (sh.size() == 2 && sh[0] == vis::kDim / 2 && patch::on(patch::vis_csplit)) return 2;  // (P4818: a d0 table, TP2)
  return local(w, "vision_language_adapter.w_out.weight") ? 1 : 0;  // the whole tower on the rank with the adapter
}

void* Vision::own(size_t bytes) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(bytes, 16)));
  allocs_.push_back(p);
  obytes_ += bytes;
  return p;
}

std::vector<uint8_t> Vision::bytes(const Weights& W, const std::string& name, std::vector<int64_t>* shape) const {
  if (!W.has(name)) qlog::fail("vision", "%s: not in the tensor table", name.c_str());
  if (W_ == 2) return W.slice(name, shape);
  if (shape) *shape = W.info(name).shape;
  return W.raw(name);
}

const bf16* Vision::vec(const Weights& W, const std::string& name, size_t elems) {
  if (!W.has(name)) qlog::fail("vision", "%s: not in the tensor table", name.c_str());
  const auto& ti = W.info(name);
  if (ti.dtype != "BF16") qlog::fail("vision", "%s: dtype %s (bf16 expected)", name.c_str(), ti.dtype.c_str());
  const auto b = bytes(W, name, nullptr);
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
  std::vector<uint8_t> wb;
  for (const auto& name : names) {
    std::vector<int64_t> sh;
    if (!W.has(name)) qlog::fail("vision", "%s: not in the tensor table", name.c_str());
    const auto b = bytes(W, name, &sh);
    if (W.info(name).dtype != "BF16" || sh.size() != 2 || sh[1] != k)
      qlog::fail("vision", "%s: shape / dtype (bf16 [·, %d] expected on this rank)", name.c_str(), k);
    rows += int(sh[0]);
    wb.insert(wb.end(), b.begin(), b.end());
  }
  if (rows != n) qlog::fail("vision", "%s…: %d rows, expected %d", names[0].c_str(), rows, n);
  // split 1 always (lin_make picks the K split from the shape: the column split's 1024-row halves would get one — other
  // chains; every whole-tower shape is split 1 already, so the whole tower's Lins are lin_upload's): every output
  // element the whole tower's chain
  Lin L = lin_make(WMat::BF16, n, k, wb.data(), nullptr, 1);
  lins_.push_back(L);
  wbytes_ += size_t(L.npad) * L.k * 2;
  return L;
}

Vision::Vision(const Init& in)
    : s_(in.s), stage_rows_(in.stage_rows), rank_(in.rank), gather_(in.gather), gather_async_(in.gather_async),
      join_(in.join) {
  const Weights& W = *in.w;
  W_ = split_of(W);  // (P4818 read here: the form of this load)
  if (!W_) qlog::fail("vision", "the tensor table does not place vision_encoder.* on this rank");
  if (stage_rows_ <= 0) qlog::fail("vision", "init: stage rows %d", stage_rows_);
  // this rank's part (vision.h): every layer whole (W 1) or its column half (W 2: wq's rows of 8 heads here), the patch
  // embedding on both, the merger and the adapter on the output rank (rank 0)
  outp_ = local(W, "vision_language_adapter.w_out.weight");
  if (W_ == 2 && (!gather_ || !gather_async_ || !join_ || rank_ < 0 || rank_ > 1))
    qlog::fail("vision", "the column split without a gather (rank %d)", rank_);
  heads_ = vis::kHeads / W_;
  {  // patch_conv [2048, 3, 14, 14] = [2048][588] (c, py, px: pack's column order), zeros to K 640
    const std::string n = V + "patch_conv.weight";
    std::vector<int64_t> sh;
    const auto w = bytes(W, n, &sh);
    if (W.info(n).dtype != "BF16" || sh != std::vector<int64_t>{vis::kDim, 3, vis::kPatch, vis::kPatch} ||
        w.size() != size_t(vis::kDim) * vis::kPatchFeat * 2)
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
  for (int i = 0; i < vis::kDepth; i++) {  // (W 2: this rank's output rows of each — heads for q / k / v)
    const std::string p = T + std::to_string(i) + ".";
    Block& b = B_[i];
    b.qkv = plain(W, {p + "attention.wq.weight", p + "attention.wk.weight", p + "attention.wv.weight"}, vis::kQkv / W_,
                  vis::kDim);
    b.o = plain(W, {p + "attention.wo.weight"}, vis::kDim / W_, vis::kDim);
    b.w13 = plain(W, {p + "feed_forward.w1.weight", p + "feed_forward.w3.weight"}, vis::kGateUp / W_, vis::kDim);
    b.w2 = plain(W, {p + "feed_forward.w2.weight"}, vis::kDim / W_, vis::kInter);
    b.n1 = vec(W, p + "attention_norm.weight", vis::kDim);
    b.n2 = vec(W, p + "ffn_norm.weight", vis::kDim);
  }
  if (W.has(T + std::to_string(vis::kDepth) + ".attention_norm.weight"))
    qlog::fail("vision", "more than %d tower layers in the table", vis::kDepth);
  if (outp_) {
    pre_mm_ = vec(W, "pre_mm_projector_norm.weight", vis::kDim);
    merge_ = plain(W, {"patch_merger.merging_layer.weight"}, vis::kDim, vis::kMergeIn);
    win_ = plain(W, {"vision_language_adapter.w_in.weight"}, vis::kOut, vis::kDim);
    wout_ = plain(W, {"vision_language_adapter.w_out.weight"}, vis::kOut, vis::kOut);
  }

  // the call's buffers: donors first (largest first, first fit), the rest of its own. Aliases: the patch rows [P][640]
  // and the attention output in N, the merger's input [L][8192] in Q3, its output in A, w_in's in G, the GELU in H; the
  // column split: q ‖ k ‖ v [P][3072] in Q3's first half, the attention / o / w2 halves [P][1024] in its second, the
  // w13 rows [m][6144] in G's first half, the swiglu half [m][3072] in its second (the gathered rows: N, A, H).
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
  static_assert(vis::kQkv / 2 >= vis::kDim / 2 && vis::kGateUp / 2 >= vis::kInter / 2, "the column split's halves");
  static_assert(size_t(kChunk) * (vis::kGateUp / 2 + vis::kInter) <= size_t(kMlpRows) * vis::kGateUp,
                "a chunk's w13 rows + the two swiglu slots in G");
  static_assert(size_t(2) * kChunk * vis::kInter <= size_t(kMlpRows) * vis::kInter, "the two gathered swiglu slots in H");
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
  if (W_ == 2) {  // (the w13 rows of a chunk in G's first kChunk × 6144, the two swiglu slots after them)
    Oh_ = Ah_ = Q3_ + P * (vis::kQkv / 2);
    Hh_ = G_ + size_t(kChunk) * (vis::kGateUp / 2);
  }
  // persistent: the row maps, the tiles, the rope table; the output rank: the blocks, the output, the staging rows
  rows_ = static_cast<vis::PatchRow*>(own(P * sizeof(vis::PatchRow)));
  tiles_ = static_cast<int*>(own(size_t(kTileCap) * 16));
  if (outp_) {
    blocks_ = static_cast<int2*>(own(size_t(kMaxOut) * sizeof(int2)));
    out_ = static_cast<bf16*>(own(size_t(kMaxOut) * vis::kOut * 2));
    stage_ = static_cast<bf16*>(own(size_t(stage_rows_) * vis::kOut * 2));
  }
  rope_h_.assign(size_t(vis::kMaxSide) * vis::kRopePairs * 2, 0.f);
  vis::rope_table(rope_h_.data());
  rope_ = static_cast<float*>(own(rope_h_.size() * 4));
  CUDA_CHECK(cudaMemcpy(rope_, rope_h_.data(), rope_h_.size() * 4, cudaMemcpyHostToDevice));
  // the column split: one gather of the largest call's rows now (both ranks construct at the same point of the
  // engine's init) — the transport's first gathers set up what they use (Mistral 5 Flash C–D 12-24: the first image
  // after start +0.5 s without it)
  if (W_ == 2) gather_cols(Hh_, H_, kMlpRows, vis::kInter), join_(gather_async(Oh_, N_, 0, kChunk, vis::kDim));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  const double G = 1073741824.0;
  const std::string part = W_ == 1 ? std::string("30 layers + merger + adapter (the whole tower)")
                                    : "30 layers, column half " + std::to_string(rank_) + " (heads " +
                                          std::to_string(rank_ * heads_) + "–" + std::to_string(rank_ * heads_ + heads_ - 1) +
                                          ")" + (outp_ ? " + merger + adapter" : "");
  qlog::ok("vision", "Pixtral tower %s · weights %.3f GiB · own buffers %.3f GiB (%s%s) · %.3f GiB of the call's buffers "
           "in the prefill activations", part.c_str(), wbytes_ / G, obytes_ / G,
           outp_ ? ("out, staging " + std::to_string(stage_rows_) + " rows").c_str() : "row maps",
           own_calls ? (", " + std::to_string(own_calls >> 20) + " MiB of the call's").c_str() : "", in_donors / G);
}

Vision::~Vision() {
  cudaDeviceSynchronize();
  for (auto& L : lins_) lin_free(L);
  for (void* p : allocs_) cudaFree(p);
  for (auto& [n, t] : taps_v_)
    if (t.d) cudaFree(t.d);
  for (cudaEvent_t e : ev_) cudaEventDestroy(e);
}

void Vision::set_prof(bool on) {
  prof_on_ = on;
  ev_n_ = 0;
  if (on) prof_acc_.clear();
}

void Vision::mark(const char* stage) {
  if (!prof_on_) return;
  if (ev_n_ == ev_.size()) {
    cudaEvent_t e;
    CUDA_CHECK(cudaEventCreate(&e));
    ev_.push_back(e), ev_name_.push_back(nullptr);
  }
  CUDA_CHECK(cudaEventRecord(ev_[ev_n_], s_));
  ev_name_[ev_n_++] = stage;
}

void Vision::prof_add(const std::string& stage, double ms) {
  for (auto& [n, v] : prof_acc_)
    if (n == stage) {
      v += ms;
      return;
    }
  prof_acc_.push_back({stage, ms});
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

// The column split's layer after its attention (vision.h), in row chunks of kChunk with the gathers asynchronous: each
// op runs a chunk once that chunk's gather of its input has landed, and issues the gather of its own output — the next
// chunk's op runs under it. Every op is row-wise (o, the norms, w13, swiglu, w2), so the chunks change no element's
// arithmetic. The attention output (in Oh) of all rows is ready on entry; on return N holds the rows normalized by nxt
// and r the layer's residual.
void Vision::layer_split(const Block& b, const bf16* nxt, int P) {
  const int D = vis::kDim, Dh = D / 2, Ih = vis::kInter / 2, nc = (P + kChunk - 1) / kChunk;
  auto rows = [&](int c) { return std::min(kChunk, P - c * kChunk); };
  int tO[kMaxPatches / kChunk], to[kMaxPatches / kChunk], tw[kMaxPatches / kChunk], tH[2] = {-1, -1};
  for (int c = 0; c < nc; c++) tO[c] = gather_async(Oh_, N_, c * kChunk, rows(c), D);
  mark("gather");
  for (int c = 0; c < nc; c++) {  // o: this rank's output columns of every row
    join_(tO[c]);
    lin(b.o, N_ + size_t(c) * kChunk * D, Ah_ + size_t(c) * kChunk * Dh, rows(c));
    to[c] = gather_async(Ah_, A_, c * kChunk, rows(c), D);
  }
  mark("o");
  // r += o, n = ffn_norm(r); w13 → swiglu (this rank's hidden half) → its gather (two slots: H's and Hh's halves) →
  // w2 (this rank's output columns, a chunk behind) → its gather
  auto w2 = [&](int c) {
    join_(tH[c & 1]);
    lin(b.w2, H_ + size_t(c & 1) * kChunk * vis::kInter, Ah_ + size_t(c) * kChunk * Dh, rows(c));
    tw[c] = gather_async(Ah_, A_, c * kChunk, rows(c), D);
  };
  for (int c = 0; c < nc; c++) {
    const size_t r0 = size_t(c) * kChunk;
    join_(to[c]);
    vis::rms(R_ + r0 * D, A_ + r0 * D, b.n2, N_ + r0 * D, rows(c), s_);
    lin(b.w13, N_ + r0 * D, G_, rows(c));
    bf16* hh = Hh_ + size_t(c & 1) * kChunk * Ih;
    vis::swiglu(G_, hh, rows(c), s_, Ih);
    const AgPiece pc{hh, H_ + size_t(c & 1) * kChunk * vis::kInter, (long long)Ih * 2, (long long)vis::kInter * 2, 0,
                     (long long)Ih * 2, Ih * 2};
    tH[c & 1] = gather_async_(&pc, 1, rows(c));
    if (c) w2(c - 1);
  }
  w2(nc - 1);
  mark("mlp");
  for (int c = 0; c < nc; c++) {  // r += the MLP, then the next layer's attention_norm or pre_mm_projector_norm
    const size_t r0 = size_t(c) * kChunk;
    join_(tw[c]);
    vis::rms(R_ + r0 * D, A_ + r0 * D, nxt, N_ + r0 * D, rows(c), s_);
  }
  mark("rms");
}

int Vision::gather_async(const bf16* half, bf16* full, int r0, int M, int cols) {
  const long long h = (long long)(cols / W_) * 2;  // bytes of a rank's half row
  const AgPiece p{half + size_t(r0) * (cols / W_), full + size_t(r0) * cols, h, (long long)cols * 2, 0, h, int(h)};
  return gather_async_(&p, 1, M);
}

void Vision::gather_cols(const bf16* half, bf16* full, int M, int cols) {
  const long long h = (long long)(cols / W_) * 2;  // bytes of a rank's half row
  const AgPiece p{half, full, h, (long long)cols * 2, 0, h, int(h)};
  gather_(&p, 1, M);
}

std::vector<std::pair<std::string, std::pair<const bf16*, std::vector<long>>>> Vision::taps() const {
  std::vector<std::pair<std::string, std::pair<const bf16*, std::vector<long>>>> v;
  for (auto& [n, t] : taps_v_) v.push_back({n, {t.d, t.shape}});
  return v;
}

void Vision::encode(const std::vector<VisImage>& imgs) {
  // P2939 vit_turns: the attention's CTAs of 128 query rows as two 4-warp halves taking turns a key tile — same bits
  const bool turns = patch::on(patch::vit_turns);
  const int qrows = turns ? 128 : vit::kQTile;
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
  const int nt = vit::attn_tiles(seq.data(), int(seq.size()), tiles.data(), kTileCap, qrows);
  CUDA_CHECK(cudaMemcpyAsync(rows_, rows.data(), size_t(P) * sizeof(vis::PatchRow), cudaMemcpyHostToDevice, s_));
  if (outp_) CUDA_CHECK(cudaMemcpyAsync(blocks_, blocks.data(), size_t(L) * sizeof(int2), cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(tiles_, tiles.data(), size_t(nt) * 16, cudaMemcpyHostToDevice, s_));
  mark("upload");
  {
    long o = 0;
    for (const auto& im : imgs) {
      const size_t n = 3ul * im.H * im.W;
      CUDA_CHECK(cudaMemcpyAsync(pix_ + o, im.chw, n * 4, cudaMemcpyHostToDevice, s_));
      o += long(n);
    }
  }
  mark("upload");
  // patches (in N, rows of kPatchLd) → the patch embedding (A) → ln_pre → r (both ranks: the whole rows)
  vis::pack(pix_, rows_, P, N_, s_);
  mark("pack");
  lin(patch_, N_, A_, P);
  mark("patch");
  tap("patch", A_, P, vis::kDim);
  vis::rms(A_, nullptr, ln_pre_, R_, P, s_);
  tap("embed", R_, P, vis::kDim);
  // the column split's rows: q ‖ k ‖ v of this rank's heads, its halves of the attention / o / w13 / w2 outputs
  const int D = vis::kDim, Dh = D / W_, Ih = vis::kInter / W_;
  vit::AttnShape sh{heads_, 3L * heads_ * vis::kHeadDim, long(heads_) * vis::kHeadDim, 2L * heads_ * vis::kHeadDim,
                    W_ == 1 ? long(D) : long(Dh)};
  sh.head_dim = vis::kHeadDim;
  sh.q_rows = qrows;
  sh.turns = turns;
  bf16* const O = W_ == 1 ? N_ : Oh_;  // (the attention output: N's place on one rank, the half before its gather)
  vis::rms(R_, nullptr, B_[0].n1, N_, P, s_);
  mark("rms");
  for (int i = 0; i < vis::kDepth; i++) {
    const Block& b = B_[i];
    const bool last = i + 1 == vis::kDepth;
    // (after the last layer: the output rank's pre_mm_projector_norm; the other rank's normalized rows are unused — its
    // own ffn_norm as the weight)
    const bf16* nxt = last ? (outp_ ? pre_mm_ : b.n2) : B_[i + 1].n1;
    lin(b.qkv, N_, Q3_, P);
    mark("qkv");
    vis::rope(Q3_, P, rows_, rope_, s_, heads_);
    mark("rope");
    vit::attn(sh, Q3_, O, tiles_, nt, s_);  // (n is consumed by qkv: the attention output takes its place)
    mark("attn");
    if (W_ == 2) {
      layer_split(b, nxt, P);
    } else {
      lin(b.o, N_, A_, P);
      mark("o");
      vis::rms(R_, A_, b.n2, N_, P, s_);
      mark("rms");
      for (int r0 = 0; r0 < P; r0 += kMlpRows) {  // the MLP in passes (the gate ‖ up buffer)
        const int m = std::min(kMlpRows, P - r0);
        lin(b.w13, N_ + size_t(r0) * D, G_, m);
        mark("w13");
        vis::swiglu(G_, H_, m, s_, Ih);
        mark("swiglu");
        lin(b.w2, H_, A_ + size_t(r0) * D, m);
        mark("w2");
      }
      // r += the MLP, then the next layer's attention_norm or pre_mm_projector_norm
      vis::rms(R_, A_, nxt, N_, P, s_);
      mark("rms");
    }
    if (taps_on_) tap("block" + std::to_string(i), R_, P, vis::kDim);
  }
  if (!outp_) {
    out_n_ = 0;
  } else {
    tap("pre_mm", N_, P, vis::kDim);
    // the patch merger and the adapter (buffers of the tower's: vision.h)
    vis::merge(N_, blocks_, L, Q3_, s_);
    mark("merge");
    lin(merge_, Q3_, A_, L);
    mark("merger");
    tap("merged", A_, L, vis::kDim);
    lin(win_, A_, G_, L);
    mark("w_in");
    vis::gelu_tanh(G_, H_, L, s_);
    mark("gelu");
    lin(wout_, H_, out_, L);
    mark("w_out");
    tap("out", out_, L, vis::kOut);
    out_n_ = L;
  }
  CUDA_CHECK(cudaStreamSynchronize(s_));  // (the caller's pixels, the host maps above)
  if (prof_on_) {
    for (size_t e = 1; e < ev_n_; e++) {
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev_[e - 1], ev_[e]));
      prof_add(ev_name_[e], ms);
    }
    ev_n_ = 0;
  }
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
