// load.cc — Mistral 5 Nano's weights on this rank (model/load.h: the forms; tools/tensor_table.py: the placement). The
// rank's slice widths come from the table's world (W.world(): 2 halves, 1 whole) — every check below at that width.
#include "model/load.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "core/log.h"
#include "core/names.h"
#include "kernels/dsa/dsa.h"
#include "kernels/w2k/w2k.h"
#include "model/patches.h"
#include "model/rows.h"

namespace PLUS_NS {

namespace {

constexpr int kH = 3072, kExperts = 512;
// P840 cert_head: the exact tiles a call may compute (1,536 of TP2's 8,192 a rank / TP1's 16,384 — more: the full head)
// and the logit rows a certified call holds at most (the decode kernel's 64)
constexpr int kCertCap = 1536, kCertRows = 64;
// P4680 lin12_load: the calls whose P098 prefill (over the 12-bit copy) measured no slower than their bf16 prefill path
// (engine/tests/test_lin12.py on GB10, rank 0's real weights; results/…/u5.md) — none of the prefill ones: µs bf16 →
// P098 at lanes of 256 / 2048 rows: GDP input 313 → 287 / 1406 → 1583, wo and latent up 22 → 30 / 139 → 166, router
// (fp32) 33 → 109 / 181 → 146; latent down (split 2) and the indexer's (split 8) have bf16 outputs P098 does not take
// (its fallback: 64-row passes, 2–5× slower). So they keep the bf16 copy for M > 64 (Lin::dec12); lm_head (decode rows
// only) keeps only the copy.
constexpr bool PF12_GDP_IN = false, PF12_GDP_WO = false, PF12_UP = false, PF12_DOWN = false, PF12_ROUTER = false,
               PF12_IKW = false, PF12_HEAD = true;

float bf16_value(uint16_t x) {
  const uint32_t u = uint32_t(x) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
uint16_t f2bf_rn(float f) {  // round to nearest even (finite f)
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

struct Loader {
  const Weights& W;
  size_t bytes = 0;
  // this rank's slices of the split tensors (TP2 halves; world 1 whole): GDP heads, dense / shared hidden, vocabulary
  int heads = kGdpH, dense = kDenseHidden / 2, shared = kSharedHidden / 2, vocab = kVocabHalf;

  template <class T>
  T* dev(const void* h, size_t nb) {
    void* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, std::max<size_t>(nb, 16)));
    CUDA_CHECK(cudaMemcpy(d, h, nb, cudaMemcpyHostToDevice));
    bytes += nb;
    return static_cast<T*>(d);
  }
  void want_dt(const std::string& n, const char* dt) {
    if (W.info(n).dtype != dt) qlog::fail("load", "%s: dtype %s, want %s", n.c_str(), W.info(n).dtype.c_str(), dt);
  }
  // a BF16 vector / matrix slice as stored
  bf16* bf(const std::string& n, size_t want) {
    want_dt(n, "BF16");
    auto b = W.slice(n);
    if (want && b.size() != 2 * want) qlog::fail("load", "%s: %zu elements on this rank, want %zu", n.c_str(), b.size() / 2, want);
    return dev<bf16>(b.data(), b.size());
  }
  // fp32 on the host: F32 as stored, BF16 widened (exact)
  std::vector<float> f32h(const std::string& n, size_t want) {
    const auto& dt = W.info(n).dtype;
    auto b = W.slice(n);
    std::vector<float> v;
    if (dt == "F32") {
      v.resize(b.size() / 4);
      std::memcpy(v.data(), b.data(), b.size());
    } else if (dt == "BF16") {
      v.resize(b.size() / 2);
      for (size_t i = 0; i < v.size(); i++) {
        uint16_t x;
        std::memcpy(&x, b.data() + 2 * i, 2);
        v[i] = bf16_value(x);
      }
    } else {
      qlog::fail("load", "%s: dtype %s", n.c_str(), dt.c_str());
    }
    if (want && v.size() != want) qlog::fail("load", "%s: %zu elements on this rank, want %zu", n.c_str(), v.size(), want);
    return v;
  }
  float* f32(const std::string& n, size_t want) {
    auto v = f32h(n, want);
    return dev<float>(v.data(), v.size() * 4);
  }
  size_t b12 = 0, bbf = 0, n12 = 0, nx = 0;  // P4680: 12-bit copies' bytes, bf16 copies kept beside them, values, exceptions
  // a bf16 linear (this rank's slices along n). dec: every decode step reads it → P4680 lin12_load adds P013's 12-bit
  // copy; pf12: P098's prefill tiles over that copy measured no slower than this call's bf16 prefill path
  // (engine/tests/test_lin12.py) — with P098 on, such a Lin keeps only the copy (kPack12Only); the others keep the bf16
  // copy, which M > 64 reads (Lin::dec12). P4680 off: the bf16 copy alone.
  Lin lin(const std::vector<std::string>& names, bool dec = false, bool pf12 = false) {
    for (auto& n : names) want_dt(n, "BF16");
    const int mode = !(dec && patch::on(patch::lin12_load)) ? kPack12None
                     : pf12 && patch::on(patch::lin12_prefill) ? kPack12Only : kPack12Both;
    Lin L = lin_upload(W, names, mode);
    L.dec12 = mode == kPack12Both && !pf12;
    if (L.w) bytes += size_t(L.npad) * L.k * 2;
    if (L.pk) {
      const size_t b = size_t(L.npad / 16) * (L.k / 32) * 768 + L.npad + (size_t(L.npad / 16) + 1) * 4 + size_t(L.pk_nx) * 4;
      bytes += b, b12 += b, n12 += size_t(L.n) * L.k, nx += L.pk_nx;
      if (L.w) bbf += size_t(L.npad) * L.k * 2;
    }
    return L;
  }
  // lin's form with `pad` zero output rows after the tensors' (an output row a 16-B multiple for the row gathers, e.g.
  // P4882's KW: 132 → 136); the same 64-row tiles while npad stays (132 and 136 → 192), so the real columns' bits are
  // lin's
  Lin lin_pad(const std::vector<std::string>& names, int pad, bool dec, bool pf12) {
    for (auto& n : names) want_dt(n, "BF16");
    const int mode = !(dec && patch::on(patch::lin12_load)) ? kPack12None
                     : pf12 && patch::on(patch::lin12_prefill) ? kPack12Only : kPack12Both;
    std::vector<uint8_t> wb;
    int n = 0, k = -1;
    for (const auto& name : names) {
      std::vector<int64_t> sh;
      auto b = W.slice(name, &sh);
      if (sh.size() != 2 || (k >= 0 && sh[1] != k)) qlog::fail("load", "%s: shape", name.c_str());
      k = int(sh[1]), n += int(sh[0]);
      wb.insert(wb.end(), b.begin(), b.end());
    }
    wb.resize(wb.size() + size_t(pad) * k * 2, 0);
    Lin L = lin_make(WMat::BF16, n + pad, k, wb.data(), nullptr, 0, mode);
    L.dec12 = mode == kPack12Both && !pf12;
    if (L.w) bytes += size_t(L.npad) * L.k * 2;
    if (L.pk) {
      const size_t b = size_t(L.npad / 16) * (L.k / 32) * 768 + L.npad + (size_t(L.npad / 16) + 1) * 4 + size_t(L.pk_nx) * 4;
      bytes += b, b12 += b, n12 += size_t(L.n) * L.k, nx += L.pk_nx;
      if (L.w) bbf += size_t(L.npad) * L.k * 2;
    }
    return L;
  }
  // MXFP8 W8A8 from BF16 + qscale_weight: kernels/gemm gemm_upload sees the F32 qscale beside each weight (the official
  // load's rounding, gemm_mx8_from_bf16), this rank's slices concatenated along n
  GemmLin mx8(const std::vector<std::string>& prefixes) {
    std::vector<std::string> names;
    for (const auto& x : prefixes) {
      want_dt(x + ".weight", "BF16");
      want_dt(x + ".qscale_weight", "F32");
      names.push_back(x + ".weight");
    }
    GemmLin L = gemm_upload(W, names);
    if (L.fmt != kGemmMxfp8A8) qlog::fail("load", "%s: GEMM format %d, want MXFP8 W8A8", prefixes[0].c_str(), L.fmt);
    bytes += size_t(L.npad) * L.k + size_t(L.npad) * L.k / 32;
    return L;
  }
  // P4808 / P4809 / P4815 (any on at load, or M5N_W2K_COPY=1 — tests: a load whose runs turn them on later): a shared /
  // dense w2 also as kernels/w2k's per-neuron copy (the decode calls' bytes; which calls take it: the patches at the
  // call, layer.cc)
  GemmLin w2(const std::string& prefix) {
    static const bool copy = patch::on(patch::w2_skip) || patch::on(patch::w2_skip_sh) ||
                             patch::on(patch::w2_skip_sh16) || [] {
                               const char* e = std::getenv(PLUS_ENV("W2K_COPY"));
                               return e && *e == '1';
                             }();
    GemmLin L = mx8({prefix});
    if (copy && w2k_make(L)) bytes += w2k_bytes(L);
    return L;
  }
  // a wide-residual connection (load.h Conn): rd = a reader's prefix ("…reader."), wr = its writer's ("…writer.", or
  // "" for a reader alone)
  Conn conn(const std::string& rd, const std::string& wr) {
    Conn c;
    auto r = f32h(rd + "read_logit", 3);
    for (int s = 0; s < 3; s++) {
      c.logit[s] = r[s];
      const float f = 1.f / (1.f + std::exp(-r[s]));
      c.f[s] = bf16_value(f2bf_rn(f));  // the read factor in bf16 (the fork's .to(x.dtype))
    }
    if (!wr.empty()) {
      auto w = f32h(wr + "write_logit", 3), k = f32h(wr + "discount.retention_logit", 3);
      for (int s = 0; s < 3; s++) {
        c.logit[3 + s] = w[s], c.logit[6 + s] = k[s];
        c.f[3 + s] = (1.f / (1.f + std::exp(-w[s]))) * 2.f;
        c.f[6 + s] = std::fma(1.f / (1.f + std::exp(k[s])), -0.1f, 1.f);
      }
    }
    float blk[18];
    std::memcpy(blk, c.logit, sizeof c.logit);
    std::memcpy(blk + 9, c.f, sizeof c.f);
    c.d = dev<float>(blk, sizeof blk);
    return c;
  }

  DsaW dsa(const std::string& a) {
    DsaW d;
    d.qkv = mx8({a + "wq", a + "wk", a + "wv"});
    d.wo = mx8({a + "wo"});
    const std::string i = a + "indexer.";
    d.iq = mx8({i + "wq_b"});
    // (KW rows of kKwLd = 136: 4 zero outputs past [wk ‖ weights_proj]'s 132 — P4882 gathers KW, 16-B rows)
    d.ikw = lin_pad({i + "wk.weight", i + "weights_proj.weight"}, kKwLd - 132, true, PF12_IKW);
    if (d.qkv.n != 4608 || d.wo.n != kH || d.wo.k != 4096 || d.iq.n != 512 || d.ikw.n != kKwLd)
      qlog::fail("load", "%s: DSA shapes qkv %d, wo %d×%d, wq_b %d, [wk ‖ weights_proj] %d", a.c_str(), d.qkv.n, d.wo.n,
                 d.wo.k, d.iq.n, d.ikw.n);
    if (W.world() == 2) {  // P4940 (load.h DsaW): views, whatever the patch state
      d.qh[0] = gemm_rows(d.qkv, 0, 2048), d.qh[1] = gemm_rows(d.qkv, 2048, 2048), d.kvh = gemm_rows(d.qkv, 4096, 512);
      d.oh[0] = gemm_rows(d.wo, 0, kH / 2), d.oh[1] = gemm_rows(d.wo, kH / 2, kH / 2);
    }
    d.iqn_w = bf(i + "q_input_norm.weight", kH), d.iqn_b = bf(i + "q_input_norm.bias", kH);
    d.ikn_w = bf(i + "k_norm.weight", 128), d.ikn_b = bf(i + "k_norm.bias", 128);
    return d;
  }

  GdpLin gdp(int sub) {
    const std::string a = "layers." + std::to_string(sub) + ".attention.";
    GdpLin g;
    // one merged bf16 GEMM (kernels/gdp: the fork's wqkv_gate and w_decay_beta in one — both bf16 out, fp32 sums)
    g.in = lin({a + "wq.weight", a + "wk.weight", a + "wv.weight", a + "wo_gate.weight", a + "w_decay.weight",
                a + "w_beta.weight"}, true, PF12_GDP_IN);
    g.wo = lin({a + "wo.weight"}, true, PF12_GDP_WO);
    if (patch::on(patch::gdp_owo) && W.world() == 2) {  // P4887: the whole wo (the checkpoint's bytes, no split)
      const auto raw = W.raw(a + "wo.weight");
      const size_t want = size_t(kH) * 2 * kGdpCore * 2;
      if (W.info(a + "wo.weight").dtype != "BF16" || raw.size() != want)
        qlog::fail("load", "%swo.weight: %zu bytes (want the whole bf16 %zu)", a.c_str(), raw.size(), want);
      g.wof = lin_make(WMat::BF16, kH, 2 * kGdpCore, raw.data(), nullptr, 0, kPack12None);
      bytes += size_t(g.wof.npad) * g.wof.k * 2;
    }
    const GdpShape gs = gdp_shape(heads);  // (TP2: kGdpN, kGdpCore, kGdpQKV)
    if (g.in.n != gs.n || g.in.k != kH || g.wo.n != kH || g.wo.k != gs.core)
      qlog::fail("load", "%s: GDP shapes in %d×%d, wo %d×%d", a.c_str(), g.in.n, g.in.k, g.wo.n, g.wo.k);
    g.core = gdp_upload(W, sub);
    if (g.core.heads != heads) qlog::fail("load", "%s: GDP core of %d heads, %d expected", a.c_str(), g.core.heads, heads);
    bytes += size_t(gs.qkv) * 4 * 2 + gs.core * 2 + (heads == kGdpH ? 128 : 256);
    return g;
  }

  MoeW moe(const std::string& p, bool experts) {
    MoeW m;
    m.router = lin({p + "gate.weight"}, true, PF12_ROUTER);
    want_dt(p + "router_biases", "F32");
    m.bias = f32(p + "router_biases", kExperts);
    m.down = lin({p + "routed_expert_down_proj.weight"}, true, PF12_DOWN);
    m.up = lin({p + "routed_expert_up_proj.weight"}, true, PF12_UP);
    m.lnorm = bf(p + "routed_expert_norm.weight", 768);
    m.sc_norm = bf(p + "shortcut_moe_pre_norm.weight", kH);
    m.sh1 = mx8({p + "shared_experts.w1"});
    m.sh2 = w2(p + "shared_experts.w2");
    if (m.router.n != kExperts || m.down.n != 768 || m.up.n != kH || m.sh1.n != shared || m.sh2.k != shared)
      qlog::fail("load", "%s: MoE shapes router %d, down %d, up %d, shared %d / %d", p.c_str(), m.router.n, m.down.n,
                 m.up.n, m.sh1.n, m.sh2.k);
    if (W.world() == 2) {  // P4804 (load.h MoeW): views, whatever the patch state
      m.rh[0] = lin_rows(m.router, 0, kExperts / 2), m.rh[1] = lin_rows(m.router, kExperts / 2, kExperts / 2);
      m.dh[0] = lin_rows(m.down, 0, 384), m.dh[1] = lin_rows(m.down, 384, 384);
      m.uh[0] = lin_rows(m.up, 0, kH / 2), m.uh[1] = lin_rows(m.up, kH / 2, kH / 2);  // (P4816)
    }
    if (experts) {
      m.ex = moe_upload(W, p);
      bytes += moe_expert_bytes(kMoeHidden / W.world());
    }
    return m;
  }
};

void free_dsa(DsaW& d) {
  gemm_free(d.qkv), gemm_free(d.wo), gemm_free(d.iq), lin_free(d.ikw);
  for (bf16* p : {d.iqn_w, d.iqn_b, d.ikn_w, d.ikn_b})
    if (p) cudaFree(p);
}
void free_moe(MoeW& m) {
  lin_free(m.router), lin_free(m.down), lin_free(m.up);
  w2k_free(m.sh2);
  gemm_free(m.sh1), gemm_free(m.sh2);
  for (void* p : {(void*)m.bias, (void*)m.lnorm, (void*)m.sc_norm})
    if (p) cudaFree(p);
  if (m.ex) moe_free(m.ex), m.ex = nullptr;
}

}  // namespace

ModelW load_model(const Weights& W, const LoadOpts& o) {
  if (W.world() != 1 && W.world() != 2)
    qlog::fail("load", "world %d: the tensor table's placement is TP2 (2) or one GPU (1)", W.world());
  const auto t0 = std::chrono::steady_clock::now();
  Loader ld{W, 0};
  const int wd = W.world();
  ld.heads = kGdpHeads / wd, ld.dense = kDenseHidden / wd, ld.shared = kSharedHidden / wd, ld.vocab = kVocab / wd;
  ModelW M;
  // hybrid_layer_pattern (params.json; tools/tensor_table.py checks the checkpoint against it): M GDP, * DSA, E MoE,
  // - dense FFN — a block is a mixer and at most one FFN
  const std::string pat = kPattern;
  int ng = 0, nd = 0;
  for (int i = 0; i < int(pat.size()); i++) {
    const char ch = pat[i];
    if (ch == 'M' || ch == '*') {
      BlockW B;
      B.mix = i, B.dsa = ch == '*';
      (B.dsa ? B.di : B.gi) = B.dsa ? nd++ : ng++;
      M.blocks.push_back(B);
      continue;
    }
    if (M.blocks.empty() || M.blocks.back().fsub >= 0) qlog::fail("load", "pattern: sublayer %d has no mixer", i);
    BlockW& B = M.blocks.back();
    B.fsub = i, B.ffn = ch == '-' ? 'd' : 'm';
  }
  if (int(M.blocks.size()) != kBlocks || ng != kGdpLayers || nd != kDsaLayers)
    qlog::fail("load", "pattern: %zu blocks, %d GDP, %d DSA", M.blocks.size(), ng, nd);
  for (auto& B : M.blocks) {
    qlog::where_layer() = B.mix;
    const std::string p = "layers." + std::to_string(B.mix) + ".";
    B.attn = ld.conn(p + "attention_connection.reader.", p + "attention_connection.writer.");
    B.attn_norm = ld.bf(p + "attention_norm.weight", kH);
    if (B.dsa) B.d = ld.dsa(p + "attention.");
    else B.g = ld.gdp(B.mix);
    if (B.ffn) {
      // an MoE's tensors sit under its mixer's index, a dense FFN's under its own (docs/model.md)
      const std::string own = "layers." + std::to_string(B.fsub) + ".";
      const std::string f = W.has(own + "ffn_norm.weight") ? own : p;
      B.ffnc = ld.conn(f + "ffn_connection.reader.", f + "ffn_connection.writer.");
      B.ffn_norm = ld.bf(f + "ffn_norm.weight", kH);
      if (B.ffn == 'd') {
        B.f.w1 = ld.mx8({f + "ffn.ffn.w1"});
        B.f.w2 = ld.w2(f + "ffn.ffn.w2");
        if (B.f.w1.n != ld.dense || B.f.w2.k != ld.dense)
          qlog::fail("load", "%s: dense %d / %d", f.c_str(), B.f.w1.n, B.f.w2.k);
      } else {
        B.sc = ld.conn(f + "shortcut_moe_reader.", "");
        B.m = ld.moe(f, o.experts);
      }
    }
  }
  qlog::where_layer() = -1;
  {
    auto e = W.slice("tok_embeddings.weight");  // this rank's vocabulary half (d0; world 1: whole)
    if (e.size() != size_t(ld.vocab) * kH * 2) qlog::fail("load", "tok_embeddings: %zu bytes on this rank", e.size());
    M.embed = ld.dev<bf16>(e.data(), e.size());
  }
  M.head = ld.lin({"output.weight"}, true, PF12_HEAD);
  if (M.head.n != ld.vocab || M.head.k != kH) qlog::fail("load", "output: %d×%d on this rank", M.head.n, M.head.k);
  // P840: the INT8 screen + bound from the same rows (kernels/cert) — both worlds (TP2: its verify steps of ≥ 2 rows,
  // model.cc)
  if (patch::on(patch::cert_head)) {
    ld.want_dt("output.weight", "BF16");
    auto b = W.slice("output.weight");
    cert_build(M.cert, reinterpret_cast<const uint16_t*>(b.data()), ld.vocab, kH, kCertCap, kCertRows);
    ld.bytes += M.cert.bytes;
  }
  M.norm = ld.bf("norm.weight", kH);
  M.readout = ld.conn("wide_residual_readout.", "");
  M.bytes = ld.bytes;
  qlog::info("load", "rank%d · weights %.2f GiB on the device (experts %s; P4680 12-bit copies %.2f GiB, bf16 kept beside "
             "them %.2f GiB, exceptions %.4f %%) · %.0f s", W.rank(), M.bytes / double(1 << 30), o.experts ? "in" : "out",
             ld.b12 / double(1 << 30), ld.bbf / double(1 << 30), ld.n12 ? 100.0 * ld.nx / ld.n12 : 0.0,
             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  return M;
}

void free_model(ModelW& M) {
  for (auto& B : M.blocks) {
    for (Conn* c : {&B.attn, &B.ffnc, &B.sc})
      if (c->d) cudaFree(c->d), c->d = nullptr;
    for (bf16* p : {B.attn_norm, B.ffn_norm})
      if (p) cudaFree(p);
    lin_free(B.g.in), lin_free(B.g.wo), lin_free(B.g.wof);
    if (B.g.core.conv_w) cudaFree(const_cast<bf16*>(B.g.core.conv_w));  // (gdp_upload's one block)
    free_dsa(B.d);
    w2k_free(B.f.w2);
    gemm_free(B.f.w1), gemm_free(B.f.w2);
    free_moe(B.m);
  }
  M.blocks.clear();
  if (M.embed) cudaFree(M.embed), M.embed = nullptr;
  lin_free(M.head);
  cert_free(M.cert);
  if (M.norm) cudaFree(M.norm), M.norm = nullptr;
  if (M.readout.d) cudaFree(M.readout.d), M.readout.d = nullptr;
}

}  // namespace PLUS_NS
