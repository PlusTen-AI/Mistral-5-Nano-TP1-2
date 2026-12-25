// dflash.cc — Mistral 5 Nano's DFlash-2 drafter on the common library (contract: dflash.h, core/drafter.h). From Muse
// Glimmer 1.5's wrapper (models/muse-glimmer-1.5 model/dflash.cc): the shape, the config check and the 4-bit source.
#include "model/dflash.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>

#include "core/log.h"
#include "model/patches.h"

namespace PLUS_NS {

dsk::Config Dflash2::config() {
  dsk::Config c;
  c.kind = dsk::Backbone::kQwen3, c.markov = dsk::Markov::kSelector;
  c.hidden = kDflHidden, c.layers = kDflLayers, c.qheads = 16, c.kvheads = 2, c.inter = 6144;
  c.block = kDflBlock, c.anchor_first = false;  // the anchor row + 15 mask rows: drafts from the mask rows
  // is_causal true, sliding_window 2048: row j (position p + j) sees keys max(0, p + j − 2047) … p + j (SpecForge
  // dflash_mask.py: the context below the anchor from anchor + j − (window − 1), the block rows ≤ j) — kernels/dsk attn
  // causal 1
  c.causal = true, c.window = 2048, c.row_window = false;
  c.ntaps = kDflTaps, c.vocab = kDflVocab, c.vocab_real = kDflVocab, c.mask_token = kDflMask;
  c.mrank = 256, c.sel_topk = kDflTopK, c.conv_group = 16;
  c.confidence = false, c.draw_trunc = false;  // draws at the temperature only (the selector walk's softmax(S / T))
  c.eps = 1e-6f, c.theta = 1e4f;
  // SpecForge's CUDA path's rounding points (dflash.h): the fused conv's fp32 coefficients and taps with one rounding,
  // the candidates the top 32 of the bf16 head values, S = unary + bf16(pair) kept fp32 — Config::muse_round's points;
  // its 16-bit decode of the 4-bit linears (lin_nvfp4_muse form 1, c = fl(e4m3 · g))
  c.muse_round = true;
  return c;
}

namespace {
// "key": <number> of a JSON text (the first occurrence; NaN when missing)
double num(const std::string& j, const std::string& key) {
  const size_t a = j.find("\"" + key + "\"");
  if (a == std::string::npos) return NAN;
  const size_t c = j.find(':', a);
  return c == std::string::npos ? NAN : std::strtod(j.c_str() + c + 1, nullptr);
}
// "key": <literal> (true / false / "text" …) of a JSON text, "" when missing
std::string lit(const std::string& j, const std::string& key) {
  const size_t a = j.find("\"" + key + "\"");
  if (a == std::string::npos) return "";
  size_t c = j.find(':', a);
  if (c == std::string::npos) return "";
  c = j.find_first_not_of(" \t\r\n", c + 1);
  if (c == std::string::npos) return "";
  size_t e = j.find_first_of(",}\n", c);
  while (e > c && (j[e - 1] == ' ' || j[e - 1] == '\r' || j[e - 1] == '\t')) e--;
  return j.substr(c, e - c);
}
}  // namespace

std::string Dflash2::cfg_check(const std::string& j) {
  if (j.empty()) return "config.json missing";
  const dsk::Config c = config();
  const struct {
    const char* k;
    double v;
  } want[] = {{"hidden_size", double(c.hidden)},         {"num_hidden_layers", double(c.layers)},
              {"num_attention_heads", double(c.qheads)}, {"num_key_value_heads", double(c.kvheads)},
              {"intermediate_size", double(c.inter)},    {"head_dim", 128.0},
              {"block_size", double(c.block)},           {"sliding_window", double(c.window)},
              {"vocab_size", double(c.vocab)},           {"selector_rank", double(c.mrank)},
              {"selector_top_k", double(c.sel_topk)},    {"conv_group_size", double(c.conv_group)},
              {"conv_kernel_size", 2.0},                 {"mask_token_id", double(c.mask_token)},
              {"rope_theta", double(c.theta)},           {"num_target_layers", double(kDflTargetLayers)}};
  std::string bad;
  char b[160];
  for (const auto& w : want)
    if (!(num(j, w.k) == w.v)) std::snprintf(b, sizeof b, "%s %g (built for %g); ", w.k, num(j, w.k), w.v), bad += b;
  if (!(std::fabs(num(j, "rms_norm_eps") - double(c.eps)) < 1e-12))
    std::snprintf(b, sizeof b, "rms_norm_eps %g (built for %g); ", num(j, "rms_norm_eps"), double(c.eps)), bad += b;
  if (j.find("\"DFlash2DraftModel\"") == std::string::npos) bad += "architectures: not DFlash2DraftModel; ";
  if (lit(j, "is_causal") != "true") bad += "is_causal not true; ";
  if (lit(j, "tap_mode") != "\"readout\"") bad += "tap_mode not \"readout\" (built for the mixer-input readouts); ";
  if (lit(j, "arch") != "\"A\"") bad += "dflash_config arch not \"A\"; ";
  if (lit(j, "hidden_act") != "\"silu\"") bad += "hidden_act not silu; ";
  // the identity draft transforms (absent = identity): output_multiplier / final_logit_softcapping on the candidates,
  // input_embedding_scale on the embedding (SpecForge transform_unary_logits)
  for (const char* k : {"output_multiplier", "input_embedding_scale"})
    if (!std::isnan(num(j, k)) && num(j, k) != 1.0)
      std::snprintf(b, sizeof b, "%s %g (built for 1); ", k, num(j, k)), bad += b;
  if (!std::isnan(num(j, "final_logit_softcapping")) && num(j, "final_logit_softcapping") > 0)
    bad += "final_logit_softcapping set (built for none); ";
  // target_layer_ids in order
  size_t a = j.find("\"target_layer_ids\"");
  a = a == std::string::npos ? a : j.find('[', a);
  for (int i = 0; i < kDflTaps; i++) {
    const long v = a == std::string::npos ? -1 : std::strtol(j.c_str() + a + 1, nullptr, 10);
    if (v != kDflTapLayer[i]) {
      std::snprintf(b, sizeof b, "target_layer_ids[%d] %ld (built for %d); ", i, v, kDflTapLayer[i]), bad += b;
      break;
    }
    a = j.find(',', a + 1);
  }
  return bad;
}

// ---- the 4-bit source: kernels/linear lin_make_nvfp4's quantization (linear.cu) with a group's global scale -------
namespace {
// e4m3 (fn) of a finite v ≥ 0, saturating at 448, round to nearest even (the device's __nv_cvt_float_to_fp8
// __NV_SATFINITE __NV_E4M3 for these values): the 127 finite non-negative codes are monotone in value
struct E4m3Tab {
  float v[127];
  E4m3Tab() {
    for (int c = 0; c < 127; c++) {
      const int e = c >> 3, m = c & 7;
      v[c] = e ? std::ldexp(1.f + m / 8.f, e - 7) : std::ldexp(m / 8.f, -6);
    }
  }
  uint8_t enc(float x) const {
    if (!(x > 0.f)) return 0;
    if (x >= v[126]) return 126;
    int lo = 0, hi = 126;  // v[lo] ≤ x < v[hi]
    while (hi - lo > 1) {
      const int md = (lo + hi) / 2;
      (v[md] <= x ? lo : hi) = md;
    }
    const float dl = x - v[lo], dh = v[hi] - x;
    if (dl < dh) return uint8_t(lo);
    if (dh < dl) return uint8_t(hi);
    return uint8_t((lo & 1) ? hi : lo);  // a tie: the even code
  }
};
const E4m3Tab& e4m3() {
  static const E4m3Tab t;
  return t;
}
float bf2f(uint16_t u) {
  const uint32_t w = uint32_t(u) << 16;
  float f;
  std::memcpy(&f, &w, 4);
  return f;
}
uint8_t e2m1(float v) {  // linear.cu lin_make_nvfp4's thresholds
  const float x = std::fabs(v);
  const uint8_t m = x <= 0.25f ? 0 : x < 0.75f ? 1 : x <= 1.25f ? 2 : x < 1.75f ? 3 : x <= 2.5f ? 4 : x < 3.5f ? 5 : x <= 5.f ? 6 : 7;
  return uint8_t((v < 0.f ? 8 : 0) | m);
}
template <class F>
void par_rows(int64_t n, F f) {
  const int T = int(std::max(1u, std::min(32u, std::thread::hardware_concurrency())));
  std::vector<std::thread> th;
  for (int t = 0; t < T; t++)
    th.emplace_back([&, t] {
      for (int64_t r = t; r < n; r += T) f(r);
    });
  for (auto& x : th) x.join();
}
float amax_bf16(const std::vector<uint8_t>& w) {
  const uint16_t* p = reinterpret_cast<const uint16_t*>(w.data());
  const size_t n = w.size() / 2;
  float a = 0.f;
  for (size_t i = 0; i < n; i++) a = std::max(a, std::fabs(bf2f(p[i])));
  return a;
}
// the fused Lin a 4-bit matrix belongs to (its global scale is the group's): "" = kept BF16
std::string group_of(const std::string& n) {
  auto has = [&](const char* s) { return n.find(s) != std::string::npos; };
  if (n == "fc.weight") return n;
  if (n.rfind("layers.", 0) != 0) return "";
  const std::string L = n.substr(0, n.find('.', 7));  // "layers.<l>"
  if (has(".self_attn.k_proj.weight")) return "k";
  if (has(".self_attn.v_proj.weight")) return "v";
  if (has(".mlp.gate_proj.weight") || has(".mlp.up_proj.weight")) return L + ".gu";
  if (has(".self_attn.q_proj.weight") || has(".self_attn.o_proj.weight") || has(".mlp.down_proj.weight")) return n;
  return "";
}
struct Q4 {
  std::unique_ptr<StFile> st;
  std::map<std::string, float> g;  // group → global scale
  std::mutex mu;
  long sub = 0;
  float gscale(const std::string& grp) {
    std::lock_guard<std::mutex> lk(mu);
    auto it = g.find(grp);
    if (it != g.end()) return it->second;
    float a = 0.f;
    for (const auto& [name, e] : st->tensors())
      if (group_of(name) == grp) {
        if (e.dtype != "BF16") qlog::fail("dflash", "%s: %s (the 4-bit source takes the BF16 checkpoint)", name.c_str(),
                                          e.dtype.c_str());
        a = std::max(a, amax_bf16(st->bytes(e)));
      }
    const float gs = a > 0.f ? a / (448.f * 6.f) : 1.f;  // (lin_make_nvfp4: amax / (448 · 6), 1 for a zero matrix)
    g[grp] = gs;
    return gs;
  }
};
}  // namespace

dsk::Source Dflash2::q4_source(const std::string& file, long* nsub) {
  auto q = std::make_shared<Q4>();
  q->st = std::make_unique<StFile>(file, "dflash");
  return [q, nsub](const std::string& name) {
    const StFile::Ent& e = q->st->at(name);
    dsk::Tensor t;
    t.shape = e.shape;
    const std::string grp = group_of(name);
    if (grp.empty()) {  // as stored
      if (e.dtype == "BF16") t.fmt = dsk::kTBF16;
      else if (e.dtype == "F32") t.fmt = dsk::kTF32;
      else qlog::fail("dflash", "%s: dtype %s", name.c_str(), e.dtype.c_str());
      t.w = q->st->bytes(e);
      return t;
    }
    if (e.dtype != "BF16" || e.shape.size() != 2 || e.shape[1] % 16)
      qlog::fail("dflash", "%s: BF16 [n, k % 16] expected for its 4-bit form", name.c_str());
    const float g = q->gscale(grp);
    const int64_t n = e.shape[0], k = e.shape[1], G = k / 16;
    const std::vector<uint8_t> w = q->st->bytes(e);
    const uint16_t* x = reinterpret_cast<const uint16_t*>(w.data());
    t.fmt = dsk::kTNVFP4, t.g = g;
    t.w.assign(size_t(n) * k / 2, 0), t.sc.assign(size_t(n) * G, 0x38);  // zero groups: codes 0, scale 1
    std::vector<long> sub(size_t(n), 0);
    const E4m3Tab& E = e4m3();
    par_rows(n, [&](int64_t r) {
      for (int64_t j = 0; j < G; j++) {
        const uint16_t* v = x + size_t(r) * k + 16 * j;
        float a = 0.f;
        for (int i = 0; i < 16; i++) a = std::max(a, std::fabs(bf2f(v[i])));
        const uint8_t sb = E.enc(a / (6.f * g));
        const float sf = sb == 0 ? 0.f : E.v[sb];
        if (sf == 0.f) continue;
        if (sf < 0x1p-6f) sub[size_t(r)]++;
        t.sc[size_t(r) * G + j] = sb;
        uint8_t* c = t.w.data() + size_t(r) * k / 2 + 8 * j;
        for (int i = 0; i < 16; i += 2)
          c[i / 2] = uint8_t(e2m1(bf2f(v[i]) / (sf * g)) | (e2m1(bf2f(v[i + 1]) / (sf * g)) << 4));
      }
    });
    long ns = 0;
    for (long s : sub) ns += s;
    if (nsub) *nsub += ns;
    return t;
  };
}

void Dflash2::load(const Init& in, const dsk::Hooks& hooks, cudaStream_t s) {
  dsk::Config c = config();
  if (in.zlab) c.muse_round = false;
  const size_t sl = in.file.rfind('/');
  const std::string dir = sl == std::string::npos ? "." : in.file.substr(0, sl);
  std::string j;
  {
    std::ifstream f(dir + "/config.json");
    if (f) {
      std::stringstream ss;
      ss << f.rdbuf();
      j = ss.str();
    }
  }
  const std::string bad = cfg_check(j);
  if (!bad.empty()) qlog::fail("dflash", "%s/config.json: %s", dir.c_str(), bad.c_str());
  dsk::Drafter::Init di;
  di.cfg = c, di.rank = in.rank, di.world = in.world, di.comm = in.comm, di.slots = in.slots;
  di.max_rows = std::max(64, c.block * in.slots);
  // K and V bf16 (the card's ring: 5,120 B a token at BF16 — V past e4m3's range is not checked here: bf16 holds it)
  di.ctx_rows = in.ctx_rows, di.k_fp8 = false, di.v_fp8 = false;
  di.pre_cut = false;  // the whole file: each rank cuts its part
  di.whole_m = in.whole_m;
  q4_subnormal = 0;
  d.load(di, q4_source(in.file, &q4_subnormal), hooks, s);
}

}  // namespace PLUS_NS
