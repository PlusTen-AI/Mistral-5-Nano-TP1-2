// moe_load.cc — a MoE layer's 512 routed experts from the checkpoint (this rank's slices through the tensor table) into
// kernels/moe's layout (moe.h moe_upload). Table rules: <prefix>experts.<e>.w1.weight / .w1.weight_scale split d0 (the
// rank's 2048 hidden rows), .w2.weight / .w2.weight_scale split d1 (its 2048 hidden columns: 1024 code bytes, 64 scales);
// world 1 (tools/tensor_table.py --world 1): every one whole — the experts at hidden 4096 (kernels/moe moe_alloc).
// moe_finish keeps one scale form (P1200).
#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

#include "core/log.h"
#include "core/weights.h"
#include "kernels/moe/moe.h"

namespace PLUS_NS {

MoeExperts* moe_upload(const Weights& W, const std::string& prefix) {
  if (W.world() != 1 && W.world() != 2) qlog::fail("moe", "world %d (1 or 2)", W.world());
  const int hid = kMoeHidden / W.world();  // this rank's expert hidden (TP2: kMoeHiddenR)
  MoeExperts* E = moe_alloc(hid);
  std::atomic<int> next{0};
  std::vector<std::thread> th;
  const int nt = std::max(1, std::min(load_threads(), 8));
  for (int i = 0; i < nt; i++)
    th.emplace_back([&] {
      for (int e; (e = next.fetch_add(1)) < kMoeExperts;) {
        const std::string p = prefix + "experts." + std::to_string(e) + ".";
        auto get = [&](const char* n, int64_t r, int64_t c) {
          std::vector<int64_t> sh;
          auto v = W.slice(p + n, &sh);
          if (sh.size() != 2 || sh[0] != r || sh[1] != c)
            qlog::fail("moe", "%s%s: shape [%lld, %lld] on this rank, want [%lld, %lld]", p.c_str(), n,
                       sh.size() > 0 ? (long long)sh[0] : -1LL, sh.size() > 1 ? (long long)sh[1] : -1LL, (long long)r,
                       (long long)c);
          return v;
        };
        const auto w1 = get("w1.weight", hid, kMoeLatent / 2);
        const auto s1 = get("w1.weight_scale", hid, kMoeLatent / 32);
        const auto w2 = get("w2.weight", kMoeLatent, hid / 2);
        const auto s2 = get("w2.weight_scale", kMoeLatent, hid / 32);
        moe_expert_put(E, e, w1.data(), s1.data(), w2.data(), s2.data());
      }
    });
  for (auto& x : th) x.join();
  moe_finish(E, prefix.c_str());
  return E;
}

}  // namespace PLUS_NS
