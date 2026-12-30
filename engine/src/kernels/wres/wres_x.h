// wres_x.h — Mistral 5 Nano's own fused all-reduce + wide-residual step (P4946 ar_wres, layer.cc ar.mix): the GDP
// mixer's all-reduce whose call also carries P4804's rx rows (kernels/moe moe_rx_pack / moe_cand_pack). Those rows are
// not interleaved with U's: U [M][H] then rx [M][ldx] right after U's M rows (one contiguous all-reduce in the base).
// The fused call's wire row m is [U row m (H) | rx row m (ldx)] (Comm::ar_rows ld = wl = H + ldx, buf = U): CTA m sends
// both, sums both with the peer's (all_reduce_bf16's bf16(float(a) + float(b)) — the bytes the base all-reduce leaves
// in each place) and runs wres_step's step from U row m's sums (common kernels/wres wres_ar_step's body, two 0). The
// rest — ld H alone, no rx — is the common wres_ar_step (kernels/wres/wres.h).
#pragma once
#include "kernels/wres/wres.h"

namespace PLUS_NS {

// P4948 ar_route: the MoE route of the summed rx row in the same kernel (after the step, warp 0 of the row's CTA, from
// the row in shared memory) — kernels/moe/route_dev.cuh route_rx_row (P4804's logits form, ldx kRxW) or route_c_row
// (P4945's candidates, ldx kRcW): moe_route_rx's / moe_route_crx's arithmetic on the same bytes → ids / w [M][10]
struct WresRoute {
  const float* bias = nullptr;  // router_biases fp32 [512]
  int* ids = nullptr;           // [M][10]
  float* w = nullptr;           // [M][10]
  bool cand = false;            // the rx row is P4945's candidates' form
};
// d: Comm::ar_rows' descriptor (buf = U, ld = wl = H + ldx; ldx a multiple of 8, ≤ H); rx [M][ldx]; ro: P4948's route
// (null: none). Launched as a programmatic dependent when d says so (P077)
void wres_ar_step_x(const ArRowsDesc& d, bf16* rx, int ldx, bf16* S, int lds, const WresWrite* wr, const WresRead* r,
                    int nr, cudaStream_t s, const WresRoute* ro = nullptr);

// ---- P4816 moe_lat_mix (TP2 decode / verify, layer.cc ar.lat / wr.ffn in its steps): an MoE block's FFN update is
// routed + shared where the routed (the latent up) was computed by output halves — rank r its H / 2 columns — into a
// halves region up [2][T][H / 2] (half h: columns h · H / 2 … of every row, contiguous: kernels/linear writes [T][n]),
// the latent norm writing −0.0 into the other half. The FFN all-reduce's region: the shared w2's partial rows sh [T][H]
// then the halves (up = sh + T · H) — the plain all-reduce of its 2 · T · H elements leaves the shared sums and both
// halves exactly (x + (−0) = x).
// wres_step_u: wres_step's write (wr's logits; wr->u / u2 not read) with the update fl(up) + fl(sh) per column — the
// base's routed u + shared u2 (k_wres's fadd order) from the two places — then nr ≤ 2 reads: the same bits as wres_step
// with u = the whole up [T][H], u2 = sh. A programmatic launch (k_wres's)
void wres_step_u(bf16* S, int lds, int T, const bf16* sh, const bf16* up, const WresWrite* wr, const WresRead* r,
                 int nr, cudaStream_t s);
// wres_ar_step_u: the all-reduce in the transport's fused kernel (Comm::ar_rows(sh, T, 2H, H + H / 2): d's buf = sh,
// ld 2H — the region's 2 · H elements a row — the wire row [sh row (H) | this rank's half of the row (H / 2)]): the
// shared summed (all_reduce_bf16's add, stored back), the peer's half received into its place in up, then
// wres_step_u's step from them (common wres_ar_step's two-2 form with the halves in their own region) — the same bits
// as the plain all-reduce of the region then wres_step_u
void wres_ar_step_u(const ArRowsDesc& d, bf16* up, bf16* S, int lds, const WresWrite* wr, const WresRead* r, int nr,
                    cudaStream_t s);

}  // namespace PLUS_NS
