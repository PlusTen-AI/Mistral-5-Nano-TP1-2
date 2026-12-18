// gemm.cu — Mistral 5 Nano's build of the format GEMM library (common kernels/gemm, contract gemm.h): MXFP8 W8A8 (the
// BF16 + qscale trunk rounded at load, gemm_upload → gemm_mx8_from_bf16) with the fork's activation rule (ActMxBc,
// PLUS_GEMM_MXBC) and the clamped squared ReLU epilogue (params.json squared_relu_tanh_clamp_scale 16); fp8b is built
// with it (PLUS_GEMM_FB) but not used. The library's schedule switches at their defaults (the forms GLM measured:
// P1015 / P1101 / P1014 / P1016 — no Nano patch numbers until a Nano measurement picks otherwise), P900 tune.
#define PLUS_GEMM_MXBC 1
#include "kernels/gemm/gemm_impl.cuh"
#include "model/patches.h"

namespace PLUS_NS {

GemmModel gemm_model() {
  GemmModel m;
  m.mx_bc = true;     // the fork's MXFP8 activation rule (wide_residual.py:88-96)
  m.relu2_c = 16.f;   // squared_relu_tanh_clamp_scale
  m.tune = patch::on(patch::tune);  // P900
  return m;
}

}  // namespace PLUS_NS
