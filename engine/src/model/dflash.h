// dflash.h — Mistral 5 Nano's second drafter: DFlash-2, tlwu/NemoChonk-Nano-95B-A7B-DFlash2 @9ab9d4aa (BF16, 1.12 GB;
// config.json: DFlash2DraftModel, 5 Qwen3-style layers, hidden 3072, GQA 16 / 2 × 128, SwiGLU 6144, RMSNorm eps 1e-6,
// RoPE θ 1e4 (default, neox) on the draft positions, every layer "sliding_attention" window 2048 with is_causal TRUE —
// causal inside the 16-row block —; dflash_config block 16, mask token 999, target_layer_ids 5 21 39 57 72, tap_mode
// "readout", conv 2 taps group 16, selector rank 256 top 32, arch "A"; the target's embedding and lm_head shared, not
// stored) on the common drafter library (core/drafter.h Markov::kSelector + Config::conv_group; kernels/dsk dsk + dfl2 —
// top 32 and 128 query rows a kv head are the library's `top` / attention parts). Starting point: Muse Glimmer 1.5's
// wrapper on the same library (models/muse-glimmer-1.5 model/dflash.{h,cc}; its unit 12-19: drafts == the reference
// walk), the shape, the mask and the weights' 4-bit form changed; the round rule (model/dfl_len.h) is Glimmer's.
// Behaviour (the card's reference): SpecForge `DFlash2DraftModel` (sgl-project/SpecForge @0829fb73 — the last tree with
// specforge/modeling/draft/dflash2.py, the module the card imports — DFlashGroupedConv, Qwen3DFlash2DecoderLayer,
// CandidateSelector.score_candidates / greedy_path, _sample_draft_tokens: the candidates = topk(lm_head(h).float(), 32)
// of the bf16 head output; dflash_mask.py create_dflash_sdpa_mask: row j of the block sees the context keys kp < anchor
// with kp ≥ anchor + j − 2047, and — is_causal — the block rows ≤ j). Rounding points: SpecForge's CUDA path — the
// fused Triton conv (dflash2_conv_triton.py: fp32 coefficients base + delta, fp32 sum of the taps, one rounding), S =
// unary (fp32 of the bf16 head value) + bf16 transition, kept fp32 — which are Config::muse_round's points (dfl2.h
// conv2 / cand_pack / sel_edges muse); the rest at the common kernels' (bf16 forward). The drafts only propose: the
// target verifies every one.
//   weights  4-bit (12-12 drafter rule) from the BF16 checkpoint at load, as Glimmer's assistant is: q / k / v / o,
//            gate / up / down, fc NVFP4 W4A16 — quantized here on the host by kernels/linear lin_make_nvfp4's rule
//            (amax / (448 · 6) a group, e4m3 satfinite scales a 16, its e2m1 thresholds) with one global scale a fused
//            Lin: every layer's k_proj together (the context K Lin), every layer's v_proj together (the context V Lin),
//            each layer's gate ‖ up, each other matrix on its own — and read in Config::muse_round's 16-bit decode
//            (lin_nvfp4_muse form 1); what Glimmer's modelopt pack kept BF16 stays BF16 (the convs' kernel_projection
//            and base_kernel, hidden_projection, the two codebooks, norms). world 1: whole; world 2: cut at load (q 8 /
//            kv 1 heads, inter 3072, fc 1536 output rows a rank + a row gather; the convs, hidden_projection, the
//            codebooks whole on both ranks)
//   taps     tap_mode "readout": the normalized INPUT of target layers 5, 21, 39, 57's mixer — the attention-norm read
//            of DSA blocks 3, 12, 22, 32 (layer.h A: RMSNorm of the wide residual's σ-read, × attention_norm) — and 72 =
//            the final readout feeding the lm_head (HN: readout read + final norm), bf16, concatenated in that order:
//            [M][5 · 3072], row stride 15360. Context rows: fc → hidden_norm → every layer's k (k_norm, RoPE) / v — no
//            input norm, no conv
//   target   Hooks::embed — the target's BF16 embedding rows (this rank's vocabulary rows + the bf16 all-reduce at world
//            2: exact); Hooks::head — this rank's vocabulary part of the head's fp32 logits from the MTP's draft-only
//            NVFP4 head copy (model/mtp.h kMtpHeadNvfp4; else the target's bf16 lm_head): M = 16 · B rows
//   drafts   15 a round (every mask row), each with its q probability (drawn: the walk's own; greedy: the walk row's
//            softmax at T 1 at its argmax — greedy_conf_rows); the verify rows by model/dfl_len.h over the round-cost
//            table — one rule for every temperature and round size
//   KV       a ring per slot and layer (Caches ring kind): ring_rows() 2176 rows (window + block + 64) × row_bytes().
//            K and V bf16 (the card's ring: 5,120 B a token at BF16) — world 1 1024 B, world 2 512 B a row: 5 layers →
//            11.1 MB a slot (world 1), 5.6 MB a slot a rank (world 2)
#pragma once
#include <string>

#include "core/drafter.h"

namespace PLUS_NS {

constexpr int kDflHidden = 3072, kDflVocab = 262144, kDflTargetLayers = 72;
constexpr int kDflLayers = 5, kDflTaps = 5, kDflBlock = 16, kDflDrafts = kDflBlock - 1, kDflMask = 999;
constexpr int kDflTopK = 32;
// the checkpoint's target_layer_ids (tap_mode "readout"): the mixer inputs of sublayers 5, 21, 39, 57 (DSA blocks 3,
// 12, 22, 32 of the 40 — layer.cc reads their attention-norm rows) and 72 (the final readout)
constexpr int kDflTapLayer[kDflTaps] = {5, 21, 39, 57, 72};
constexpr int kDflTapBlock[kDflTaps - 1] = {3, 12, 22, 32};  // the program blocks whose mixer read is tap 0 … 3
constexpr int kDflTapsW = kDflTaps * kDflHidden;              // a row's taps: 15360 bf16
// context rows a ctx call at most: a prompt chunk's last ring_rows() (2176: the only rows a later block reads — the
// ring keeps the newest) + one verify step's (≤ 128 a decode-kind step)
constexpr int kDflCtxRows = 2304;
// the tap index of program block L (−1: none; the final readout is tap 4, after the last block)
constexpr int dfl_tap_block(int L) {
  for (int i = 0; i < kDflTaps - 1; i++)
    if (kDflTapBlock[i] == L) return i;
  return -1;
}

struct Dflash2 {
  struct Init {
    // the drafter checkpoint's model.safetensors (whole; config.json beside it is checked) — dev tools: /draft
    // (MODELS_DRAFT), else M5N_DFLASH2
    std::string file;
    int rank = 0, world = 1;
    PComm* comm = nullptr;  // world > 1
    int slots = 1;          // sequences a draft call at most (16 · slots rows a call)
    int ctx_rows = kDflCtxRows;
    bool whole_m = true;    // P3340 dfl_whole_m: every linear at its call's whole M (Glimmer's form)
    // tests: the 4-bit weights read in the exact form (w = e2m1 · e4m3 · g, one fp32 scale on the sums) instead of
    // the muse 16-bit decode; and the conv / candidates / selector at z-lab's bf16 points (Config::muse_round off)
    bool zlab = false;
  };
  static dsk::Config config();  // the drafter's shape (load checks it against config.json)
  // the checkpoint's config.json beside `file` against config() → mismatch lines (empty: it matches); "" read: missing
  static std::string cfg_check(const std::string& config_json);
  // the BF16 checkpoint as the library's Source with the 4-bit matrices quantized at load (above); subnormal e4m3
  // scales counted in *nsub (lin_make_nvfp4 keeps them: its kernels read them exactly)
  static dsk::Source q4_source(const std::string& file, long* nsub = nullptr);
  void load(const Init& in, const dsk::Hooks& hooks, cudaStream_t s);
  dsk::Drafter d;
  long q4_subnormal = 0;
};

}  // namespace PLUS_NS
