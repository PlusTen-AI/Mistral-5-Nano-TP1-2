# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) — what one forward pass computes

The math this engine implements, written from the model maker's serving code: Mistral's vLLM fork
`github.com/mistral/Mistral5-NemoChonk-Preview` @ `16916ca8d880553d3fa46e40715654c1b6d2f2c3` (model files
`vllm/models/mistral/mistral_large5/nvidia/`, config `vllm/transformers_utils/configs/mistral.py`; below `F/` = the model
folder, `cfg` = the config file). Checkpoint `mistralai/NemoChonk-Nano-95B-A7B-Preview` @
`734979ee6f2e51b194a223139ce58b00f7a6dde2` (Mistral format: `params.json`, `tekken.json`, 4 `consolidated-*` shards,
63.28 GB). Read 2026-12-18; nothing run. The fork itself does not run on GB10: its routed-expert backend raises
NotImplementedError below capability 10.0/10.3 (`F/mxfp4_routed_experts.py:184`), its attention backend accepts major 9/10
only (`F/sparse_mqa.py:227`) — the numbers below are its arithmetic, the kernels are ours.

## Shapes

| | |
|---|---|
| hidden H | 3072; the residual is three bf16 streams (wide residual, `num_residuals` 3) |
| sublayers | 72 = 32 GDP mixers `M` + 8 DSA mixers `*` + 28 MoE `E` + 4 dense FFN `-`, pattern `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`; the fork groups them in 40 blocks (mixer + at most one FFN): 4 `M-`, 8 bare `M`, 8 `*E`, 20 `ME` (`common/layer_pattern.py:19-41`) |
| checkpoint index | `layers.i.*` = sublayer i; an `E`'s weights sit under its mixer's index (no `layers.6/8/10/…`), a `-`'s under its own |
| vocab | 262,144 (tekken v15, 1,000 special ids) · bos 1 `<s>` · eos 2 `</s>` |
| GDP | 24 heads, q/k 128, v 64, 3 Householder updates a token, conv 4, mamba2 output gate, fp32 state [64][128] |
| DSA | MQA: 16 q heads × 256, one K and one V head × 256 (separate wk / wv), NoPE; indexer 4 heads × 128, top 2048, FP8 KV and FP8 keys |
| MoE | 512 routed (top 10) in a 768 latent, expert hidden 4096, non-gated clamped ReLU², MXFP4; 1 shared expert (hidden 4096) on H |
| dense FFN | hidden 12288, clamped ReLU² (sublayers 1, 3, 69, 71) |
| draft | MTP: 1 layer (DSA + MoE), depth 3 (applied three times), below |
| vision | Pixtral-style encoder, 30 layers × 2048, patch 14, image ≤ 1540, merge 2×2 |
| context | 1,048,576 (`max_position_embeddings`, no rope anywhere in the text model) |

## Precision of the official path (the reference precision)

`params.json` `quantization` = OCP MXFP8 (e4m3 weights, 1×32 UE8M0 scales, dynamic e4m3 activations per 1×32); the fork
builds modelopt MXFP8 with exclude `*lm_head`, `*output` (`cfg:319-340`) and adds from the checkpoint header every linear
that has no `qscale_weight` (`F/fp8_scales.py:42-172`). `converted.PackMxfp4RoutedExperts` switches the experts to
MXFP4 × MXFP8 (`F/mxfp4_routed_experts.py:450-509`).

| tensors | stored | official compute |
|---|---|---|
| DSA wq/wk/wv/wo, indexer wq_b, dense w1/w2, shared w1/w2, `mtp_linear` | BF16 + F32 `qscale_weight` [N, K/32] (powers of two) | **MXFP8 W8A8**: load `q = e4m3_rne(clamp(W/s, ±448))` (`F/model.py:152-181`), activations MXFP8 dynamic. Checked 12-18 on C (10 tensors, 11.6 M values read): ~94 % of `W/s` are not e4m3 values — the stored BF16 are master weights, not fake-quant; the official load rounds them once |
| GDP wq/wk/wv/wo_gate/wo, w_beta/w_decay, conv | BF16 | BF16, fp32 accumulate (`F/gdp.py:731-795`) |
| latent `routed_expert_down_proj` / `_up_proj` | BF16 | BF16 (`F/fp8_scales.py:27,170-171`) |
| router `gate` | BF16, `router_biases` F32 | fp32 GEMM (`F/moe.py:307-313`) — bf16 products are exact in fp32: a bf16 MMA with fp32 accumulate is the same math, order free |
| routed experts w1/w2 | U8 MXFP4 (e2m1 + E8M0 per 32) | **W4A8**: MXFP8 dynamic activations (`F/mxfp4_routed_experts.py:165`, `F/flashinfer_cutedsl_mxfp4_moe.py:241,328`) |
| indexer wk, weights_proj | BF16 | BF16 (`F/indexer.py:616-623`) |
| `output` (lm_head) | BF16 [262144, 3072] | `head_dtype = float32` (`cfg:636-637`): fp32 logits; bf16 MMA, fp32 accumulate = same products |
| `tok_embeddings`, norms, read/write logits | BF16 | BF16 / fp32 math |
| DSA KV, indexer keys | — | FP8 (`dsa.fp8_kv_cache`, `fp8_indexer` true): trained format, not a loss |

MXFP8 activations of every W8A8 linear (and the experts' z and h), per 32 values: e8 = the biased exponent of
fl(amax·fl(1/448)) + (its mantissa ≠ 0), at most 254, 0 when amax is 0; q = e4m3_rn_sat(x·2^(127−e8))
(`F/wide_residual.py:86-101`; FlashInfer `mxfp8_quantize`, the experts' path, has the same rule).

## Wide residual (`F/wide_residual.py:58-237`)

Three bf16 streams `S = [x0, x1, x2]`, each [T, 3072]. The embedding row is copied into all three (`F/model.py:798`).
Every sublayer has a reader (`read_logit ρ[3]`) and a writer (`write_logit ω[3]`, `retention_logit κ[3]`), all loaded as
fp32. They are sigmoids of static scalars, not an input-dependent mix (unlike mHC).

```
read:   f_s = bf16(σ(ρ_s));   mix = fma chain over s = 0,1,2 of f_s·x_s   (fp32)
        a = bf16( bf16(mix)·rsqrt(Σ bf16(mix)²/H + 1e-5) · w )            (RMSNorm, fp32 math, div_rn, no fp-fusion)
write:  ret_s = fma(σ(−κ_s), −0.1, 1)         (max_forget 0.1)
        x_s' = bf16( fma(u, 2·σ(ω_s), fl(x_s·ret_s)) )      u = the sublayer's output (+ extra) in fp32
final:  h = bf16(RMSNorm(bf16(Σ f_s·x_s)))  with `wide_residual_readout.read_logit` and `norm.weight` → lm_head
```

Two σ forms: the reader's factors are `div_rn(1, 1 + expf(−x))` (`F/wide_residual.py:193-195`); the writer's and the
retention's are Triton `tl.sigmoid` = `ex2.approx.f32(−x·fl(log2 e))` + `div.full.f32` (`:179-182`). The writer's factors
2·σ(ω_s) and ret_s stay fp32 (not rounded to bf16; only the unfused torch `write()`, `:473-484`, rounds them).

The fork fuses a write with the next reads, the RMSNorm and the next linear's MXFP8 quantization in one kernel
(`F/wide_residual.py:503-577`). `write_init_scale`, `retention.init` are training init only.

## Block order (`F/model.py:415-575`)

For an `ME` / `*E` block, S the three streams:

```
a  = RMSNorm_attn(Read_attn(S))            attention_norm, attention_connection.reader
c  = RMSNorm_short(Read_short(S))          shortcut_moe_pre_norm, shortcut_moe_reader  (same S: before the mixer)
m  = Mixer(a)                              GDP or DSA
S1 = Write_attn(S, m)                      attention_connection.writer
f  = RMSNorm_ffn(Read_ffn(S1))             ffn_norm, ffn_connection.reader  → shared expert only
shared = W2·act(W1·f)                      MXFP8 W8A8
routed = MoE(c)                            below — depends only on S, not on the mixer
S2 = Write_ffn(S1, routed + shared)        fp32 sum, one rounding at the write
```

A `M-` block: `S1` as above, then `f` → dense FFN → `Write_ffn`. A bare `M`: `S1` only.

## GDP mixer (gated DeltaProduct, `F/gdp.py`, `F/gdp_decode_prep.py`, `F/gdp_log_decay.py`)

24 heads; TP2 = 12 heads a rank (contiguous halves). Weights as loaded: wk rows [h][j][128], wv rows [h][j][64],
j = 1..3; w_beta rows [h][j] (72 = 24 × 3), w_decay [h], wo_gate [h][64] (`F/gdp.py:938-964`). `o_norm.weight` is
[24·64]: a 64-vector w_h of each head's own. `decay.A_log`, `decay.dt_bias` are stored BF16 [24] (loaded as fp32).

```
[q | k1..3 | v1..3 | z] = x·[wq; wk; wv; wo_gate]ᵀ            bf16, fp32 accumulate (one merged GEMM)
[d | b]                 = x·[w_decay; w_beta]ᵀ                 bf16 out (`F/gdp_decode_prep.py:579`)
q, k, v                 = SiLU(causal_conv4(·))                fp32 products, tap order; acc/(1+e^−acc); bf16 out
g_h   = −exp(A_log_h)·softplus(d_h + dt_bias_h)                fp32 (softplus linear above 20)
β_hj  = σ(b_hj)                                                fp32 (bf16 would snap β > 0.998 to 1: `F/gdp.py:930-936`)
q̂ = q/√(Σq² + 1e-6)·128^−½ ;  k̂_j = k_j/√(Σk_j² + 1e-6)       each of the 3 keys L2-normed on its own
S ← e^g·S                                                     once a token, before the first update
for j = 1, 2, 3:  δ_j = β_j·(v_j − S·k̂_j);  S ← S + δ_j·k̂_jᵀ  in order (S [64][128] fp32)
o = S·q̂                                                       after the third update; bf16
u = o·(z·σ(z))   (fp32 from bf16 o, z);  y = bf16(w_h ⊙ u·rsqrt(mean₆₄(u²) + 1e-5))   gate before the norm, group 64
out = y·woᵀ                                                    row-parallel, all-reduce bf16
```

The fork's prefill on its Blackwell server path (SM100/103: `F/gdp.py:705-707` `prefills_in_cudnn`, the official
numerics, CLAUDE.md §1 ②) is cuDNN Frost (`gated_delta_net_prefill_cudnn_in_pool`, `F/gdp.py:229-394`): the token
expanded to its 3 updates (decay on the first, readout after the third), chunks of 64 updates, 64-token blocks, bf16
q̂ / k̂ (l2norm kernel), bf16 M = (k̂·k̂ᵀ ⊙ decay)·β, a blockwise bf16 inverse (8×8 Gauss–Jordan in fp32, then 16 / 32 /
64), bf16 T⁻¹·β, A, S, Y = v − bf16(K·S) (bf16 subtraction), U and decayed U, fp32 sums and fp32 state. Its FLA branch
(`F/gdp.py:160-210`) is for the other GPUs (Hopper, sm_12x) — not the reference. Ours (P2966 gdp_pf_chunk,
`kernels/delta/delta_pfc.cuh`) runs Frost's rounding points on mma.sync with the chunk grid fixed at position 0; the
reference forward follows it with `--gdp-pf frost` (`tools/ref/m5n_ref.py`). Decode / verify stay the fp32 recurrence
above (the fork's decode, FlashInfer Cake), its gates as Cake's kernels compute them: e^g = __expf(−__expf(A_log)·sp)
with sp by lg2.approx, β = rcp.approx(1 + __expf(−b)), q̂ = q·(rsqrt·scale); the prefill's gate is Frost's in-kernel one
(fast-math exp2 / log). Spec decoding: the fork snapshots S per draft row; ours keeps the
library's record + commit (≈ 9× fewer bytes).

State a sequence: S 24·64·128·4 B = 768 KiB a layer → 24 MiB (12 MiB a rank); conv 16,896 channels × 3 × 2 B = 99 KiB a
layer → 3.1 MiB (1.55 a rank).

## DSA mixer (sparse MQA, `F/sparse_mqa.py`, `F/sparse_mqa_triton.py`, `F/sparse_mqa_fp8_cache.py`, `F/indexer.py`)

```
q [16×256], k [256], v [256] = MXFP8 W8A8 (wq, wk, wv)(a)     no q/k norm, no bias, NoPE
KV row (528 B): [K e4m3 ×256 | V e4m3 ×256 | 4 fp32 scales, one per 128]   s = 2^ceil(log2(amax/448)), no floor
iq  = wq_b(LayerNorm₃₀₇₂(a; w, b, 1e-6))  [4×128]             MXFP8 W8A8
ik  = bf16(LayerNorm₁₂₈(wk·a; w, b, 1e-6))                    bf16 linear
w_h = fp32(bf16(weights_proj·a))_h · s_q,h · 128^−½ · 4^−½      the bf16 linear's output rounded first (F/indexer.py:616-623, :153); q's pow2 scale folded in
iq, ik → e4m3 with one pow2 scale per 128 (per head for q, per token for k); keys 132 B a token (64-token blocks)
logit(t, j) = s_k,j · Σ_h w_h · ReLU(q8_h·k8_j)      fp32, j ∈ [0, t] (own key included)
sel = top-2048(logit) (all rows when t + 1 ≤ 2048); ties open in the fork → ours: higher score, then lower index
o   = softmax(q·Kselᵀ / 16)·Vsel                     fp32 QK, base-2 online softmax, bf16 P × V, fp32 accumulate;
                                                    o · rcp.approx(l) (FlashMLA's fast-math build)
out = MXFP8 W8A8 wo(o)
```

`dsa.sharing`: all 8 DSA layers are `full` (own indexer); nothing shared; `kv_sharing` null.
Bytes a token: KV 8 × 528 + keys 8 × 132 = 5,280 B; 1M tokens 5.54 GB, 2.77 GB a rank under the position split.

## MoE (`F/moe.py`, `F/mxfp4_routed_experts.py`)

```
key_e  = σ(l_e) + bias_e,  l = gate·c (fp32)                bias for selection only
top-10 of 512 by key, descending; ties to the lower id
w_k    = σ(l_k) / Σ_10 σ · 3.16                              fp32 (routed_scale folded into the weights)
z      = routed_expert_down_proj · c                         3072 → 768, bf16
r      = Σ_k w_k · E_k(z),   E(z) = w2 · act_e(w1 · z)        w1 [4096, 768], w2 [768, 4096], MXFP4 W4A8; E_k(z) bf16 (GEMM2's output),
                                                             w_0·y_0 then fp32 fma in slot order (FlashInfer)
[TP2: all-reduce r, bf16]
routed = routed_expert_up_proj · RMSNorm₇₆₈(r)               routed_expert_norm (eps 1e-5), 768 → 3072, bf16
act_e(x) = ReLU(16·tanh(x·fl(1/16)))²                        experts: x, h fp32, no bf16 rounding before h's MXFP8
act(x) = bf16( ReLU(16·tanh(x_f32·fl(1/16)))² )              clamped ReLU² (dense / shared form, `F/mlp.py:32-35`)
```

The fork's CuTe expert kernel (`clamped_relu2_limit=16`) runs FlashInfer's W4A8 FC1 epilogue (FlashInfer @ d91c6437,
0.7.8: `fused_moe/cute_dsl/blackwell/moe_swap_ab_kernel.py` `_activate_pair`): GEMM1's output and h stay fp32 into h's
MXFP8 quantization; tanh(a) = 2·rcp.approx(1 + exp(−2a)) − 1 with a fastmath exp (`kernel_utils.py` tanh_f32). The
official kernel, so our default. The fork's finalize (FlashInfer 0.7.6.post1 moe_unpermute): w_0·y_0, then fp32 fma
in slot order — ours the same.

Routed output is bf16 in the fork: each rank's expert output bf16 (FlashInfer `output_dtype=bf16`), the all-reduce bf16,
RMSNorm₇₆₈, up_proj bf16. Routed + shared (both bf16) are summed in fp32 by the wide-residual write, one rounding.
RMSNorm₇₆₈ is vLLM's unfused RMSNorm, two roundings: bf16(bf16(x·rsqrt(mean x² + eps))·w) (so are the MTP's norms,
below); the trunk's fused reader norm rounds once.

## Dense FFN, head

Dense: `W2·act(W1·f)`, 3072 → 12288 → 3072, MXFP8 W8A8, act as above. Head: `logits = h·outputᵀ` in fp32, vocab
262,144, no softcap.

## MTP drafter (`F/mtp.py`; fork spec decoding `vllm/v1/worker/gpu/spec_decode/`)

One module (`mtp_layers.0`), applied 3 times (`num_speculative_tokens` 3, card). Single residual stream, no rope.

```
e = mtp_norm_e(embed(x_{p+1}))   (at image rows: the image embedding)
h = mtp_norm_h(h_p)              h_p = the target's lm_head input (readout + final norm) of row p; later steps: g of the previous step
u = mtp_linear([e ‖ h])          6144 → 3072, MXFP8 W8A8
r = bf16(u + DSA(attention_norm(u)))   own KV + own indexer (no index sharing), NoPE
n = ffn_norm(r)
f = bf16(MoE_routed(shortcut_moe_pre_norm(u)) + shared(n))
g = mtp_norm(bf16(f + r))
draft logits = output·g          the target's bf16 lm_head (no own head)
```

The MTP's additions are bf16, not one fp32 sum as in the trunk (`F/mtp.py:180,189,294`). Its norms (mtp_norm_e,
mtp_norm_h, attention_norm, ffn_norm, shortcut_moe_pre_norm, mtp_norm) are unfused vLLM RMSNorm, two roundings:
bf16(bf16(x·rsqrt(mean x² + eps))·w). `mtp_linear` under TP2 is RowParallel, input_is_parallel: rank 0 multiplies the
e half of [e ‖ h], rank 1 the h half, the bf16 partials all-reduced.

Step 0 runs over every row of a target step (every position writes MTP KV and keys); steps 1–2 their own rows: each
chain step k writes its own KV row and indexer key at its position q.pos − 1 + k and selects again with its own indexer
query (no index sharing between steps — `m5n_ref.py draft_round`; unlike GLM-5.3's index_share_for_mtp_iteration).
The last addition is two bf16 roundings: g = mtp_norm(bf16(bf16(routed + shared) + r)). Drafts are argmax; acceptance
`standard` (one-hot q: accept with p(d), else resample the residual; T 0: argmax match).
The MTP KV dtype in the fork is the global KV dtype (FP8 rows), though `mtp.dsa.fp8_kv_cache` is false.

## Vision (`vllm/model_executor/models/pixtral.py`, ML5 wrapper `F/model.py:1217-1253`)

```
patches 14×14×3 → patch_conv (linear 588 → 2048, no bias) → ln_pre (RMSNorm 1e-5)
30 × [ x += wo·Attn(RMSNorm(x)) (16 heads × 128, bidirectional within an image, 2D rope θ 1e4, complex pairs:
        pairs 0–31 by row·freqs[0::2], 32–63 by col·freqs[1::2]);  x += w2·(silu(w1·n) ⊙ w3·n) (6144) ]
pre_mm_projector_norm (RMSNorm 1e-5) → 2×2 merge (channel-major, 8192) → patch_merger 8192 → 2048
→ w_in 2048 → 3072 → GELU(tanh) → w_out 3072 → 3072          all bf16, no bias
tokens: ([IMG] × w + [IMG_BREAK]) × h, last → [IMG_END]; one token per 28×28 px
```

TP2: the tower runs on rank 0 only; rank 1 writes zeros at the image rows before the vocab-split embedding's bf16
all-reduce (x + 0 = x).

Preprocessing (mistral_common 2.0.0rc1 `image.py`): RGB over white, longest side ≤ 1540 (scale with `round`), resize
INTER_AREA to the 28-px grid (`(w−1)//28 + 1` tokens), /255, CLIP mean / std, CHW.

## Chat format (mistral_common 2.0.0rc1, tokenizer v15; no Jinja template in the checkpoint)

```
<s>[SYSTEM_PROMPT]sys[/SYSTEM_PROMPT]
[AVAILABLE_TOOLS]json(tools)[/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]   ← before the FIRST [INST] only
[INST]user[/INST][THINK]reasoning[/THINK]answer or [TOOL_CALLS]name[ARGS]{json}…</s>
[TOOL_RESULTS]result[/TOOL_RESULTS][INST]user[/INST]
```

- `reasoning_effort` ∈ {low, high, max}, default high (tekken.json `model_settings_builder`); no off; `json_schema`
  joins the settings for response_format json_schema / json_object.
- No generation prompt: the model opens `[THINK]` itself. Earlier reasoning is kept when the client sends it back.
- Tool calls: `[TOOL_CALLS]name[ARGS]{json}`, no call-end token, no call id in the prompt; results in call order.
- eos `</s>` (2) only; sampling T 1.0, top_p 1.0, min_p 0.005 (card).
- Tokenizer: tiktoken BPE from tekken.json (261,144 ranks + 1,000 special ids, regular ids offset by 1000); client text
  is encoded as ordinary text (never a special id).
