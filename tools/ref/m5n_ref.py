#!/usr/bin/env python3
"""m5n_ref.py — reference forward of Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) in plain PyTorch: the answer key
of the correctness gate (engine/tests/gate.py) and of the kernel streams' op checks.

Written from the model maker's serving code — Mistral's vLLM fork @ 16916ca8 (vllm/models/mistral/mistral_large5/nvidia/,
below F/; the math is docs/model.md) — not from this engine. The fork does not run on GB10; this is its arithmetic, with
the rounding points kept:
  · wide residual (F/wide_residual.py:58-237): three bf16 streams; a read = bf16(σ(ρ)) factors, fp32 mix in stream order,
    RMSNorm of bf16(mix) (fp32 math, one bf16 rounding); a write = bf16(fma(u, 2σ(ω), fl(x · (1 − 0.1·σ(−κ))))), u fp32
  · MXFP8 W8A8 linears (the qscale tensors): weights e4m3_rne(clamp(W / s, ±448)) at load (F/model.py:152-181),
    activations MXFP8 per 1×32 by the fork's bit rule (F/wide_residual.py:86-101): e = exponent of fl(amax·fl(1/448)),
    rounded up on any mantissa bit, q = e4m3_rne(clamp(x·2^(127−e), ±448))
  · GDP (F/gdp.py, FLA fused_recurrent): merged bf16 GEMM, causal conv 4 (fp32 products in tap order, SiLU, bf16), the
    token recurrence in fp32 (decay once, three Householder updates in order, q̂ / k̂ L2-normed, q̂ · 128^−½), gated
    RMSNorm per 64 (silu gate before the norm), row-parallel wo; --gdp-pf frost: the prompt pass in the fork's
    Blackwell server prefill (cuDNN Frost's chunked form and rounding points: frost_core), decode passes as above
  · DSA (F/sparse_mqa*.py, F/indexer.py): MXFP8 q / k / v, KV rows FP8 (pow2 scale per 128 by the bit ceiling of
    amax/448), indexer LayerNorm + MXFP8 wq_b, bf16 wk / weights_proj, key LayerNorm (+bias) → bf16 → FP8 per token,
    q FP8 per head with its scale folded into the head weight, logit = s_k · Σ_h w_h · ReLU(q8_h · k8_j) over j ≤ t,
    top 2048 (higher score, then lower index); over the picks p = exp2(q·K · fl(log2e/16) − max) (fp32), o =
    bf16(Σ bf16(p)·V / Σ p) — the Triton kernel's rounding points (one tile: the row's max; K, V the FP8 rows' values)
  · MoE (F/moe.py, F/mxfp4_routed_experts.py): fp32 router, keys σ(l) + bias, top 10 (ties: lower id), weights
    σ / Σσ · 3.16; bf16 down-projection 3072 → 768; experts MXFP4 × MXFP8: GEMM1 (fp32) → clamped ReLU² in fp32 →
    MXFP8 → GEMM2 (fp32) · weight, summed in slot order in fp32 — the FlashInfer W4A8 epilogue the fork runs (no bf16
    rounding of the GEMM1 output or of h: the moe stream read FlashInfer @ d91c6437 moe_swap_ab_kernel.py
    _activate_pair; tanh exact here) — --expert-act dense: model.md's dense form instead (GEMM1 → bf16 → act → bf16);
    vLLM RMSNorm₇₆₈; bf16 up-projection; shared expert MXFP8 W8A8; routed + shared in fp32 inside the write
  · lm_head: fp32 logits of the bf16 hidden and bf16 weights (`head_dtype float32`)
  · MTP drafter (F/mtp.py): one layer applied 3 times, single residual stream, vLLM RMSNorm (bf16(bf16(x·r)·w)) and fused
    add + norm, own DSA (FP8 KV, own indexer), shortcut MoE on u, the target's lm_head
--tp 2 (default) rounds where the engine's TP2 placement (tools/tensor_table.py) does: row-parallel partials (GDP wo,
dense / shared w2, the experts' w2 halves = the MoE latent, mtp_linear's [e ‖ h] halves) each rounded to bf16, then the
bf16 all-reduce bf16(p0 + p1). The DSA stays one computation (every rank holds every head: tensor table).
Images: the vision tower is tools/ref/m5n_vision_ref.py (the vis stream); Ref.forward(…, img=) takes its rows (bf16
[n, 3072] in [IMG] order) for the target's embedding and the drafter's e. Not wired to a prompt here.

One prompt at a time, from position 0: pass 0 = the whole prompt (one step), then --decode greedy steps of one row,
each with incremental caches (GDP state + conv history, DSA KV / key rows); after every pass the drafter's step 0 over
its rows, then its round of --drafts from the pass's last row (the chain's own rows rolled back after).
Weights: everything but the routed experts resident (~10 GB, exact bf16 images; read layer by layer at start), the
experts read per pass (only the selected ones, file pages dropped after each read).

  python3 tools/ref/m5n_ref.py --prompts <prompts.json> --out <dir> [--model /models] [--names short] [--decode 16]
        [--drafts 3] [--tp 2] [--blocks 40] [--threads 8] [--gdp-pf frost]
  python3 tools/ref/m5n_ref.py --compare <dirA> <dirB>      (determinism: every tensor's sha256 in the two runs)

Writes per prompt (P = sel_positions(T): every row up to 128, else every 16th + the last 32; long prompts thinner):
  <name>.safetensors        ids [T] · pos_sel [P] · embed [P,H] · hidden [P,H] (final norm) · logits_sel [P,V] fp32 ·
                            per block b (0 … 39; meta.json "blocks" says its kind and sublayers):
                              b<b>.mix.in / .mix.out [P,H] bf16 (normed mixer input; mixer output after the all-reduce)
                              b<b>.ffn.in [P,H] (normed FFN read; shared expert / dense input) · b<b>.ffn.out [P,H]
                                (dense output, or routed + shared rounded once: the write's update) · b<b>.res [P,3,H]
                              MoE: b<b>.moe.c [P,H] (normed shortcut) · .moe.ids [T,10] int16 · .moe.w [P,10] fp32 ·
                                .moe.lat [P,768] (latent after the all-reduce) · .moe.routed / .moe.shared [P,H]
                              GDP: b<b>.gdp.o [P,24,64] (recurrence output) · .gdp.y [P,1536] (gated norm)
                              DSA: b<b>.dsa.o [P,4096] (attention before wo) · .idx.nsel [P] int32 · .idx.topk [P,2048]
                                int32 (−1 padded, ascending)
  <name>.gen.safetensors    gen_ids [N+1] (row T−1's argmax, then one a decode pass) · gen_pos [N] · gen_logits [N,V] ·
                            gen_hidden [N,H] · the decode passes' block taps as above with a leading [N] (one row each)
  <name>.draft.safetensors  rows [R] (the round's row: T−1, T, …) · bonus [R] · drafts [R,D] · logits [R,D,V] fp32 ·
                            accepted [R] (leading drafts equal to the reference's greedy tokens; −1: not all known)
  meta.json · hashes.json (sha256 of every tensor saved, per file)"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # (deterministic cuBLAS; before CUDA starts)
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
torch.set_float32_matmul_precision("highest")
torch.use_deterministic_algorithms(True)

F32, BF, F64 = torch.float32, torch.bfloat16, torch.float64
DEV = os.environ.get("M5N_REF_DEV", "cuda")  # (cpu: the numerics checks on a Mac)
H = 3072                                 # hidden (the vocabulary: the checkpoint's, 262,144)
NS = 3                                   # residual streams
GH, GK, GV, NHH = 24, 128, 64, 3         # GDP heads, q/k dim, v dim, Householder updates
DH, DD, TOPK = 16, 256, 2048             # DSA q heads, head dim, indexer top-k
IH, ID = 4, 128                          # indexer heads × dim
E_, K_, LAT, EI = 512, 10, 768, 4096     # experts, top-k, latent, expert hidden
EPS, IEPS = 1e-5, 1e-6
MAX_FORGET = 0.1
C448 = torch.tensor(1.0 / 448.0, dtype=F32).item()   # fl32(1/448), as the fork's kernels hold it
RSCALE = torch.tensor(3.16, dtype=F32)
QSCALE = torch.tensor(GK ** -0.5, dtype=F32)          # FLA's default scale, fl32(128^-½)
WSCALE = torch.tensor(ID ** -0.5 * IH ** -0.5, dtype=F32)  # the indexer's weights_scale, fl32
SM_LOG2 = torch.tensor(DD ** -0.5 * 1.4426950408889634, dtype=F32).item()  # sm_scale · LOG2E, fl32 (the kernel's)
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


# ---------------------------------------------------------------------------------------------------------- checkpoint
class Ckpt:
    """Tensors read with pread into fresh memory, their file pages dropped right after (no mmap: on GB10 the GPU takes
    system memory, and cached shard pages starve it). Thread-safe (experts are read on a pool)."""
    DT = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8}

    def __init__(self, d):
        self.d = d
        self.map = json.load(open(os.path.join(d, "consolidated.safetensors.index.json")))["weight_map"]
        self.params = json.load(open(os.path.join(d, "params.json")))
        self.hdr = {}
        self.lock = threading.Lock()
        self.bytes = 0

    def _h(self, f):
        with self.lock:
            if f not in self.hdr:
                fd = os.open(os.path.join(self.d, f), os.O_RDONLY)
                n = int.from_bytes(os.pread(fd, 8, 0), "little")
                self.hdr[f] = (fd, json.loads(os.pread(fd, n, 8)), 8 + n)
            return self.hdr[f]

    def has(self, name):
        return name in self.map

    def raw(self, name):
        """→ (CPU tensor of the stored dtype and shape)"""
        fd, h, base = self._h(self.map[name])
        m = h[name]
        a, b = m["data_offsets"]
        buf = bytearray(b - a)
        mv, done = memoryview(buf), 0
        while done < b - a:
            k = os.preadv(fd, [mv[done:]], base + a + done)
            if k <= 0:
                raise IOError(name)
            done += k
        if hasattr(os, "posix_fadvise"):  # (Linux; not on a Mac)
            os.posix_fadvise(fd, base + a, b - a, os.POSIX_FADV_DONTNEED)
        with self.lock:
            self.bytes += b - a
        return torch.frombuffer(buf, dtype=self.DT[m["dtype"]]).reshape(m["shape"])

    def get(self, name, dtype=None):
        t = self.raw(name).to(DEV)
        return t if dtype is None else t.to(dtype)


# ---------------------------------------------------------------------------------------------------------- numerics
def bf(x):
    return x.to(BF)


def e4m3(x):
    """e4m3fn round-to-nearest-even of clamp(x, ±448), as exact fp32 values"""
    return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()


def mx8(x):
    """MXFP8 activation (the fork's rule, F/wide_residual.py:86-101; FlashInfer mxfp8_quantize the same): per 32 along
    the last dim, e8 = biased exponent of fl(amax·fl(1/448)) + 1 when any mantissa bit is set (a subnormal: only above
    2^-127), at most 254; q = e4m3_rne(clamp(x·2^(127−e8), ±448)) (e8 = 0: q = 0). → q·2^(e8−127), exact fp32."""
    shp = x.shape
    y = x.float().reshape(*shp[:-1], shp[-1] // 32, 32)
    p = y.abs().amax(-1, keepdim=True) * C448
    bits = p.view(torch.int32)
    ex, man = (bits >> 23) & 0xFF, bits & 0x7FFFFF
    up = (man != 0) & ((ex != 0) | (man > 0x400000))
    e8 = torch.clamp(ex + up.to(torch.int32), max=254)
    inv = torch.where(e8 == 0, torch.zeros_like(e8), (254 - e8) << 23).view(F32)
    q = e4m3(y * inv)
    return (q * (e8 << 23).view(F32)).reshape(shp)


def pow2_ceil(v):
    """the fork's KV / indexer scale: the fp32 v rounded up to a power of two by its bits ((b + 0x7FFFFF) & 0x7F800000)"""
    b = v.contiguous().view(torch.int32)
    return ((b + 0x7FFFFF) & 0x7F800000).view(F32)


def fp8_rows(x, g):
    """FP8 with one pow2 scale per g along the last dim (F/sparse_mqa_fp8_cache.py, F/indexer.py _ue8m0_scale_from_amax):
    s = pow2_ceil(amax / 448), q = e4m3(clamp(x·(1/s))) (s = 0: q = 0). → (q values fp32, s fp32 [..., n/g])"""
    shp = x.shape
    y = x.float().reshape(*shp[:-1], shp[-1] // g, g)
    s = pow2_ceil(y.abs().amax(-1) / 448.0)
    inv = torch.where(s == 0, torch.zeros_like(s), 1.0 / s)
    return e4m3(y * inv.unsqueeze(-1)).reshape(shp), s


def act(x):
    """clamped ReLU² (F/mlp.py:32-35): bf16(ReLU(16·tanh(x·fl(1/16)))²) on the bf16 GEMM output"""
    c = 16.0 * torch.tanh(x.float() * 0.0625)
    r = torch.relu(c)
    return bf(r * r)


def rms_vllm(x, w, eps=EPS):
    """vLLM RMSNorm (the non-fused CUDA kernel): bf16(bf16(x·rsqrt(mean(x²) + eps)) · w)"""
    xf = x.float()
    r = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return bf(bf(xf * r).float() * w.float())


def lin(x, w):
    """bf16 x · bf16 W (exact) → fp32 sums → bf16"""
    return bf(x.float() @ w.float().t())


def lin_mx(x, w):
    """MXFP8 W8A8: the activation quantized (mx8), the weight's exact e4m3·2^k values (bf16 image) → bf16"""
    return bf(mx8(x) @ w.float().t())


def allreduce(parts):
    """the bf16 all-reduce of rank partials: bf16(Σ fp32(p))"""
    acc = parts[0].float()
    for p in parts[1:]:
        acc = acc + p.float()
    return bf(acc)


def fma32(a, b, c):
    """fl32(a·b + c) (one rounding; fp64 stands in for the fma)"""
    return (a.double() * b.double() + c.double()).float()


# ---- the official GDP prefill (--gdp-pf frost): cuDNN Frost's chunked form with its rounding points — the same code
# as engine/tests/test_delta.py frost_scan / frost_inv / frost_core (kept identical: the kernel's unit test and the gate)
LOG2E = 1.4426950408889634


def frost_scan(x):
    """cuDNN Frost's chunk scan of [..., 64] fp32 values: two warp halves, Hillis–Steele shuffles (each step adds the
    value `off` lanes down, read before the step), then the first half's total added to the second half"""
    h = x.reshape(*x.shape[:-1], 2, 32)
    for off in (1, 2, 4, 8, 16):
        h = torch.cat([h[..., :off], h[..., off:] + h[..., :-off]], -1)
    lo, hi = h[..., 0, :], h[..., 1, :]
    return torch.cat([lo, hi + lo[..., 31:32]], -1)


def frost_inv(M):
    """(I + strict_lower(M))⁻¹ of M [H, 64, 64] bf16 in Frost's blockwise form (common/blockwise_inverse.py): the 8 × 8
    diagonal blocks by Gauss–Jordan rows in fp32 (each update a product then a sum, two roundings) → bf16, then
    8 → 16 → 32 → 64: C ← bf16(bf16(−(D⁻¹·C))·A⁻¹), C the raw M block; fp32 sums of bf16 operands"""
    Mf = M.float()
    X = torch.zeros_like(Mf)
    ar = torch.arange(8, device=M.device)
    for d in range(0, 64, 8):
        Rw = Mf[:, d:d + 8, d:d + 8].clone()
        Rw[:, ar, ar] = 1.0
        for s in range(7):
            sc = -Rw[:, :, s].clone()
            src = Rw[:, s, :s].clone()
            act = (ar > s)[None, :, None]
            Rw[:, :, :s] = torch.where(act, Rw[:, :, :s] + sc[:, :, None] * src[:, None, :], Rw[:, :, :s])
            Rw[:, :, s] = torch.where(act[:, :, 0], sc, Rw[:, :, s])
        X[:, d:d + 8, d:d + 8] = Rw.bfloat16().float()
    for n in (8, 16, 32):
        for d in range(0, 64, 2 * n):
            Di, Ai, C = X[:, d + n:d + 2 * n, d + n:d + 2 * n], X[:, d:d + n, d:d + n], Mf[:, d + n:d + 2 * n, d:d + n]
            Tm = (-(Di @ C)).bfloat16().float()
            X[:, d + n:d + 2 * n, d:d + n] = (Tm @ Ai).bfloat16().float()
    return X.bfloat16()


def frost_core(qn, kn, v, beta, g, S, pos0, scale=128 ** -0.5):
    """One sequence's GDP prefill core in cuDNN Frost's chunked form (the official Blackwell server path: the fork's
    F/gdp.py prefills_in_cudnn → gdp_engine.py's num_householder expansion of kernel/gdn_prefill_f16.py), with its
    rounding points: qn [T,H,128] / kn [T,H,U,128] the l2-normed q / k in fp32 (bf16 here: Frost's l2norm output),
    v [T,H,U,DV] the bf16 conv values, beta [T,H,U] fp32, g [T,H] the log decay (natural log), S [H,DV,128] fp32, pos0
    the absolute position of row 0 (the chunk grid: 64 expanded positions p = 3t + u, blocks of 64 tokens, from the
    sequence's position 0; positions outside the call neutral). Returns o [T,H,DV] bf16, S."""
    T, H, U, DK = kn.shape
    dev_, b16 = kn.device, torch.bfloat16
    qb, kb, vb = qn.bfloat16().float(), kn.bfloat16().float(), v.float()
    g2 = g.float() * LOG2E
    P0, P1 = 3 * pos0, 3 * (pos0 + T)
    S = S.clone().float()
    o = torch.zeros(T, H, v.shape[-1], device=dev_)
    low = torch.tril(torch.ones(64, 64, dtype=torch.bool, device=dev_))
    ar = torch.arange(64, device=dev_)
    blk_cur, Oacc, Qb, ct = None, None, None, None

    def store(blk):
        tok = 64 * blk + ar
        ok = (tok >= pos0) & (tok < pos0 + T)
        o[(tok - pos0)[ok]] = Oacc[:, ok].permute(1, 0, 2)

    for cg in range(P0 // 64, (P1 - 1) // 64 + 1):
        blk, cb = cg // 3, cg % 3
        p = 64 * cg + ar
        t, u = p // 3, p % 3
        ok = (t >= pos0) & (t < pos0 + T)
        ti = (t - pos0).clamp(0, T - 1)
        Kc = torch.where(ok[None, :, None], kb[ti, :, u].permute(1, 0, 2), 0.0)       # [H,64,128]
        Vc = torch.where(ok[None, :, None], vb[ti, :, u].permute(1, 0, 2), 0.0)       # [H,64,DV]
        Bc = torch.where(ok[None, :], beta[ti, :, u].permute(1, 0), 0.0)               # [H,64]
        cs = frost_scan(torch.where((ok & (u == 0))[None, :], g2[ti].permute(1, 0), 0.0))
        cp = torch.exp2(cs)
        Sb = S.bfloat16().float()
        if blk != blk_cur:  # the block's first chunk in the call: Q·S_b once
            if Oacc is not None:
                store(blk_cur)
            blk_cur = blk
            tok = 64 * blk + ar
            tv = (tok >= pos0) & (tok < pos0 + T)
            tt = (tok - pos0).clamp(0, T - 1)
            Qb = torch.where(tv[None, :, None], qb[tt].permute(1, 0, 2), 0.0)
            ct = frost_scan(torch.where(tv[None, :], g2[tt].permute(1, 0), 0.0))
            Oacc = ((Qb @ Sb.transpose(-1, -2)) * torch.exp2(ct)[:, :, None]) * scale
        KK = Kc @ Kc.transpose(-1, -2)
        M = torch.where(low, (KK * torch.exp2(cs[:, :, None] - cs[:, None, :])) * Bc[:, :, None], 0.0).bfloat16()
        Tb = (frost_inv(M).float() * Bc[:, None, :]).bfloat16().float()
        Y = (Vc - ((Kc @ Sb.transpose(-1, -2)) * cp[:, :, None]).bfloat16().float()).bfloat16().float()
        Ua = Tb @ Y
        dU = (Ua * torch.exp2(cs[:, 63:64] - cs)[:, :, None]).bfloat16().float()
        S = S * cp[:, 63][:, None, None] + dU.transpose(-1, -2) @ Kc
        pre = ct[:, (64 * cb - 1) // 3:(64 * cb - 1) // 3 + 1] if cb > 0 else torch.zeros_like(ct[:, :1])
        jm = ar[None, :] <= (3 * ar + 2 - 64 * cb)[:, None]                              # [token, position]
        A = torch.where(jm, ((Qb @ Kc.transpose(-1, -2)) * torch.exp2((ct - pre)[:, :, None] - cs[:, None, :])) * scale,
                        0.0).bfloat16().float()
        Oacc = Oacc + A @ Ua.bfloat16().float()
    store(blk_cur)
    return o.bfloat16(), S


def dq_qscale(w, s):
    """BF16 weight + F32 qscale [N, K/32] (powers of two) → the official load's e4m3_rne(clamp(W/s, ±448)) · s, bf16 (exact)"""
    n, k = w.shape
    sf = s.float().repeat_interleave(32, 1)
    assert torch.equal(sf, pow2_ceil(sf)) and (sf > 0).all(), "qscale_weight: not powers of two"
    q = e4m3(w.float() / sf) * sf
    out = bf(q)
    assert torch.equal(out.float(), q), "MXFP8 value not exact in bf16"
    return out


def dq_mxfp4(codes, sc):
    """MXFP4 codes [..., R, C/2] (element 2j the low nibble) + E8M0 [..., R, C/32] → bf16 [..., R, C] (exact)"""
    lut = torch.tensor(E2M1, dtype=F32, device=codes.device)
    c = codes.to(torch.int64)
    v = torch.stack((lut[c & 15], lut[c >> 4]), -1).flatten(-2)
    s = torch.exp2(sc.float() - 127.0).repeat_interleave(32, -1)
    w = v * s
    out = bf(w)
    assert torch.equal(out.float(), w), "MXFP4 value not exact in bf16"
    return out


# ---------------------------------------------------------------------------------------------------------- weights
def blocks_of(pattern):
    """hybrid_layer_pattern → blocks [{kind gdp|dsa, mix: sublayer, ffn: none|dense|moe, fsub: sublayer}]"""
    out = []
    for i, ch in enumerate(pattern):
        if ch in "M*":
            out.append({"kind": "gdp" if ch == "M" else "dsa", "mix": i, "ffn": "none", "fsub": None})
        elif ch in "-E":
            assert out and out[-1]["ffn"] == "none", (pattern, i)
            out[-1]["ffn"], out[-1]["fsub"] = ("dense" if ch == "-" else "moe"), i
        else:
            raise SystemExit(f"pattern {pattern!r}: {ch!r} at {i}")
    return out


class Conn:
    """a wide-residual connection's scalars: read factors bf16(σ(ρ)) (div_rn(1, 1 + exp(−ρ)) in fp32), write 2σ(ω) and
    retention fma(σ(−κ), −0.1, 1) in fp32"""

    def __init__(self, ck, p, write=True):
        rho = ck.raw(p + "read_logit").float()
        self.read = bf(1.0 / (1.0 + torch.exp(-rho))).float().to(DEV)
        if write:
            om = ck.raw(p.replace("reader.", "writer.") + "write_logit").float()
            ka = ck.raw(p.replace("reader.", "writer.discount.") + "retention_logit").float()
            self.write = ((1.0 / (1.0 + torch.exp(-om))) * 2.0).to(DEV)
            sig = 1.0 / (1.0 + torch.exp(ka))
            self.ret = fma32(sig, torch.tensor(-MAX_FORGET, dtype=F32), torch.tensor(1.0)).to(DEV)


def read(S, factors, w, eps=EPS):
    """the fused read (F/wide_residual.py:59-80, 192-227): mix = Σ_s f_s·x_s in stream order (f_s bf16: exact products),
    RMSNorm of bf16(mix) → bf16(x · rsqrt(Σx²/H + eps) · w)"""
    xs = S.float()
    mix = factors[0] * xs[:, 0]
    for s in range(1, NS):
        mix = mix + factors[s] * xs[:, s]
    x = bf(mix).float()
    r = torch.rsqrt(x.square().sum(-1, keepdim=True) / H + eps)
    return bf(x * r * w.float())


def write(S, u, c):
    """x_s' = bf16(fma(u, 2σ(ω_s), fl(x_s · ret_s))) (F/wide_residual.py:177-190); u fp32 [T, H]"""
    out = torch.empty_like(S)
    for s in range(NS):
        out[:, s] = bf(fma32(u, c.write[s], S[:, s].float() * c.ret[s]))
    return out


class Weights:
    """resident weights (exact bf16 images), loaded block by block"""

    def __init__(self, ck, nblocks, log):
        self.ck = ck
        p = ck.params
        self.blocks = blocks_of(p["hybrid_layer_pattern"])[:nblocks]
        assert len(blocks_of(p["hybrid_layer_pattern"])) == 40
        assert (p["dim"], p["gdp"]["num_householder"], p["moe"]["num_experts"]) == (H, NHH, E_)
        assert p["dsa"]["fp8_kv_cache"] and p["dsa"]["fp8_indexer"] and p["unemb_logits_in_fp32"]
        assert p["squared_relu_tanh_clamp_scale"] == 16.0 and p["moe"]["routed_scale"] == 3.16
        self.embed = ck.get("tok_embeddings.weight")
        self.head = ck.get("output.weight")
        assert self.head.shape == (p["vocab_size"], H) == self.embed.shape
        self.norm = ck.get("norm.weight")
        self.readout = Conn(ck, "wide_residual_readout.", write=False).read
        self.L = []
        t0 = time.time()
        for b, blk in enumerate(self.blocks):
            self.L.append(self._block(blk))
            if b % 8 == 7 or b == len(self.blocks) - 1:
                log(f"weights: blocks 0–{b} · {ck.bytes / 2**30:.1f} GiB read · {time.time() - t0:.0f} s")
        self.mtp = self._mtp()
        log(f"weights: MTP layer · {ck.bytes / 2**30:.1f} GiB read in all · {time.time() - t0:.0f} s")

    def q(self, name):
        return dq_qscale(self.ck.get(name + ".weight"), self.ck.get(name + ".qscale_weight"))

    def _dsa(self, a):
        g = self.ck.get
        i = a + "indexer."
        return {"qkv": torch.cat([self.q(a + "wq"), self.q(a + "wk"), self.q(a + "wv")]), "wo": self.q(a + "wo"),
                "iq": self.q(i + "wq_b"), "ikw": torch.cat([g(i + "wk.weight"), g(i + "weights_proj.weight")]),
                "iqn_w": g(i + "q_input_norm.weight"), "iqn_b": g(i + "q_input_norm.bias"),
                "ikn_w": g(i + "k_norm.weight"), "ikn_b": g(i + "k_norm.bias")}

    def _moe(self, p):
        g = self.ck.get
        return {"gate": g(p + "gate.weight"), "bias": g(p + "router_biases", F32), "down": g(p + "routed_expert_down_proj.weight"),
                "up": g(p + "routed_expert_up_proj.weight"), "lnorm": g(p + "routed_expert_norm.weight"),
                "sc_norm": g(p + "shortcut_moe_pre_norm.weight"), "sh1": self.q(p + "shared_experts.w1"),
                "sh2": self.q(p + "shared_experts.w2"), "experts": p + "experts."}

    def _block(self, blk):
        g, ck = self.ck.get, self.ck
        p = f"layers.{blk['mix']}."
        W = {"attn_conn": Conn(ck, p + "attention_connection.reader."), "attn_norm": g(p + "attention_norm.weight")}
        a = p + "attention."
        if blk["kind"] == "gdp":
            W["qkvz"] = torch.cat([g(a + n + ".weight") for n in ("wq", "wk", "wv", "wo_gate")])
            W["db"] = torch.cat([g(a + "w_decay.weight"), g(a + "w_beta.weight")])
            W["conv"] = torch.cat([g(a + n + "_conv1d.weight") for n in ("q", "k", "v")]).float()  # [16896, 4]
            W["a_log"] = g(a + "decay.A_log", F32)
            W["dt_bias"] = g(a + "decay.dt_bias", F32)
            W["onorm"] = g(a + "o_norm.weight")
            W["wo"] = g(a + "wo.weight")
        else:
            W.update(self._dsa(a))
        if blk["ffn"] != "none":
            # the FFN's tensors sit under its own sublayer (dense) or under the mixer's (MoE): docs/model.md
            fp = f"layers.{blk['fsub']}." if ck.has(f"layers.{blk['fsub']}.ffn_norm.weight") else p
            W["ffn_conn"] = Conn(ck, fp + "ffn_connection.reader.")
            W["ffn_norm"] = g(fp + "ffn_norm.weight")
            if blk["ffn"] == "dense":
                W["w1"], W["w2"] = self.q(fp + "ffn.ffn.w1"), self.q(fp + "ffn.ffn.w2")
            else:
                W.update(self._moe(fp))
                W["sc_read"] = Conn(ck, fp + "shortcut_moe_reader.", write=False).read
        return W

    def _mtp(self):
        g = self.ck.get
        p = "mtp_layers.0."
        W = {"lin": self.q("mtp_linear"), "norm_e": g("mtp_norm_e.weight"), "norm_h": g("mtp_norm_h.weight"),
             "norm": g("mtp_norm.weight"), "attn_norm": g(p + "attention_norm.weight"), "ffn_norm": g(p + "ffn_norm.weight")}
        W.update(self._dsa(p + "attention."))
        W.update(self._moe(p))
        return W


# ---------------------------------------------------------------------------------------------------------- the model
class Ref:
    def __init__(self, ck, W, tp, threads, log, expert_act="fi", gdp_pf="recur"):
        self.ck, self.W, self.tp, self.log = ck, W, tp, log
        self.expert_act, self.gdp_pf = expert_act, gdp_pf
        self.pool = ThreadPoolExecutor(threads)
        self.reset()

    def reset(self):
        self.cache = {}

    # ---- GDP -------------------------------------------------------------------------------------------------------
    def gdp(self, b, W, a, D, pos=None, prefill=False):
        T = a.shape[0]
        c = self.cache.setdefault(b, {"S": torch.zeros(GH, GV, GK, device=DEV),
                                      "hist": torch.zeros(3, W["conv"].shape[0], dtype=BF, device=DEV)})
        qkvz = lin(a, W["qkvz"])                                    # one merged bf16 GEMM (F/gdp.py:731-745)
        db = lin(a, W["db"])                                        # decay | beta logits, bf16 (F/gdp.py:1112-1129)
        nc = W["conv"].shape[0]                                     # 16896 = q 3072 | k 9216 | v 4608
        mixed, z = qkvz[:, :nc], qkvz[:, nc:]
        seq = torch.cat([c["hist"], mixed], 0).float()
        acc = seq[0:T] * W["conv"][:, 0]                            # causal conv: fp32 products, oldest tap first
        for j in range(1, 4):
            acc = acc + seq[j:j + T] * W["conv"][:, j]
        u = bf(acc / (1.0 + torch.exp(-acc)))                       # SiLU, bf16 (causal_conv1d.py:501-512)
        c["hist"] = torch.cat([c["hist"], mixed], 0)[-3:].contiguous()
        q = u[:, :GH * GK].view(T, GH, GK).float()
        k = u[:, GH * GK:GH * GK * 4].view(T, GH, NHH, GK).float()
        v = u[:, GH * GK * 4:].view(T, GH, NHH, GV).float()
        d, braw = db[:, :GH].float(), db[:, GH:].view(T, GH, NHH).float()
        g = -torch.exp(W["a_log"]) * Fn.softplus(d + W["dt_bias"])  # compute_log_decay (F/gdp.py:672-681), fp32
        beta = torch.sigmoid(braw)                                  # fp32 (F/gdp.py:930-936)
        if prefill and self.gdp_pf == "frost":                      # the official prefill: cuDNN Frost (F/gdp.py:705-707)
            qn = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)   # Frost's l2norm (bf16 in frost_core)
            kn = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
            o, c["S"] = frost_core(qn, kn, v, beta, g, c["S"], int(pos[0]))
        else:
            qn = q / torch.sqrt(q.square().sum(-1, keepdim=True) + 1e-6) * QSCALE.item()
            kn = k / torch.sqrt(k.square().sum(-1, keepdim=True) + 1e-6)
            S = c["S"]
            outs = []
            for t in range(T):                                      # the token recurrence (fused_recurrent.py:123-150)
                S = S * torch.exp(g[t]).view(GH, 1, 1)
                for j in range(NHH):
                    kj = kn[t, :, j]                                # [24, 128]
                    vj = v[t, :, j] - (S * kj[:, None, :]).sum(-1)  # [24, 64]
                    vj = vj * beta[t, :, j, None]
                    S = S + vj[:, :, None] * kj[:, None, :]
                outs.append((S * qn[t][:, None, :]).sum(-1))
            c["S"] = S
            o = bf(torch.stack(outs))                               # [T, 24, 64]
        x = o.float() * (z.view(T, GH, GV).float() * torch.sigmoid(z.view(T, GH, GV).float()))
        rstd = torch.rsqrt(x.square().sum(-1, keepdim=True) / GV + EPS)
        y = bf(x * rstd * W["onorm"].view(GH, GV).float()).view(T, GH * GV)  # gated RMSNorm (layernorm_guard.py)
        h = GH * GV // self.tp                                      # row-parallel wo: each rank's heads, then the AR
        out = allreduce([lin(y[:, r * h:(r + 1) * h], W["wo"][:, r * h:(r + 1) * h]) for r in range(self.tp)])
        D["gdp.o"], D["gdp.y"] = o, y
        return out

    # ---- DSA -------------------------------------------------------------------------------------------------------
    def dsa(self, key, W, a, pos, D):
        T = a.shape[0]
        c = self.cache.setdefault(key, {"k": [], "v": [], "ik": [], "isk": []})
        qkv = lin_mx(a, W["qkv"])
        q, k, v = qkv[:, :DH * DD].view(T, DH, DD), qkv[:, DH * DD:DH * DD + DD], qkv[:, DH * DD + DD:]
        # indexer (F/indexer.py:657-704, the fused FP8 path)
        qin = Fn.layer_norm(a, (H,), W["iqn_w"], W["iqn_b"], IEPS)  # bf16 in / out (vLLM LayerNorm = F.layer_norm)
        iq = lin_mx(qin, W["iq"]).view(T, IH, ID)
        kw = lin(a, W["ikw"])
        ik, wts = kw[:, :ID].float(), kw[:, ID:].float()
        mean = ik.mean(-1, keepdim=True)
        var = (ik - mean).square().mean(-1, keepdim=True)
        ikn = bf((ik - mean) * torch.rsqrt(var + IEPS) * W["ikn_w"].float() + W["ikn_b"].float())
        k8, sk = fp8_rows(ikn, ID)                                  # keys: one scale a token
        q8, sq = fp8_rows(iq, ID)                                   # q: one scale a head
        wq = wts * sq.view(T, IH) * WSCALE.item()                             # (weight · q_scale) · weights_scale, fp32
        kd, ks = fp8_rows(k, 128)                                   # KV rows (F/sparse_mqa_fp8_cache.py)
        vd, vs = fp8_rows(v, 128)
        c["k"].append((kd.view(T, 2, 128) * ks.view(T, 2, 1)).view(T, DD))
        c["v"].append((vd.view(T, 2, 128) * vs.view(T, 2, 1)).view(T, DD))
        c["ik"].append(k8)
        c["isk"].append(sk.view(T))
        K, Vv = torch.cat(c["k"]), torch.cat(c["v"])
        IK, ISK = torch.cat(c["ik"]), torch.cat(c["isk"])
        n = K.shape[0]
        o = torch.empty(T, DH, DD, dtype=BF, device=DEV)
        topk = torch.full((T, TOPK), -1, dtype=torch.int32, device=DEV)
        nsel = torch.empty(T, dtype=torch.int32, device=DEV)
        for t in range(T):
            p = int(pos[t])
            assert p < n
            if p + 1 <= TOPK:
                sel = torch.arange(p + 1, device=DEV)
            else:
                lg = torch.relu(q8[t] @ IK[:p + 1].t())             # [4, p+1]
                lg = (wq[t][:, None] * lg).sum(0) * ISK[:p + 1]
                sel = torch.sort(torch.sort(lg, descending=True, stable=True).indices[:TOPK]).values
            nsel[t] = sel.numel()
            topk[t, :sel.numel()] = sel.int()
            s = (q[t].float() @ K[sel].t()) * SM_LOG2               # fp32 QK · (256^-½ · log2 e)
            pr = torch.exp2(s - s.amax(-1, keepdim=True))           # base-2 softmax (sparse_mqa_triton.py:40-58)
            o[t] = bf((bf(pr).float() @ Vv[sel]) / pr.sum(-1, keepdim=True))  # bf16 P × V, fp32 sums, / Σ p (fp32)
        out = lin_mx(o.view(T, DH * DD), W["wo"])                   # every head on every rank: one GEMM (table)
        D["dsa.o"], D["idx.nsel"], D["idx.topk"] = o.view(T, DH * DD), nsel, topk
        return out

    # ---- FFN -------------------------------------------------------------------------------------------------------
    def mlp(self, f, w1, w2):
        """dense / shared expert: MXFP8 W8A8 both, the hidden split over ranks (w1 rows, w2 K), partials all-reduced"""
        fq = mx8(f)
        hi = w1.shape[0] // self.tp
        parts = []
        for r in range(self.tp):
            h = act(bf(fq @ w1[r * hi:(r + 1) * hi].float().t()))
            parts.append(bf(mx8(h) @ w2[:, r * hi:(r + 1) * hi].float().t()))
        return allreduce(parts)

    def experts(self, prefix, ids):
        """the selected experts' bf16 images, read on the pool: e → (w1 [4096, 768], w2 [768, 4096])"""
        names = ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale")
        raw = self.pool.map(lambda e: [self.ck.raw(f"{prefix}{e}.{n}") for n in names], ids)
        out = {}
        for e, (w1, s1, w2, s2) in zip(ids, raw):
            out[e] = (dq_mxfp4(w1.to(DEV), s1.to(DEV)), dq_mxfp4(w2.to(DEV), s2.to(DEV)))
        return out

    def moe(self, W, c, f, D):
        T = c.shape[0]
        logits = c.float() @ W["gate"].float().t()                  # fp32 router (GateLinear force_fp32_compute)
        s = torch.sigmoid(logits)
        keys = s + W["bias"]
        keys = torch.where(torch.isnan(keys), torch.full_like(keys, float("inf")), keys)
        ids = torch.sort(keys, dim=-1, descending=True, stable=True).indices[:, :K_]   # descending, ties: lower id
        ws = s.gather(1, ids)
        w = ws / ws.sum(-1, keepdim=True) * RSCALE.item()
        z = lin(c, W["down"])                                       # bf16 latent 3072 → 768 (replicated)
        zq = mx8(z)
        hi = EI // self.tp
        Y = torch.zeros(self.tp, T, K_, LAT, device=DEV)
        uniq = torch.unique(ids).tolist()
        for i0 in range(0, len(uniq), 64):
            ex = self.experts(W["experts"], uniq[i0:i0 + 64])
            for e, (w1, w2) in ex.items():
                rows, slots = (ids == e).nonzero(as_tuple=True)
                g = zq[rows] @ w1.float().t()                       # GEMM1, fp32
                if self.expert_act == "fi":                         # FlashInfer's epilogue: h in fp32
                    c_ = torch.relu(16.0 * torch.tanh(g * 0.0625))
                    g = c_ * c_
                else:                                               # model.md's dense form: bf16 in, bf16 out
                    g = act(bf(g))
                for r in range(self.tp):                            # this rank's half of the expert hidden
                    Y[r, rows, slots] = mx8(g[:, r * hi:(r + 1) * hi]) @ w2[:, r * hi:(r + 1) * hi].float().t()
            del ex
        parts = []
        for r in range(self.tp):
            acc = Y[r, :, 0] * w[:, 0:1]
            for kk in range(1, K_):                                 # slot order, fp32
                acc = acc + Y[r, :, kk] * w[:, kk:kk + 1]
            parts.append(bf(acc))
        lat = allreduce(parts)
        routed = lin(rms_vllm(lat, W["lnorm"]), W["up"])
        shared = self.mlp(f, W["sh1"], W["sh2"])
        D.update({"moe.ids": ids.to(torch.int16), "moe.w": w, "moe.lat": lat, "moe.routed": routed, "moe.shared": shared})
        return routed, shared

    # ---- the target ------------------------------------------------------------------------------------------------
    def forward(self, ids, pos, img=None, prefill=False):
        """one step over rows ids at positions pos (consecutive, after the caches) → (hidden bf16, logits fp32, taps);
        prefill: a prompt pass (--gdp-pf frost: the GDP core in the official prefill form)"""
        W = self.W
        x = W.embed[ids]
        if img is not None:                                         # the vision tower's rows at the [IMG] tokens (id 10)
            x = x.clone()
            x[ids == 10] = img.to(BF)
        taps = {"embed": x}
        S = x[:, None, :].expand(-1, NS, -1).contiguous()          # the embedding in every stream (F/model.py:798)
        for b, blk in enumerate(W.blocks):
            L, D = W.L[b], {}
            a = read(S, L["attn_conn"].read, L["attn_norm"])
            if blk["ffn"] == "moe":                                 # the routed path reads S before the mixer
                cin = read(S, L["sc_read"], L["sc_norm"])
            m = self.gdp(b, L, a, D, pos, prefill) if blk["kind"] == "gdp" else self.dsa(b, L, a, pos, D)
            S = write(S, m.float(), L["attn_conn"])
            D["mix.in"], D["mix.out"] = a, m
            if blk["ffn"] != "none":
                f = read(S, L["ffn_conn"].read, L["ffn_norm"])
                if blk["ffn"] == "dense":
                    u = self.mlp(f, L["w1"], L["w2"]).float()
                else:
                    routed, shared = self.moe(L, cin, f, D)
                    u = routed.float() + shared.float()            # fp32, one rounding in the write
                    D["moe.c"] = cin
                S = write(S, u, L["ffn_conn"])
                D["ffn.in"], D["ffn.out"] = f, bf(u)
            D["res"] = S
            for k_, v_ in D.items():
                taps[f"b{b}.{k_}"] = v_
        h = read(S, W.readout, W.norm)                              # the final readout + norm (F/model.py:757-760)
        taps["hidden"] = h
        return h, self.head(h), taps

    def head(self, h):
        """fp32 logits of the bf16 hidden and bf16 lm_head (unemb_logits_in_fp32), in vocabulary pieces"""
        V = self.W.head.shape[0]
        out = torch.empty(h.shape[0], V, device=DEV)
        hf = h.float()
        for v0 in range(0, V, 32768):
            out[:, v0:v0 + 32768] = hf @ self.W.head[v0:v0 + 32768].float().t()
        return out

    # ---- the MTP drafter (F/mtp.py) ---------------------------------------------------------------------------------
    def mtp(self, ids, pos, hprev, img=None):
        """one MTP pass: ids = the next tokens, hprev the target's final hidden rows (or the previous pass's g)"""
        M = self.W.mtp
        e = self.W.embed[ids]
        if img is not None:
            e = e.clone()
            e[ids == 10] = img.to(BF)
        en, hn = rms_vllm(e, M["norm_e"]), rms_vllm(hprev, M["norm_h"])
        if self.tp == 2:   # RowParallel, input_is_parallel: rank 0 holds the e half of [e ‖ h], rank 1 the h half
            u = allreduce([lin_mx(en, M["lin"][:, :H]), lin_mx(hn, M["lin"][:, H:])])
        else:
            u = lin_mx(torch.cat([en, hn], -1), M["lin"])
        D = {}
        att = self.dsa("mtp", M, rms_vllm(u, M["attn_norm"]), pos, D)
        r = bf(att.float() + u.float())                             # fused add + RMSNorm: the residual rounded first
        nf = rms_vllm(r, M["ffn_norm"])
        routed, shared = self.moe(M, rms_vllm(u, M["sc_norm"]), nf, D)
        ffn = bf(routed.float() + shared.float())                   # (bf16 + bf16 in the fork)
        g = rms_vllm(bf(ffn.float() + r.float()), M["norm"])
        D.update({"u": u, "att": att, "r": r, "ffn": ffn, "g": g})
        return g, self.head(g), D

    def mtp_rollback(self, n):
        c = self.cache.get("mtp")
        if c is None:
            return
        for k_ in c:
            t = torch.cat(c[k_])[:n]
            c[k_] = [t]


# ---------------------------------------------------------------------------------------------------------- driver
LONG_SEL = 16384


def sel_positions(T):
    """the rows a dump saves: every row up to 128; else every 16th and the last 32 (to 16,384); a longer prompt every
    4096th, every 64th of its second half and the last 32"""
    if T <= 128:
        return list(range(T))
    if T <= LONG_SEL:
        return sorted(set(range(0, T, 16)) | set(range(T - 32, T)))
    return sorted(set(range(0, T, 4096)) | set(range(T // 2, T, 64)) | set(range(T - 32, T)))


def sha(t):
    return hashlib.sha256(t.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def save(path, d, hashes):
    d = {k: v.detach().contiguous().cpu() for k, v in d.items()}
    save_file(d, path)
    hashes[os.path.basename(path)] = {k: sha(v) for k, v in sorted(d.items())}


def run(R, tok, name, ids, a, out, hashes):
    T = len(ids)
    sel = sel_positions(T)
    psel = torch.tensor(sel, device=DEV)
    R.reset()
    t0 = time.time()
    ti = torch.tensor(ids, device=DEV)
    pos = torch.arange(T, device=DEV)
    h, lg, taps = R.forward(ti, pos, prefill=True)
    gen = [int(lg[-1].argmax())]
    dump = {"ids": torch.tensor(ids, dtype=torch.int32), "pos_sel": psel.int(), "logits_sel": lg[psel]}
    for k_, v_ in taps.items():
        dump[k_] = v_ if k_.endswith("moe.ids") else v_[psel]
    nxt = torch.tensor(ids[1:] + [gen[0]], device=DEV)
    lp = torch.log_softmax(lg[:-1], -1)
    nll = -lp.gather(1, ti[1:, None]).mean().item()
    acc = (lg[:-1].argmax(-1) == ti[1:]).float().mean().item()
    R.log(f"{name}: prompt {T} tokens · {time.time() - t0:.0f} s · next-token NLL {nll:.3f} · top-1 {acc:.3f} · "
          f"→ {gen[0]} {tok.decode(gen) if tok else ''!r}")
    save(os.path.join(out, f"{name}.safetensors"), dump, hashes)
    del dump
    # the drafter's step 0 over the prompt rows, then the round from row T − 1
    rounds = {"rows": [], "bonus": [], "drafts": [], "logits": []}
    first = {}

    def draft_round(rows_ids, rows_pos, hid, keep):
        g, dl, Dm = R.mtp(rows_ids, rows_pos, hid)
        d = [int(dl[-1].argmax())]
        lgs = [dl[-1]]
        if not first:
            first.update({f"step0.{k_}": v_[-1:] if v_.dim() and v_.shape[0] == rows_ids.shape[0] else v_
                          for k_, v_ in Dm.items()})
        gp = g[-1:]
        for kk in range(1, a.drafts):
            g2, dl2, Dm2 = R.mtp(torch.tensor([d[-1]], device=DEV), rows_pos[-1:] + kk, gp)
            if len(first) and f"step{kk}.g" not in first:
                first.update({f"step{kk}.{k_}": v_ for k_, v_ in Dm2.items()})
            d.append(int(dl2[-1].argmax()))
            lgs.append(dl2[-1])
            gp = g2
        R.mtp_rollback(keep)
        return d, torch.stack(lgs)

    d, dlg = draft_round(nxt, pos, h, T)
    rounds["rows"].append(T - 1), rounds["bonus"].append(gen[0]), rounds["drafts"].append(d), rounds["logits"].append(dlg)
    gl, gh, gt = [], [], {}
    for p in range(a.decode):
        P_ = T + p
        h1, lg1, taps1 = R.forward(torch.tensor([gen[-1]], device=DEV), torch.tensor([P_], device=DEV))
        gen.append(int(lg1[-1].argmax()))
        gl.append(lg1[0]), gh.append(h1[0])
        for k_, v_ in taps1.items():
            gt.setdefault(k_, []).append(v_[0])
        d, dlg = draft_round(torch.tensor([gen[-1]], device=DEV), torch.tensor([P_], device=DEV), h1, P_ + 1)
        rounds["rows"].append(P_), rounds["bonus"].append(gen[-1]), rounds["drafts"].append(d)
        rounds["logits"].append(dlg)
    N = a.decode
    acc_n = []
    for i, (b0, dr) in enumerate(zip(rounds["bonus"], rounds["drafts"])):   # round i: bonus = gen[i], drafts → gen[i+1 …]
        if i + len(dr) > N:
            acc_n.append(-1)
            continue
        n = 0
        while n < len(dr) and dr[n] == gen[i + 1 + n]:
            n += 1
        acc_n.append(n)
    full = [x for x in acc_n if x >= 0]
    mean_acc = sum(full) / max(1, len(full))
    R.log(f"{name}: {N} decode steps · {time.time() - t0:.0f} s · greedy {tok.decode(gen) if tok else gen!r}")
    R.log(f"{name}: MTP rounds of {a.drafts}: accepted {acc_n} · mean {mean_acc:.2f} of {a.drafts} over {len(full)} "
          f"rounds · first round drafts {rounds['drafts'][0]} vs greedy {gen[1:1 + a.drafts]}")
    if N:
        g = {"gen_ids": torch.tensor(gen, dtype=torch.int32), "gen_pos": torch.arange(T, T + N, dtype=torch.int32),
             "gen_logits": torch.stack(gl), "gen_hidden": torch.stack(gh)}
        g.update({k_: torch.stack(v_) for k_, v_ in gt.items()})
        save(os.path.join(out, f"{name}.gen.safetensors"), g, hashes)
    dd = {"rows": torch.tensor(rounds["rows"], dtype=torch.int32), "bonus": torch.tensor(rounds["bonus"], dtype=torch.int32),
          "drafts": torch.tensor(rounds["drafts"], dtype=torch.int32), "logits": torch.stack(rounds["logits"]),
          "accepted": torch.tensor(acc_n, dtype=torch.int32)}
    dd.update(first)
    save(os.path.join(out, f"{name}.draft.safetensors"), dd, hashes)
    return {"tokens": T, "gen": gen, "drafts": rounds["drafts"], "accepted": acc_n, "mean_accepted": mean_acc,
            "nll": nll, "top1": acc, "seconds": round(time.time() - t0)}


def compare(da, db):
    ha, hb = json.load(open(os.path.join(da, "hashes.json"))), json.load(open(os.path.join(db, "hashes.json")))
    same = diff = 0
    first = []
    for f in sorted(set(ha) | set(hb)):
        for k_ in sorted(set(ha.get(f, {})) | set(hb.get(f, {}))):
            if ha.get(f, {}).get(k_) == hb.get(f, {}).get(k_):
                same += 1
            else:
                diff += 1
                first.append(f"{f}:{k_}")
    print(f"[ref] compare {da} {db}: {same} tensors identical, {diff} differ" + (f" — first {first[:8]}" if diff else ""))
    return diff == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/models")
    ap.add_argument("--prompts", default="")
    ap.add_argument("--out", default="/work/ref/s1")
    ap.add_argument("--names", default="short")
    ap.add_argument("--decode", type=int, default=16)
    ap.add_argument("--drafts", type=int, default=3)
    ap.add_argument("--tp", type=int, default=2, choices=(1, 2))
    ap.add_argument("--blocks", type=int, default=40, help="smoke runs: the first N blocks (no head check)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--expert-act", choices=("fi", "dense"), default="fi",
                    help="routed experts' activation: fi = FlashInfer's fp32 epilogue (the official run time), dense = "
                         "model.md's dense form (bf16 GEMM1 output and h)")
    ap.add_argument("--gdp-pf", choices=("recur", "frost"), default="recur",
                    help="the prompt pass's GDP core: recur = the fp32 token recurrence (the fork's decode), frost = the "
                         "fork's Blackwell server prefill, cuDNN Frost's chunked form (the engine's P2966)")
    ap.add_argument("--compare", nargs=2, default=None)
    a = ap.parse_args()
    if a.compare:
        sys.exit(0 if compare(*a.compare) else 1)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    def log(msg):
        print(f"[ref] {time.strftime('%H:%M:%S')} {msg}", flush=True)

    ck = Ckpt(a.model)
    prompts = json.load(open(a.prompts or os.path.join(a.out, "prompts.json")))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        from m5n_tok import Tekken
        tok = Tekken(a.model)
    except Exception as ex:  # (decode only: a log line)
        log(f"no tokenizer ({ex}): ids only")
        tok = None
    with torch.no_grad():
        W = Weights(ck, a.blocks, log)
        R = Ref(ck, W, a.tp, a.threads, log, a.expert_act, a.gdp_pf)
        hashes, res = {}, {}
        for name in a.names.split(","):
            res[name] = run(R, tok, name, prompts[name], a, a.out, hashes)
    meta = {"model": a.model, "params": ck.params.get("hybrid_layer_pattern"), "tp": a.tp, "decode": a.decode,
            "expert_act": a.expert_act, "gdp_pf": a.gdp_pf,
            "drafts": a.drafts, "blocks": W.blocks, "results": res, "read_gib": round(ck.bytes / 2**30, 1),
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1), "seconds": round(time.time() - t0),
            "fork": "github.com/mistral/Mistral5-NemoChonk-Preview @ 16916ca8d880553d3fa46e40715654c1b6d2f2c3"}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    json.dump(hashes, open(os.path.join(a.out, "hashes.json"), "w"), indent=1)
    log(f"done · {ck.bytes / 2**30:.1f} GiB read · peak {meta['peak_gib']} GiB on the GPU · {time.time() - t0:.0f} s "
        f"→ {a.out}")


if __name__ == "__main__":
    main()
