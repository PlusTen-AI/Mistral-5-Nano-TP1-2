#!/usr/bin/env python3
"""m5n_vision_ref.py — Mistral 5 Nano's image path as the model maker's serving code computes it, in torch: the
reference for the engine's vision tower (engine/src/model/vision.{h,cc}, kernels/vision/tower.h; engine/tests/
test_vision.py) and the image rows the S1 / S3 gates feed the language model.

Source (read, not imported: the fork needs the whole vLLM): Mistral's vLLM fork @16916ca8
vllm/model_executor/models/pixtral.py — pack_image_patches :1824, VisionTransformer.forward_packed :1352 (patch_conv as
F.linear on the packed patches, ln_pre), precompute_freqs_cis_2d :964, _apply_rotary_emb_vit_complex :991, Attention
:1087 (qkv_proj = wq ‖ wk ‖ wv, MMEncoderAttention per image, scale 128^-½), FeedForward :1047 (gate_up = w1 ‖ w3,
SiluAndMul), TransformerBlock :1167, PixtralForConditionalGeneration._process_image_input :711 (pre_mm_projector_norm
→ PatchMerger.forward :1444 with permute / get_sub_grids :1496 → VisionLanguageAdapter :1406), the ML5 wrapper
vllm/models/mistral/mistral_large5/nvidia/model.py:1217-1253 (GELU tanh — params.json projector_gelu_tanh_approximate;
pre_mm_projector_norm eps = the text model's rms_norm_eps 1e-5). vLLM's RMSNorm: fp32 statistics, x · rsqrt rounded to
the input dtype, times the weight; SiluAndMul: silu rounded, then the product.

Two forms of the same forward (Tower):
  bf16  as served: bf16 weights and activations, each op rounding where the module code rounds; attention on PyTorch's
        fused SDPA (flash for bf16: FlashAttention-2's bf16 P, the form of the fork's MMEncoderAttention backend)
  fp32  the truth the engine's and the served form's errors are set against: weights upcast, every op in fp32, pixels
        not rounded
run(images) → taps {patch, embed, block<i>, pre_mm, merged, out}; local(images, taps) runs every stage on the given
taps of the stage before it (the engine's rows: kernel correctness with nothing carried in).
For the language-model gates: encode(images) → per image [L_i, 3072] bf16 rows; span(H, W) → the prompt's image token
ids; place(ids, rows) → which prompt rows take which image row.

  python3 tools/ref/m5n_vision_ref.py cpu      the CPU check (no weights: random small ones, 2 layers): the merge order of
      the forward's permute path = the merge-index path of the fork's encoder graphs (_make_merge_indices) = the engine's
      block map (vision.cc), bitwise; span / place on two images; a whole bf16 and fp32 forward runs."""
import argparse
import json
import math
import os
import struct

import numpy as np
import torch
import torch.nn.functional as F

BF = torch.bfloat16
DIM, HEADS, HD, DEPTH, INTER, OUT = 2048, 16, 128, 30, 6144, 3072
PATCH, MERGE, MAX_PX, THETA, EPS = 14, 2, 1540, 10000.0, 1e-5
IMG, IMG_BREAK, IMG_END = 10, 12, 13  # params.json vision_encoder: image_token_id, image_break_token_id, image_end_token_id
MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)  # mistral_common DATASET_*
KEYS = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")
# pass: the engine's rms error against the fp32 truth ≤ this × the served bf16 form's — per stage on the same input
# (stage_gate), and at the end output (end_gate)
BF16_MARGIN = 1.25


# ------------------------------------------------------------------------------------------------------------ weights
def shard_files(model):
    """the checkpoint's safetensors files (a folder) or the one file given"""
    if os.path.isfile(model):
        return [model]
    return sorted(os.path.join(model, f) for f in os.listdir(model) if f.endswith(".safetensors"))


def header(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return n, json.loads(fh.read(n))


def load_vision_state(model):
    """the vision tensors (KEYS) of a Mistral-format checkpoint folder (consolidated-*.safetensors) or one file"""
    from safetensors import safe_open
    sd = {}
    for f in shard_files(model):
        _, h = header(f)
        ks = [k for k in h if k != "__metadata__" and k.startswith(KEYS)]
        if ks:
            with safe_open(f, framework="pt", device="cpu") as fh:
                for k in ks:
                    sd[k] = fh.get_tensor(k)
    if "vision_encoder.patch_conv.weight" not in sd:
        raise SystemExit(f"{model}: no vision_encoder.* tensors")
    return sd


# -------------------------------------------------------------------------------------------------------------- pixels
def normalize(rgb):
    """mistral_common image.py normalize on a uint8 / float [H, W, 3] array: /255 (fp32), − mean, / std → fp32 CHW"""
    x = np.divide(rgb.astype(np.float32), np.float32(255.0), dtype=np.float32)
    x -= np.asarray(MEAN, dtype=np.float32)
    x /= np.asarray(STD, dtype=np.float32)
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def synthetic(w, h, seed=0):
    """a picture-like uint8 [h, w, 3] (gradients, discs, stripes, noise) — the processor's resized size given directly"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([xx / max(w - 1, 1), yy / max(h - 1, 1), 0.5 + 0.5 * np.sin((xx + yy) / 37.0)], -1) * 200
    for _ in range(12):
        cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(8, max(16, min(w, h) / 4))
        img[(xx - cx) ** 2 + (yy - cy) ** 2 < r * r] = rng.uniform(0, 255, 3)
    img[(xx.astype(int) // 9) % 5 == 0] *= 0.6
    img += rng.normal(0, 6, img.shape)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def pack_image_patches(images):
    """pixtral.py:1824 — CHW images → (N, C·14·14) rows, (c, py, px) order, row-major patches per image; grids"""
    grids, out = [], []
    for im in images:
        c, h, w = im.shape
        r, q = h // PATCH, w // PATCH
        grids.append((r, q))
        out.append(im[:, :r * PATCH, :q * PATCH].reshape(c, r, PATCH, q, PATCH).permute(1, 3, 0, 2, 4)
                   .reshape(r * q, c * PATCH * PATCH))
    return torch.cat(out), grids


# ---------------------------------------------------------------------------------------------------------- the forward
def precompute_freqs_cis_2d(dim, height, width, theta):
    """pixtral.py:964 as written (on the CPU, as the fork builds it once)"""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    h = torch.arange(height, device=freqs.device)
    w = torch.arange(width, device=freqs.device)
    freqs_h = torch.outer(h, freqs[::2]).float()
    freqs_w = torch.outer(w, freqs[1::2]).float()
    freqs_2d = torch.cat([freqs_h[:, None, :].repeat(1, width, 1), freqs_w[None, :, :].repeat(height, 1, 1)], dim=-1)
    return torch.polar(torch.ones_like(freqs_2d), freqs_2d)


def freqs_cis_real():
    """VisionTransformer.freqs_cis: the real view [110, 110, 64, 2] fp32"""
    return torch.view_as_real(precompute_freqs_cis_2d(HD, MAX_PX // PATCH, MAX_PX // PATCH, THETA))


def rope_complex(xq, xk, freqs_cis):
    """pixtral.py:991 _apply_rotary_emb_vit_complex (xq / xk [1, N, H, D], freqs_cis [N, D/2, 2])"""
    freqs = torch.view_as_complex(freqs_cis)[None, :, None, :]
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    return torch.view_as_real(xq_ * freqs).flatten(3).type_as(xq), torch.view_as_real(xk_ * freqs).flatten(3).type_as(xk)


def rms_norm(x, w, eps=EPS):
    """vLLM RMSNorm (no residual): fp32 statistics, x · rsqrt → input dtype, × weight"""
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    return (xf * torch.rsqrt(var + eps)).to(x.dtype) * w


def get_sub_grids(x, image_sizes, m):
    """pixtral.py:1496 as written"""
    d = x.shape[-1]
    out = []
    for i, tok in enumerate(x.split([h * w for h, w in image_sizes])):
        h, w = image_sizes[i]
        g = tok.view(h, w, d).permute(2, 0, 1)[None]
        out.append(F.unfold(g, kernel_size=m, stride=m).view(1, d, m, m, -1)[0])
    return out


def permute(x, image_sizes, m=MERGE):
    """PatchMerger.permute (pixtral.py) → (N / 4, D · 4), channel-major"""
    return torch.cat([g.view(-1, g.shape[-1]).t() for g in get_sub_grids(x, image_sizes, m)], dim=0)


def merge_indices(grids, m=MERGE):
    """pixtral.py:179 _make_merge_indices (the encoder-graph path), host numpy"""
    idx, off = [], 0
    for h, w in grids:
        g = np.arange(off, off + h * w).reshape(h // m, m, w // m, m)
        idx.append(g.transpose(0, 2, 1, 3).reshape(-1, m * m))
        off += h * w
    return np.concatenate(idx)


def engine_blocks(grids):
    """vision.cc's block map: per merged row (its top-left patch row, the image's patches a row) → the 4 rows in k order"""
    rows, p0 = [], 0
    for h, w in grids:
        for bi in range(h // 2):
            for bj in range(w // 2):
                b = p0 + 2 * bi * w + 2 * bj
                rows.append([b, b + 1, b + w, b + w + 1])
        p0 += h * w
    return np.array(rows)


class Tower:
    """the fork's vision path (pixtral.py + the ML5 wrapper) on `device` in `dtype` (bf16 served / fp32 truth)"""

    def __init__(self, sd, device="cuda", dtype=BF, layers=DEPTH):
        g = lambda k: sd[k].to(device, dtype)  # noqa: E731
        self.dev, self.dt, self.layers = device, dtype, layers
        self.patch_w = g("vision_encoder.patch_conv.weight").reshape(DIM, -1)
        self.ln_pre = g("vision_encoder.ln_pre.weight")
        self.blk = []
        for i in range(layers):
            p = f"vision_encoder.transformer.layers.{i}."
            self.blk.append(dict(
                qkv=torch.cat([g(p + f"attention.{n}.weight") for n in ("wq", "wk", "wv")]),
                wo=g(p + "attention.wo.weight"), n1=g(p + "attention_norm.weight"), n2=g(p + "ffn_norm.weight"),
                w13=torch.cat([g(p + "feed_forward.w1.weight"), g(p + "feed_forward.w3.weight")]),
                w2=g(p + "feed_forward.w2.weight")))
        self.pre_mm = g("pre_mm_projector_norm.weight")
        self.merge_w = g("patch_merger.merging_layer.weight")
        self.w_in = g("vision_language_adapter.w_in.weight")
        self.w_out = g("vision_language_adapter.w_out.weight")
        self.fc = freqs_cis_real().to(device)  # fp32 (asserted by apply_rotary_emb_vit)
        self.sdpa_used = None

    def _sdpa(self, q, k, v):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        order = ([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION] if self.dt == BF else
                 [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])
        for b in order if self.dev != "cpu" else [SDPBackend.MATH]:
            try:
                with sdpa_kernel(b):  # (4D views: the fused kernels take no 3D call)
                    o = F.scaled_dot_product_attention(q[None], k[None], v[None], scale=HD ** -0.5)[0]
                self.sdpa_used = str(b).split(".")[-1]
                return o
            except RuntimeError:
                continue
        raise RuntimeError(f"no SDPA kernel for {self.dt} on {self.dev}")

    def block(self, x, b, fc, seqs):
        """TransformerBlock.forward on x [N, 2048] (the images packed, seqs their patch counts)"""
        n = rms_norm(x, b["n1"])
        qkv = F.linear(n, b["qkv"])
        q, k, v = (t.reshape(1, -1, HEADS, HD) for t in qkv.chunk(3, dim=-1))
        q, k = rope_complex(q, k, fc)
        outs, s0 = [], 0
        for s in seqs:  # MMEncoderAttention over cu_seqlens: each image attends to itself
            sl = slice(s0, s0 + s)
            o = self._sdpa(q[0, sl].transpose(0, 1), k[0, sl].transpose(0, 1), v[0, sl].transpose(0, 1))
            outs.append(o.transpose(0, 1).reshape(s, DIM))
            s0 += s
        h = x + F.linear(torch.cat(outs), b["wo"])
        gu = F.linear(rms_norm(h, b["n2"]), b["w13"])
        return h + F.linear(F.silu(gu[..., :INTER]) * gu[..., INTER:], b["w2"])

    def _fc(self, grids):
        pos = torch.from_numpy(np.concatenate([np.indices((h, w)).reshape(2, -1).T for h, w in grids])).to(self.dev)
        return self.fc[pos[:, 0], pos[:, 1]]

    def merger(self, n, grids):
        return F.linear(permute(n, grids), self.merge_w)

    def adapter(self, m):
        return F.linear(F.gelu(F.linear(m, self.w_in), approximate="tanh"), self.w_out)

    @torch.inference_mode()
    def run(self, images):
        """images: fp32 CHW (cpu) → taps"""
        patches, grids = pack_image_patches(images)
        seqs, fc, t = [h * w for h, w in grids], self._fc(grids), {}
        t["patch"] = F.linear(patches.to(self.dev, self.dt), self.patch_w)
        x = t["embed"] = rms_norm(t["patch"], self.ln_pre)
        for i, b in enumerate(self.blk):
            x = t[f"block{i}"] = self.block(x, b, fc, seqs)
        t["pre_mm"] = rms_norm(x, self.pre_mm)
        t["merged"] = self.merger(t["pre_mm"], grids)
        t["out"] = self.adapter(t["merged"])
        return t

    @torch.inference_mode()
    def local(self, images, taps):
        """every stage on the engine's previous tap (upcast exactly for fp32) → {stage: this form's output}"""
        patches, grids = pack_image_patches(images)
        seqs, fc = [h * w for h, w in grids], self._fc(grids)
        y = lambda k: taps[k].to(self.dev, self.dt)  # noqa: E731
        o = {"patch": F.linear(patches.to(self.dev, self.dt), self.patch_w), "embed": rms_norm(y("patch"), self.ln_pre)}
        for i, b in enumerate(self.blk):
            o[f"block{i}"] = self.block(y(f"block{i - 1}" if i else "embed"), b, fc, seqs)
        o["pre_mm"] = rms_norm(y(f"block{self.layers - 1}"), self.pre_mm)
        o["merged"] = self.merger(y("pre_mm"), grids)
        o["out"] = self.adapter(y("merged"))
        return o


def stage_names(layers=DEPTH):
    return ["patch", "embed"] + [f"block{i}" for i in range(layers)] + ["pre_mm", "merged", "out"]


# ------------------------------------------------------------------------------------------- for the language-model gates
def encode(tower, images):
    """per image its output rows [L_i, 3072] (the [IMG] tokens' input embeddings, in span order)"""
    out = tower.run(images)["out"]
    return list(out.split([(im.shape[1] // 28) * (im.shape[2] // 28) for im in images]))


def span(H, W):
    """the prompt's ids of an H × W (resized) image: ([IMG] × W/28 + [IMG_BREAK]) × H/28, the last an [IMG_END]"""
    t = ([IMG] * (W // 28) + [IMG_BREAK]) * (H // 28)
    t[-1] = IMG_END
    return t


def place(ids):
    """prompt row of every [IMG] token, in order: row j takes the j-th image row of the prompt's images concatenated"""
    return [i for i, t in enumerate(ids) if t == IMG]


# --------------------------------------------------------------------------------------------------------------- gates
def rel(a, b):
    """max |a − b| / max |b| and the relative RMS (fp32)"""
    a, b = a.float().cpu(), b.float().cpu()
    d = (a - b).abs()
    return float(d.max() / b.abs().max().clamp_min(1e-30)), float(d.pow(2).mean().sqrt() / b.pow(2).mean().sqrt())


def stage_gate(eng, loc16, loc32, names):
    """kernel correctness stage by stage on the engine's own previous tap: the engine's rms error against the fp32 op ≤
    BF16_MARGIN × the served bf16 op's → [(stage, engine err, served err, bitwise share vs served, ok)]"""
    rows = []
    for k in names:
        e16 = eng[k].to(BF).cpu()
        same = (e16.view(torch.int16) == loc16[k].to(BF).cpu().view(torch.int16))
        er, sr = rel(eng[k], loc32[k])[1], rel(loc16[k], loc32[k])[1]
        rows.append((k, er, sr, float(same.float().mean()), er <= BF16_MARGIN * sr))
    return rows


def end_gate(eng, truth, served):
    """the divergence carried to the output rows: engine's rms error vs the fp32 forward ≤ BF16_MARGIN × the served
    bf16 forward's → (engine err, served err, bar, ok)"""
    er, sr = rel(eng, truth)[1], rel(served, truth)[1]
    return er, sr, BF16_MARGIN * sr, er <= BF16_MARGIN * sr


# ---------------------------------------------------------------------------------------------------------------- cpu
def random_state(layers=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s, sc=0.02: (torch.randn(*s, generator=g) * sc).to(BF)  # noqa: E731
    sd = {"vision_encoder.patch_conv.weight": r(DIM, 3, PATCH, PATCH), "vision_encoder.ln_pre.weight": 1 + r(DIM),
          "pre_mm_projector_norm.weight": 1 + r(DIM), "patch_merger.merging_layer.weight": r(DIM, 4 * DIM),
          "vision_language_adapter.w_in.weight": r(OUT, DIM), "vision_language_adapter.w_out.weight": r(OUT, OUT)}
    for i in range(layers):
        p = f"vision_encoder.transformer.layers.{i}."
        for n in ("wq", "wk", "wv", "wo"):
            sd[p + f"attention.{n}.weight"] = r(DIM, DIM)
        sd[p + "feed_forward.w1.weight"], sd[p + "feed_forward.w3.weight"] = r(INTER, DIM), r(INTER, DIM)
        sd[p + "feed_forward.w2.weight"] = r(DIM, INTER)
        sd[p + "attention_norm.weight"], sd[p + "ffn_norm.weight"] = 1 + r(DIM), 1 + r(DIM)
    return sd


def cpu_check():
    ok = True
    imgs = [normalize(synthetic(84, 56, 1)), normalize(synthetic(56, 112, 2))]  # 6 × 4 and 4 × 8 patches
    _, grids = pack_image_patches(imgs)
    N = sum(h * w for h, w in grids)
    x = torch.randn(N, 8)
    a = permute(x, grids)
    mi = merge_indices(grids)
    b = x[torch.from_numpy(mi)].transpose(1, 2).reshape(mi.shape[0], -1)  # _merge_patches_by_index
    eb = engine_blocks(grids)
    c = x[torch.from_numpy(eb)].transpose(1, 2).reshape(eb.shape[0], -1)  # vision.cc block map, tower.cu's d·4 + k
    m_ok = torch.equal(a, b) and torch.equal(a, c)
    ok &= m_ok
    print(f"[vref] merge order: permute (forward) = merge indices (graphs) = engine block map · {'ok' if m_ok else 'FAIL'}")
    ids = sum((span(im.shape[1], im.shape[2]) for im in imgs), [])
    pl = place(ids)
    s_ok = (len(pl) == N // 4 and ids.count(IMG_BREAK) == sum(im.shape[1] // 28 - 1 for im in imgs) and
            ids.count(IMG_END) == 2)
    ok &= s_ok
    print(f"[vref] span: {len(ids)} ids, {len(pl)} [IMG] rows for {N // 4} output rows · {'ok' if s_ok else 'FAIL'}")
    sd = random_state()
    t16, t32 = Tower(sd, "cpu", BF, 2), Tower(sd, "cpu", torch.float32, 2)
    r16, r32 = t16.run(imgs), t32.run(imgs)
    l16 = t16.local(imgs, r16)
    shp = r16["out"].shape == (N // 4, OUT) and all(torch.equal(l16[k], r16[k]) for k in stage_names(2))
    er = rel(r16["out"], r32["out"])[1]
    ok &= shp and er < 0.05
    print(f"[vref] forward: out {tuple(r16['out'].shape)}, local = run bitwise on its own taps {shp} · bf16 vs fp32 rms "
          f"rel {er:.2e} · {'ok' if shp and er < 0.05 else 'FAIL'}")
    print(f"[vref] {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["cpu"])
    a = ap.parse_args()
    raise SystemExit(0 if cpu_check() else 1)
