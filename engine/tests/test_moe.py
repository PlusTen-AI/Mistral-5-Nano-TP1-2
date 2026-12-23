#!/usr/bin/env python3
"""test_moe.py — kernels/moe (routing, routed experts W4A8 on lat_a8.cuh, latent RMSNorm) on one real MoE layer of the
checkpoint (/models), decode M 4 / 16 and a prefill chunk M 8192 in one run, both TP2 ranks' expert slices on this GPU.
  python3 engine/tests/test_moe.py [--model /models] [--layer layers.5.] [--rows 4,16,8192]
Inputs: c = bf16(N(0, 1) · shortcut_moe_pre_norm.weight) [M, 3072]; logits = c · gateᵀ, z = bf16(c · down_projᵀ) in torch
fp32 (the router / down GEMMs are kernels/linear's, not tested here). Checks per M:
  route     bitwise = a plain reference kernel (same σ / div.full arithmetic, argmax rounds, tree sum); against torch's
            accurate sigmoid: the same ids and slots except at near-ties, w within a few ulps (reported)
  z MXFP8   bitwise = FlashInfer's mxfp8_quantize rule written in torch
  plan      every pair once, experts in id order, an expert's pairs in (row, slot) order
  GEMMs     per rank, per used expert: h (MXFP8) and y bitwise = the straight W4A8 chain from row-major layouts
            (bind/moe_k.cu k_ref_chain = fmt_mxfp4_a8 k_ref_a8<true>'s arithmetic) + the epilogue alone (lat_a8 k_ref_act_q); combine = Σ w·y (fp64) to 1e-6,
            the bf16 form = bf16(the fp32 form) bitwise
  fork      ranks 0 + 1 (fp32) against the fork's arithmetic in torch (MXFP4 dequant, MXFP8 z, accurate tanh clamped ReLU²,
            MXFP8 h, the same routing): relative L2 error (reported; pass ≤ 1e-3)
  norm      latent RMSNorm768 of bf16(bf16(p0) + bf16(p1)) against torch's (vLLM rms_norm form): ≥ 99 % equal, ≤ 1 ulp
--ab (instead of the checks above; rows default 4,16,96,8192): the patches' arms against the base on the same inputs, both
ranks' slices — P2980 moe_pf (M > 64: lat_a8 pf tiles), P2981 moe_pf_dn (with P2980: the combine in the down tiles; its
scratch y is the park buffer — h compared, not y) and P1200 moe_scale4 (the compact scales: a second upload of the
layer with the patch on at moe_alloc): part fp32 / bf16 bitwise the base's (and at M > 64 the scratch's h / y), then
µs a call (rank 0, CUDA events, median of --reps timed calls after 2 warm ones, a 64 MiB write before each call so the
experts' weights come from DRAM as in a step), and the layer's scale spans (rows > 3: P1200 keeps the byte form).
Exit 1 on any failure."""
import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402
from safetensors import safe_open  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/models")
ap.add_argument("--layer", default="layers.5.")
ap.add_argument("--rows", default="")
ap.add_argument("--ab", action="store_true", help="P2980 / P1200 against the base: bits + µs")
ap.add_argument("--reps", type=int, default=0, help="--ab: timed calls (default 50 for M ≤ 64, 15 above)")
a = ap.parse_args()
a.rows = a.rows or ("4,16,96,8192" if a.ab else "4,16,8192")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = torch.device("cuda")
bad = []


def say(name, ok, msg):
    print(f"[moe] {'ok  ' if ok else 'FAIL'} {name}: {msg}", flush=True)
    if not ok:
        bad.append(name)


t0 = time.time()
try:
    m = ext.load("moe", ["src/kernels/moe/moe.cu", "tests/bind/moe_k.cu", "src/model/patches.cc"],
                 log="/tmp/moe-build.log")
except Exception:
    print("".join(open("/tmp/moe-build.log").readlines()[-80:]), flush=True)
    raise
print(f"[moe] built in {time.time() - t0:.0f} s", flush=True)

# ---- checkpoint -------------------------------------------------------------------------------------------------------
idx = json.load(open(os.path.join(a.model, "consolidated.safetensors.index.json")))["weight_map"]
handles = {}


def T(name):
    f = idx[name]
    if f not in handles:
        handles[f] = safe_open(os.path.join(a.model, f), "pt")
    return handles[f].get_tensor(name)


L = a.layer
gate = T(L + "gate.weight").to(dev)
bias = T(L + "router_biases").to(dev).float().contiguous()
down = T(L + "routed_expert_down_proj.weight").to(dev)
nw = T(L + "routed_expert_norm.weight").to(dev).contiguous()
prew = T(L + "shortcut_moe_pre_norm.weight").to(dev)
t0 = time.time()
W1 = torch.stack([T(f"{L}experts.{e}.w1.weight") for e in range(512)])        # [512, 4096, 384]
S1 = torch.stack([T(f"{L}experts.{e}.w1.weight_scale") for e in range(512)])  # [512, 4096, 24]
W2 = torch.stack([T(f"{L}experts.{e}.w2.weight") for e in range(512)])        # [512, 768, 2048]
S2 = torch.stack([T(f"{L}experts.{e}.w2.weight_scale") for e in range(512)])  # [512, 768, 128]
print(f"[moe] read {L} experts in {time.time() - t0:.0f} s", flush=True)


def rank_slices(r):  # TP2: w1 rows / w2 columns of hidden [2048 r, 2048 r + 2048)
    return (W1[:, 2048 * r:2048 * (r + 1)].contiguous(), S1[:, 2048 * r:2048 * (r + 1)].contiguous(),
            W2[:, :, 1024 * r:1024 * (r + 1)].contiguous(), S2[:, :, 64 * r:64 * (r + 1)].contiguous())


R = [rank_slices(r) for r in range(2)]
if a.ab:
    del W1, S1, W2, S2
    print(f"[moe] defaults: moe_pf {m.patch_on('moe_pf')}, moe_scale4 {m.patch_on('moe_scale4')}", flush=True)
    for r in range(2):  # the compact form's condition: a tile row's scales span ≤ 3 (the row's whole K: one tile column)
        sp = [(x.int().amax(-1) - x.int().amin(-1)) for x in (R[r][1], R[r][3])]
        print(f"[moe] rank {r} scale spans: w1 rows max {int(sp[0].max())} (> 3: {int((sp[0] > 3).sum())}), "
              f"w2 rows max {int(sp[1].max())} (> 3: {int((sp[1] > 3).sum())})", flush=True)

    def upload(r, cs, sl=None):
        m.patch_set("moe_scale4", cs)
        h = m.experts_new()
        for e in range(512):
            m.expert_put(h, e, *(x[e] for x in (sl or R[r])))
        return h, m.experts_finish(h)

    HB, HC = [], []
    for r in range(2):
        HB.append(upload(r, False)[0])
        h, kept = upload(r, True)
        HC.append(h)
        print(f"[moe] rank {r} P1200 compact scales kept: w1 {bool(kept & 1)}, w2 {bool(kept & 2)} (a matrix with a row "
              f"spanning > 3 values keeps bytes)", flush=True)
    # w2's compact path on synthetic fitting scales (rank 0's w2 scales clamped to row min + 3): both forms of that layer
    s2c = torch.minimum(R[0][3].int(), R[0][3].int().amin(-1, keepdim=True) + 3).to(torch.uint8).contiguous()
    RS = (R[0][0], R[0][1], R[0][2], s2c)
    HSB = upload(0, False, RS)[0]
    HSC, kept = upload(0, True, RS)
    say("synthetic w2 scales: both matrices compact", kept == 3, f"kept {kept}")
    rows = [int(x) for x in a.rows.split(",")]
    sc = m.scratch_new(max(rows))
    gen = torch.Generator(device=dev).manual_seed(5)
    flush = torch.empty(64 << 20, dtype=torch.uint8, device=dev)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def call(h, pf, z, ids, w, f32, dn=False):
        m.patch_set("moe_pf", pf)
        m.patch_set("moe_pf_dn", dn)
        return m.experts(h, sc, z, ids, w, f32)

    def timed(fn, n):
        ts = []
        for i in range(n + 2):
            flush.zero_()
            e0.record()
            fn()
            e1.record()
            torch.cuda.synchronize()
            if i >= 2:
                ts.append(e0.elapsed_time(e1) * 1000)
        ts.sort()
        return ts[len(ts) // 2], ts[0], ts[-1]

    for M in rows:
        tag = f"M {M}"
        c = (torch.randn(M, 3072, device=dev, generator=gen) * prew.float()).bfloat16()
        lg = (c.float() @ gate.float().t()).contiguous()
        z = (c.float() @ down.float().t()).bfloat16().contiguous()
        ids, w = m.route(lg, bias)
        arms = [("P1200", False, HC, False)] + ([("P2980", True, HB, False), ("P2980+P1200", True, HC, False),
                                                 ("P2981+P2980", True, HB, True), ("P2981+P2980+P1200", True, HC, True)]
                                                if M > 64 else [])
        for r in range(2):
            b32 = call(HB[r], False, z, ids, w, True)
            vb = m.view(sc, M) if M > 64 else None
            b16 = call(HB[r], False, z, ids, w, False)
            for name, pf, HH, dn in arms:
                p32 = call(HH[r], pf, z, ids, w, True, dn)
                extra = ""
                if vb is not None:
                    v = m.view(sc, M)
                    dh = int((v[2] != vb[2]).sum()) + int((v[3] != vb[3]).sum())
                    dy = 0 if dn else int((v[4].view(torch.int32) != vb[4].view(torch.int32)).sum())
                    extra = f", scratch h {dh} bytes" + ("" if dn else f" / y {dy} values") + " differ"
                    ok_s = dh == 0 and dy == 0
                else:
                    ok_s = True
                p16 = call(HH[r], pf, z, ids, w, False, dn)
                d32 = int((p32.view(torch.int32) != b32.view(torch.int32)).sum())
                d16 = int((p16.view(torch.int16) != b16.view(torch.int16)).sum())
                say(f"{tag} rank {r} {name} = base", d32 == 0 and d16 == 0 and ok_s,
                    f"part fp32 {d32} / bf16 {d16} values differ{extra}")
        for pf, dn in ([(False, False), (True, False), (True, True)] if M > 64 else [(False, False)]):
            # the w2 compact path (synthetic scales), rank 0 (P2981: against the base path's bytes form)
            q32 = call(HSB, False if dn else pf, z, ids, w, True)
            c32 = call(HSC, pf, z, ids, w, True, dn)
            d32 = int((q32.view(torch.int32) != c32.view(torch.int32)).sum())
            arm = "P2981+P2980" if dn else "P2980" if pf else "base"
            say(f"{tag} synthetic w2 scales {arm}: compact = bytes", d32 == 0, f"{d32} values differ")
        n = a.reps or (50 if M <= 64 else 15)
        res = []
        for name, pf, HH, dn in [("base", False, HB, False)] + arms:
            md, lo, hi = timed(lambda: call(HH[0], pf, z, ids, w, False, dn), n)
            res.append(f"{name} {md:.1f} ({lo:.1f}–{hi:.1f})")
        print(f"[moe] {tag} µs a call (rank 0, bf16 part, median (min–max) of {n}): " + " · ".join(res), flush=True)
        if M > 64:  # where a call's time goes: one call an arm under the profiler, µs by kernel
            from torch.profiler import ProfilerActivity, profile
            for name, pf, HH, dn in [("base", False, HB, False)] + arms:
                flush.zero_()
                torch.cuda.synchronize()
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    call(HH[0], pf, z, ids, w, False, dn)
                    torch.cuda.synchronize()
                ks = []
                for ev in prof.key_averages():
                    t = getattr(ev, "device_time_total", None) or getattr(ev, "cuda_time_total", 0)
                    if t and "zero_" not in ev.key and "fill" not in ev.key.lower():
                        k = ev.key.replace("void ", "").split("<")[0].split("(")[0]
                        ks.append((t, ("pf::" if "::pf::" in k else "") + k.split("::")[-1][:32]))
                ks.sort(reverse=True)
                print(f"[moe] {tag} {name} kernels µs: " + " · ".join(f"{k} {t:.0f}" for t, k in ks[:8]), flush=True)
    m.patch_set("moe_pf", True)
    m.patch_set("moe_pf_dn", True)
    m.patch_set("moe_scale4", True)
    m.scratch_free(sc)
    for h in HB + HC + [HSB, HSC]:
        m.experts_free(h)
    print(f"[moe] {'PASS' if not bad else 'FAIL: ' + ', '.join(bad)}", flush=True)
    sys.exit(1 if bad else 0)
H = []
for r in range(2):
    h = m.experts_new()
    for e in range(512):
        m.expert_put(h, e, *(x[e] for x in R[r]))
    m.experts_finish(h)
    H.append(h)
RD = [tuple(x.to(dev) for x in R[r]) for r in range(2)]
del W1, S1, W2, S2

# ---- torch forms of the fork's arithmetic ---------------------------------------------------------------------------
E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32, device=dev)
INV448 = torch.tensor(1 / 448, dtype=torch.float32, device=dev)


def e8(s):  # 2^(s − 127), fp32 (s = 0: 2^-127)
    return torch.ldexp(torch.ones_like(s, dtype=torch.float32), s.int() - 127)


def deq4(codes, sc):  # [N, K/2] e2m1 pairs (low nibble = even k), [N, K/32] → fp32 [N, K]
    v = torch.stack([E2M1[(codes & 15).long()], E2M1[(codes >> 4).long()]], -1).flatten(-2)
    return (v.view(v.shape[0], -1, 32) * e8(sc)[..., None]).view(v.shape)


def deq8(q, sc):  # e4m3 bytes [R, K], ue8m0 [R, K/32] → fp32
    v = q.view(torch.float8_e4m3fn).float()
    return (v.view(v.shape[0], -1, 32) * e8(sc)[..., None]).view(v.shape)


def fi_quant(x):  # FlashInfer mxfp8_quantize / FC1 epilogue: fp32 [R, K] → (e4m3 bytes, ue8m0 [R, K/32])
    Rr, K = x.shape
    xb = x.view(Rr, K // 32, 32)
    v = xb.abs().amax(-1) * INV448
    b = v.view(torch.int32)
    e, mn = (b >> 23) & 255, b & 0x7FFFFF
    bump = ((mn != 0) & ~((e == 0) & (mn <= 0x400000))).int()
    sf = torch.clamp(e + bump, max=254)
    sf = torch.where(v <= 0, torch.zeros_like(sf), sf)
    inv = torch.where(sf == 0, torch.zeros_like(v), (torch.clamp(254 - sf, min=0) << 23).view(torch.float32))
    q = (xb * inv[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8).view(Rr, K)
    return q, sf.to(torch.uint8)


def act_acc(u):  # clamped ReLU², limit 16, accurate tanh (fp32)
    return torch.relu(16 * torch.tanh(u / 16)) ** 2


# ---- the activation alone ---------------------------------------------------------------------------------------------
u = torch.linspace(-80, 80, 1 << 20, device=dev)
hk, ha = m.ref_act(u), act_acc(u)
print(f"[moe] act: FlashInfer form (ex2 / rcp approx) vs accurate tanh: max |Δh| {float((hk - ha).abs().max()):.3e} "
      f"(h ≤ 256), max rel {float(((hk - ha).abs() / ha.clamp(min=1e-30)).max()):.3e}", flush=True)

sc = m.scratch_new(max(int(x) for x in a.rows.split(",")))
gen = torch.Generator(device=dev).manual_seed(5)
for M in (int(x) for x in a.rows.split(",")):
    tag = f"M {M}"
    c = (torch.randn(M, 3072, device=dev, generator=gen) * prew.float()).bfloat16()
    lg = (c.float() @ gate.float().t()).contiguous()
    z = (c.float() @ down.float().t()).bfloat16().contiguous()

    # route
    ids, w = m.route(lg, bias)
    ids_r, w_r = m.route_ref(lg, bias)
    say(f"{tag} route = plain ref", torch.equal(ids, ids_r) and torch.equal(w.view(torch.int32), w_r.view(torch.int32)),
        f"ids {int((ids != ids_r).sum())} differ, w {int((w != w_r).sum())} differ")
    sig = torch.sigmoid(lg)
    key = sig + bias
    ks, ki = torch.sort(key, dim=1, descending=True, stable=True)
    same = (ki[:, :10].int() == ids).all(1)
    gap = (ks[:, :10] - ks[:, 1:11]).min(1).values
    near = gap[~same]
    wt = sig.gather(1, ids.long())
    wt = wt / wt.sum(1, keepdim=True) * 3.16
    say(f"{tag} route ≈ torch sigmoid", bool((near < 1e-6).all()),
        f"{int(same.sum())}/{M} rows the same ids and slots; the others at key gaps ≤ "
        f"{float(near.max()) if near.numel() else 0:.1e}; w max rel {float(((w - wt).abs() / wt).max()):.2e}")

    # z MXFP8
    m.act_rows(sc, z)
    v0 = m.view(sc, M)
    zq_t, zs_t = fi_quant(z.float())
    say(f"{tag} z MXFP8", torch.equal(v0[0], zq_t) and torch.equal(v0[1][:, :24], zs_t),
        f"{int((v0[0] != zq_t).sum())} codes, {int((v0[1][:, :24] != zs_t).sum())} scales differ")

    parts, parts16 = [], []
    for r in range(2):
        p32 = m.experts(H[r], sc, z, ids, w, True)
        zq, zs, hq, hs, y, cnt, off, nact, prow, pidx = m.view(sc, M)
        P = M * 10
        # plan
        inv = torch.empty(P, dtype=torch.long, device=dev)
        inv[pidx.long()] = torch.arange(P, device=dev)
        kk = ids.view(-1)[inv]
        okp = bool(((kk[1:] > kk[:-1]) | ((kk[1:] == kk[:-1]) & (inv[1:] > inv[:-1]))).all()) and \
            torch.equal(prow.long(), inv // 10) and int(cnt.sum()) == P and \
            int(nact) == int((cnt > 0).sum())
        if r == 0:
            say(f"{tag} plan", okp, f"{int(nact)} experts used")
        # GEMMs bitwise, expert by expert
        w1, s1, w2, s2 = RD[r]
        nh = ny = 0
        for e in torch.nonzero(cnt).view(-1).tolist():
            o, n_ = int(off[e]), int(cnt[e])
            rows = prow[o:o + n_].long()
            uq = m.ref_a8(zq[rows].contiguous(), zs[rows, :24].contiguous(), w1[e], s1[e])
            hq_r, hs_r = m.ref_act_q(uq)
            nh += int((hq[o:o + n_] != hq_r).sum()) + int((hs[o:o + n_] != hs_r).sum())
            yr = m.ref_a8(hq[o:o + n_].contiguous(), hs[o:o + n_].contiguous(), w2[e], s2[e])
            ny += int((y[o:o + n_].view(torch.int32) != yr.view(torch.int32)).sum())
        say(f"{tag} rank {r} h, y = W4A8 chain", nh == 0 and ny == 0, f"{nh} h bytes, {ny} y values differ")
        ref = (w.double()[..., None] * y.double()[pidx.long().view(M, 10)]).sum(1)
        err = float((p32.double() - ref).abs().max() / ref.abs().max())
        p16 = m.experts(H[r], sc, z, ids, w, False)
        say(f"{tag} rank {r} combine", err <= 1e-6 and torch.equal(p16, p32.bfloat16()),
            f"fp32 vs fp64 Σ max rel {err:.1e}; bf16 form = bf16(fp32) {torch.equal(p16, p32.bfloat16())}")
        parts.append(p32)
        parts16.append(p16)

    # the fork's arithmetic in torch (both ranks: the full hidden)
    zdq = deq8(zq_t, zs_t)
    ref = torch.zeros(M, 768, dtype=torch.float64, device=dev)
    flat = ids.view(-1).long()
    order = torch.argsort(flat, stable=True)
    ue, uc = torch.unique_consecutive(flat[order], return_counts=True)
    st = 0
    for e, n_ in zip(ue.tolist(), uc.tolist()):
        pi = order[st:st + n_]
        st += n_
        rows, slots = pi // 10, pi % 10
        y = torch.zeros(n_, 768, device=dev)
        for r in range(2):
            w1, s1, w2, s2 = RD[r]
            hh = act_acc(zdq[rows] @ deq4(w1[e], s1[e]).t())
            q, s_ = fi_quant(hh)
            y += deq8(q, s_) @ deq4(w2[e], s2[e]).t()
        ref.index_add_(0, rows, w[rows, slots].double()[:, None] * y.double())
    got = parts[0].double() + parts[1].double()
    rel = float((got - ref).norm() / ref.norm())
    say(f"{tag} vs fork arithmetic", rel <= 1e-3,
        f"rel L2 {rel:.2e}, max |Δ| {float((got - ref).abs().max()):.2e} (max |ref| {float(ref.abs().max()):.2e})")

    # latent norm
    rr = (parts16[0].float() + parts16[1].float()).bfloat16()
    out = m.latent_norm(rr, nw)
    x = rr.float()
    s_ = torch.rsqrt((x * x).sum(-1, keepdim=True) / 768 + 1e-5)
    tn = ((x * s_).bfloat16().float() * nw.float()).bfloat16()
    du = (out.view(torch.int16).int() - tn.view(torch.int16).int()).abs()
    eq = float((du == 0).float().mean())
    say(f"{tag} latent norm", eq >= 0.99 and int(du.max()) <= 1, f"{100 * eq:.3f} % equal, max {int(du.max())} ulp")

m.scratch_free(sc)
for h in H:
    m.experts_free(h)
print(f"[moe] {'PASS' if not bad else 'FAIL: ' + ', '.join(bad)}", flush=True)
sys.exit(1 if bad else 0)
