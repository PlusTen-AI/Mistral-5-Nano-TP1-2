#!/usr/bin/env python3
"""test_wsplit.py — P4940 dsa_wsplit / P4804 moe_rsplit on one GPU with the checkpoint's real weights (one DSA layer,
one MoE layer; tests/bind/wsplit.cpp: the engine's model/rows.h views and kernels/moe rx kernels):
  bits   decode kind, M 1 … 128 (the decode-kind steps' rows): the DSA [wq ‖ wk ‖ wv] whole (one GEMM, the MXFP8 bytes of
         its activation as the boundary writes them) == q half r ‖ [wk ‖ wv] as one two-weight call (each r); wo whole ==
         its output half r (bf16 activation quantized by the call); the router (fp32 out) and latent down (bf16 out,
         P013's 12-bit copy at M ≤ 64, the bf16 copy above — the engine's dec12 Lins) whole == their row halves. The rx
         form: both ranks' moe_rx_pack rows summed as the RDMA all-reduce sums bf16 (rn of the fp32 sum) carry the
         latent halves and the logits' bits exactly (also random 32-bit patterns, NaN / ±inf / ±0 / subnormal), and
         moe_route_rx on them == moe_route on the whole router's logits (ids, w); moe_rx_own's places
  ms     µs a call, weights cold (copies rotated past L2), M 1 / 4 / 16 / 32: whole vs what a rank calls with the patches
         on (q half ‖ k ‖ v, wo half, router half, down half), and the rx kernels (warm) beside moe_route
  --rcand  P4945 moe_rcand only (the parts above are P4940 / P4804's, proven 12-29 lay u1): the candidates' form —
         per M the real router's halves → both ranks' moe_cand_pack rows summed as the all-reduce sums bf16 carry the
         latent halves exactly and moe_route_crx == moe_route on all 512 logits (ids, w); moe_cand_own's places (record
         bytes [r·64, +64) of RL's row, z half) and moe_route_crec on the gathered records == moe_route; then the
         patterns — random 32-bit logits (NaN / ±inf / ±0 / subnormal), and ties: logits on a few integers with a zero
         bias (cross-rank ties → the lower id), every logit equal, one rank holding all ten — each == moe_route; µs
         (warm) of the four kernels beside moe_rx_pack / moe_route_rx at M 1 / 4 / 16 / 32 / 64
  --lat  P4816 moe_lat_mix only: the latent up's output halves (model/rows.h views of the real up, P013's 12-bit copy at
         M ≤ 64, the bf16 one above) == the whole up's columns, M 1 … 128; moe_latent_norm_x (the real norm weight) ==
         moe_latent_norm on the all-reduce's sum bf16(float(a) + float(b)) of two partials laid as a DSA block's RP
         slots [M][2][768] (and on one partial, r2 null), its −0.0 fill exactly the region's [M][1536] (every other
         byte untouched), partials with ±0 / subnormals / large values; µs cold whole up vs a half at M 1 / 4 / 16 / 32
         and the norms (warm)
  node, dev container:  python3 engine/tests/test_wsplit.py [--model /models] [--dsa 5] [--moe layers.5.] [--rcand]
                        [--lat]"""
import argparse
import json
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402
from safetensors import safe_open  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/models")
ap.add_argument("--dsa", default="layers.5.attention.", help="a DSA layer's prefix")
ap.add_argument("--moe", default="layers.5.", help="an MoE layer's prefix")
ap.add_argument("--rows", default="1,2,3,4,5,7,8,12,16,17,24,32,48,64,65,96,128")
ap.add_argument("--time", default="1,4,16,32")
ap.add_argument("--rcand", action="store_true", help="P4945 moe_rcand's checks only")
ap.add_argument("--lat", action="store_true", help="P4816 moe_lat_mix's checks only")
a = ap.parse_args()
dev = torch.device("cuda")
X = ext.load("wsplit", ["src/kernels/linear/linear.cu", "src/kernels/gemm/gemm.cu", "src/kernels/moe/moe.cu",
                        "src/core/weights.cc", "src/model/patches.cc"], log="/tmp/build-wsplit.log")
idx = json.load(open(os.path.join(a.model, "consolidated.safetensors.index.json")))["weight_map"]
hs = {}


def T(name):
    f = idx[name]
    if f not in hs:
        hs[f] = safe_open(os.path.join(a.model, f), "pt")
    return hs[f].get_tensor(name)


def bits16(t):  # bf16 → int16 bits (cpu, contiguous)
    return t.contiguous().view(torch.int16)


def eq(u, v):  # bitwise (same shape, same bytes)
    return u.shape == v.shape and torch.equal(u.contiguous().view(torch.uint8), v.contiguous().view(torch.uint8))


bad = []
torch.manual_seed(5)


def rcand():  # P4945 moe_rcand (the module docstring's --rcand)
    P = a.moe
    wr = T(P + "gate.weight")
    bias = T(P + "router_biases").float().to(dev).contiguous()
    router = X.lin_bf16(bits16(wr), 1)
    down = X.lin_bf16(bits16(T(P + "routed_expert_down_proj.weight")), 1)
    rh = [X.lin_view(router, 0, 256), X.lin_view(router, 256, 256)]
    dh = [X.lin_view(down, 0, 384), X.lin_view(down, 384, 384)]
    sc = T(P + "shortcut_moe_pre_norm.weight").float()
    n = 0

    def through(lh, zh, b, M, what):  # both forms → ids / w, each against moe_route on the whole row
        nonlocal n
        lg = torch.cat(lh, 1).contiguous()
        ids, w = X.route(lg, b)
        rxc = [X.cand_pack(lh[r], b, zh[r], r) for r in (0, 1)]
        s = (rxc[0].float() + rxc[1].float()).bfloat16().contiguous()  # the all-reduce's bf16(x + y)
        z = torch.cat(zh, 1).contiguous()
        ids2, w2 = X.route_crx(s, b)
        REC0 = torch.full((M, 2048), 0x33, dtype=torch.uint8, device=dev)
        Z0 = torch.full((M, 768), -2.0, device=dev).bfloat16()
        own = [X.cand_own(lh[r], b, zh[r], r, REC0, Z0) for r in (0, 1)]
        G = REC0.clone()  # dsa.ux's gather: rank r's piece = bytes [r·64, +64) of its own row
        for r in (0, 1):
            G[:, 64 * r:64 * (r + 1)] = own[r][0][:, 64 * r:64 * (r + 1)]
        ids3, w3 = X.route_crec(G.contiguous(), b)
        n += 4
        if not eq(s[:, :768].contiguous(), z):
            bad.append(f"{what}: rx z != the halves' z")
        if not (eq(ids, ids2) and eq(w, w2)):
            bad.append(f"{what}: route_crx != moe_route (ids {eq(ids, ids2)}, w {eq(w, w2)})")
        if not (eq(ids, ids3) and eq(w, w3)):
            bad.append(f"{what}: route_crec != moe_route (ids {eq(ids, ids3)}, w {eq(w, w3)})")
        for r in (0, 1):
            R1, Z1 = own[r]
            o = 1 - r
            ok = eq(Z1[:, 384 * r:384 * (r + 1)].contiguous(), zh[r]) and eq(Z1[:, 384 * o:384 * (o + 1)].contiguous(),
                                                                              Z0[:, :384].contiguous())
            ok = ok and eq(R1[:, 64 * o:64 * (o + 1)].contiguous(), REC0[:, :64].contiguous())
            ok = ok and eq(R1[:, 128:].contiguous(), REC0[:, 128:].contiguous())
            if not ok:
                bad.append(f"{what}: cand_own rank {r} wrote outside its places")

    rows = [int(x) for x in a.rows.split(",")]
    for M in rows:
        c = (torch.randn(M, 3072) * sc).bfloat16().to(dev).contiguous()  # the shortcut read
        lh = [X.lin_run(rh[r], c, M, True) for r in (0, 1)]
        zh = [X.lin_run(dh[r], c, M, False) for r in (0, 1)]
        through(lh, zh, bias, M, f"M {M}")
    print(f"rcand bits (real router): {n} comparisons over M {a.rows}, {len(bad)} differ", flush=True)
    M = 128
    zz = [(torch.randn(M, 384, device=dev) * 3).bfloat16().contiguous() for _ in (0, 1)]
    zero = torch.zeros(512, device=dev)
    pat = torch.randint(-2**31, 2**31 - 1, (M, 512), dtype=torch.int32, device=dev)
    pat[0, :8] = torch.tensor([0, -2**31, 0x7F800000, -8388608, 0x7FC00001, 1, -2**31 + 1, 0x007FFFFF],
                              dtype=torch.int32)
    pat[1, :] = 0x7FC00000  # every logit NaN: every key +inf — the ten lowest ids
    lgp = pat.view(torch.float32)
    ties = torch.randint(-2, 3, (M, 512), device=dev).float()  # many equal keys across the ranks (bias 0)
    flat = torch.full((M, 512), 0.25, device=dev)
    one = torch.full((M, 512), -4.0, device=dev)
    one[:, 256:] = 4.0  # rank 1 holds the ten
    one[: M // 2, 256:] = -4.0  # … and rank 0 for half the rows (its own ten)
    one[: M // 2, :256] = 4.0
    k0 = len(bad)
    for nm, lg, b in (("patterns", lgp, bias), ("patterns, bias 0", lgp, zero), ("ties", ties, zero),
                      ("ties, bias", ties, bias), ("flat", flat, zero), ("one rank", one, zero)):
        through([lg[:, :256].contiguous(), lg[:, 256:].contiguous()], zz, b, M, nm)
    print(f"rcand patterns / ties ({M} rows each): {len(bad) - k0} differ", flush=True)
    print("µs a call (warm, best of 3 × 500): rx_pack · route_rx | cand_pack · route_crx · cand_own · route_crec")
    for M in (1, 4, 16, 32, 64):
        rl = torch.randn(M, 256, device=dev)
        z = torch.randn(M, 384, device=dev).bfloat16()
        lg = torch.randn(M, 512, device=dev)
        rxb = torch.zeros(M, 2816, device=dev).bfloat16()
        rxc = torch.zeros(M, 896, device=dev).bfloat16()
        rec = torch.zeros(M, 2048, dtype=torch.uint8, device=dev)
        k = [min(X.bench_rx(i, rl, z, rxb, lg, bias, M, 500) for _ in range(3)) for i in (1, 2)]
        k += [min(X.bench_rc(i, rl, z, rxc, rec, bias, M, 500) for _ in range(3)) for i in range(4)]
        print(f"M {M:3d}: {k[0]:.2f} · {k[1]:.2f} | {k[2]:.2f} · {k[3]:.2f} · {k[4]:.2f} · {k[5]:.2f}  "
              f"(rx row bytes a rank on the all-reduce: {2 * 2816} → {2 * 896})", flush=True)
    print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad))
    sys.exit(1 if bad else 0)


def latmix():  # P4816 moe_lat_mix (the module docstring's --lat)
    P = a.moe
    wu = bits16(T(P + "routed_expert_up_proj.weight"))
    up = X.lin_bf16(wu, 1)
    uh = [X.lin_view(up, 0, 1536), X.lin_view(up, 1536, 1536)]
    print(f"up {X.lin_info(up)} · half {X.lin_info(uh[0])}  (n, k, npad, split, bf16, 12-bit, exceptions)", flush=True)
    lw = T(P + "routed_expert_norm.weight").to(dev).contiguous()
    n = 0
    rows = [int(x) for x in a.rows.split(",")]
    for M in rows:
        x = (torch.randn(M, 768, device=dev) * 1.3).bfloat16().contiguous()  # the latent norm's output
        y = X.lin_run(up, x, M, False)
        for r in (0, 1):
            n += 1
            if not eq(X.lin_run(uh[r], x, M, False), y[:, 1536 * r:1536 * (r + 1)].contiguous()):
                bad.append(f"M {M}: up half {r} != the whole up's columns")
        # the norm: two partials as a DSA block's RP slots, and one (a GDP block's summed latent rows)
        rp = (torch.randn(M, 1536, device=dev) * 0.8).bfloat16()
        if M >= 4:  # (±0, subnormals, large: the sum's rounding and the zeros' signs)
            rp[0, :4] = torch.tensor([0.0, -0.0, 1e-39, -6e18])
            rp[0, 768:772] = torch.tensor([-0.0, -0.0, 1e-39, -6e18])
            rp[1, :768] = -rp[1, 768:]
        rp = rp.contiguous()
        rp0 = rp.clone()
        sm = (rp[:, :768].float() + rp[:, 768:].float()).bfloat16().contiguous()  # the all-reduce's bf16(a + b)
        ref = torch.zeros(M, 768, dtype=torch.bfloat16, device=dev)
        X.lat_norm(sm, 0, lw, ref, E, 0, True)
        Z0 = torch.full((M, 1536), 3.25, dtype=torch.bfloat16, device=dev)
        for off2, src in ((768, rp), (0, sm)):
            out = torch.full((M, 768), 7.0, dtype=torch.bfloat16, device=dev)
            z = Z0.clone()
            X.lat_norm(src, off2, lw, out, z, 1536, False)
            n += 2
            if not eq(out, ref):
                form = "two slots" if off2 else "one partial"
                bad.append(f"M {M}: latent_norm_x ({form}) != moe_latent_norm of the sum")
            if not (z.view(torch.int16) == -32768).all().item():
                bad.append(f"M {M}: latent_norm_x's −0.0 fill")
        zz = torch.full((M, 2048), 3.25, dtype=torch.bfloat16, device=dev)  # (nz < ldz: only the first nz a row)
        out = torch.zeros(M, 768, dtype=torch.bfloat16, device=dev)
        X.lat_norm(sm, 0, lw, out, zz, 1536, False)
        n += 1
        if not ((zz[:, :1536].view(torch.int16) == -32768).all().item() and (zz[:, 1536:] == 3.25).all().item()):
            bad.append(f"M {M}: latent_norm_x wrote outside its nz elements")
        if not eq(out, ref):
            bad.append(f"M {M}: latent_norm_x (nz < ldz) output")
        if not eq(rp, rp0):
            bad.append(f"M {M}: latent_norm_x wrote its input")
    print(f"lat bits: {n} comparisons over M {a.rows}, {len(bad)} differ", flush=True)
    cu = copies(lambda: X.lin_bf16(wu, 1), 3072 * 768 * 3.5)
    g_u = [[h] for h in cu]
    g_uh = [[X.lin_view(h, 0, 1536)] for h in cu]
    fl = lambda by: by / 237e9 * 1e6  # noqa: E731  (µs at 237 GB/s)
    print("µs a call (cold; best of 3 × 200) — up whole → a rank's half [12-bit bytes floor µs]; latent norms (warm)")
    for M in [int(x) for x in a.time.split(",")]:
        x = torch.randn(M, 768, device=dev).bfloat16().contiguous()
        t = [min(X.bench(1, g, [], 0, x, E, E, M, 200) for _ in range(3)) for g in (g_u, g_uh)]
        rp = torch.randn(M, 1536, device=dev).bfloat16().contiguous()
        out = torch.zeros(M, 768, dtype=torch.bfloat16, device=dev)
        z = torch.zeros(M, 1536, dtype=torch.bfloat16, device=dev)
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        tn = []
        for off2, zt, plain in ((0, E, True), (0, z, False), (768, z, False)):
            best = 1e9
            for _ in range(3):
                ev[0].record()
                for _ in range(500):
                    X.lat_norm(rp, off2, lw, out, zt, 1536, plain)
                ev[1].record()
                torch.cuda.synchronize()
                best = min(best, ev[0].elapsed_time(ev[1]) * 1000 / 500)
            tn.append(best)
        print(f"M {M:3d}: up {t[0]:6.2f} → {t[1]:6.2f} [{fl(3072 * 768 * 1.5):5.2f} → {fl(1536 * 768 * 1.5):5.2f}] · "
              f"norm {tn[0]:.2f} · norm_x + −0 fill {tn[1]:.2f} · two slots {tn[2]:.2f}", flush=True)
    print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad))
    sys.exit(1 if bad else 0)


def copies(make, nbytes):
    g = max(3, math.ceil(1.0e9 / nbytes))
    return [make() for _ in range(g)]


E = torch.empty(0, dtype=torch.uint8, device=dev)
if a.rcand:
    rcand()
if a.lat:
    latmix()
D = a.dsa
wqkv = torch.cat([T(D + n + ".weight") for n in ("wq", "wk", "wv")])
sqkv = torch.cat([T(D + n + ".qscale_weight") for n in ("wq", "wk", "wv")]).float().contiguous()
qkv = X.gemm_mx8(bits16(wqkv), sqkv, 0)
wo = X.gemm_mx8(bits16(T(D + "wo.weight")), T(D + "wo.qscale_weight").float().contiguous(), 0)
qh = [X.gemm_view(qkv, 0, 2048), X.gemm_view(qkv, 2048, 2048)]
kv = X.gemm_view(qkv, 4096, 512)
oh = [X.gemm_view(wo, 0, 1536), X.gemm_view(wo, 1536, 1536)]
print(f"qkv {X.gemm_info(qkv)} · q half {X.gemm_info(qh[0])} · kv {X.gemm_info(kv)} · wo {X.gemm_info(wo)} · "
      f"wo half {X.gemm_info(oh[0])}  (n, k, npad, split)", flush=True)
P = a.moe
wr, wd = T(P + "gate.weight"), T(P + "routed_expert_down_proj.weight")
bias = T(P + "router_biases").float().to(dev).contiguous()
router, down = X.lin_bf16(bits16(wr), 1), X.lin_bf16(bits16(wd), 1)
rh = [X.lin_view(router, 0, 256), X.lin_view(router, 256, 256)]
dh = [X.lin_view(down, 0, 384), X.lin_view(down, 384, 384)]
print(f"router {X.lin_info(router)} · half {X.lin_info(rh[0])} · down {X.lin_info(down)} · half {X.lin_info(dh[0])}"
      "  (n, k, npad, split, bf16, 12-bit, exceptions)", flush=True)
sc = T(P + "shortcut_moe_pre_norm.weight").float()
n = 0
E = torch.empty(0, dtype=torch.uint8, device=dev)
rows = [int(x) for x in a.rows.split(",")]
for M in rows:
    xa = (torch.randn(M, 3072, device=dev) * 1.5).bfloat16().contiguous()  # the mixer read
    q, qs = X.act_quant(xa)
    y = X.gemm_run([qkv], [0], 4608, xa, q, qs, M)
    for r in (0, 1):
        ys = X.gemm_run([qh[r], kv], [2048 * r, 4096], 4608, xa, q, qs, M)
        n += 1
        if not (eq(ys[:, 2048 * r:2048 * (r + 1)], y[:, 2048 * r:2048 * (r + 1)]) and eq(ys[:, 4096:], y[:, 4096:])):
            bad.append(f"M {M}: q half {r} ‖ k ‖ v != the whole qkv")
    xo = (torch.randn(M, 4096, device=dev) * 0.7).bfloat16().contiguous()  # the attention output (quantized by the call)
    u = X.gemm_run([wo], [0], 3072, xo, E, E, M)
    for r in (0, 1):
        us = X.gemm_run([oh[r]], [1536 * r], 3072, xo, E, E, M)
        n += 1
        if not eq(us[:, 1536 * r:1536 * (r + 1)], u[:, 1536 * r:1536 * (r + 1)]):
            bad.append(f"M {M}: wo half {r} != the whole wo")
    c = (torch.randn(M, 3072) * sc).bfloat16().to(dev).contiguous()  # the shortcut read
    lg = X.lin_run(router, c, M, True)
    z = X.lin_run(down, c, M, False)
    lh = [X.lin_run(rh[r], c, M, True) for r in (0, 1)]
    zh = [X.lin_run(dh[r], c, M, False) for r in (0, 1)]
    for r in (0, 1):
        n += 2
        if not eq(lh[r], lg[:, 256 * r:256 * (r + 1)].contiguous()):
            bad.append(f"M {M}: router half {r} != the whole router")
        if not eq(zh[r], z[:, 384 * r:384 * (r + 1)].contiguous()):
            bad.append(f"M {M}: down half {r} != the whole down")
    # the rx form through the all-reduce's bf16 sum (fp32 add, rn to bf16 — rdma_ar.cu's)
    rx = [X.rx_pack(lh[r], zh[r], r) for r in (0, 1)]
    s = (rx[0].float() + rx[1].float()).bfloat16()
    n += 3
    if not eq(s[:, :768].contiguous(), z):
        bad.append(f"M {M}: rx z != the whole down's z")
    ids, w = X.route(lg, bias)
    ids2, w2 = X.route_rx(s.contiguous(), bias)
    if not (eq(ids, ids2) and eq(w, w2)):
        bad.append(f"M {M}: route_rx != moe_route (ids {eq(ids, ids2)}, w {eq(w, w2)})")
    RL0 = torch.full((M, 512), 3.5, device=dev)
    Z0 = torch.full((M, 768), -2.0, device=dev).bfloat16()
    for r in (0, 1):
        R1, Z1 = X.rx_own(lh[r], zh[r], r, RL0, Z0)
        ok = eq(R1[:, 256 * r:256 * (r + 1)].contiguous(), lh[r]) and eq(Z1[:, 384 * r:384 * (r + 1)].contiguous(), zh[r])
        o = 1 - r
        ok = ok and eq(R1[:, 256 * o:256 * (o + 1)].contiguous(), RL0[:, :256].contiguous())
        if not ok:
            bad.append(f"M {M}: rx_own rank {r}")
print(f"bits: {n} comparisons over M {a.rows}, {len(bad)} differ", flush=True)

# the rx form's exactness on every bit pattern: random 32-bit logits (NaN, ±inf, ±0, subnormals among them)
M = 128
pat = torch.randint(-2**31, 2**31 - 1, (M, 512), dtype=torch.int32, device=dev)
pat[0, :8] = torch.tensor([0, -2**31, 0x7F800000, -8388608, 0x7FC00001, 1, -2**31 + 1, 0x007FFFFF], dtype=torch.int32)
lgp = pat.view(torch.float32)
zp = (torch.randn(M, 768, device=dev) * 3).bfloat16()
zp[0, :4] = torch.tensor([0.0, -0.0, 1e-40, -1e-40]).bfloat16()
rx = [X.rx_pack(lgp[:, 256 * r:256 * (r + 1)].contiguous(), zp[:, 384 * r:384 * (r + 1)].contiguous(), r) for r in (0, 1)]
s = (rx[0].float() + rx[1].float()).bfloat16()
pl = s[:, 768:].float().to(torch.int64).view(M, 2, 4, 256)  # [part][plane][i] → the logits' bits
u = (pl[:, :, 0] | pl[:, :, 1] << 8 | pl[:, :, 2] << 16 | pl[:, :, 3] << 24).view(M, 512)
u = torch.where(u >= 2**31, u - 2**32, u).to(torch.int32)
fin = torch.isfinite(s.float()).all().item()
okp = torch.equal(u, pat) and eq(s[:, :768].contiguous(), zp) and fin
ids, w = X.route(lgp.contiguous(), bias)
ids2, w2 = X.route_rx(s.contiguous(), bias)
okr = eq(ids, ids2) and eq(w, w2)
print(f"rx patterns ({M} rows of random 32-bit logits): bits back {okp} (every rx value finite {fin}) · route {okr}",
      flush=True)
if not okp:
    bad.append("rx: a logit's bits or a z value not carried exactly")
if not okr:
    bad.append("rx: route_rx != moe_route on the patterns")


# ---- µs, cold weights
def copies(make, nbytes):
    g = max(3, math.ceil(1.0e9 / nbytes))
    return [make() for _ in range(g)]


wq_b, sq_b = bits16(wqkv), sqkv
wo_b, so_b = bits16(T(D + "wo.weight")), T(D + "wo.qscale_weight").float().contiguous()
wr_b, wd_b = bits16(wr), bits16(wd)
cq = copies(lambda: X.gemm_mx8(wq_b, sq_b, 0), 4608 * 3072 * 33 / 32)
co = copies(lambda: X.gemm_mx8(wo_b, so_b, 0), 3072 * 4096 * 33 / 32)
cr = copies(lambda: X.lin_bf16(wr_b, 1), 512 * 3072 * 3.5)
cd = copies(lambda: X.lin_bf16(wd_b, 1), 768 * 3072 * 3.5)
g_qkv = [[h] for h in cq]
g_qh = [[X.gemm_view(h, 0, 2048), X.gemm_view(h, 4096, 512)] for h in cq]
g_wo = [[h] for h in co]
g_oh = [[X.gemm_view(h, 0, 1536)] for h in co]
g_r = [[h] for h in cr]
g_rh = [[X.lin_view(h, 0, 256)] for h in cr]
g_d = [[h] for h in cd]
g_dh = [[X.lin_view(h, 0, 384)] for h in cd]
fl = lambda by: by / 237e9 * 1e6  # noqa: E731  (µs at 237 GB/s)


def best(*args):
    return min(X.bench(*args) for _ in range(3))


print("µs a call (cold; best of 3 × 200 calls) — whole → a rank's call with P4940 / P4804 [bytes floor µs]")
for M in [int(x) for x in a.time.split(",")]:
    xa = (torch.randn(M, 3072, device=dev) * 1.5).bfloat16().contiguous()
    q, qs = X.act_quant(xa)
    xo = (torch.randn(M, 4096, device=dev) * 0.7).bfloat16().contiguous()
    c = (torch.randn(M, 3072, device=dev)).bfloat16().contiguous()
    t = [best(0, g_qkv, [0], 4608, xa, q, qs, M, 200), best(0, g_qh, [0, 4096], 4608, xa, q, qs, M, 200),
         best(0, g_wo, [0], 3072, xo, E, E, M, 200), best(0, g_oh, [0], 3072, xo, E, E, M, 200),
         best(2, g_r, [], 0, c, E, E, M, 200), best(2, g_rh, [], 0, c, E, E, M, 200),
         best(1, g_d, [], 0, c, E, E, M, 200), best(1, g_dh, [], 0, c, E, E, M, 200)]
    print(f"M {M:3d}: qkv {t[0]:6.1f} → {t[1]:6.1f} [{fl(4608 * 3072 * 33 / 32):5.1f} → {fl(2560 * 3072 * 33 / 32):5.1f}] · "
          f"wo {t[2]:6.1f} → {t[3]:6.1f} [{fl(3072 * 4096 * 33 / 32):5.1f} → {fl(1536 * 4096 * 33 / 32):5.1f}] · "
          f"router {t[4]:5.1f} → {t[5]:5.1f} [{fl(512 * 3072 * 1.5):4.1f} → {fl(256 * 3072 * 1.5):4.1f}] · "
          f"down {t[6]:5.1f} → {t[7]:5.1f} [{fl(768 * 3072 * 1.5):4.1f} → {fl(384 * 3072 * 1.5):4.1f}] · "
          f"Σ {sum(t[0::2]):6.1f} → {sum(t[1::2]):6.1f}", flush=True)
    lg = torch.randn(M, 512, device=dev)
    rl = torch.randn(M, 256, device=dev)
    zz = torch.randn(M, 384, device=dev).bfloat16()
    rxb = torch.zeros(M, 2816, device=dev).bfloat16()
    k = [min(X.bench_rx(i, rl, zz, rxb, lg, bias, M, 500) for _ in range(3)) for i in range(4)]
    print(f"        rx (warm): moe_route {k[0]:.2f} · moe_rx_pack {k[1]:.2f} · moe_route_rx {k[2]:.2f} · moe_rx_own "
          f"{k[3]:.2f} µs", flush=True)

# ---- item 3 (audit #6): the small decode linears' same-bit schedules — P115 / P165's one- / two-warp CTAs (forced here
# at any split: the rule takes them at ≤ 2 splits only) and P777 lin_dec_deep (96 KB stages), bits against the rule's
# output and µs cold, for the router / down (whole: TP1, halves: P4804) and the latent up / GDP wo shape (3072 × 768)
wu_b = bits16(T(P + "routed_expert_up_proj.weight"))
up = X.lin_bf16(wu_b, 1)
cu = copies(lambda: X.lin_bf16(wu_b, 1), 3072 * 768 * 3.5)
lins = [("router", g_r, router, True), ("router½", g_rh, rh[0], True), ("down", g_d, down, False),
        ("down½", g_dh, dh[0], False), ("up/gdp.wo", [[h] for h in cu], up, False)]
print("item 3 — µs a call (cold): rule · warps 1 / 2 / 4 · +P777 (rule) — bits vs the rule")
for M in [int(x) for x in a.time.split(",")]:
    c = (torch.randn(M, 3072, device=dev)).bfloat16().contiguous()
    cl = (torch.randn(M, 768, device=dev)).bfloat16().contiguous()
    for nm, g, h, f32 in lins:
        xx = cl if nm.startswith("up") else c
        kind = 2 if f32 else 1
        X.p114_warps(0)
        ref = X.lin_run(h, xx, M, f32)
        row, ok = [], True
        for wv in (0, 1, 2, 4):
            X.p114_warps(wv)
            ok = ok and eq(X.lin_run(h, xx, M, f32), ref)
            row.append(best(kind, g, [], 0, xx, E, E, M, 200))
        X.p114_warps(0)
        X.patch_set("lin_dec_deep", True)
        ok = ok and eq(X.lin_run(h, xx, M, f32), ref)
        row.append(best(kind, g, [], 0, xx, E, E, M, 200))
        X.patch_set("lin_dec_deep", False)
        if not ok:
            bad.append(f"item 3 M {M} {nm}: a schedule's output differs")
        print(f"M {M:3d} {nm:10s} " + " · ".join(f"{t:6.2f}" for t in row) + f"  bits {'same' if ok else 'DIFFERENT'}",
              flush=True)
print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad))
sys.exit(1 if bad else 0)
