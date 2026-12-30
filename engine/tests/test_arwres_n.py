#!/usr/bin/env python3
"""test_arwres_n.py — P4946 ar_wres / P4947 ar_lnorm at Mistral 5 Nano's widths on both ranks (TP2, no checkpoint;
tests/bind/arwres_n.cpp; common test_arwres.py's form — that one proves the fused path at Flash's H 5632):
  M5N_TREE=<t> tools/tp2.sh arw python3 engine/tests/test_arwres_n.py
  bits  M 1 / 2 / 4 / 16 / 28 / 64 × the boundary forms layer.cc ar.mix / ar.ffn issue — U [M][3072] alone (GDP mixer
        without P4804 rows, dense FFN) and U then P4804's rx rows [M][2816] (moe_rx_pack's) or [M][896] (P4945's) —
        each with 1 read (bf16 + MXFP8 bytes) and 2 reads (+ MXFP8 bytes alone): the buffer after (U and rx), the
        streams and the read outputs == the all-reduce + wres_step, bitwise; the rx forms also with P4948's route (rx
        parts made by moe_rx_pack / moe_cand_pack from random logits — ties included — and z): ids / w == moe_route_rx /
        moe_route_crx on the reference's sums; P4816's latent rows [M][768] after U (the moved experts' partial in the
        GDP mixer's all-reduce, wres_x's second piece); P4947: SF [M][3840] (shared ‖ latent) → the buffer and RN == the
        all-reduce + moe_latent_norm; P4816's FFN region (the shared rows [M][3072] then the up's halves [2][M][1536],
        this rank's half its values, the peer's −0.0) with 1 / 2 reads — the base's form (the region's all-reduce, the
        whole up assembled from the halves, wres_step(u = up, u2 = shared)) == the all-reduce + wres_step_u == the fused
        wres_ar_step_u: the region after, the streams and the read outputs, bitwise. A call off the fused path (≤ 8 KiB)
        returns false (nothing issued — both ranks alike) and runs the reference
  time  µs a call back-to-back, reference vs fused, M 1 / 4 / 16 / 64 (the fused forms' sizes); P4816's FFN region:
        the all-reduce (12 KiB a row) + wres_step_u vs wres_ar_step_u (9 KiB a row on the link)
Exit 1 when a bits check fails."""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29663)
ap.add_argument("--iters", type=int, default=200)
ap.add_argument("--reps", type=int, default=9)
a = ap.parse_args()
os.environ.setdefault(ext.nm.env("RDMA_TIMEOUT_S"), "30")
m = ext.load("arwres_n", ["src/core/comm.cc", "src/kernels/comm/rdma_ar.cu", "src/model/patches.cc",
                          "src/kernels/wres/wres.cu", "src/kernels/moe/moe.cu"],
             log=f"/tmp/arwres_n_build{a.rank}.log", ldflags=["-lnccl", "-libverbs"])
R0 = a.rank == 0
m.init(a.rank, a.head_ip, a.port)
for p in ("rdma_ar", "rdma_gather", "ar_pdl", "ar_bf_post", "ar_host_seq", "ar_plan"):  # (the served defaults)
    m.set_patch(p, True)
H = m.hidden()
assert H == 3072, H
dev = "cuda"
bad = []


def say(*x):
    if R0:
        print(*x, flush=True)


def gen(shape, seed, scale=1.0):
    g = torch.Generator(device=dev).manual_seed(seed)
    return (torch.randn(shape, generator=g, device=dev) * scale).to(torch.bfloat16)


def eq(x, y):
    return torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))


def bufs(M):
    u8 = dict(dtype=torch.uint8, device=dev)
    return (torch.zeros((M, H), dtype=torch.bfloat16, device=dev), torch.zeros((M, H), **u8),
            torch.zeros((M, H // 32), **u8), torch.zeros((M, H), **u8), torch.zeros((M, H // 32), **u8))


LX = (0, 2816, 896, 768)  # U alone · + P4804's rx rows · + P4945's · + P4816's latent rows
RXW = (2816, 896)  # (the forms with a route: moe.pack's rx rows)
E0 = torch.empty(0, device=dev)
n = 0
for M in (1, 2, 4, 16, 28, 64):
    for lx in LX:
        for nr, route in ((1, False), (2, False), (2, True)):
            if route and lx not in RXW:
                continue
            n += 1
            UB = gen((M * (H + lx),), 1000 * n + 17 * a.rank + 1, 0.5)  # (this rank's partial: U then rx)
            g = torch.Generator(device=dev).manual_seed(1000 * n + 7)
            bias = (torch.randn(512, generator=g, device=dev) * 0.05).float()
            # (a valid rx part: this rank's halves packed as moe.pack packs them; integer logits → many ties)
            if lx in RXW:
                g2 = torch.Generator(device=dev).manual_seed(1000 * n + 11 + 31 * a.rank)
                rl = torch.randint(-3, 4, (M, 256), generator=g2, device=dev).float() * 0.5
                zz = gen((M, 384), 1000 * n + 13 + 31 * a.rank, 2.0)
                m.rx_part(UB, M, lx, rl.contiguous(), zz.contiguous(), bias, a.rank)
            S = gen((M, 3 * H), 1000 * n + 2)
            g = torch.Generator(device=dev).manual_seed(1000 * n + 3)
            lg = (torch.randn(12, generator=g, device=dev) * 2).float()
            w0, w1 = gen((H,), 1000 * n + 4), gen((H,), 1000 * n + 5)
            out = []
            for fused in (False, True):
                u, s_ = UB.clone(), S.clone()
                o = bufs(M)
                ids = torch.full((M, 10), -7, dtype=torch.int32, device=dev)
                wt = torch.full((M, 10), -7.0, device=dev)
                rb = bias if route else E0
                ok = m.step(u, M, lx, s_, lg, w0, w1, *o, nr, True, fused, rb, ids, wt)
                if fused and not ok:  # (off the fused path: both ranks alike — the reference instead)
                    ok = m.step(u, M, lx, s_, lg, w0, w1, *o, nr, True, False, rb, ids, wt)
                    fz = False
                elif fused:
                    fz = True
                torch.cuda.synchronize()
                out.append((u, s_) + o + ((ids, wt) if route else ()))
            want = M * (H + lx) * 2 > 8192
            same = all(eq(x, y) for x, y in zip(out[0], out[1]))
            if not same:
                bad.append(f"M {M} lx {lx} reads {nr} route {route}: " + " ".join(
                    f"{k} {eq(x, y)}" for k, x, y in zip(("U", "S", "y0", "q0", "qs0", "q1", "qs1", "ids", "w"), out[0],
                                                         out[1])))
            if fz != want:
                bad.append(f"M {M} lx {lx}: fused {fz}, want {want}")
            say(f"[arw-n] bits M {M:2d} rx {lx:4d} reads {nr}{' + route' if route else ''}: fused {fz} · "
                f"{'same' if same else 'DIFFER'}")
    # P4947: SF rows (shared 3072 ‖ latent 768)
    n += 1
    SF = gen((M, H + 768), 1000 * n + 17 * a.rank + 1, 0.5)
    lw = gen((768,), 1000 * n + 4)
    res = []
    for fused in (False, True):
        sf = SF.clone()
        rn = torch.zeros((M, 768), dtype=torch.bfloat16, device=dev)
        ok = m.lat_step(sf, H, lw, rn, fused)
        if fused and not ok:
            m.lat_step(sf, H, lw, rn, False)
        torch.cuda.synchronize()
        res.append((sf, rn, ok))
    same = eq(res[0][0], res[1][0]) and eq(res[0][1], res[1][1])
    want = M * (H + 768) * 2 > 8192
    if not same or res[1][2] != want:
        bad.append(f"lat M {M}: fused {res[1][2]} (want {want}), SF {eq(res[0][0], res[1][0])} RN {eq(res[0][1], res[1][1])}")
    say(f"[arw-n] bits M {M:2d} latent: fused {res[1][2]} · {'same' if same else 'DIFFER'}")
    # P4816: the FFN region → wr.ffn's step (u_step modes: 0 the base's form, 1 unfused wres_step_u, 2 fused)
    for nr in (1, 2):
        n += 1
        Hh = H // 2
        R = torch.empty(M * 2 * H, dtype=torch.bfloat16, device=dev)
        R[:M * H] = gen((M * H,), 1000 * n + 17 * a.rank + 1, 0.5)
        hv = R[M * H:].view(2, M, Hh)
        hv[a.rank] = gen((M, Hh), 1000 * n + 23 * a.rank + 5, 0.5)
        hv[1 - a.rank] = -0.0  # (the latent norm's −0.0 in the peer's half)
        S = gen((M, 3 * H), 1000 * n + 2)
        g = torch.Generator(device=dev).manual_seed(1000 * n + 3)
        lg = (torch.randn(12, generator=g, device=dev) * 2).float()
        w0, w1 = gen((H,), 1000 * n + 4), gen((H,), 1000 * n + 5)
        outs, fz = [], None
        for mode in (0, 1, 2):
            r, s_ = R.clone(), S.clone()
            o = bufs(M)
            RT = torch.zeros((M, H), dtype=torch.bfloat16, device=dev)
            ok = m.u_step(r, RT, M, s_, lg, w0, w1, *o, nr, True, mode)
            if mode == 2:
                fz = ok
                if not ok:
                    m.u_step(r, RT, M, s_, lg, w0, w1, *o, nr, True, 1)
            torch.cuda.synchronize()
            outs.append((r, s_) + o)
        same = all(eq(x, y) and eq(x, z) for x, y, z in zip(outs[0], outs[1], outs[2]))
        want = M * (H + Hh) * 2 > 8192
        if not same or fz != want:
            bad.append(f"P4816 region M {M} reads {nr}: fused {fz} (want {want}) · " + " ".join(
                f"{k} {eq(x, y)}/{eq(x, z)}" for k, x, y, z in zip(("R", "S", "y0", "q0", "qs0", "q1", "qs1"), outs[0],
                                                                     outs[1], outs[2])))
        say(f"[arw-n] bits M {M:2d} P4816 region reads {nr}: fused {fz} · {'same' if same else 'DIFFER'}")

# timing: zeros (in-place sums stay finite)
for lx, tag in ((0, "U alone"), (2816, "U + rx (P4804)"), (896, "U + rx (P4945)"), (-1, "SF + latent norm")):
    for M in (1, 4, 16, 64):
        ld = H + 768 if lx < 0 else H + lx
        if M * ld * 2 <= 8192:
            continue  # (the LL path: not fused)
        UB = torch.zeros((M * ld,), dtype=torch.bfloat16, device=dev)
        S = torch.zeros((M, 3 * H), dtype=torch.bfloat16, device=dev)
        lg = torch.zeros(12, dtype=torch.float32, device=dev)
        w0 = torch.ones(H, dtype=torch.bfloat16, device=dev)
        o = bufs(M)
        what, lxx = (1, 0) if lx < 0 else (0, lx)
        r = m.timed(what, UB, M, lxx, S, lg, w0, w0, *o, 2, False, a.iters, a.reps, H, E0, E0, E0)
        f = m.timed(what, UB, M, lxx, S, lg, w0, w0, *o, 2, True, a.iters, a.reps, H, E0, E0, E0)
        line = (f"[arw-n] time {tag:18s} M {M:2d} ({M * ld * 2 // 1024} KiB): reference {r[0]:6.2f} µs (min {r[1]:.2f}) · "
                f"fused {f[0]:6.2f} (min {f[1]:.2f})")
        if lx > 0:  # P4948: + moe.route.x's route (reference: AR + wres + moe_route_rx / _crx; fused: in the kernel)
            bias = torch.zeros(512, device=dev)
            ids = torch.zeros((M, 10), dtype=torch.int32, device=dev)
            wt = torch.zeros((M, 10), device=dev)
            rr = m.timed(what, UB, M, lxx, S, lg, w0, w0, *o, 2, False, a.iters, a.reps, H, bias, ids, wt)
            fr = m.timed(what, UB, M, lxx, S, lg, w0, w0, *o, 2, True, a.iters, a.reps, H, bias, ids, wt)
            line += f" | + route: reference {rr[0]:6.2f} · fused {fr[0]:6.2f}"
        say(line)
# P4816's FFN region: the all-reduce of the region (12 KiB a row) + wres_step_u vs the fused wres_ar_step_u (9 KiB)
for M in (1, 4, 16, 64):
    R = torch.zeros(M * 2 * H, dtype=torch.bfloat16, device=dev)
    RT = torch.zeros((M, H), dtype=torch.bfloat16, device=dev)
    S = torch.zeros((M, 3 * H), dtype=torch.bfloat16, device=dev)
    lg = torch.zeros(12, dtype=torch.float32, device=dev)
    w0 = torch.ones(H, dtype=torch.bfloat16, device=dev)
    o = bufs(M)
    r = m.u_timed(R, RT, M, S, lg, w0, w0, *o, 2, 1, a.iters, a.reps)
    f = m.u_timed(R, RT, M, S, lg, w0, w0, *o, 2, 2, a.iters, a.reps)
    say(f"[arw-n] time P4816 region      M {M:2d}: all-reduce + step_u {r[0]:6.2f} µs (min {r[1]:.2f}) · "
        f"fused {f[0]:6.2f} (min {f[1]:.2f})")
m.close()
for b in bad:
    say(f"[arw-n] FAIL {b}")
say(f"{'PASS' if not bad else 'FAIL'} test_arwres_n: {n} bit cases, {len(bad)} failures")
sys.exit(1 if bad else 0)
