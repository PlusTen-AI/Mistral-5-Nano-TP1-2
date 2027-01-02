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
scratch y is the park buffer — h compared, not y), P1200 moe_scale4 (the compact scales: a second upload of the
layer with the patch on at moe_alloc) and P2728 moe_w2_skip (w2 per neuron, the decode down reading the live neurons
only: a third upload with it on — decode tiles, M > 64 on the base tiles / P2980 / P2981; the synthetic w2 compact
scales too; each row of an M-row call against the same row called alone, M 1; world 1: the whole hidden, 4096, its
own uploads P1200 / P1200 + P2728 and scratch): part fp32 / bf16 bitwise the base's (and at M > 64 the scratch's h / y), then
µs a call (rank 0, CUDA events, median of --reps timed calls after 2 warm ones, a 64 MiB write before each call so the
experts' weights come from DRAM as in a step), and the layer's scale spans (rows > 3: P1200 keeps the byte form).
--ybf (instead of the checks above): P4873 moe_y_bf16, the official y dtype and finalize — with it off, a y-writing path's
fp32 y (moe_view; decode run_k M ≤ 64, the P2980 tiles above) is the down's d; a host reference of FlashInfer 0.7.6.post1's
deterministic finalize on bf16(d) (slot 0 an fp32 multiply, then fp32 fma in slot order; bf16 out: one rounding); with it
on, every path's part fp32 / bf16 == the reference bitwise — decode M 1 … 64 (P2728 + P1200, the served uploads), prompt
calls 96 / 2,048 / 8,192 rows by P2913 (served), P2981 + P2980 and P2980 alone; both TP2 ranks; and batch invariance
(every M's rows == the 8,192 call's first rows).
Exit 1 on any failure."""
import argparse
import collections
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
ap.add_argument("--ybf", action="store_true", help="P4873 moe_y_bf16's bit checks (docstring)")
ap.add_argument("--reps", type=int, default=0, help="--ab: timed calls (default 50 for M ≤ 64, 15 above)")
ap.add_argument("--w2diag", action="store_true", help="--ab, P2728 diagnosis only: a sector-read probe (32-B units at "
                "patterns, L2 fetch granularity limits), then rank 0 P1200 vs P2728 + P1200 at --rows: µs a call, µs by kernel, "
                "the inputs' union-dead w2 neurons")
ap.add_argument("--sector", action="store_true", help="--w2diag: the sector-read probe first")
ap.add_argument("--w1pf", action="store_true", help="--ab, world 1 only (hidden 4096): P1200 vs P2728 + P1200 under the "
                "serving prefill tiles (P2980 + P2981) at --rows — part bitwise and µs a call")
ap.add_argument("--fu", action="store_true", help="--ab, P2913 only: the fused prefill kernel (lat_a8_fu.cuh) against the "
                "serving prefill path (P2981 + P2980) on the same uploads — both TP2 ranks + world 1 in the serving forms "
                "(P2728 + P1200), rank 0 in the other w1 / w2 forms (bytes, P1200, P2728, synthetic compact w2 with and "
                "without P2728): part fp32 + bf16 bitwise at every --rows (default 96,2048,8192), then µs a call at the "
                "largest (rank 0 and world 1, serving forms)")
ap.add_argument("--ws", action="store_true", help="with --ybf / --fu: P2914 moe_pf_fw (k_fw, P2913 warp-specialized) "
                "only — --ybf: its arm at the prompt sizes (96 / 2,048 / 8,192) == the official finalize, both ranks, and "
                "its batch invariance; --fu: P2914 == P2981 + P2980 bitwise in every form, then µs P2913 vs P2914")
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


def rn32(x, e):
    """fl32 of the exact value x + e (x fp64, e its exact remainder): x's fp32 rounding, unless x lies on a midpoint of
    two fp32 neighbours and e ≠ 0 — then the side e points to"""
    r = x.float()
    rd = r.double()
    inf = torch.full_like(r, float("inf"))
    o = torch.where(rd > x, torch.nextafter(r, -inf), torch.nextafter(r, inf)).double()
    tie = (x == (rd + o) * 0.5) & (e != 0)
    return torch.where(tie, torch.where(e > 0, torch.maximum(rd, o), torch.minimum(rd, o)).float(), r)


def fma32(a_, b_, c_):
    """__fmaf_rn(a, b, c) on the host: a·b exact in fp64 (fp32 × bf16), then the exact sum by TwoSum"""
    p_ = a_.double() * b_.double()
    c_ = c_.double()
    s_ = p_ + c_
    bb = s_ - p_
    e_ = (p_ - (s_ - bb)) + (c_ - bb)
    return rn32(s_, e_)


def official(y32, pidx, w):
    """FlashInfer 0.7.6.post1 blackwell/moe_finalize.py moe_unpermute on y = bf16(d) (y32 [P][768] by pair, pidx [M·10]
    row · 10 + slot → pair): slot 0 mul.rn.f32, later slots fma.rn.f32 in slot order → the fp32 sum"""
    M = w.shape[0]
    yb = y32[pidx.long()].view(M, 10, 768).bfloat16().float()
    acc = None
    for k in range(10):
        wk = w[:, k:k + 1].expand(-1, 768)
        acc = (wk.double() * yb[:, k].double()).float() if k == 0 else fma32(wk, yb[:, k], acc)
    return acc


if a.ybf:
    gen = torch.Generator(device=dev).manual_seed(7)
    dflt = {k: m.patch_on(k) for k in ("moe_y_bf16", "moe_pf", "moe_pf_dn", "moe_pf_fu", "moe_pf_fw", "moe_scale4",
                                       "moe_w2_skip")}
    HS = []
    for r in range(2):  # the served uploads: P1200 compact scales + P2728 w2 per neuron
        m.patch_set("moe_scale4", True), m.patch_set("moe_w2_skip", True)
        h = m.experts_new()
        for e in range(512):
            m.expert_put(h, e, *(x[e] for x in R[r]))
        m.experts_finish(h)
        HS.append(h)
    MX = 8192
    sc = m.scratch_new(MX)
    c = (torch.randn(MX, 3072, device=dev, generator=gen) * prew.float()).bfloat16()
    lg = (c.float() @ gate.float().t()).contiguous()
    z8 = (c.float() @ down.float().t()).bfloat16().contiguous()
    i8, w8 = m.route(lg, bias)

    def sw(pf, dn, fu, ybf, fw=False):
        m.patch_set("moe_pf", pf), m.patch_set("moe_pf_dn", dn), m.patch_set("moe_pf_fu", fu)
        m.patch_set("moe_y_bf16", ybf), m.patch_set("moe_pf_fw", fw)

    for r in range(2):
        full = {}
        for M in ((96, 2048, 8192) if a.ws else (1, 2, 3, 4, 8, 16, 33, 64, 96, 2048, 8192)):
            z, ids, w = z8[:M].contiguous(), i8[:M].contiguous(), w8[:M].contiguous()
            sw(M > 64, False, False, False)  # a y-writing path, off: y = d (fp32)
            m.experts(HS[r], sc, z, ids, w, True)
            v = m.view(sc, M)
            ref = official(v[4], v[9], w)
            arms = [("decode run_k", (False, False, False))] if M <= 64 else [
                ("P2913 (served)", (True, True, True)), ("P2981 + P2980", (True, True, False)), ("P2980", (True, False, False))]
            if a.ws:
                arms = [("P2914", (True, True, True))]
            for nm_, (pf, dn, fu) in arms:
                sw(pf, dn, fu, True, a.ws)
                o32 = m.experts(HS[r], sc, z, ids, w, True)
                o16 = m.experts(HS[r], sc, z, ids, w, False)
                n32 = int((o32.view(torch.int32) != ref.view(torch.int32)).sum())
                n16 = int((o16.view(torch.int16) != ref.bfloat16().view(torch.int16)).sum())
                say(f"ybf rank {r} M {M} {nm_}", n32 == 0 and n16 == 0,
                    f"part fp32 == the official finalize on bf16(y): {n32} differ, bf16 == bf16(that): {n16} differ")
                if nm_ != "P2980" and (M <= 64 or nm_.startswith("P2913") or nm_ == "P2914"):
                    full[M] = o16
            if a.ws:
                continue
            sw(M > 64, False, False, False)
            old = m.experts(HS[r], sc, z, ids, w, True)
            print(f"[moe] ybf rank {r} M {M}: the old form (fp32 y, fma from +0) differs from the official in "
                  f"{int((old.view(torch.int32) != ref.view(torch.int32)).sum())} of {ref.numel()}", flush=True)
        inv = [M for M, o in full.items() if not torch.equal(o.view(torch.int16), full[8192][:M].view(torch.int16))]
        say(f"ybf rank {r} batch invariance", not inv, f"every M's rows == the 8,192 call's first rows (differ: {inv})")
    for k, v_ in dflt.items():
        m.patch_set(k, v_)
    m.scratch_free(sc)
    for h in HS:
        m.experts_free(h)
    print(f"[moe] {'PASS' if not bad else 'FAIL: ' + ', '.join(bad)}", flush=True)
    sys.exit(1 if bad else 0)
if a.ab:
    RW = (W1, S1, W2, S2)  # world 1: the whole hidden (P2728's arms)
    del W1, S1, W2, S2
    if a.w2diag and a.sector:
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        big = torch.randint(0, 255, (1 << 30,), dtype=torch.uint8, device=dev)  # 1 GiB: past L2
        sink = torch.zeros(1 << 16, dtype=torch.int32, device=dev)
        ctas, per = (1 << 30) // 32 // 4096, 4096

        def sect(P, Q):
            ts = []
            for i in range(7):
                e0.record()
                m.sector(big, ctas, per, P, Q, sink)
                e1.record()
                torch.cuda.synchronize()
                if i >= 2:
                    ts.append(e0.elapsed_time(e1) * 1000)
            return sorted(ts)[2]
        g0 = m.fetch_gran(0)
        for gr in [0, 32, 64, 128]:
            if gr:
                m.fetch_gran(gr)
            base_t = sect(1, 1)
            line = [f"all {base_t:.0f} µs ({(1 << 30) / base_t / 1e3:.0f} GB/s)"]
            for P, Q in ((2, 1), (4, 1), (4, 2), (8, 1), (8, 2), (5, 1)):
                tt = sect(P, Q)
                line.append(f"{Q}/{P} {tt / base_t:.2f}")
            print(f"[moe] sector probe, L2 fetch granularity {'default ' + str(g0) if not gr else gr} B: time vs all — "
                  + " · ".join(line), flush=True)
        m.fetch_gran(g0)
        del big
    if a.w2diag:
        m.patch_set("moe_scale4", True)
        HCd, HKd = [], []
        for dk, L_ in ((False, HCd), (True, HKd)):
            m.patch_set("moe_w2_skip", dk)
            h = m.experts_new()
            for e in range(512):
                m.expert_put(h, e, *(x[e] for x in R[0]))
            m.patch_set("moe_w2_skip", False)
            m.experts_finish(h)
            L_.append(h)
        rows = [int(x) for x in a.rows.split(",")]
        sc = m.scratch_new(max(rows))
        flush = torch.empty(64 << 20, dtype=torch.uint8, device=dev)
        gen = torch.Generator(device=dev).manual_seed(5)
        from torch.profiler import ProfilerActivity, profile
        for M in rows:
            c = (torch.randn(M, 3072, device=dev, generator=gen) * prew.float()).bfloat16()
            lg = (c.float() @ gate.float().t()).contiguous()
            z = (c.float() @ down.float().t()).bfloat16().contiguous()
            ids, w = m.route(lg, bias)
            m.experts(HCd[0], sc, z, ids, w, False)
            v = m.view(sc, M)
            hq, cnt, off, nact = v[2], v[5].cpu(), v[6].cpu(), int(v[7][0])
            dead = tot = 0
            for e in range(512):
                if cnt[e] > 0:
                    live = (hq[int(off[e]):int(off[e]) + int(cnt[e])] != 0).any(0)
                    dead += int((~live).sum())
                    tot += 2048
            line = []
            for name, HH in (("P1200", HCd[0]), ("P2728+P1200", HKd[0])):
                ks = collections.defaultdict(list)
                for i in range(12):
                    flush.zero_()
                    torch.cuda.synchronize()
                    with profile(activities=[ProfilerActivity.CUDA]) as prof:
                        m.experts(HH, sc, z, ids, w, False)
                        torch.cuda.synchronize()
                    if i < 2:
                        continue
                    for ev in prof.key_averages():
                        t = getattr(ev, "device_time_total", None) or getattr(ev, "cuda_time_total", 0)
                        if t and "zero_" not in ev.key and "fill" not in ev.key.lower():
                            k = ev.key.replace("void ", "").split("<")[0].split("(")[0].split("::")[-1][:20]
                            ks[k].append(t)
                line.append(name + ": " + " · ".join(f"{k} {sorted(t)[len(t) // 2]:.1f}" for k, t in
                                                     sorted(ks.items(), key=lambda x: -sorted(x[1])[len(x[1]) // 2])[:5]))
            print(f"[moe] M {M} ({nact} experts, union-dead w2 neurons {dead / max(1, tot):.3f}) µs by kernel (median of 10, "
                  f"weights from DRAM): " + " | ".join(line), flush=True)
        m.scratch_free(sc)
        for h in HCd + HKd:
            m.experts_free(h)
        print(f"[moe] {'PASS' if not bad else 'FAIL: ' + ', '.join(bad)}", flush=True)
        sys.exit(1 if bad else 0)
    if a.w1pf:  # world 1 prefill tiles only
        def up1(dk):
            m.patch_set("moe_scale4", True)
            m.patch_set("moe_w2_skip", dk)
            h = m.experts_new(4096)
            for e in range(512):
                m.expert_put(h, e, *(x[e] for x in RW))
            m.patch_set("moe_w2_skip", False)
            m.experts_finish(h)
            return h
        HC1, HK1 = up1(False), up1(True)
        rows = [int(x) for x in a.rows.split(",")]
        sc1 = m.scratch_new(max(rows), 4096)
        flush = torch.empty(64 << 20, dtype=torch.uint8, device=dev)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        gen = torch.Generator(device=dev).manual_seed(5)
        m.patch_set("moe_pf", True)
        m.patch_set("moe_pf_dn", True)
        for M in rows:
            c = (torch.randn(M, 3072, device=dev, generator=gen) * prew.float()).bfloat16()
            lg = (c.float() @ gate.float().t()).contiguous()
            z = (c.float() @ down.float().t()).bfloat16().contiguous()
            ids, w = m.route(lg, bias)
            d = sum(int((m.experts(HC1, sc1, z, ids, w, f).view(torch.int16) !=
                         m.experts(HK1, sc1, z, ids, w, f).view(torch.int16)).sum()) for f in (True, False))
            say(f"M {M} world 1 P2728+P2981+P2980+P1200 = P2981+P2980+P1200", d == 0, f"part fp32 + bf16: {d} halves differ")
            res = []
            for name, HH in (("P2981+P2980+P1200", HC1), ("P2728+P2981+P2980+P1200", HK1)):
                ts = []
                for i in range((a.reps or 15) + 2):
                    flush.zero_()
                    e0.record()
                    m.experts(HH, sc1, z, ids, w, False)
                    e1.record()
                    torch.cuda.synchronize()
                    if i >= 2:
                        ts.append(e0.elapsed_time(e1) * 1000)
                ts.sort()
                res.append(f"{name} {ts[len(ts) // 2]:.1f} ({ts[0]:.1f}–{ts[-1]:.1f})")
            print(f"[moe] M {M} µs a call (world 1, bf16 part, median (min–max)): " + " · ".join(res), flush=True)
        m.scratch_free(sc1)
        m.experts_free(HC1)
        m.experts_free(HK1)
        print(f"[moe] {'PASS' if not bad else 'FAIL: ' + ', '.join(bad)}", flush=True)
        sys.exit(1 if bad else 0)
    if a.fu:  # P2913 against P2981 + P2980 (the serving prefill path): bits on the same uploads, then µs
        import subprocess  # the fused kernel's instances without a stack frame / local memory (cuobjdump), else not run
        try:
            ru = subprocess.run(["cuobjdump", "-res-usage", m.__file__], capture_output=True, text=True,
                                timeout=300).stdout.splitlines()
        except Exception as ex:  # noqa: BLE001
            ru = []
            print(f"[moe] (cuobjdump: {ex})", flush=True)
        res = [ru[i + 1].strip().split(" CONSTANT")[0] for i, x in enumerate(ru[:-1])
               if "k_fu" in x or (a.ws and "k_fw" in x)]
        spill = [x for x in res if " STACK:0 " not in f" {x} " or " LOCAL:0 " not in f" {x} "]
        print("[moe] k_fu resources: " + " | ".join(res), flush=True)
        say("k_fu (P2913)" + (" + k_fw (P2914)" if a.ws else "") + " built without spills (STACK 0, LOCAL 0)", bool(res) and not spill, f"{len(spill)} spill")
        if not res or spill:
            print("[moe] FAIL: k_fu not run (resources)", flush=True)
            sys.exit(1)

        def upl(sl, cs, dk, hidden=2048):
            m.patch_set("moe_scale4", cs)
            m.patch_set("moe_w2_skip", dk)
            h = m.experts_new(hidden)
            for e in range(512):
                m.expert_put(h, e, *(x[e] for x in sl))
            m.patch_set("moe_w2_skip", False)
            kept = m.experts_finish(h)
            return h, kept
        s2c = torch.minimum(R[0][3].int(), R[0][3].int().amin(-1, keepdim=True) + 3).to(torch.uint8).contiguous()
        RS = (R[0][0], R[0][1], R[0][2], s2c)  # rank 0 with w2 scales that fit the compact form (its CS path)
        forms = []  # (name, experts, hidden, w1 / w2 compact expected)
        for name, sl, cs, dk, hid, want in (("rank 0 P2728+P1200", R[0], True, True, 2048, 1),
                                            ("rank 1 P2728+P1200", R[1], True, True, 2048, 1),
                                            ("world 1 P2728+P1200", RW, True, True, 4096, 1),
                                            ("rank 0 bytes", R[0], False, False, 2048, 0),
                                            ("rank 0 P1200", R[0], True, False, 2048, 1),
                                            ("rank 0 P2728", R[0], False, True, 2048, 0),
                                            ("rank 0 P1200 w2-compact", RS, True, False, 2048, 3),
                                            ("rank 0 P2728+P1200 w2-compact", RS, True, True, 2048, 3)):
            h, kept = upl(sl, cs, dk, hid)  # (kept: 1 w1 compact, 2 w2 compact — which kernel form the arm runs)
            print(f"[moe] {name}: compact scales kept {kept}" + ("" if kept == want else f" (expected {want})"), flush=True)
            forms.append((name, h, hid))
        del RW
        rows = [int(x) for x in (a.rows if a.rows != "4,16,96,8192" else "96,2048,8192").split(",")]
        sc = m.scratch_new(max(rows))
        sc1 = m.scratch_new(max(rows), 4096)
        gen = torch.Generator(device=dev).manual_seed(5)
        flush = torch.empty(64 << 20, dtype=torch.uint8, device=dev)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        m.patch_set("moe_pf", True)
        m.patch_set("moe_pf_dn", True)

        def callf(h, hid, fu, z, ids, w, f32, fw=False):
            m.patch_set("moe_pf_fu", fu)
            m.patch_set("moe_pf_fw", fw)
            return m.experts(h, sc1 if hid == 4096 else sc, z, ids, w, f32)

        for M in rows:
            c = (torch.randn(M, 3072, device=dev, generator=gen) * prew.float()).bfloat16()
            lg = (c.float() @ gate.float().t()).contiguous()
            z = (c.float() @ down.float().t()).bfloat16().contiguous()
            ids, w = m.route(lg, bias)
            for name, h, hid in forms:
                d = 0
                for f32 in (True, False):
                    b = callf(h, hid, False, z, ids, w, f32).clone()
                    f = callf(h, hid, True, z, ids, w, f32, a.ws)
                    d += int((b.view(torch.int16) != f.view(torch.int16)).sum())
                say(f"M {M} {name} {'P2914' if a.ws else 'P2913'} = P2981+P2980", d == 0, f"part fp32 + bf16: {d} halves differ")
        M = max(rows)  # µs at the decision shape (a prompt chunk's one experts call)
        c = (torch.randn(M, 3072, device=dev, generator=gen) * prew.float()).bfloat16()
        lg = (c.float() @ gate.float().t()).contiguous()
        z = (c.float() @ down.float().t()).bfloat16().contiguous()
        ids, w = m.route(lg, bias)
        for name, h, hid in forms[:3:2]:  # rank 0 and world 1, serving forms
            res = []
            for fu, fw in (((True, False), (True, True)) if a.ws else ((False, False), (True, False))):
                ts = []
                for i in range((a.reps or 15) + 2):
                    flush.zero_()
                    e0.record()
                    callf(h, hid, fu, z, ids, w, False, fw)
                    e1.record()
                    torch.cuda.synchronize()
                    if i >= 2:
                        ts.append(e0.elapsed_time(e1) * 1000)
                ts.sort()
                res.append(f"{'P2914' if fw else 'P2913' if fu else 'P2981+P2980'} {ts[len(ts) // 2]:.1f} "
                           f"({ts[0]:.1f}–{ts[-1]:.1f})")
            print(f"[moe] M {M} {name} µs a call (bf16 part, median (min–max) of {a.reps or 15}, weights from DRAM): "
                  + " · ".join(res), flush=True)
        m.patch_set("moe_pf_fu", False)
        m.patch_set("moe_pf_fw", False)
        m.patch_set("moe_scale4", True)
        m.scratch_free(sc)
        m.scratch_free(sc1)
        for _, h, _ in forms:
            m.experts_free(h)
        print(f"[moe] {'PASS' if not bad else 'FAIL: ' + ', '.join(bad)}", flush=True)
        sys.exit(1 if bad else 0)
    print(f"[moe] defaults: moe_pf {m.patch_on('moe_pf')}, moe_scale4 {m.patch_on('moe_scale4')}, moe_w2_skip "
          f"{m.patch_on('moe_w2_skip')}", flush=True)
    for r in range(2):  # the compact form's condition: a tile row's scales span ≤ 3 (the row's whole K: one tile column)
        sp = [(x.int().amax(-1) - x.int().amin(-1)) for x in (R[r][1], R[r][3])]
        print(f"[moe] rank {r} scale spans: w1 rows max {int(sp[0].max())} (> 3: {int((sp[0] > 3).sum())}), "
              f"w2 rows max {int(sp[1].max())} (> 3: {int((sp[1] > 3).sum())})", flush=True)

    def upload(r, cs, sl=None, dk=False, hidden=2048):
        m.patch_set("moe_scale4", cs)
        m.patch_set("moe_w2_skip", dk)
        h = m.experts_new(hidden)
        for e in range(512):
            m.expert_put(h, e, *(x[e] for x in (sl or R[r])))
        m.patch_set("moe_w2_skip", False)
        return h, m.experts_finish(h)

    HB, HC, HK = [], [], []
    for r in range(2):
        HB.append(upload(r, False)[0])
        HK.append(upload(r, True, dk=True)[0])
        h, kept = upload(r, True)
        HC.append(h)
        print(f"[moe] rank {r} P1200 compact scales kept: w1 {bool(kept & 1)}, w2 {bool(kept & 2)} (a matrix with a row "
              f"spanning > 3 values keeps bytes)", flush=True)
    # w2's compact path on synthetic fitting scales (rank 0's w2 scales clamped to row min + 3): both forms of that layer
    s2c = torch.minimum(R[0][3].int(), R[0][3].int().amin(-1, keepdim=True) + 3).to(torch.uint8).contiguous()
    RS = (R[0][0], R[0][1], R[0][2], s2c)
    HSB = upload(0, False, RS)[0]
    HSK = upload(0, True, RS, dk=True)[0]
    HSC, kept = upload(0, True, RS)
    say("synthetic w2 scales: both matrices compact", kept == 3, f"kept {kept}")
    HC1 = upload(0, True, RW, hidden=4096)[0]  # world 1
    HK1 = upload(0, True, RW, dk=True, hidden=4096)[0]
    del RW
    rows = [int(x) for x in a.rows.split(",")]
    sc = m.scratch_new(max(rows))
    sc1 = m.scratch_new(max(rows), 4096)
    gen = torch.Generator(device=dev).manual_seed(5)
    flush = torch.empty(64 << 20, dtype=torch.uint8, device=dev)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def call(h, pf, z, ids, w, f32, dn=False, s=None):
        m.patch_set("moe_pf", pf)
        m.patch_set("moe_pf_dn", dn)
        return m.experts(h, s or sc, z, ids, w, f32)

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
        arms = [("P1200", False, HC, False), ("P2728+P1200", False, HK, False)] + (
            [("P2980", True, HB, False), ("P2980+P1200", True, HC, False), ("P2981+P2980", True, HB, True),
             ("P2981+P2980+P1200", True, HC, True), ("P2728+P2980+P1200", True, HK, False),
             ("P2728+P2981+P2980+P1200", True, HK, True)] if M > 64 else [])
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
            k32 = call(HSK, pf, z, ids, w, True, dn)
            d32 = int((q32.view(torch.int32) != c32.view(torch.int32)).sum())
            dk32 = int((q32.view(torch.int32) != k32.view(torch.int32)).sum())
            arm = "P2981+P2980" if dn else "P2980" if pf else "base"
            say(f"{tag} synthetic w2 scales {arm}: compact = bytes", d32 == 0, f"{d32} values differ")
            say(f"{tag} synthetic w2 scales {arm}: P2728 compact = bytes", dk32 == 0, f"{dk32} values differ")
        # P2728: each row of this call = the row called alone (batch invariance, decode M 1 tiles), both worlds
        for nm_, HH, s_ in (("rank 0", HK[0], sc), ("world 1", HK1, sc1)):
            full = call(HH, M > 64, z, ids, w, True, M > 64, s_)
            nd = 0
            for i in sorted({0, M // 2, M - 1}):
                one = call(HH, False, z[i:i + 1].contiguous(), ids[i:i + 1].contiguous(), w[i:i + 1].contiguous(), True,
                           s=s_)
                nd += int((one.view(torch.int32) != full[i:i + 1].view(torch.int32)).sum())
            say(f"{tag} {nm_} P2728 rows = alone (rows 0, M/2, M-1)", nd == 0, f"{nd} values differ")
        # world 1 (hidden 4096): P2728 against P1200 (P1200 = the bytes form: its own test above at hidden 2048)
        arms1 = [("P2728+P1200", False, False)] + ([("P2728+P2980+P1200", True, False),
                                                   ("P2728+P2981+P2980+P1200", True, True)] if M > 64 else [])
        for name, pf, dn in arms1:
            d = 0
            for f32 in (True, False):
                bb = call(HC1, pf, z, ids, w, f32, dn, sc1)
                kk = call(HK1, pf, z, ids, w, f32, dn, sc1)
                d += int((bb.view(torch.int16) != kk.view(torch.int16)).sum())
            say(f"{tag} world 1 {name} = P1200" + (" (same tiles)" if pf else ""), d == 0, f"part fp32 + bf16: {d} halves differ")
        n = a.reps or (50 if M <= 64 else 15)
        res = []
        for name, pf, HH, dn in [("base", False, HB, False)] + arms:
            md, lo, hi = timed(lambda: call(HH[0], pf, z, ids, w, False, dn), n)
            res.append(f"{name} {md:.1f} ({lo:.1f}–{hi:.1f})")
        call(HB[0], False, z, ids, w, False)
        zf = float((m.view(sc, M)[2] == 0).float().mean())
        print(f"[moe] {tag} µs a call (rank 0, bf16 part, median (min–max) of {n}; h zero bytes {zf:.3f}): " +
              " · ".join(res), flush=True)
        if M <= 64:
            res1 = []
            for name, HH in (("P1200", HC1), ("P2728+P1200", HK1)):
                md, lo, hi = timed(lambda: call(HH, False, z, ids, w, False, s=sc1), n)
                res1.append(f"{name} {md:.1f} ({lo:.1f}–{hi:.1f})")
            print(f"[moe] {tag} µs a call (world 1, bf16 part): " + " · ".join(res1), flush=True)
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
    m.scratch_free(sc1)
    for h in HB + HC + HK + [HSB, HSC, HSK, HC1, HK1]:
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
