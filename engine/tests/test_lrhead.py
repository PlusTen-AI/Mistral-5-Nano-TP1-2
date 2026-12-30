#!/usr/bin/env python3
"""test_lrhead.py — P3306 mtp_lrhead / P3307 dfl_lrhead's unit check (one GPU, the checkpoint's real lm_head; the factor
random — its quality is tools/draft_lowrank.py's probes). One run:
  dq       tools/draft_lowrank.py nvfp4_dq (the tool's copy of lin_make_nvfp4) == the engine's NVFP4 copy, bit for bit
           (its first 8,192 rows through an identity: each output one product, e2m1 · e4m3 · g)
  topsel   kernels/mtp lr_topsel == the rule in torch (per slice the K / S largest — a stable sort: ties by ascending id
           —, written ids above the slice's K/S-th value ascending, then the ones equal to it ascending), random and
           tie-heavy scores, B 1 / 4 / 16, the shapes the engine uses; fill: the rows −inf after
  rerank   lr_rerank's logits vs the fp64 sum of the same NVFP4 values (|Δ| / the row's largest |logit|) and vs the
           draft head's own kernel (lin_forward_f32) at those ids; a row alone == in a batch of 4 bitwise; records =
           {id + off, the bits}
  unpack   lr_unpack == the rows built in torch, bitwise
  µs       cold (a 256 MB write between calls), median of 30: the draft head as now (lin_forward_f32 of the NVFP4 copy)
           against the shortlist path (lrb → lra → topsel → rerank; A bf16 or NVFP4) — TP2's part (131,072 ids) and
           TP1's whole vocabulary, M 1 / 4 (the MTP's c1 / c4 rows a head step) and 16 / 64 (the hook's 16 · B), the
           shortlist whole a part (2 halves of the vocabulary) and in 32 / 16 slices (≤ 8,192 ids: lr_topsel's shared-
           memory form), each kernel alone too
  tools/agent.sh <name> --gpu python3 engine/tests/test_lrhead.py [--model /models] [--json FILE]
--json: the µs table written there (tools/draft_lowrank.py --unit reads it to pick the shortlists' slices).
Exit 1 on a failed check (µs reported only)."""
import json
import argparse
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "tools"))
from draft_lowrank import head_bf16, nvfp4_dq  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/models")
ap.add_argument("--json", default="")
a = ap.parse_args()
table = {}
L = ext.load("lrhead", ["src/kernels/mtp/mtp_k.cu", "src/kernels/linear/linear.cu", "src/core/weights.cc",
                        "src/model/patches.cc"], log="/tmp/build-lrhead.log")
dev = torch.device("cuda")
torch.manual_seed(0)
bad = []
NINF = float("-inf")


def say(name, ok, msg):
    print(f"[lr] {'ok  ' if ok else 'FAIL'} {name}: {msg}", flush=True)
    if not ok:
        bad.append(name)


W = head_bf16(a.model)  # [262144][3072] bf16, cpu
V, H = W.shape
VH = V // 2

# ---- dq: the tool's NVFP4 values == the engine's copy ---------------------------------------------------------------
h8 = L.make(W[:8192].contiguous(), True, False)
eye = torch.eye(H, dtype=torch.bfloat16, device=dev)
eng = L.fwd(h8, eye, True).t().contiguous()  # [8192][3072]: column k of row r = w[r][k] · 1
tool = nvfp4_dq(W[:8192], dev)
say("dq", torch.equal(eng, tool), f"8192 rows × {H}: {int((eng != tool).sum())} values differ (±0 equal)")
L.drop(h8)
del eng, tool, eye


# ---- topsel ----------------------------------------------------------------------------------------------------------
def ref_topsel(sc, K, S):
    B, n = sc.shape
    ns, kc = n // S, K // S
    out = torch.empty(B, K, dtype=torch.int32)
    x = sc.cpu()
    for b in range(B):
        for s in range(S):
            v = x[b, s * ns:(s + 1) * ns]
            order = torch.sort(-v, stable=True).indices[:kc]
            T = v[order[-1]]
            sel = order.sort().values
            gt = sel[v[sel] > T]
            eq = sel[v[sel] == T]
            out[b, s * kc:(s + 1) * kc] = torch.cat([gt, eq]).int() + s * ns
    return out


cases = [(VH, 1024, 1), (VH, 128, 1), (V, 2048, 2), (V, 256, 2), (VH, 1024, 16), (V, 2048, 32)]
for n, K, S in cases:
    for kind in ("randn", "ties"):
        for B in (1, 4, 16):
            x = torch.randn(B, n, device=dev)
            if kind == "ties":  # (no zeros: the kernel orders −0 below +0, torch calls them equal)
                x = torch.round(x * 4) / 4 + 0.125
            sc = x.clone()
            idx = torch.empty(B, K, dtype=torch.int32, device=dev)
            L.topsel(sc, K, S, idx, True)
            r = ref_topsel(x, K, S)
            ok = torch.equal(idx.cpu(), r) and bool(torch.isneginf(sc).all())
            if not ok or B == 16:
                say(f"topsel n {n} K {K} S {S} {kind} B {B}", ok,
                    f"ids {'==' if torch.equal(idx.cpu(), r) else '!='} the rule, rows −inf {bool(torch.isneginf(sc).all())}")

# ---- rerank / unpack -------------------------------------------------------------------------------------------------
hh = L.make(W[:VH].contiguous(), True, False)  # rank 0's part, as the MTP's copy (split 1)
Wq = nvfp4_dq(W[:VH], dev)
g = (torch.randn(4, H, device=dev) * 0.8).bfloat16()
x = torch.randn(4, VH, device=dev)
K = 1024
idx = torch.empty(4, K, dtype=torch.int32, device=dev)
L.topsel(x, K, 1, idx, True)
lh = torch.full((4, VH), NINF, device=dev)
pk = torch.empty(4, K, 2, dtype=torch.int32, device=dev)
L.rerank(hh, g, idx, lh, pk, 7 * VH)
ref = g.double() @ Wq.double().t()  # [4][VH]
full = L.fwd(hh, g, True)  # the draft head's own kernel
il = idx.long()
got = lh.gather(1, il)
d64 = float(((got.double() - ref.gather(1, il)).abs().max(1).values / ref.abs().max(1).values).max())
dk = float(((got - full.gather(1, il)).abs().max(1).values / full.abs().max(1).values).max())
inf_ok = int(torch.isfinite(lh).sum()) == 4 * K
say("rerank vs fp64", d64 < 1e-5, f"max |Δ| / max |logit| {d64:.2e} (only the shortlist finite: {inf_ok})")
say("rerank vs the head kernel", dk < 1e-5, f"max |Δ| / max |logit| {dk:.2e} (sums in another order)")
pk_ok = torch.equal(pk[..., 0].long(), il + 7 * VH) and torch.equal(pk[..., 1], got.view(torch.int32))
say("rerank records", pk_ok and inf_ok, "{id + off, bits} == the written logits")
alone = True
for b in range(4):
    l1 = torch.full((1, VH), NINF, device=dev)
    L.rerank(hh, g[b:b + 1].contiguous(), idx[b:b + 1].contiguous(), l1, torch.empty(0, device=dev), 0)
    alone &= torch.equal(l1.view(torch.int32), lh[b:b + 1].view(torch.int32))
say("rerank batch-invariant", alone, "each row alone == in the batch of 4, bitwise")
pk2 = torch.stack([(il + VH).int(), got.view(torch.int32)], -1)  # (a second "rank": the same values at other ids)
p2 = torch.cat([pk, pk2], 1).contiguous()
lf = torch.empty(4, 8 * VH, device=dev)
L.unpack(p2.contiguous(), lf)
want = torch.full((4, 8 * VH), NINF, device=dev)
want.scatter_(1, il + 7 * VH, got)
want.scatter_(1, il + VH, got)
say("unpack", torch.equal(lf.view(torch.int32), want.view(torch.int32)), "rows == torch's, bitwise")
L.drop(hh)
del Wq, ref, full, lf, want

# ---- µs --------------------------------------------------------------------------------------------------------------
flush = torch.empty(64 << 20, dtype=torch.float32, device=dev)


def us(fn, reps=30):
    t = []
    for _ in range(reps + 3):
        flush.zero_()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        t.append(e0.elapsed_time(e1) * 1000)
    return statistics.median(t[3:])


R = 256
for tag, n, rows in (("TP2 part", VH, slice(0, VH)), ("TP1 whole", V, slice(0, V))):
    head = L.make(W[rows].contiguous(), True, False)
    Ab = (torch.randn(n, R) * 0.05).bfloat16()
    Bb = (torch.randn(R, H) * 0.02).bfloat16()
    la, la4, lb = L.make(Ab, False, False), L.make(Ab, True, True), L.make(Bb, False, False)
    tp = 2 if n == VH else 1
    for M, S in ((1, 2 // tp), (4, 2 // tp), (16, 2 // tp), (64, 2 // tp), (1, 32 // tp), (4, 32 // tp), (16, 16 // tp),
                 (64, 16 // tp), (16, 32 // tp), (64, 32 // tp)):  # (S: slices of the part)
        hook = M >= 16
        K = (256 if hook else 2048) // tp
        g = (torch.randn(M, H, device=dev) * 0.8).bfloat16()
        out = torch.empty(M, n, device=dev)
        u = torch.empty(M, R, dtype=torch.bfloat16, device=dev)
        idx = torch.empty(M, K, dtype=torch.int32, device=dev)
        pk = torch.empty(M, K, 2, dtype=torch.int32, device=dev)
        none = torch.empty(0, device=dev)
        base = us(lambda: L.fwd_into(head, g, out))

        def path(A, fill):
            L.fwd_into(lb, g, u)
            L.fwd_into(A, u, out)
            L.topsel(out, K, S, idx, fill)
            L.rerank(head, g, idx, out if fill else none, none if fill else pk, 0)
        fill = hook or tp == 1  # (TP2's MTP rows: records, no −inf fill)
        p16, p4 = us(lambda: path(la, fill)), us(lambda: path(la4, fill))
        t_b = us(lambda: L.fwd_into(lb, g, u))
        t_a, t_a4 = us(lambda: L.fwd_into(la, u, out)), us(lambda: L.fwd_into(la4, u, out))
        L.fwd_into(la, u, out)
        t_s = us(lambda: (out.normal_(), L.topsel(out, K, S, idx, fill))) - us(lambda: out.normal_())
        L.fwd_into(la, u, out)
        L.topsel(out, K, S, idx, fill)
        t_r = us(lambda: L.rerank(head, g, idx, out if fill else none, none if fill else pk, 0))
        table[f"{tp},{M},{S}"] = [base, p16, p4]
        print(f"[lr] µs {tag} M {M} ({'hook' if hook else 'MTP'} K {K} S {S}{' fill' if fill else ''}): head now "
              f"{base:.1f} · shortlist A bf16 {p16:.1f} ({base / p16:.2f}×) · A NVFP4 {p4:.1f} ({base / p4:.2f}×) || lrb "
              f"{t_b:.1f} · lra bf16 {t_a:.1f} / NVFP4 {t_a4:.1f} · topsel {t_s:.1f} · rerank {t_r:.1f}", flush=True)
    for S in (1, 2, 16, 32):  # (slices of the part)
        K = 2048 // tp
        out = torch.randn(1, n, device=dev)
        idx = torch.empty(1, K, dtype=torch.int32, device=dev)
        t = us(lambda: (out.normal_(), L.topsel(out, K, S, idx, True))) - us(lambda: out.normal_())
        print(f"[lr] µs {tag} topsel M 1 K {K} slices {S} (a part): {t:.1f}", flush=True)
    for h_ in (head, la, la4, lb):
        L.drop(h_)

if a.json:
    json.dump({"us": table, "pass": not bad}, open(a.json, "w"), indent=1)
print(f"[lr] {'PASS' if not bad else 'FAIL ' + ', '.join(bad)}", flush=True)
sys.exit(1 if bad else 0)
