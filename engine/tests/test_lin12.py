#!/usr/bin/env python3
"""test_lin12.py — P4680 lin12_load's unit check (one GPU, the checkpoint's real weights, rank 0's slices): each bf16
linear a decode step reads, uploaded with no 12-bit copy (kPack12None: the bf16 kernels) and with only P013's 12-bit
copy (kPack12Only: the decode kernel over it at M ≤ 64, P098's tiles above) — outputs bitwise equal at every M, and µs
per call (decode M 4 / 16 with cold weights: copies rotated past 256 MB; prefill lanes M 256 / 2048). Decides which
Lins keep only the copy (P098 no slower than the bf16 prefill path) and which keep the bf16 copy for M > 64 (Lin::dec12).
  tools/agent.sh <name> --gpu python3 engine/tests/test_lin12.py [--model /models]
Exceptions: the share of values P013 stores apart (exponent more than 7 below the row's largest; p013_pack12.cuh)."""
import argparse
import json
import mmap
import os
import struct
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/models")
ap.add_argument("--side", action="store_true", help="P4879 inproj_side only: lin_forward_side on gdp.in's 12-bit copy == "
                "lin_forward bitwise at M 1 … 64, then µs cold at M 1 / 4 / 16 (both forms, the call alone)")
a = ap.parse_args()

# ---- the checkpoint's tensors (safetensors header + mmap; rows / columns of rank 0) ---------------------------------
idx = json.load(open(os.path.join(a.model, "consolidated.safetensors.index.json")))["weight_map"]
_files = {}


def tensor(name, rows=None, cols=None):
    fn = os.path.join(a.model, idx[name])
    if fn not in _files:
        f = open(fn, "rb")
        n = struct.unpack("<Q", f.read(8))[0]
        _files[fn] = (json.loads(f.read(n)), 8 + n, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
    hdr, base, mm = _files[fn]
    h = hdr[name]
    assert h["dtype"] == "BF16", (name, h["dtype"])
    o0, o1 = h["data_offsets"]
    t = torch.frombuffer(memoryview(mm)[base + o0:base + o1], dtype=torch.int16).view(*h["shape"])
    if rows:
        t = t[rows[0]:rows[1]]
    if cols:
        t = t[:, cols[0]:cols[1]]
    return t.contiguous().clone()


G, D = "layers.0.attention.", "layers.5."
calls = [  # name, tensors (row slices of rank 0), fp32 out, decode / prefill
    ("gdp.in", torch.cat([tensor(G + "wq.weight", (0, 1536)), tensor(G + "wk.weight", (0, 4608)),
                          tensor(G + "wv.weight", (0, 2304)), tensor(G + "wo_gate.weight", (0, 768)),
                          tensor(G + "w_decay.weight", (0, 12)), tensor(G + "w_beta.weight", (0, 36))]), False, True),
    ("gdp.wo", tensor(G + "wo.weight", cols=(0, 768)), False, True),
    ("moe.up", tensor(D + "routed_expert_up_proj.weight"), False, True),
    ("moe.down", tensor(D + "routed_expert_down_proj.weight"), False, True),
    ("moe.router", tensor(D + "gate.weight"), True, True),
    ("dsa.ikw", torch.cat([tensor(D + "attention.indexer.wk.weight"), tensor(D + "attention.indexer.weights_proj.weight")]),
     False, True),
    ("head", tensor("output.weight", (0, 131072)), True, False),
]

LM = ext.load("tune", ["src/kernels/linear/linear.cu", "src/core/weights.cc", "src/model/patches.cc"],
              log="/tmp/build-lin12.log")
LM.force(0, -1), LM.force(1, -1)  # (the table and the rule, as the engine)
dev = torch.device("cuda")
torch.manual_seed(0)
X = {}
COLD = 256 << 20


def xin(k):
    if k not in X:
        X[k] = (torch.randn(2048, k, device=dev) * 0.5).bfloat16().contiguous()
    return X[k]


def same(u, v):
    return all(torch.equal(p.view(torch.uint8), q.view(torch.uint8)) for p, q in zip(u, v))


def exceptions(w):
    e = (w.to(dev).int() >> 8) & 0x7F
    base = (e.max(dim=1, keepdim=True).values - 7).clamp(min=0)
    return (e < base).sum().item() / w.numel()


def best(groups, x, M, f32, it):
    return min(LM.bench(groups, x, M, f32, it) for _ in range(3)) * 1000


if a.side:  # P4879: the side footprint is the same kernel — bits at every decode M, then its own µs (alone: no expert beside)
    name, w, f32, pf = calls[0]
    n, k = w.shape
    wb, s = w.view(torch.uint8), torch.empty(0, dtype=torch.uint8)
    hs = [LM.make(0, wb, s, k, 0, 2) for _ in range(max(1, COLD // (n * k * 2) + 1))]
    x = xin(k)
    bad_m = [M for M in range(1, 65) if not torch.equal(LM.run([hs[0]], x, M, False)[0].view(torch.int16),
                                                        LM.run_side(hs[0], x, M).view(torch.int16))]
    print(f"[lin12] P4879 {name} {n} × {k}: lin_forward_side == lin_forward at M 1 … 64: "
          f"{'bitwise' if not bad_m else f'DIFFER at {bad_m}'}", flush=True)
    for M in (1, 4, 16):
        t0 = min(LM.bench([[h] for h in hs], x, M, False, 200) for _ in range(3)) * 1000
        t1 = min(LM.bench_side(hs, x, M, 200) for _ in range(3)) * 1000
        print(f"[lin12] P4879 {name} M {M}: µs cold, alone — lin_forward {t0:.1f}, side {t1:.1f}", flush=True)
    sys.exit(1 if bad_m else 0)

print(f"{'call':11s} {'n × k':>13s} split P098 exc%   M     bf16 µs   12-bit µs   ratio  bits")
fail = 0
for name, w, f32, pf in calls:
    n, k = w.shape
    wb = w.view(torch.uint8)
    s = torch.empty(0, dtype=torch.uint8)
    h0, h2 = LM.make(0, wb, s, k, 0, 0), LM.make(0, wb, s, k, 0, 2)
    split = LM.info(h0)[2]
    takes = f32 or split == 1
    ng = max(1, min(64, COLD // (n * k * 2) + 1))  # decode: copies past L2 (rotated per call)
    g0 = [[h0]] + [[LM.make(0, wb, s, k, 0, 0)] for _ in range(ng - 1)]
    g2 = [[h2]] + [[LM.make(0, wb, s, k, 0, 2)] for _ in range(ng - 1)]
    exc = exceptions(w) * 100
    for M in [4, 16] + ([256, 2048] if pf else []):
        x = xin(k)
        ok = same(LM.run([h0], x, M, f32), LM.run([h2], x, M, f32))
        fail += not ok
        it = 200 if M <= 64 else 20
        t0 = best(g0 if M <= 64 else [[h0]], x, M, f32, it)
        t2 = best(g2 if M <= 64 else [[h2]], x, M, f32, it)
        print(f"{name:11s} {n:6d} × {k:4d} {split:5d} {'yes' if takes else 'no ':4s} {exc:5.3f} {M:4d} {t0:11.2f} "
              f"{t2:11.2f} {t2 / t0:7.3f}  {'same' if ok else 'DIFFERENT'}", flush=True)
    del g0, g2
print("FAIL: outputs differ" if fail else "PASS: every output bitwise the bf16 copy's")
sys.exit(1 if fail else 0)
