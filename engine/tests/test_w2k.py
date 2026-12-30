#!/usr/bin/env python3
"""test_w2k.py — kernels/w2k (P4808 w2_skip: the shared / dense FFN w2 at decode reading only the live neurons' bytes)
against the base dec-kind GEMM of the same weight, on the checkpoint's w2 tensors (/models): layers.5.shared_experts.w2
and layers.1.ffn.ffn.w2 at their TP2 rank slices (both ranks: the k halves) and whole (world 1).
  python3 engine/tests/test_w2k.py [--model /models] [--rows 1,2,3,4,7,8,9,12,16] [--fit sh=z1/M:d/…,dense=…]
Inputs h bf16 [M, k] (the clamped ReLU² output's form: ≥ 0, many exact zeros): per neuron a firing probability
p = 1 − u, u ~ Beta(α, β) fitted per weight to the measured per-row zero share z1 (= E u) and union-dead share d_M
(= E u^M, the first M given; step 0's real-decode shares by default), each row's neuron live with p (independent
rows), live values bf16(|N(0, 1)|² / 2); plus planted
forms: no zeros, all dead, dead 32-groups / 128-stages, one live row a neuron, values that quantize to e4m3 0 under
their group's scale (bf16 ≠ 0, the call's byte 0: dead by the kernel's rule).
Checks per shape and M: y bf16 bitwise the base call; the GemmWs activation bytes (q, qs) bitwise gemm_act_quant's;
the live mask = the OR over rows of q & 0x7f ≠ 0. Then µs a call (median of --reps, a 64 MiB write before each):
base vs w2k at M 1 / 4 / 16 on the fitted inputs, and at M 4 with no zeros (the kernel's cost when nothing is dead).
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
ap.add_argument("--rows", default="1,2,3,4,7,8,9,12,16")
ap.add_argument("--fit", default="sh=0.495/4:0.250/16:0.085,dense=0.752/4:0.528/16:0.323",
                help="per weight: z1 (per-row e4m3 zero share) / M:union-dead share … (measured, step 0) — the Beta's "
                "concentration from the first M")
ap.add_argument("--reps", type=int, default=40)
ap.add_argument("--time-rows", default="1,4,16")
a = ap.parse_args()
bad = []


def say(name, ok, msg):
    print(f"[w2k] {'ok  ' if ok else 'FAIL'} {name}: {msg}", flush=True)
    if not ok:
        bad.append(name)


t0 = time.time()
try:
    m = ext.load("w2k", ["src/kernels/w2k/w2k.cu", "src/kernels/gemm/gemm.cu", "src/model/patches.cc",
                         "src/core/weights.cc"], log="/tmp/w2k-build.log")
except Exception:
    print("".join(open("/tmp/w2k-build.log").readlines()[-80:]), flush=True)
    raise
print(f"[w2k] built in {time.time() - t0:.0f} s", flush=True)

# ---- the Beta model of the firing probabilities
def eum(al, be, M):
    v = 1.0
    for i in range(M):
        v *= (al + i) / (al + be + i)
    return v


BETA = {}
for item in a.fit.split(","):
    tag, rest = item.split("=")
    parts = rest.split("/")
    z1 = float(parts[0])
    dm = [(int(x.split(":")[0]), float(x.split(":")[1])) for x in parts[1:]]
    M0, D0 = dm[0]
    lo, hi = 1e-3, 1e4  # concentration s = α + β: E u^M falls from z1 (s → 0) toward z1^M (s → ∞)
    for _ in range(200):
        sc = (lo * hi) ** 0.5
        if eum(z1 * sc, (1 - z1) * sc, M0) > D0:
            lo = sc
        else:
            hi = sc
    sc = (lo * hi) ** 0.5
    BETA[tag] = (z1 * sc, (1 - z1) * sc)
    al, be = BETA[tag]
    print(f"[w2k] {tag} Beta(α {al:.4f}, β {be:.4f}): E u^M " +
          " ".join(f"M {M} {eum(al, be, M):.3f}" for M in (1, 2, 4, 8, 16)) + " · measured " +
          " ".join(f"M {x} {d:.3f}" for x, d in [(1, z1)] + dm), flush=True)
torch.manual_seed(1229)
gen = torch.Generator().manual_seed(1229)
_w = torch.empty(1 << 26, device="cuda")
for _ in range(50):  # (clocks up before the first timings)
    _w.mul_(1.0)
del _w
TAG = "sh"


def fitted(M, k):
    al, be = BETA[TAG]
    u = torch.distributions.Beta(torch.tensor(al), torch.tensor(be)).sample((k,))
    live = torch.rand(M, k, generator=gen) >= u[None, :]  # dead with probability u
    v = torch.randn(M, k, generator=gen).pow(2) / 2
    return (v * live).to(torch.bfloat16)


def planted(kind, M, k):
    v = (torch.randn(M, k, generator=gen).pow(2) / 2 + 1e-3).to(torch.bfloat16)
    if kind == "dense":
        return v
    if kind == "all-dead":
        return torch.zeros(M, k, dtype=torch.bfloat16)
    if kind == "groups":  # whole 32-groups and 128-stages dead, the rest half live
        live = torch.rand(M, k, generator=gen) < 0.5
        g = torch.rand(k // 32, generator=gen) < 0.4
        live &= ~g.repeat_interleave(32)[None, :]
        st = torch.rand(k // 128, generator=gen) < 0.3
        live &= ~st.repeat_interleave(128)[None, :]
        return (v * live).to(torch.bfloat16)
    if kind == "one-row":  # each neuron live in exactly one row (or none)
        r = torch.randint(0, M + 1, (k,), generator=gen)
        live = torch.arange(M)[:, None] == r[None, :]
        return (v * live).to(torch.bfloat16)
    if kind == "tiny":  # a group's max 1, the others 1e-7 … (e4m3 0 under the scale; bf16 ≠ 0), some exact 0
        x = torch.full((M, k), 1e-7)
        x[:, ::32] = 1.0
        x[torch.rand(M, k, generator=gen) < 0.3] = 0.0
        x[:, 1::64] = 0.25  # half the groups: one more live neuron
        return x.to(torch.bfloat16)
    raise ValueError(kind)


def bf16_bits(t):
    return t.contiguous().view(torch.int16)


def load(name, k_half=None):
    idx = json.load(open(os.path.join(a.model, "consolidated.safetensors.index.json")))["weight_map"]
    out = {}
    for t in (name + ".weight", name + ".qscale_weight"):
        with safe_open(os.path.join(a.model, idx[t]), "pt") as f:
            out[t] = f.get_tensor(t)
    w, qs = out[name + ".weight"], out[name + ".qscale_weight"]
    if k_half is not None:  # TP2 rank r: the input-column half (qscale: its k/32 columns)
        r, K = k_half, w.shape[1] // 2
        w, qs = w[:, r * K:(r + 1) * K], qs[:, r * K // 32:(r + 1) * K // 32]
    return w.contiguous().view(torch.int16), qs.float().contiguous()


shapes = [("sh", "layers.5.shared_experts.w2"), ("dense", "layers.1.ffn.ffn.w2")]
rows = [int(x) for x in a.rows.split(",")]
trow = [int(x) for x in a.time_rows.split(",")]
times = []
for tag, name in shapes:
    TAG = tag
    for rk in (0, 1, None):
        w, qs = load(name, rk)
        h = m.make(w, qs, True)
        if h < 0:
            say(f"{tag} make", False, "w2k_make refused the shape")
            continue
        n, k, npad, split, kb = m.info(h)
        sname = f"{tag} {'TP2 r' + str(rk) if rk is not None else 'TP1'} {n}×{k}"
        say(f"{sname} copy", kb == npad * k and split == 2, f"split {split}, per-neuron copy {kb / 2**20:.1f} MiB")
        nbad = 0
        cases = 0
        for M in rows:
            ins = [("fitted", fitted(M, k))] + [(p, planted(p, M, k)) for p in ("dense", "all-dead", "groups", "one-row",
                                                                                "tiny")]
            for kind, x in ins:
                x = x.cuda()
                y0 = torch.full((M, n + 64), -1.0, dtype=torch.bfloat16, device="cuda")  # (ldy > n: nothing past n)
                y1 = y0.clone()
                m.call(h, 0, x, y0)
                m.call(h, 1, x, y1)
                q, qsb, mk = m.scratch(M, k)
                q0, qs0 = m.act_quant(x)
                torch.cuda.synchronize()
                live = ((q0 & 0x7F) != 0).any(0).view(-1, 32).to(torch.int64)
                want = (live << torch.arange(32, device="cuda")).sum(1)
                ok = (torch.equal(bf16_bits(y0[:, :n]), bf16_bits(y1[:, :n])) and torch.equal(y1[:, n:], y0[:, n:]) and
                      torch.equal(q, q0) and torch.equal(qsb, qs0) and torch.equal(mk.to(torch.int64) & 0xFFFFFFFF,
                                                                                   want & 0xFFFFFFFF))
                cases += 1
                if not ok:
                    nbad += 1
                    d = (bf16_bits(y0[:, :n]) != bf16_bits(y1[:, :n])).sum().item()
                    say(f"{sname} M {M} {kind}", False,
                        f"y differs at {d} of {M * n}; q {torch.equal(q, q0)} qs {torch.equal(qsb, qs0)} mask "
                        f"{torch.equal(mk.to(torch.int64) & 0xFFFFFFFF, want & 0xFFFFFFFF)}")
        say(f"{sname} bits", nbad == 0, f"{cases - nbad} of {cases} calls bitwise (y, q, qs, mask) at M {a.rows}")
        for M in trow + [0]:  # (0: M 4 with no zeros — the kernel's cost when nothing is dead)
            x = (fitted(M, k) if M else planted("dense", 4, k)).cuda()
            y = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device="cuda")
            dead = 1 - ((m.act_quant(x)[0] & 0x7F) != 0).any(0).float().mean().item()
            tb, tk = m.time_ab(h, x, y, a.reps)  # (the two calls alternate, a 64 MiB write before each)
            floor = (n * k * (1 - dead) + n * k / 32) / 237.0e3  # µs: live codes + every scale at 237 GB/s
            times.append((sname, M, dead, tb, tk, floor))
            print(f"[w2k] µs {sname} M {M or 4:2d} {'union-dead' if M else 'no zeros  '} {dead:.3f}: base {tb:7.1f} · "
                  f"w2k {tk:7.1f} ({tk / tb - 1:+.1%}) · w2k bytes floor {floor:6.1f}", flush=True)
        m.release(h)
print(f"[w2k] {'PASS' if not bad else 'FAIL ' + ', '.join(bad)} · {time.time() - t0:.0f} s", flush=True)
sys.exit(1 if bad else 0)
