#!/usr/bin/env python3
"""draft_lowrank.py — P3306 mtp_lrhead / P3307 dfl_lrhead's factor files (after Mistral 5 Flash's P3241 tool): a rank-R
factor W ≈ A · B of the draft head (the MTP's draft-only NVFP4 copy of the checkpoint's BF16 `output.weight`, made at
load by kernels/linear lin_make_nvfp4 — reproduced here by nvfp4_dq), from the principal directions of real draft-head
inputs (the MTP's g and the second drafter's hook rows, M5N_PROF_GDUMP dumps), written as raw bf16 row-major files the
engine reads at load (MtpCfg::lr_dir: M5N_DRAFT_LR, else draft_lr/ beside the tensor table):
  lr_a.bin   A [vocab][R]   (each rank reads its vocabulary part's rows)
  lr_b.bin   B [R][3072]
  lr.json    {"rank", "vocab", "hidden", "a_fmt" (bf16 | nvfp4: the engine's form of A), "k_mtp" / "k_dfl" (shortlist
             sizes over the whole vocabulary: a rank keeps k / tp of its part), "slices" / "slices_dfl" (the MTP's / the
             hook's, over the whole vocabulary: a part's k / tp in slices / tp equal slices of its ids), "method", the calibration, the probes, sha256 of each file}
The engine scores A · bf16(B · g) only to pick each part's candidates; their logits are the NVFP4 copy's own rows (the
draft head's values for those tokens): the drafts' q rows are that distribution, the verify is unchanged, so the reply
stays plain decoding's — the factor decides only how good the drafts are.
Factor (--method): pca — P = the top R eigenvectors of the states' second moments C (the score is linear in g: no
centring), A = W · P, B = Pᵀ; rrr — the reduced-rank fit of W under C (minimum E‖(W − A·B) g‖²: the top R of
C^½ Wᵀ W C^½ → V_R, A = W C^½ V_R, B = V_Rᵀ C^-½); auto — the one whose held-out MTP min_p mass is higher. C = the mean
of the two sets' second moments (--dfl-weight the hook set's share; one set: its own). --a-fmt auto: nvfp4 when its
held-out numbers are within 0.002 (mass) / 0.005 (top-32) of bf16's on both sets, else bf16.
Probes (in-sample and held out — --holdout N: every N-th block of 1,024 rows of each set left out of the factor): the
exact NVFP4 logits of the rows against the engine's shortlist rule (TP2: each half's k / 2 in slices / 2 — the halves'
NVFP4 forms of A by their own global scales; TP1: the whole vocabulary's k): the full argmax in the shortlist, the T 1
softmax mass held, the share of rows whose min_p 0.005 set (T 1) lies inside and that set's mass held, the full top 32's
share inside (the hook's candidates).
  node, dev container (GPU):  python3 tools/draft_lowrank.py <checkpoint> <out dir> --states <p>.r0.bin
      [--dstates <p>.dfl.r0.bin] [--holdout 8] [--rank 256] [--k-mtp 2048] [--k-dfl 256] [--slices 1]
      [--method auto] [--a-fmt auto] [--note TEXT]
  no --states: the head's own SVD (no calibration: weaker — Mistral 5 Flash 12-29 argmax 0.925 / mass 0.889)
nvfp4_dq is checked against the engine's copy bit for bit by engine/tests/test_lrhead.py."""
import argparse
import collections
import hashlib
import json
import mmap
import os
import struct

import torch

H = 3072
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def head_bf16(ckpt):
    """the checkpoint's output.weight [vocab][3072] bf16 (cpu)"""
    idx = json.load(open(os.path.join(ckpt, "consolidated.safetensors.index.json")))["weight_map"]
    fn = os.path.join(ckpt, idx["output.weight"])
    with open(fn, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))["output.weight"]
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    assert h["dtype"] == "BF16" and h["shape"][1] == H, h
    o0, o1 = h["data_offsets"]
    return torch.frombuffer(memoryview(mm)[8 + n + o0:8 + n + o1], dtype=torch.bfloat16).view(*h["shape"]).clone()


def nvfp4_dq(w, dev="cuda", chunk=16384):
    """kernels/linear lin_make_nvfp4's values of a bf16 matrix [n][k] (one global scale g = amax / (448 · 6); per row
    and 16 columns an e4m3 (satfinite, nearest even) scale of amax16 / (6g), 0 → the group stored as zeros; codes by the
    library's e2m1 thresholds) as fp32: e2m1 · e4m3 · g (the kernel's operands e2m1 · e4m3 · 2^-8 × g · 2^8)"""
    n, k = w.shape
    amax = max(float(w[r:r + chunk].to(dev).float().abs().max()) for r in range(0, n, chunk))
    g = (torch.tensor(amax, dtype=torch.float32, device=dev) / torch.tensor(448.0 * 6.0, dtype=torch.float32, device=dev)
         if amax > 0 else torch.tensor(1.0, dtype=torch.float32, device=dev))  # (an fp32 quotient, as the C++)
    tab = E2M1.to(dev)
    out = torch.empty(n, k, dtype=torch.float32, device=dev)
    for r0 in range(0, n, chunk):
        x = w[r0:r0 + chunk].to(dev).float().view(-1, k // 16, 16)
        a = x.abs().amax(-1)
        sb = (a / (6.0 * g)).clamp(max=448.0).to(torch.float8_e4m3fn).float()  # (satfinite: ≤ 448)
        q = x / (sb * g)[..., None]
        v = q.abs()
        m = ((v > 0.25).int() + (v >= 0.75).int() + (v > 1.25).int() + (v >= 1.75).int() + (v > 2.5).int() +
             (v >= 3.5).int() + (v > 5.0).int())
        val = tab[m] * torch.where(q < 0, -1.0, 1.0)
        val = torch.where((sb == 0)[..., None], torch.zeros_like(val), val)
        out[r0:r0 + chunk] = ((val * sb[..., None]) * g).view(-1, k)
    return out


def states(files, dev):
    fs = [f for f in files.split(",") if f and os.path.exists(f) and os.path.getsize(f)]
    for f in set(filter(None, files.split(","))) - set(fs):
        print(f"[lr] {f}: missing or empty — left out", flush=True)
    if not fs:
        return None
    G = torch.cat([torch.frombuffer(bytearray(open(f, "rb").read()), dtype=torch.bfloat16).view(-1, H)
                   for f in fs]).to(dev).float()
    return G[G.abs().sum(1) > 0]


def split(G, holdout):
    if G is None or not holdout:
        return G, None
    blk = torch.arange(G.shape[0], device=G.device) // 1024
    return G[blk % holdout != holdout - 1], G[blk % holdout == holdout - 1]


def second(G):
    return (G.t() @ G / G.shape[0]).double()


def factor(W, C, R, method):
    if method == "pca":
        ev, Q = torch.linalg.eigh(C)
        P = Q[:, -R:].flip(1).float()
        return (W @ P), P.t().contiguous(), float(ev[-R:].sum() / ev.sum())
    ev, Q = torch.linalg.eigh(C)
    ev = ev.clamp(min=float(ev.max()) * 1e-7)
    Ch = (Q * ev.sqrt()) @ Q.t()
    Cih = (Q * ev.rsqrt()) @ Q.t()
    WtW = torch.zeros(H, H, dtype=torch.float64, device=W.device)
    for r in range(0, W.shape[0], 32768):
        x = W[r:r + 32768].double()
        WtW += x.t() @ x
    e2, Vr = torch.linalg.eigh(Ch @ WtW @ Ch)
    Vr = Vr[:, -R:].flip(1)
    A = W @ (Ch @ Vr).float()
    B = (Vr.t() @ Cih).float().contiguous()
    return A, B, float(e2[-R:].sum() / e2.sum())


def engine_a(A, a_fmt, halves):
    """A as the engine holds it: bf16, or each rank part's NVFP4 form (lin_make_nvfp4 of the bf16 rows, its own scale)"""
    Ab = A.bfloat16()
    if a_fmt == "bf16":
        return Ab.float()
    V = A.shape[0]
    return torch.cat([nvfp4_dq(Ab[i * V // halves:(i + 1) * V // halves], A.device) for i in range(halves)])


def shortlist(s, K, S):
    """the engine's rule — S equal slices of the whole vocabulary's ids, K / S the best of each (a rank's part holds S /
    tp of them: the same rule at tp 1 and 2) — as a boolean mask"""
    n, V = s.shape
    m = torch.zeros(n, V, dtype=torch.bool, device=s.device)
    w, kc = V // S, K // S
    for i in range(S):
        top = s[:, i * w:(i + 1) * w].topk(kc, dim=1).indices + i * w
        m.scatter_(1, top, True)
    return m


def probe(Gp, W, B, Aeng, specs):
    """metrics of rows Gp (fp32, the dumped bf16 values) for each shortlist spec (name, K, S)"""
    acc = collections.Counter()
    n = 0
    lnmp = float(torch.log(torch.tensor(0.005)))
    for c0 in range(0, Gp.shape[0], 256):
        Gt = Gp[c0:c0 + 256]
        f = Gt @ W.t()
        u = (Gt.bfloat16().float() @ B.bfloat16().float().t()).bfloat16().float()  # lin_forward's bf16 u
        s = u @ Aeng.t()
        mx, am = f.max(1)
        p = torch.softmax(f.double(), 1)
        keep = f >= (mx + lnmp)[:, None]
        top32 = f.topk(32, dim=1).indices
        for tag, k_, s_ in specs:
            m = shortlist(s, k_, s_)
            acc[tag + ".argmax"] += float(m.gather(1, am[:, None]).sum())
            acc[tag + ".mass"] += float((p * m).sum())
            acc[tag + ".mp_in"] += float(((keep & ~m).sum(1) == 0).sum())
            acc[tag + ".mp_mass"] += float(((p * (m & keep)).sum(1) / (p * keep).sum(1)).sum())
            acc[tag + ".top32"] += float(m.gather(1, top32).float().mean(1).sum())
        n += Gt.shape[0]
    return {k: v / n for k, v in acc.items()}, n


def pick_slices(us, fmt, pm, pd, km, kd, s0, sd0):
    """the shortlists' slices (whole vocabulary) from the unit µs ({"tp,M,S": [head, path A bf16, path A NVFP4]}, S a
    part's slices) and the held-out probes (alt specs k<K>s<S> measured beside)"""
    col = 1 if fmt == "bf16" else 2

    def gain(rows, sw, ss):  # mean µs a head call saved: sw / ss = a part's slices whole / sliced by tp
        d = [us[f"{tp},{M},{sw[tp]}"][col] - us[f"{tp},{M},{ss[tp]}"][col] for tp in (2, 1) for M in rows
             if f"{tp},{M},{sw[tp]}" in us and f"{tp},{M},{ss[tp]}" in us]
        return sum(d) / len(d) if d else 0.0
    g = gain((1, 4), {2: 1, 1: 2}, {2: 16, 1: 32})
    lm = pm["mtp.mp_mass"] - pm.get(f"k{km}s32.mp_mass", -1)
    la = pm["mtp.argmax"] - pm.get(f"k{km}s32.argmax", -1)
    s = 32 if g > 5 and lm <= 0.001 and la <= 0.001 else s0
    print(f"[lr] slices: MTP sliced (32) saves {g:.1f} µs a head call (A {fmt}), loses min_p mass {lm:.4f} argmax "
          f"{la:.4f} → {s}", flush=True)
    best, bg = sd0, 0.0
    for S in (16, 32):
        gd = gain((16, 64), {2: 1, 1: 2}, {2: S // 2, 1: S})
        lt = pd["dfl.top32"] - pd.get(f"k{kd}s{S}.top32", -1) if pd else 1.0
        print(f"[lr] slices: hook {S} saves {gd:.1f} µs a call, loses top-32 share {lt:.4f}", flush=True)
        if gd > 5 and lt <= 0.005 and gd > bg:
            best, bg = S, gd
    print(f"[lr] slices: hook → {best}", flush=True)
    return s, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--states", default="", help="comma list of M5N_PROF_GDUMP MTP dumps (<prefix>.r<rank>.bin)")
    ap.add_argument("--dstates", default="", help="comma list of the hook's dumps (<prefix>.dfl.r<rank>.bin)")
    ap.add_argument("--dfl-weight", type=float, default=0.5)
    ap.add_argument("--holdout", type=int, default=8)
    ap.add_argument("--k-mtp", type=int, default=2048)
    ap.add_argument("--k-dfl", type=int, default=256)
    ap.add_argument("--slices", type=int, default=2)
    ap.add_argument("--slices-dfl", type=int, default=0, help="the hook's slices (0: --slices)")
    ap.add_argument("--alt", default="", help="more shortlists probed beside (reported only): 'K/S,…' e.g. '1024/2,4096/2,"
                    "2048/32,128/2,512/2'")
    ap.add_argument("--method", default="auto", choices=("auto", "pca", "rrr"))
    ap.add_argument("--a-fmt", default="auto", choices=("auto", "bf16", "nvfp4"))
    ap.add_argument("--probe-rows", type=int, default=4096)
    ap.add_argument("--note", default="")
    ap.add_argument("--unit", default="", help="engine/tests/test_lrhead.py --json's µs table: the slices picked from it "
                    "and the probes (sliced when it saves > 5 µs a head call on the shapes' mean and loses ≤ 0.001 of the "
                    "MTP's held-out min_p mass and argmax / ≤ 0.005 of the hook's top-32 share), else --slices / "
                    "--slices-dfl as given")
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(1)
    Wb = head_bf16(a.ckpt)
    V = Wb.shape[0]
    W = nvfp4_dq(Wb, dev)  # the draft head (its global scale over the whole vocabulary: TP1's copy)
    R = a.rank
    Gm, Gd = states(a.states, dev), states(a.dstates, dev)
    cal = {}
    if Gm is None:
        U, S_, Vt = torch.svd_lowrank(W, q=R + 64, niter=4)
        A, B = U[:, :R] * S_[:R], Vt[:, :R].t().contiguous()
        meth, fmt, kept = "svd", (a.a_fmt if a.a_fmt != "auto" else "bf16"), None
        print(f"[lr] no states: the head's SVD, rank {R}", flush=True)
        res = {}
    else:
        Gm_f, Gm_h = split(Gm, a.holdout)
        Gd_f, Gd_h = split(Gd, a.holdout)
        C = second(Gm_f) if Gd_f is None else (1 - a.dfl_weight) * second(Gm_f) + a.dfl_weight * second(Gd_f)
        cal = {"mtp_rows": int(Gm.shape[0]), "dfl_rows": int(Gd.shape[0]) if Gd is not None else 0,
               "holdout": a.holdout, "dfl_weight": a.dfl_weight if Gd is not None else 0.0}
        print(f"[lr] states: MTP {Gm.shape[0]} rows ({Gm_f.shape[0]} for the factor), hook "
              f"{0 if Gd is None else Gd.shape[0]} ({0 if Gd_f is None else Gd_f.shape[0]}) · held out every "
              f"{a.holdout}th block of 1,024", flush=True)
        sets = {}
        for nm, G in (("mtp", Gm_h if Gm_h is not None else Gm_f), ("dfl", Gd_h if Gd_h is not None else Gd_f),
                      ("mtp_in", Gm_f), ("dfl_in", Gd_f)):
            if G is not None:
                sets[nm] = G[torch.randperm(G.shape[0], device=dev)[:a.probe_rows]]
        res, facs = {}, {}
        sd = a.slices_dfl or a.slices
        specs = [("mtp", a.k_mtp, a.slices), ("dfl", a.k_dfl, sd)]
        for x in filter(None, a.alt.split(",")):
            k_, s_ = (int(v) for v in x.split("/"))
            specs.append((f"k{k_}s{s_}", k_, s_))
        for meth in ("pca", "rrr") if a.method == "auto" else (a.method,):
            A, B, kept = factor(W, C, R, meth)
            facs[meth] = (A, B, kept)
            for fmt in ("bf16", "nvfp4") if a.a_fmt == "auto" else (a.a_fmt,):
                for tp in (2, 1):
                    Ae = engine_a(A, fmt, tp)
                    for nm, G in sets.items():
                        if tp == 1 and nm.endswith("_in"):
                            continue
                        r, n = probe(G, W, B, Ae, specs)
                        res[(meth, fmt, tp, nm)] = r
                        print(f"[lr] {meth} (energy {kept:.4f}) A {fmt} · tp {tp} · {nm} {n} rows · MTP k {a.k_mtp}: "
                              f"argmax {r['mtp.argmax']:.4f} mass {r['mtp.mass']:.4f} min_p set inside "
                              f"{r['mtp.mp_in']:.4f} its mass {r['mtp.mp_mass']:.4f} top32 {r['mtp.top32']:.4f} · "
                              f"hook k {a.k_dfl}: argmax {r['dfl.argmax']:.4f} top32 {r['dfl.top32']:.4f} "
                              f"min_p mass {r['dfl.mp_mass']:.4f}", flush=True)
                        for t, k_, s_ in specs[2:]:
                            print(f"[lr]   alt k {k_} slices {s_}: argmax {r[t + '.argmax']:.4f} mass {r[t + '.mass']:.4f}"
                                  f" min_p set inside {r[t + '.mp_in']:.4f} its mass {r[t + '.mp_mass']:.4f} top32 "
                                  f"{r[t + '.top32']:.4f}", flush=True)
                del Ae
        key = lambda m, f: res[(m, f, 2, "mtp")]["mtp.mp_mass"]  # noqa: E731
        meth = a.method if a.method != "auto" else max(facs, key=lambda m: key(m, "bf16" if a.a_fmt == "auto" else a.a_fmt))
        fmt = a.a_fmt
        if fmt == "auto":
            ok = all(res[(meth, "bf16", 2, s)][f"{t}.mp_mass"] - res[(meth, "nvfp4", 2, s)][f"{t}.mp_mass"] <= 0.002 and
                     res[(meth, "bf16", 2, s)][f"{t}.top32"] - res[(meth, "nvfp4", 2, s)][f"{t}.top32"] <= 0.005
                     for s in ("mtp", "dfl") if (meth, "bf16", 2, s) in res for t in ("mtp", "dfl"))
            fmt = "nvfp4" if ok else "bf16"
        A, B, kept = facs[meth]
        print(f"[lr] chosen: {meth} (energy {kept:.4f}), A {fmt}", flush=True)
        if a.unit:
            a.slices, a.slices_dfl = pick_slices(json.load(open(a.unit))["us"], fmt, res[(meth, fmt, 2, "mtp")],
                                                 res[(meth, fmt, 2, "dfl")] if (meth, fmt, 2, "dfl") in res else None,
                                                 a.k_mtp, a.k_dfl, a.slices, a.slices_dfl or a.slices)
    os.makedirs(a.out, exist_ok=True)
    meta = {"rank": R, "vocab": V, "hidden": H, "a_fmt": fmt, "k_mtp": a.k_mtp, "k_dfl": a.k_dfl, "slices": a.slices,
            "slices_dfl": a.slices_dfl or a.slices,
            "method": meth, "calibration": cal, "note": a.note,
            "probe_tp2": {s: res[(meth, fmt, 2, s)] for s in ("mtp", "dfl", "mtp_in", "dfl_in")
                          if (meth, fmt, 2, s) in res},
            "probe_tp1": {s: res[(meth, fmt, 1, s)] for s in ("mtp", "dfl") if (meth, fmt, 1, s) in res}}
    for name, t in (("lr_a.bin", A), ("lr_b.bin", B)):
        b = t.bfloat16().contiguous().cpu().view(torch.uint8).numpy().tobytes()
        with open(os.path.join(a.out, name), "wb") as fh:
            fh.write(b)
        meta[name] = hashlib.sha256(b).hexdigest()
    with open(os.path.join(a.out, "lr.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"[lr] wrote {a.out}: rank {R} · {meth} · A {fmt} · k_mtp {a.k_mtp} · k_dfl {a.k_dfl} · slices {a.slices} / "
          f"{a.slices_dfl or a.slices}", flush=True)


if __name__ == "__main__":
    main()
