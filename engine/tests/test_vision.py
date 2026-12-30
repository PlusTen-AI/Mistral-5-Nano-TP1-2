#!/usr/bin/env python3
"""test_vision.py — Mistral 5 Nano's vision tower (engine/src/model/vision.{h,cc}, kernels/vision/tower.cu and the
common vit.cu at head_dim 128) on one GPU, against the fork's arithmetic (tools/ref/m5n_vision_ref.py Tower), plus the
common vit attention's old path (head_dim 64) against another revision's vit.cu, bit for bit.

  python3 engine/tests/test_vision.py build [--old <dir>]            compile the bindings only
  python3 engine/tests/test_vision.py check --model /models [--old <dir>]   one run of what decides:
      vit64   (--old: a folder holding that revision's kernels/vision/vit.{h,cu}) the vit attention at head_dim 64 —
              random qkv, sequences 100 / 64 / 257 rows, GLM's shape {16, 3072, 1024, 2048, 1024}, forms base / P901 /
              P902 — this tree's build bitwise the old one's
      vit128  the attention alone at 16 × 128 on random qkv (sequences 300 / 1320): rms error vs fp32 SDPA ≤ 1.25 × the
              served bf16 SDPA's
      tower   two images in one call, 1540 × 1540 (110 × 110 patches: the largest) and 616 × 420 (44 × 30), synthetic
              pictures normalized as mistral_common does (the pixels are the input; resizing is the server's):
              rope    the engine's rope table bitwise precompute_freqs_cis_2d's (torch on the CPU, as the fork builds it)
              kernels every stage on the engine's own previous tap: rms error vs the fp32 op ≤ 1.25 × the served bf16 op's
              end     the output rows' rms error vs the fp32 forward ≤ 1.25 × the served bf16 forward's
              batch   the small image encoded alone: its rows bitwise its rows in the two-image call (batch invariance;
                      also a second encode)
              hooks   the staging copy and put_rows bitwise
  python3 engine/tests/test_vision.py split --model /models          P4818 vis_csplit, the column split (model/vision.h —
      each rank a column half of every layer, rank 0 the merger + adapter; tools/tensor_table.py vision_rule) on one
      GPU: both ranks' parts loaded from a table placed for two ranks, each run in a thread of its own, their gathers
      host-side copies, against the whole tower (the `rep` table) on the same images: the two-image call's output rows
      and every stage tap bitwise, and the largest image (1540 × 1540) alone bitwise; the whole tower's wall ms for it
      (one GPU: the number the TP2 run compares with — no split speed here, the two halves share one GPU)
  <model>: the checkpoint folder (Mistral format: the vision tensors in its consolidated-*.safetensors); the table:
  <work>/dev/vision/table.tsv (written here from the file headers, every vision tensor `rep`)."""
import argparse
import contextlib
import hashlib
import io
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ROOT = os.path.dirname(HERE)  # engine/
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "tools", "ref"))
import m5n_vision_ref as R  # noqa: E402

WD = "/work/dev/vision" if os.path.isdir("/work") else "/tmp"
SRC = ["src/model/vision.cc", "src/kernels/vision/tower.cu", "src/kernels/vision/vit.cu",
       "src/kernels/linear/linear.cu", "src/core/weights.cc", "src/model/patches.cc"]
BF = torch.bfloat16


def mod():
    os.makedirs(WD, exist_ok=True)
    log = f"{WD}/vision-build.log"
    try:
        return ext.load("vision_test", SRC, log=log, ldflags=["-lcuda"])
    except Exception as x:  # noqa: BLE001
        print(f"[vision] build FAILED: {str(x).splitlines()[-1] if str(x) else x} · log {log}")
        sys.exit(1)


def vit_mod(tag, inc_first=None):
    """the vit binding over this tree's vit.cu (tag new) or another revision's (tag old: its folder first)"""
    from torch.utils import cpp_extension
    inc = ([inc_first] if inc_first else []) + [os.path.join(ROOT, "src")]
    src = [os.path.join(ROOT, "tests", "bind", "vit_test.cpp"), os.path.join(inc[0], "kernels", "vision", "vit.cu")]
    bdir = os.path.join(ext.CACHE, f"vit_{tag}")
    os.makedirs(bdir, exist_ok=True)
    buf, t = io.StringIO(), time.time()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            m = cpp_extension.load(name=f"{ext.nm.SHORT}_vit_{tag}", sources=src, extra_include_paths=inc,
                                   build_directory=bdir, extra_cflags=["-O3", "-std=c++17", "-fvisibility=hidden"] +
                                   ext.NAMES, extra_cuda_cflags=ext.FLAGS + ["-Xcompiler", "-fvisibility=hidden"],
                                   with_cuda=True, verbose=True)
    except Exception as x:  # noqa: BLE001
        with open(f"{WD}/vit-{tag}-build.log", "w") as f:
            f.write(buf.getvalue())
        print(f"[vision] vit {tag} build FAILED: {str(x).splitlines()[-1] if str(x) else x} · log {WD}/vit-{tag}-build.log")
        sys.exit(1)
    print(f"[vision] built vit_{tag} ({os.path.relpath(src[1], os.path.dirname(ROOT)) if not inc_first else src[1]}) · "
          f"{time.time() - t:.0f} s")
    return m


def table(model):
    """a tensor table of the vision tensors (every one `rep`) → (model dir, table path)"""
    d = os.path.dirname(model) if os.path.isfile(model) else model
    os.makedirs(WD, exist_ok=True)
    path = f"{WD}/table.tsv"
    cols = "name file offset nbytes dtype shape layer block part tp lin".split()
    with open(path, "w") as fo:
        fo.write("\t".join(cols) + "\n")
        for f in R.shard_files(model):
            n, hdr = R.header(f)
            for k, v in sorted(hdr.items(), key=lambda kv: kv[1]["data_offsets"][0] if kv[0] != "__metadata__" else -1):
                if k == "__metadata__" or not k.startswith(R.KEYS):
                    continue
                a, b = v["data_offsets"]
                row = dict(name=k, file=os.path.relpath(f, d), offset=8 + n + a, nbytes=b - a, dtype=v["dtype"],
                           shape="x".join(map(str, v["shape"])) or "-", layer=-1, block="vision", part="-", tp="rep",
                           lin="-")
                fo.write("\t".join(str(row[c]) for c in cols) + "\n")
    return d, path


def split_table(model):
    """the vision tensors placed as the served table places them (tools/tensor_table.py vision_rule, world 2)"""
    d, path = table(model)
    sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "tools"))
    import tensor_table as TT  # noqa: E402
    TT.WORLD = 2
    out = f"{WD}/table-split.tsv"
    with open(path) as fi, open(out, "w") as fo:
        cols = fi.readline().rstrip("\n").split("\t")
        fo.write("\t".join(cols) + "\n")
        for ln in fi:
            r = dict(zip(cols, ln.rstrip("\n").split("\t")))
            r["tp"] = TT.vision_rule(r["name"])[3:]
            fo.write("\t".join(r[c] for c in cols) + "\n")
    return d, out


def check_split(a):
    m = mod()
    d, tbl = table(a.model)
    m.init(d, tbl, 4096)
    imgs = [R.normalize(R.synthetic(1540, 1540, 1)), R.normalize(R.synthetic(616, 420, 2))]
    whole, _ = m.encode(imgs, True)  # (first: the one-thread forwards set the kernels' state up)
    wt = dict(m.taps())
    _, stbl = split_table(a.model)
    m.set_patch("vis_csplit", True)  # (P4818: read when the towers are built)
    parts = m.split_init(d, stbl, 4096)
    print(f"[vision] split table: rank 0 split / adapter {parts[:2]} · rank 1 {parts[2:]}")
    ok = parts == [2, 1, 2, 0]
    sout, _, _ = m.split_encode(imgs, True)
    st0, st1 = dict(m.split_taps(0)), dict(m.split_taps(1))
    same = torch.equal(whole.view(torch.int16), sout.view(torch.int16))
    diff = [k for k in wt if k not in st0 or not torch.equal(wt[k].view(torch.int16), st0[k].view(torch.int16))]
    d1 = [k for k in st1 if not torch.equal(st1[k].view(torch.int16), wt[k].view(torch.int16))]
    ok &= same and not diff and not d1 and set(st0) == set(wt)
    print(f"[vision] two-image call: out {tuple(whole.shape)} whole {sha(whole)} · split {sha(sout)} · "
          f"{'bitwise' if same else 'DIFFER'} · taps {len(wt)} whole / {len(st0)} rank 0 / {len(st1)} rank 1, differing "
          f"{(diff + d1)[:5] or 'none'}")
    m.timed_encode(imgs[:1])  # (warm)
    o1, ms = m.timed_encode(imgs[:1])
    o2, _, _ = m.split_encode(imgs[:1], False)
    bb = torch.equal(o1.view(torch.int16), o2.view(torch.int16))
    ok &= bb
    print(f"[vision] 1540x1540 alone ({o1.shape[0]} output rows, out {sha(o1)}): split bitwise whole {bb} · the whole "
          f"tower's encode {ms:.1f} ms (one GPU)")
    m.split_close()
    m.close()
    return ok


def sha(t):
    return hashlib.sha256(t.contiguous().view(torch.int16).cpu().numpy().tobytes()).hexdigest()[:16]


def ref_attn(qkv, seqs, heads, hd, dtype):
    """per sequence SDPA on qkv rows (q ‖ k ‖ v head-major) in dtype → [rows, heads·hd] fp32"""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    D = heads * hd
    q, k, v = (qkv[:, i * D:(i + 1) * D].to(dtype).reshape(-1, heads, hd).transpose(0, 1) for i in range(3))
    out, s0 = [], 0
    be = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION] if dtype == BF else [SDPBackend.EFFICIENT_ATTENTION]
    for s in seqs:
        with sdpa_kernel(be):
            o = torch.nn.functional.scaled_dot_product_attention(q[None, :, s0:s0 + s], k[None, :, s0:s0 + s],
                                                                 v[None, :, s0:s0 + s], scale=hd ** -0.5)[0]
        out.append(o.transpose(0, 1).reshape(s, D).float())
        s0 += s
    return torch.cat(out)


def check_vit(a):
    ok = True
    new = vit_mod("new")
    g = torch.Generator(device="cuda").manual_seed(5)
    if a.old:
        old = vit_mod("old", os.path.abspath(a.old))
        seqs = [100, 64, 257]
        qkv = (torch.randn(sum(seqs), 3072, device="cuda", generator=g) * 2).to(BF)
        same = []
        for form in (0, 1, 2):
            on = new.attn(qkv, seqs, 16, 1024, 2048, 1024, 64, form)
            oo = old.attn(qkv, seqs, 16, 1024, 2048, 1024, 64, form)
            same.append(torch.equal(on.view(torch.int16), oo.view(torch.int16)))
            print(f"[vision] vit64 form {form}: new {sha(on)} · old {sha(oo)} · {'bitwise' if same[-1] else 'DIFFER'}")
        ok &= all(same)
    else:
        print("[vision] vit64: no --old, not compared")
    seqs = [300, 1320]
    qkv = (torch.randn(sum(seqs), 6144, device="cuda", generator=g) * 1.5).to(BF)
    eng = new.attn(qkv, seqs, 16, 2048, 4096, 2048, 128, 0).float()
    t32, s16 = ref_attn(qkv, seqs, 16, 128, torch.float32), ref_attn(qkv, seqs, 16, 128, BF)
    er, sr = R.rel(eng, t32)[1], R.rel(s16, t32)[1]
    good = er <= R.BF16_MARGIN * sr
    ok &= good
    print(f"[vision] vit128 (16 × 128, seqs {seqs}) rms rel vs fp32 SDPA: engine {er:.2e} · served bf16 {sr:.2e} "
          f"(× {er / max(sr, 1e-30):.2f}) · {'ok' if good else 'FAIL'}")
    return ok


def check_tower(a):
    m = mod()
    d, tbl = table(a.model)
    gib = m.init(d, tbl, 4096)
    print(f"[vision] tower on GPU · {gib:.2f} GiB (weights + buffers of its own)")
    imgs = [R.normalize(R.synthetic(1540, 1540, 1)), R.normalize(R.synthetic(616, 420, 2))]
    out, off = m.encode(imgs, True)
    taps = dict(m.taps())
    print(f"[vision] images 1540x1540 + 616x420 → {out.shape[0]} output rows (offsets {off})")
    # rope table
    rt, fc = m.rope_table(), R.freqs_cis_real()  # [110, 64, 2] (rows i < 32 by ph at any pw; i ≥ 32 by pw)
    want = torch.cat([fc[:, 0, :32], fc[0, :, 32:]], dim=1)  # (row pos: row-based pairs; col pos: col-based pairs)
    rbit = torch.equal(rt.view(torch.int32), want.contiguous().view(torch.int32))
    nd = int((rt.view(torch.int32) != want.contiguous().view(torch.int32)).sum())
    print(f"[vision] rope table vs precompute_freqs_cis_2d (torch cpu): {'bitwise' if rbit else f'{nd} values differ'}")
    ok = True
    # kernels: every stage on the engine's own input
    sd = R.load_vision_state(a.model)
    names = R.stage_names()
    t16 = R.Tower(sd, "cuda", BF)
    loc16 = t16.local(imgs, taps)
    t32 = R.Tower(sd, "cuda", torch.float32)
    del sd
    loc32 = t32.local(imgs, taps)
    rows = R.stage_gate(taps, loc16, loc32, names)
    del loc32
    key = ("patch", "embed", "block0", "block14", "block29", "pre_mm", "merged", "out")
    worst = (0.0, "")
    for k, er, sr, bit, good in rows:
        worst = max(worst, (er / max(sr, 1e-30), k))
        if k in key or not good:
            print(f"[vision] kernel {k:8s} on the engine's input, rms rel vs fp32 op: engine {er:.2e} · served {sr:.2e} "
                  f"(× {er / max(sr, 1e-30):.2f}) · bitwise vs served {bit * 100:5.1f} % · {'ok' if good else 'FAIL'}")
    kok = all(r[4] for r in rows)
    ok &= kok
    print(f"[vision] kernels: worst engine / served {worst[0]:.2f} ({worst[1]}) · {'OK' if kok else 'FAIL'} "
          f"(≤ {R.BF16_MARGIN}) · served SDPA {t16.sdpa_used}, fp32 SDPA {t32.sdpa_used}")
    # the whole forward
    ref32 = t32.run(imgs)
    del t32
    ref16 = t16.run(imgs)
    del t16
    for k in ("embed", "block0", "block14", "block29", "pre_mm", "merged"):
        print(f"[vision] carried  {k:8s} rms rel vs fp32: engine {R.rel(taps[k], ref32[k])[1]:.2e} · served "
              f"{R.rel(ref16[k], ref32[k])[1]:.2e}")
    er, sr, bar, good = R.end_gate(out, ref32["out"], ref16["out"])
    ok &= good
    print(f"[vision] end (out) rms rel vs fp32: engine {er:.2e} · served {sr:.2e} (× {er / max(sr, 1e-30):.2f}) · "
          f"{'OK' if good else 'FAIL'} (≤ {bar:.2e})")
    del ref16, ref32, loc16
    # batch invariance: the small image alone (another call: also run to run)
    alone, _ = m.encode([imgs[1]], False)
    bat = torch.equal(alone.view(torch.int16), out[off[1]:].view(torch.int16))
    # staging, put_rows
    sg = m.stage(5, 100, 7, 107)
    stg = torch.equal(sg[7:107].view(torch.int16), alone[5:105].view(torch.int16))
    e = torch.randn(300, 3072, device="cuda").to(BF)
    ridx = torch.tensor([3, 50, 299], dtype=torch.int32, device="cuda")
    src = alone[:3].contiguous()
    e1, e2 = e.clone(), e.clone()
    m.put_rows(e1, ridx, src, False)
    m.put_rows(e2, ridx, src, True)
    keep = torch.ones(300, dtype=torch.bool, device="cuda")
    keep[ridx.long()] = False
    hook = (torch.equal(e1[ridx.long()].view(torch.int16), src.view(torch.int16)) and
            bool((e2[ridx.long()] == 0).all()) and torch.equal(e1[keep], e[keep]) and torch.equal(e2[keep], e[keep]))
    ok &= bat and stg and hook
    print(f"[vision] small image alone bitwise its rows in the two-image call {bat} · staging {stg} · put_rows {hook}")
    m.close()
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["build", "check", "split"])
    ap.add_argument("--model", default="/models")
    ap.add_argument("--old", default="", help="a folder with another revision's kernels/vision/vit.{h,cu}")
    a = ap.parse_args()
    if a.what == "build":
        mod()
        vit_mod("new")
        if a.old:
            vit_mod("old", os.path.abspath(a.old))
        print("[vision] built")
        sys.exit(0)
    if a.what == "split":
        ok = check_split(a)
        print(f"[vision] split {'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)
    ok = check_vit(a)
    ok &= check_tower(a)
    print(f"[vision] {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)
