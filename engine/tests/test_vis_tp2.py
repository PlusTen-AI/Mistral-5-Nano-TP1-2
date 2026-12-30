#!/usr/bin/env python3
"""test_vis_tp2.py — P4818 vis_csplit (the vision tower split by columns over the two ranks, model/vision.h) in the
engine at TP2, against the whole tower (P4818 off's form) in the same run; one load:
  tools/tp2.sh <tree> python3 engine/tests/test_vis_tp2.py --model /models   (tp2.sh adds --rank / --head-ip)
  1. both ranks: the engine with P4818 on at load (the table: this tree's tools/tensor_table.py --world 2, made here);
     per image (synthetic pictures normalized as mistral_common does; default 448×224, 1008×1008 ≈ 1 MP, 1540×1540 the
     largest) a warm encode, then --reps timed encodes (vision_encode: the call's wall, the stream synchronized) —
     rank 0's median is the "after" number — and one encode with the stage profile (Vision::set_prof: rank 0's GPU ms
     a stage; the split's o / mlp / rms stages hold the gathers' waits); rank 0 keeps the output rows
  2. both ranks close the engine; rank 0 alone builds the whole tower as P4818 off builds it at TP2 (Weights rank 0
     of 2 over the same table, the d0 rows read whole; its own stream) and runs the same images: its median ms is the
     "before" number (rank 0's tower at TP2 today: nothing on rank 1, no gathers), and its output rows must be the split
     tower's bit for bit — the rows the prompt step takes (staging → put_rows on rank 0, zeros on rank 1: unchanged
     code), so the greedy tokens of an image prompt are the same by construction (not decoded here)
Exit status 0 when every image's rows are bitwise. Rank 1's lines (its ms) are in its log."""
import argparse
import hashlib
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "server"), os.path.join(ROOT, "tools"), os.path.join(ROOT, "tools", "ref")]
import model as M  # noqa: E402
import names  # noqa: E402
import ext  # noqa: E402
import torch  # noqa: E402
import m5n_vision_ref as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/models")
ap.add_argument("--table", default="/tmp/m5n-vis-table.tsv", help="written here from tools/tensor_table.py --world 2")
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", default=os.environ.get(names.env("HEAD_IP"), ""))
ap.add_argument("--port", type=int, default=29617)
ap.add_argument("--sizes", default="448x224,1008x1008,1540x1540", help="W x H, each a multiple of 28, ≤ 1540")
ap.add_argument("--reps", type=int, default=5)
a = ap.parse_args()
a.world, a.links = ext.run_world()
R0 = a.rank == 0
if a.world != 2:
    raise SystemExit("[vis] TP2 only (tools/tp2.sh)")


def say(*x):
    print(*x, flush=True)


def sha(t):
    return hashlib.sha256(t.contiguous().view(torch.int16).cpu().numpy().tobytes()).hexdigest()[:16]


def timed(f, pix, n):
    f(pix)  # (warm)
    ms = []
    for _ in range(n):
        t0 = time.perf_counter()
        f(pix)
        ms.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ms), min(ms), max(ms)


subprocess.run([sys.executable, os.path.join(ROOT, "tools", "tensor_table.py"), a.model, a.table, "--world", "2"],
               check=True, stdout=subprocess.DEVNULL)
SIZES = [tuple(int(v) for v in s.split("x")) for s in a.sizes.split(",")]
IMGS = {s: R.normalize(R.synthetic(s[0], s[1], 3 + i)) for i, s in enumerate(SIZES)}
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.patch("vis_csplit", True)  # (P4818: read when the tower is built, at load)
E.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, 1, 16384, 8192, 64, False, False,
                    world=a.world, links=a.links))
ext.after_init(E, M, draft=False)
if E.vision_split() != 2:
    raise SystemExit(f"[vis] rank {a.rank}: the engine's tower is not the column split (form {E.vision_split()})")
say(f"[vis] rank {a.rank}: P4818 on · vit_turns {E.patch_on('vit_turns')} · column half of every layer"
    + (" + merger + adapter" if R0 else ""))
split = {}
for s in SIZES:
    pix = IMGS[s]
    med, lo, hi = timed(E.vision_encode, pix, a.reps)
    out = E.vision_out().cpu() if R0 else None
    E.vision_prof(True)
    E.vision_encode(pix)
    prof = E.vision_prof_ms()
    E.vision_prof(False)
    split[s] = (med, lo, hi, out, prof)
    say(f"[vis] rank {a.rank} split {s[0]}x{s[1]} ({s[0] // 14 * (s[1] // 14):,} patches): encode median {med:.1f} ms "
        f"(min {lo:.1f}, max {hi:.1f}; {a.reps} reps)" + (f" · out {tuple(out.shape)} {sha(out)}" if R0 else ""))
    say(f"[vis] rank {a.rank}   stages (GPU ms, one encode): " + " · ".join(f"{n} {ms:.1f}" for n, ms in prof)
        + f" · sum {sum(ms for _, ms in prof):.1f}")
E.close()
if not R0:
    say("[vis] rank 1 done")
    sys.exit(0)

# ---- rank 0 alone: the whole tower as P4818 off builds it at TP2 ------------------------------------------------------
E.patch("vis_csplit", False)
gib = E.vision_ref_init(a.model, a.table, 8192, 2)
say(f"[vis] whole tower (P4818 off's form: rank 0 of 2, the d0 rows read whole) · {gib:.2f} GiB")
bad = 0
rows = []
for s in SIZES:
    pix = IMGS[s]
    med, lo, hi = timed(E.vision_ref_encode, pix, a.reps)
    out = E.vision_ref_out().cpu()
    sm, _, _, so, _ = split[s]
    same = out.shape == so.shape and torch.equal(out.view(torch.int16), so.view(torch.int16))
    bad += not same
    rows.append((s, med, sm, same))
    say(f"[vis] whole {s[0]}x{s[1]}: encode median {med:.1f} ms (min {lo:.1f}, max {hi:.1f}) · out {tuple(out.shape)} "
        f"{sha(out)} · split rows {'bitwise' if same else 'DIFFER'}")
E.vision_ref_close()
say("[vis] rank 0 tower ms, whole (before) → split (after):")
for s, w, sp, same in rows:
    say(f"[vis]   {s[0]}x{s[1]}: {w:.1f} → {sp:.1f} ms ({sp - w:+.1f}, × {sp / w:.2f}) · rows {'=' if same else 'DIFFER'}")
say(f"[vis] {'PASS' if not bad else 'FAIL'}: {len(rows) - bad} / {len(rows)} images' rows bitwise")
sys.exit(1 if bad else 0)
