#!/usr/bin/env python3
"""test_dfl2.py — Mistral 5 Nano's second drafter (patch 3301 dflash2: tlwu/NemoChonk-Nano-95B-A7B-DFlash2 on the common
core/drafter.h, model/dflash.{h,cc}, model/dfl_pick.cc) inside the engine at world 1 (one GPU; the target's real taps —
its DSA blocks' attention-norm reads and the final readout, written by the program's dfl.tap / draft.ctx ops) against
the answer key tools/ref/dfl2_ref.py (SpecForge DFlash2DraftModel's forward with the engine's 4-bit weights and rounding
points). Muse Glimmer 1.5's unit's checks (models/muse-glimmer-1.5/engine/tests/test_dfl2.py 1.), on the engine instead of
a bare library binding. One run:
  XX_WORLD=1 tools/agent.sh <name> --gpu python3 engine/tests/test_dfl2.py [--model /models] [--draft /draft]
                                                       [--table T] [--build]
  0. config.json == the built shape (the reference's check; the engine's load checked it too); the 4-bit form: the
     engine's quantized bytes (binding dfl_q4 = model/dflash.cc q4_source) == the reference's q4 (lin_make_nvfp4's
     rule) bitwise — codes, scales and the group's global scale — for fc, layer 0's q, layer 2's up (its gate ‖ up
     group), layer 4's k (the context K group)
  1. B 1, greedy, two prompts (doc_long, 2600 tokens — past the 2176-row ring: the window bound and the ring's wrap —
     and 900): each prompt filled (fill PROMPT, then LAST), its tap rows read (dfl_taps) and given to the reference's
     context; the first drafts (spec_begin, dfl_force 1: DFlash-2) vs the reference block at the same anchor: the
     final-norm rows (relative error ≤ max(3 × the reference's own spread — bf16 P vs fp32 softmax —, 1e-2)), the
     merged top 32 (as a set; a difference only between ids within the logit error of the 32nd), S on the engine's
     candidates, every draft == the reference's walk teacher-forced on the engine's drafts (or at a near-tie: within 2 ×
     the max |ΔS| + a bf16 ulp), the engine's drafts == the greedy walk of its own S (exact)
  2. B 2: one round of both slots (spec_round, DFlash-2): the verify step's tap rows into the reference's contexts (every
     verify row: a rejected one is rewritten by the next block), then the same checks on the B 2 draft call
Exit 1 on any failure."""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "tools", "ref"), os.path.join(ROOT, "tools"), os.path.join(ROOT, "server")]
import names  # noqa: E402

_pk = names.env("PATCHES")  # (the engine and server/model.py read the second drafter's switch here)
os.environ[_pk] = ",".join(x for x in (os.environ.get(_pk, ""), "+dflash2") if x)

import torch  # noqa: E402

import ext  # noqa: E402
import iface  # noqa: E402
import model as M  # noqa: E402
import dfl2_ref as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/models")
ap.add_argument("--draft", default="/draft")
ap.add_argument("--table", default="/tmp/m5n-df2-table1.tsv")
ap.add_argument("--prompts", default=os.path.join(ROOT, "engine", "tests", "prof_prompts.json"))
ap.add_argument("--ctx", default="2600,900")
ap.add_argument("--build", action="store_true", help="compile the engine module only (no GPU work)")
a = ap.parse_args()
bad = []


def say(name, ok, msg):
    print(f"[dfl2] {'ok  ' if ok else 'FAIL'} {name}: {msg}", flush=True)
    if not ok:
        bad.append(name)


def rel(x, y):
    x, y = x.float(), y.float()
    return float((x - y).norm() / y.norm().clamp_min(1e-30))


t0 = time.time()
E = ext.load("engine", ext.engine_sources(), log="/tmp/m5n-df2-build.log", ldflags=ext.ENGINE_LDFLAGS)
if a.build:
    print(f"[dfl2] build ok · {time.time() - t0:.0f} s")
    sys.exit(0)
FILE = os.path.join(a.draft, "model.safetensors")
torch.backends.cuda.matmul.allow_tf32 = False

# ---- 0. config and the 4-bit form ---------------------------------------------------------------------------------
cc = R.cfg_check(a.draft)
say("config", not cc, "; ".join(cc) or "config.json == the built shape (causal, top 32, readout taps 5 21 39 57 72)")
if not os.path.exists(a.table):
    import subprocess
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "tensor_table.py"), a.model, a.table, "--world", "1"],
                   check=True, stdout=subprocess.DEVNULL)
from safetensors import safe_open  # noqa: E402
with safe_open(FILE, "pt", device="cuda") as f:
    raw = {k: f.get_tensor(k) for k in f.keys()}
for name in ("fc.weight", "layers.0.self_attn.q_proj.weight", "layers.2.mlp.up_proj.weight",
             "layers.4.self_attn.k_proj.weight"):
    c, s, g = E.dfl_q4(FILE, name)
    grp = R.group_of(name)
    G = R.gscale([raw[k] for k in raw if R.group_of(k) == grp])
    rc, rs = R.q4(raw[name], G)
    ok = (torch.equal(c, rc.cpu()) and torch.equal(s, rs.cpu()) and
          torch.tensor(g, dtype=torch.float32).view(torch.int32) == G.view(torch.int32))
    sub = int(((rs.view(torch.float8_e4m3fn).float() > 0) & (rs.view(torch.float8_e4m3fn).float() < 2 ** -6)).sum())
    say(f"q4 {name}", bool(ok), f"codes {tuple(c.shape)} scales {tuple(s.shape)} g {g:.6g} (group {grp}; "
        f"{sub} subnormal scales) — the engine's bytes {'==' if ok else '!='} the reference's")

# ---- the engine (world 1) and the reference ---------------------------------------------------------------------------
CTXS = [int(x) for x in a.ctx.split(",")]
E.init(ext.init_cfg(M, a.model, a.table, 0, "", 29611, len(CTXS), max(CTXS) + 512, 4096, 64, True, False, world=1))
E.draft_init(M.DRAFTER, M.draft_args(None))
if not E.dfl_both():
    say("load", False, "the engine runs without the second drafter (files / patch)")
    sys.exit(1)
E.dfl_force(1)  # (every draft call DFlash-2)
W, fmt, G = R.load(FILE, muse=True)
del raw
Wt = R.Weights(W)
emb_head = {}
for fn in sorted(os.listdir(a.model)):
    if fn.endswith(".safetensors"):
        with safe_open(os.path.join(a.model, fn), "pt", device="cuda") as f:
            for k in ("tok_embeddings.weight", "output.weight"):
                if k in f.keys():
                    emb_head[k] = f.get_tensor(k)
embed = emb_head["tok_embeddings.weight"]
hw = emb_head.pop("output.weight")
hc, hs = R.q4(hw, R.gscale([hw]))  # (the MTP's draft head copy: lin_make_nvfp4 of the whole head at world 1)
head = R.dequant(hc, hs, R.gscale([hw]).cuda())
del hw, hc, hs
ref = R.Draft(Wt, embed, head, pv_bf16=True, muse=True)
ref32 = R.Draft(Wt, embed, head, pv_bf16=False, muse=True)  # (the spread: fp32 softmax)


def check(tag, B, slots, anchors, lasts, dbg, drafts):
    """the B sequences of the last draft call vs the reference at the same anchors"""
    for b in range(B):
        sl, P, last = slots[b], anchors[b], lasts[b]
        Hh, Hh32 = ref.block(sl, P, last), ref32.block(sl, P, last)
        rows = slice(16 * b, 16 * b + 16)
        h = dbg["h"][rows].float()
        r, sp = rel(h, Hh), rel(Hh32, Hh)
        bar = max(3 * sp, 1e-2)
        say(f"{tag} b{b} final rows", r <= bar, f"rel {r:.2e} (reference spread {sp:.2e}, bar {bar:.2e})")
        ids = dbg["ids"][16 * b + 1:16 * b + 16].long()
        own = ref.select(Hh, last)  # the reference's own candidates
        mine = ref.select(Hh, last, ids=ids, teacher=drafts[b])
        # candidates as sets: a difference only between ids within the logit error of the 32nd
        du = float((mine["u"] - dbg["x"][16 * b + 1:16 * b + 16]).abs().max())
        nd, worst = 0, 0.0
        for t in range(R.D.ND):
            se, sr = set(ids[t].tolist()), set(own["ids"][t].tolist())
            diff = se ^ sr
            nd += len(diff) // 2
            if diff:
                u32 = float(own["u"][t, -1])
                for i in diff:
                    worst = max(worst, abs(float(own["uall"][t, i]) - u32))
        say(f"{tag} b{b} candidates", worst <= 2 * du + 0.0625,
            f"top-32 sets differ by {nd} ids over 15 rows (largest gap to the 32nd value {worst:.3g}; unary max |Δ| {du:.3g})")
        S = dbg["S"][15 * b:15 * b + 15]
        dS = float((mine["S"] - S).abs().max())
        tol = 2 * dS + 2 ** -7 * float(S.abs().max())
        dr = drafts[b]
        mism = []
        for t in range(R.D.ND):
            if dr[t] != mine["drafts"][t]:
                p = 0 if t == 0 else int((ids[t - 1] == dr[t - 1]).nonzero().flatten()[0])
                row = mine["S"][t, p]
                ce = int((ids[t] == dr[t]).nonzero().flatten()[0])
                mism.append((t, float(row.max() - row[ce])))
        ok = all(g <= tol for _, g in mism)
        say(f"{tag} b{b} drafts", ok, f"15 drafts, {len(mism)} off the reference's teacher-forced walk"
            + (f" (gaps {', '.join(f't{t} {g:.3g}' for t, g in mism)}; tol {tol:.3g})" if mism else "") + f"; S max |Δ| {dS:.3g}")
        # the engine's drafts == the greedy walk of its own S (ties: the lower id)
        p, walk = 0, []
        for t in range(R.D.ND):
            c = R.pick(S[t, p], ids[t])
            walk.append(int(ids[t, c]))
            p = c
        say(f"{tag} b{b} own walk", walk == list(dr), "the engine's drafts == the greedy walk of its own S"
            if walk == list(dr) else f"{walk} vs {list(dr)}")


# ---- 1. B 1: each prompt's first drafts ----------------------------------------------------------------------------
d, = ext.prompts(a.prompts, ("doc_long",))
lasts, anchors = {}, {}
for sl, n in enumerate(CTXS):
    off = 977 * (sl + 1)
    ids = ((d * (n // len(d) + 3))[off:off + n])
    E.fill(iface.PROMPT, ids[:-1], list(range(n - 1)), [sl], [0, n - 1], [ids[-1]])
    tf = E.dfl_taps(n - 1)
    E.step(iface.LAST, [ids[-1]], [n - 1], [sl], [0, 1], False, [], [])
    tl = E.dfl_taps(1)
    taps = torch.cat([tf, tl])
    for r in (ref, ref32):
        r.ctx(sl, taps, list(range(n)))
    tok = E.spec_begin(sl, 0.0, 1, 0)
    lasts[sl], anchors[sl] = tok, n
    check(f"B1 ctx {n}", 1, [sl], [n], [tok], E.dfl_dbg(1), [E.spec_drafts(sl)])

# ---- 2. B 2: one round of both, then the B 2 draft call ---------------------------------------------------------------
pre = {sl: (E.spec_pos(sl), lasts[sl], list(E.spec_drafts(sl))) for sl in range(len(CTXS))}
out = E.spec_round(list(range(len(CTXS))), True, [])
ver = list(E.spec_verified())
Mv = sum(1 + v for v in ver)
taps = E.dfl_taps(Mv)
row = 0
for b, sl in enumerate(range(len(CTXS))):
    P0, last0, dr0 = pre[sl]
    n = 1 + ver[b]
    for r in (ref, ref32):
        r.ctx(sl, taps[row:row + n], list(range(P0, P0 + n)))
    row += n
    lasts[sl], anchors[sl] = out[b][-1], E.spec_pos(sl)
    say(f"B2 round b{b}", anchors[sl] == P0 + len(out[b]) and list(out[b][:-1]) == dr0[:len(out[b]) - 1],
        f"{ver[b]} drafts verified, {len(out[b])} tokens (anchor {P0} → {anchors[sl]})")
sls = list(range(len(CTXS)))
check("B2", len(sls), sls, [anchors[s] for s in sls], [lasts[s] for s in sls], E.dfl_dbg(len(sls)),
      [E.spec_drafts(s) for s in sls])

print(f"[dfl2] {'PASS' if not bad else 'FAIL ' + ', '.join(bad)} · {time.time() - t0:.0f} s", flush=True)
sys.exit(1 if bad else 0)
