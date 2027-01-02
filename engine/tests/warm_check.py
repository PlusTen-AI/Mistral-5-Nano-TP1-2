#!/usr/bin/env python3
"""warm_check.py — a prompt read cold in the server's form and the same prompt read warm from its prompt-end checkpoint
(restore + the rows past it) give the same bits; so do the other step forms of the same tokens (lanes ≥ 1,024 rows,
eager < 1,024, the decode path ≤ 64). GPU, one load; world 2 (tools/tp2.sh: both ranks make the same calls, rank 0
compares and prints). Flash's engine/tests/warm_check.py (2027-01-01 m5f-warm: P4861 / P4887 gdp_owo ran only in
lanes plans with SP — a prompt row's bits depended on its step form) in Nano's server form before last_ckpts (1.2.29:
a lone prompt's last piece is one LAST step saving its points inside it): a cold prompt is the 8,192 chunk, a fill to
the prompt-end point (CKPT_ALIGN) saved there, then the rows past it.
Groups that must hash the same (last-row logits):
  4129  lanes one step · 4096 + 33 (decode path)
  9120  cold (8192 + eager 896, saved at 9088, + 32) · warm (restore 9088 + 32) · lanes 7168 + 1952 · 8192 + eager 928
  9221  cold (8192 + 1024 lanes, saved at 9216, + 5) · warm (restore 9216 + 5) · lanes 7168 + 2053
  tools/tp2.sh warm python3 engine/tests/warm_check.py --model /models --table /work/cache/table.tsv
"""
import argparse
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "server"), os.path.join(ROOT, "tools")]
import ext  # noqa: E402
import iface  # noqa: E402
import model as M  # noqa: E402
import names  # noqa: E402
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/models")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--prompts", default="engine/tests/prof_prompts.json:doc_long", help="doc_long's ids (ext.doc_tokens)")
ap.add_argument("--rank", type=int, default=0)
ap.add_argument("--head-ip", default=os.environ.get(names.env("HEAD_IP"), ""))
ap.add_argument("--port", type=int, default=29613)
a = ap.parse_args()
a.world, a.links = ext.run_world()
if a.world > 1 and not a.head_ip:
    raise SystemExit(f"no head address: --head-ip or {names.env('HEAD_IP')} (tools/tp2.sh passes it)")
if a.world != 2 and a.table == ap.get_default("table"):
    a.table = ext.rank_table(a.model, a.rank, a.world, "warm")
R0 = a.rank == 0
CH, AL = 8192, M.CKPT_ALIGN


def say(*x):
    if R0:
        print(*x, flush=True)


d = ext.doc_tokens(a.prompts)
CTX, S = 16384, 2
LR = max(S * (1 + M.DRAFTS), 64)
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, S, CTX, CH, LR, pool=True, world=a.world,
                    links=a.links))
ext.after_init(E, M)
POOL_GIB = round((S * E.kv_need(CTX) + 8 * E.ckpt_need(CTX)) * 1.25 * 2 / 1024 + 0.25, 2)
E.kv_pool_init(6.0, POOL_GIB, False)
E.ckpt_init(8)
say(f"[warm] world {a.world} · KV pool {POOL_GIB:g} GiB · ctx {CTX} · gdp_owo {'on' if E.patch_on('gdp_owo') else 'off'}")


def tok(i, n):
    r = (1999 * (i + 1)) % len(d)
    rot = d[r:] + d[:r]
    return (rot * (n // len(rot) + 1))[:n]


def sha(x):
    return hashlib.sha256(x.contiguous().view(torch.int32).numpy().tobytes()).hexdigest()[:12]


def fill(P, sl, s0, e):
    ids, pos = list(P[s0:e]), list(range(s0, e))
    E.fill(iface.PROMPT, ids, pos, [sl], [0, len(ids)], [P[e]])


def last(P, sl, s0):
    ids, pos = list(P[s0:]), list(range(s0, len(P)))
    return E.step(iface.LAST, ids, pos, [sl], [0, len(ids)], False, []).cpu()[0]


def read(P, sl, cuts, save=None):
    """P read as steps [0, c0), [c0, c1), … (PROMPT fills, the last one LAST); save: (buffer, position) — the checkpoint
    saved after the fill ending there"""
    E.reset(sl)
    s0 = 0
    for c in cuts:
        fill(P, sl, s0, c)
        if save and c == save[1]:
            E.ckpt_save(sl, save[0])
        s0 = c
    return last(P, sl, s0)


bad = []
P0, P1 = tok(0, 9221), tok(1, 9221)
for name, P, forms in (
    ("4129", P0[:4129], [("lanes one", [], None), ("4096 + dec 33", [4096], None)]),
    ("9120", P0[:9120], [("cold 8192 + eager 896 (saved 9088) + 32", [8192, 9088], (0, 9088)), ("warm", "warm", (0, 9088)),
                         ("lanes 7168 + 1952", [7168], None), ("8192 + eager 928", [8192], None)]),
    ("9221", P1[:9221], [("cold 8192 + lanes 1024 (saved 9216) + 5", [8192, 9216], (1, 9216)), ("warm", "warm", (1, 9216)),
                         ("lanes 7168 + 2053", [7168], None)]),
):
    hs = []
    for fn, cuts, save in forms:
        if cuts == "warm":
            q = E.ckpt_restore(0, save[0])
            if q != save[1]:
                raise SystemExit(f"[warm] restore {save[0]}: {q}, want {save[1]}")
            lg = last(P, 0, q)
        else:
            lg = read(P, 0, cuts, save)
        hs.append((fn, sha(lg)))
    eq = len({h for _, h in hs}) == 1
    if not eq:
        bad.append(name)
    say(f"[warm] {name}: {' · '.join(f'{fn} {h}' for fn, h in hs)} → {'ALL SAME' if eq else 'DIFFERENT'}")
say(f"[warm] world {a.world} · {'ALL IDENTICAL (cold = warm = every step form, bitwise)' if not bad else 'DIFFERENT: ' + ','.join(bad)}")
E.close()
sys.exit(1 if bad and R0 else 0)
