#!/usr/bin/env python3
"""test_tree_eng.py — P813 spec_tree on the real engine (model/tree.cc), bitwise against chains; one load, world 1 or 2:
  M5N_WORLD=1 tools/agent.sh <tree> --gpu python3 engine/tests/test_tree_eng.py --model /models --table T --rank 0
  tools/tp2.sh <tree> python3 engine/tests/test_tree_eng.py --model /models --table T   (TP2: tp2.sh adds --rank / --head-ip)
At each prefill point (dense lists below 2,048 tokens; scored lists; the prefix-levels path from 12,288 local tokens; the
points sit 5 tokens before a 256-token page so the rows cross a page — TP2: a moved row changes rank):
  1. rows   one tree verify step (a 6-row spine, side rows under the root, the spine and a side node — a node with two
            side children, chains of one to three rows, a side path whose depth crosses the page) — every row's logits
            == the last row of a chain verify of its path, bitwise (GDP's virtual sequences, the DSA selection over the
            row's own path; TP2: each row's tokens on the ranks of the chain's, model/tree.cc tree_index)
  2. commit for kept paths (a spine prefix, a side path, a deep side path): the tree step + tree_commit, then a chain
            verify of three rows after it == the chain verify of the path + commit, then the same three rows, bitwise
            (the side chain's records, the KV rows / index keys moved, the history) — the slot restored between arms
            from a P146 checkpoint of the point
Exit status 0 when every check passes. No timing."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "server"), os.path.join(ROOT, "tools")]
import iface  # noqa: E402
import model as M  # noqa: E402
import names  # noqa: E402
import ext  # noqa: E402
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/models")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--prompts", default="engine/tests/prof_prompts.json")
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", default=os.environ.get(names.env("HEAD_IP"), ""))
ap.add_argument("--port", type=int, default=29613)
ap.add_argument("--points", default="1029,2555,24571", help="prefill positions p0 (each 5 before a 256 page)")
a = ap.parse_args()
a.world, a.links = ext.run_world()
R0 = a.rank == 0


def say(*x):
    if R0:
        print(*x, flush=True)


CH = 8192
PTS = [int(x) for x in a.points.split(",")]
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, 2, max(PTS) + CH + 256, CH, 64,
                    True, False, world=a.world, links=a.links))
ext.after_init(E, M)
E.patch("spec_tree", True)
E.ckpt_init(2)
doc, = ext.prompts(a.prompts, ("doc_long",))
toks = (doc * (max(PTS) // len(doc) + 3))
bad = 0


def chk(name, x, y):
    global bad
    same = x.shape == y.shape and torch.equal(x.view(torch.int32), y.view(torch.int32))
    if not same:
        bad += 1
        d = (x - y).abs().max().item() if x.shape == y.shape else float("nan")
        say(f"[tree] FAIL {name}: {tuple(x.shape)} vs {tuple(y.shape)} · max |Δ| {d:.3g}")
    return same


for p0 in PTS:
    E.reset(0)
    ids = toks[:p0]
    for c0 in range(0, p0, CH):
        k = min(CH, p0 - c0)
        if c0 + k < p0:
            E.fill(iface.PROMPT, ids[c0:c0 + k], list(range(c0, c0 + k)), [0], [0, k], [ids[c0 + k]])
        else:
            E.step(iface.LAST, ids[c0:c0 + k], list(range(c0, c0 + k)), [0], [0, k], False, [])
    if not E.ckpt_save(0, 0):
        raise SystemExit(f"[tree] p0 {p0}: ckpt_save failed (P146 prefix_ckpt)")
    T = toks[p0:p0 + 40]
    # rows: 0 root (last), 1 … 6 spine (T[1 …]); side: 7 a (root), 8 b (a), 9 c (spine 2), 10 i (c), 11 k (i), 12 e
    # (spine 4), 13 f (e), 14 g (f), 15 h (e: e's second side child — a chain under a side node); parents before
    # children as core/tree.h lays them out. At 2555 / 24571 depths 0 … 4 sit on one 256-token page, 5 … on the next: at
    # TP2 a side row goes to its depth's rank (model/tree.cc tree_index) — a / b / c / i a page further on, k past i on
    # the other rank's next page (holes between)
    tok = [T[0]] + T[1:7] + [T[20], T[21], T[22], T[23], T[24], T[25], T[26], T[27], T[28]]
    par = [-1, 0, 1, 2, 3, 4, 5, 0, 7, 2, 9, 10, 4, 12, 13, 12]
    dep = [0] * len(par)
    for r in range(1, len(par)):
        dep[r] = dep[par[r]] + 1
    pos = [p0 + d for d in dep]
    n = len(tok)
    L = E.tree_verify(tok, pos, [0], [0, n], par).clone()

    def path(r):
        out = []
        while r >= 0:
            out.append(r)
            r = par[r]
        return out[::-1]
    ok = 0
    for r in range(n):
        pr = path(r)
        ref = E.verify([tok[i] for i in pr], [p0 + j for j in range(len(pr))], [0], [0, len(pr)])
        ok += chk(f"p0 {p0} row {r} (path {pr})", L[r], ref[len(pr) - 1])
    say(f"[tree] p0 {p0}: rows {ok}/{n} bitwise the chain verify of their paths")
    # commit: kept paths — a spine prefix, a side path, a deep side path (through h: the second chain under e)
    nxt = T[30:33]
    for kp in ([0, 1, 2], [0, 1, 2, 9, 10, 11], [0, 1, 2, 3, 4, 12, 15], [0, 7, 8]):
        k = len(kp)
        E.ckpt_restore(0, 0)
        E.tree_verify(tok, pos, [0], [0, n], par)
        E.tree_commit([0], [kp])
        hist = E.history(0)
        a1 = E.verify(nxt, [p0 + k + j for j in range(3)], [0], [0, 3]).clone()
        E.ckpt_restore(0, 0)
        E.verify([tok[i] for i in kp], [p0 + j for j in range(k)], [0], [0, k])
        E.commit([0], [k])
        a2 = E.verify(nxt, [p0 + k + j for j in range(3)], [0], [0, 3])
        okc = chk(f"p0 {p0} commit {kp}", a1, a2) and hist == p0 + k
        if hist != p0 + k:
            say(f"[tree] FAIL p0 {p0} commit {kp}: history {hist} (want {p0 + k})")
        say(f"[tree] p0 {p0}: commit of path {kp} {'bitwise the chain commit' if okc else 'DIFFERENT'}")
E.close()
say(f"[tree] {'OK' if not bad else f'{bad} FAILED'}")
sys.exit(1 if bad else 0)
