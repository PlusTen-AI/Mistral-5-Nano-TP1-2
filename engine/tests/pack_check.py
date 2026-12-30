#!/usr/bin/env python3
"""pack_check.py — docs/iface.md §1.3 for server.prefill_pack on this engine (a prompt row gets the bits it gets in a step
of its own sequence alone, whatever rows and sequences share the step and wherever the prompt's pieces are cut at the
CKPT_ALIGN grid, 64), and server.checkpoint_resend (the binding's last_save / last_load: a resent prompt's first token,
drafts and caches = the cold read's). GPU, one load, world 2 or 1 (rank 0 compares and prints). Mistral 5 Flash's
pack_check form.
  tools/tp2.sh <tree> python3 engine/tests/pack_check.py --model /models --table /work/cache/table.tsv
  M5N_WORLD=1 tools/agent.sh <tree> --gpu python3 engine/tests/pack_check.py --model /models --rank 0

Six prompts (prof_prompts.json doc_long's tokens rotated per prompt, repeated to the length) in six slots, read twice:
  alone   as the server reads a prompt by itself: fills of server.chunk rows up to P146's prompt-end point (len − 1 down to
          64; none below 64), then the LAST step of the rest; spec_begin (greedy, its drafts at once)
  packed  the server's packed calls (scheduler._pack): ONE LAST step of a, b, c, d (43 / 50 / 50 / 256 rows: sparkDash's
          decode prompts, and d at PACK_MAX_POS itself — positions 0 … 255, every key on rank 0 at TP2); f's first 4,096
          rows a fill alone, then ONE fill of e's [0, 640) and f's [4096, 4736), then ONE LAST step of e's and f's rest —
          each LAST's sequences spec_begin without drafts, then ONE spec_draft
After each reading ONE decode step of all six slots (each its first token at its length: every cache row a prompt wrote
is read). Compared bitwise, per prompt: the last row's logits, the first token, the greedy drafts, the decode step's
logits — a–d must match (server/model.py PACK_MAX_POS: the prompts the server packs); e and f lie past it (TP2: a step of
several sequences attends them by the DSA position split, a lone one by P4820's row split) and are printed only.
Then the resend, for each drafter loaded (the MTP — the chooser's start —, and P3301's DFlash-2 forced: its first drafts
from the restored rings): a and f read alone again, last_save right after the LAST step, spec_begin, three decode steps
(the slot past its prompt), last_load → the logit row, first token, drafts and the next decode step's logits = the cold
read's. Exit 1 on any difference (rank 0)."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "server"), os.path.join(ROOT, "tools")]
import ext  # noqa: E402
import iface  # noqa: E402
import model as M  # noqa: E402
import names  # noqa: E402
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/models")
ap.add_argument("--table", default="/work/cache/table.tsv", help="world ≠ 2, left at this default: this rank's table")
ap.add_argument("--prompts", default="engine/tests/prof_prompts.json:doc_long", help="doc_long's ids (ext.doc_tokens)")
ap.add_argument("--rank", type=int, default=0)
ap.add_argument("--head-ip", default=os.environ.get(names.env("HEAD_IP"), ""))
ap.add_argument("--port", type=int, default=29613)
a = ap.parse_args()
a.world, a.links = ext.run_world()
if a.world > 1 and not a.head_ip:
    raise SystemExit(f"no head address: --head-ip or {names.env('HEAD_IP')} (tools/tp2.sh passes it)")
if a.world != 2 and a.table == ap.get_default("table"):
    a.table = ext.rank_table(a.model, a.rank, a.world, "pack")
R0 = a.rank == 0
CH, AL = 8192, M.CKPT_ALIGN  # server.chunk, the cut grid
LENS = {"a": 43, "b": 50, "c": 50, "d": M.PACK_MAX_POS, "e": 700, "f": 4800}
NAMES = list(LENS)
SLOT = {n: i for i, n in enumerate(NAMES)}


def say(*x):
    if R0:
        print(*x, flush=True)


d = ext.doc_tokens(a.prompts)
P = {}
for i, n in enumerate(NAMES):
    r = (997 * (i + 1)) % len(d)
    rot = d[r:] + d[:r]
    P[n] = (rot * (LENS[n] // len(rot) + 1))[:LENS[n]]
CTX = 8192
S = len(NAMES)
LR = max(S * (1 + M.DRAFTS), 64)
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, S, CTX, CH, LR, pool=True, world=a.world,
                    links=a.links))
ext.after_init(E, M)
POOL_GIB = round((S * E.kv_need(CTX) + 8 * E.ckpt_need(CTX)) * 1.25 * 2 / 1024 + 0.25, 2)
E.kv_pool_init(6.0, POOL_GIB, False)
E.ckpt_init(8)
BOTH = E.dfl_both()
say(f"[pack] world {a.world} · KV pool {POOL_GIB:g} GiB · {S} slots · ctx {CTX} · drafters: MTP"
    f"{' + DFlash-2' if BOTH else ' only (DFlash-2 not loaded: its resend arm skipped)'}")


def fill(pieces):
    """one fill (kind PROMPT) of the pieces [(name, start, end)], each sequence's rows consecutive"""
    ids, pos, sl, ss, nx = [], [], [], [0], []
    for n, s, e in pieces:
        ids += P[n][s:e]
        pos += list(range(s, e))
        sl.append(SLOT[n])
        ss.append(len(ids))
        nx.append(P[n][e])
    E.fill(iface.PROMPT, ids, pos, sl, ss, nx)


def last(pieces):
    """one LAST step of the pieces (each ends its prompt) → each sequence's last-row logits (cpu)"""
    ids, pos, sl, ss = [], [], [], [0]
    for n, s, e in pieces:
        assert e == LENS[n]
        ids += P[n][s:e]
        pos += list(range(s, e))
        sl.append(SLOT[n])
        ss.append(len(ids))
    return E.step(iface.LAST, ids, pos, sl, ss, False, []).cpu()


def begin(names_, alone):
    """spec_begin of each (greedy) from its logit row of the last step → {name: (first token, drafts)}; alone: its
    drafts at once, else none and one spec_draft over them (the server's packed form)"""
    out = {}
    for j, n in enumerate(names_):
        out[n] = E.spec_begin(SLOT[n], 0.0, 1 + SLOT[n], j, 0, 1.0, 0.0, 1.0, 0.0, 0.0, alone)
    if not alone:
        E.spec_draft([SLOT[n] for n in names_])
    return {n: (t, list(E.spec_drafts(SLOT[n]))) for n, t in out.items()}


def decode(first, names_=NAMES):
    """one decode step of the slots, each its first token at its history → {name: logits row (cpu)}"""
    pos = [E.history(SLOT[n]) for n in names_]
    lg = E.step(iface.DECODE, [first[n] for n in names_], pos, [SLOT[n] for n in names_],
                list(range(len(names_) + 1)), True, []).cpu()
    return {n: lg[i] for i, n in enumerate(names_)}


def cut(n):
    """P146's prompt-end point (len − 1 down to the grid; 0: none)"""
    q = LENS[n] - 1
    return q - q % AL


def alone_read(n):
    L, q = LENS[n], cut(n)
    for s in range(0, q, CH):
        fill([(n, s, min(s + CH, q))])
    return last([(n, q, L)])[0]


def reading(kind):
    for n in NAMES:
        E.reset(SLOT[n])
    lg, fd = {}, {}
    if kind == "alone":
        for n in NAMES:
            lg[n] = alone_read(n)
            fd.update(begin([n], True))
    else:
        rows = last([(n, 0, LENS[n]) for n in "abcd"])
        for j, n in enumerate("abcd"):
            lg[n] = rows[j]
        fd.update(begin(list("abcd"), False))
        fill([("f", 0, 4096)])
        fill([("e", 0, cut("e")), ("f", 4096, cut("f"))])
        rows = last([("e", cut("e"), LENS["e"]), ("f", cut("f"), LENS["f"])])
        lg["e"], lg["f"] = rows[0], rows[1]
        fd.update(begin(["e", "f"], False))
    dec = decode({n: fd[n][0] for n in NAMES})
    return lg, fd, dec


def same(x, y):
    return x.shape == y.shape and torch.equal(x.contiguous().view(torch.int32), y.contiguous().view(torch.int32))


bad = []
ref = reading("alone")
pk = reading("packed")
for n in NAMES:
    ok = [same(ref[0][n], pk[0][n]), ref[1][n][0] == pk[1][n][0], ref[1][n][1] == pk[1][n][1], same(ref[2][n], pk[2][n])]
    served = LENS[n] <= M.PACK_MAX_POS
    if not all(ok) and served:
        bad.append(n)
    say(f"[pack] {n} ({LENS[n]} rows{'' if served else ', past PACK_MAX_POS: not packed by the server'}): last-row logits "
        f"{'same' if ok[0] else 'DIFFERENT'} · first token {ref[1][n][0]}{'' if ok[1] else ' vs ' + str(pk[1][n][0])} · "
        f"{len(ref[1][n][1])} drafts {'same' if ok[2] else 'DIFFERENT'} · decode-step logits "
        f"{'same' if ok[3] else 'DIFFERENT'}" + ("" if ok[0] else f" (max |d| {float((ref[0][n] - pk[0][n]).abs().max()):.3g})"))
say(f"[pack] world {a.world} · {'IDENTICAL within PACK_MAX_POS (packed prompt rows = alone, bitwise)' if not bad else 'DIFFERENT: ' + ','.join(bad)}")

# server.checkpoint_resend: the cold read (alone) with last_save after its LAST step, a short reply, then last_load —
# with the MTP's first drafts (the chooser's start), then DFlash-2's (forced) when it is loaded
rbad = []
arms = [("MTP", -1)] + ([("DFlash-2", 1)] if BOTH else [])
k = 0
for dname, force in arms:
    if BOTH:
        E.dfl_force(force)
    for n in ("a", "f"):
        sl = SLOT[n]
        E.reset(sl)
        lg0 = alone_read(n)
        saved = E.last_save(sl, k)
        t0, d0 = begin([n], True)[n]
        tok = t0
        for _ in range(3):  # (the reply moves the slot past its prompt)
            row = decode({n: tok}, [n])[n]
            tok = int(row.argmax())
        q = E.last_load(sl, k)
        lg1 = E.last_logits().cpu()[0]
        t1, d1 = begin([n], True)[n]
        dec1 = decode({n: t1}, [n])[n]
        # the cold read's next decode step, again (reset, read, begin, decode)
        E.reset(sl)
        alone_read(n)
        begin([n], True)
        dec0 = decode({n: t0}, [n])[n]
        ok = [saved, q == LENS[n], same(lg0, lg1), t0 == t1, d0 == d1, same(dec0, dec1)]
        if not all(ok):
            rbad.append(f"{n}/{dname}")
        say(f"[resend] {n} ({LENS[n]} rows, {dname} drafts): last_save {saved} · last_load {q} · logit row "
            f"{'same' if ok[2] else 'DIFFERENT'} · first token {t0}{'' if ok[3] else ' vs ' + str(t1)} · {len(d0)} drafts "
            f"{'same' if ok[4] else 'DIFFERENT'} · next decode-step logits {'same' if ok[5] else 'DIFFERENT'}")
        k += 1
if BOTH:
    E.dfl_force(-1)
say(f"[resend] world {a.world} · {'ALL IDENTICAL (resend = cold read, bitwise)' if not rbad else 'DIFFERENT: ' + ','.join(rbad)}")
E.close()
sys.exit(1 if (bad or rbad) and R0 else 0)
