#!/usr/bin/env python3
"""gate.py — the correctness gate of Mistral 5 Nano: the engine (TP2, both ranks — or one GPU at world 1) against the
reference forward (tools/ref/m5n_ref.py: the fork's arithmetic @ 16916ca8 in torch, TP2 rounding emulated — --tp 1 for
the world-1 engine; its dumps <ref>/<name>.safetensors, .gen.safetensors, .draft.safetensors, prompts.json from
tools/ref/prompts.py). Run through tools/tp2.sh (it appends --rank and --head-ip):
  tools/tp2.sh gate python3 /work/src/engine/tests/gate.py --ref /work/ref/<dir> [--names short,doc_long] [--pf both]
World 1 (one GPU): M5N_WORLD=1 (ext.run_world) and --rank 0, no --head-ip — the ref dir from m5n_ref.py --tp 1; with
--table left at its default the table is made for world 1 (ext.rank_table: tools/tensor_table.py --world 1):
  M5N_WORLD=1 python3 /work/src/engine/tests/gate.py --rank 0 --ref /work/ref/<dir-tp1>
Step kinds as the server's (core/step_kind.h): every prompt step a prefill step, every decode step a decode step. Per
prompt:
  A. the prompt as prefill: one step (≤ 4096 tokens) or chunks of --chunk, taps at the dump's rows (pos_sel): per block
     every tap both sides have — b<b>.mix.in / .mix.out / .ffn.in / .ffn.out / .res, MoE .moe.c / .moe.lat /
     .moe.routed / .moe.shared, GDP .gdp.o / .gdp.y, DSA .dsa.o (relative L2), the routed sets .moe.ids (rows whose
     top-10 set equals the reference's), the indexer's picks .idx.topk (overlap) and counts .idx.nsel; the final hidden;
     logits (top-1 agreement, KL(ref ‖ engine), max |Δ|) and the prompt's next-token NLL, engine and reference side by
     side (a bug makes the engine systematically worse; rounding noise does not)
  B. the same prompt through the caches: prefill chunks of 1000, the rest less 32 as one, the last 32 positions one
     decode step each — logits against the reference and against A (bitwise while every kernel keeps the decode bits:
     the prefill-rule patches off)
  G. plain greedy decoding from the prompt's end for the reference's N tokens: the tokens (first difference) and each
     decode step's logits against .gen.safetensors (the reference's own greedy rows; after a first difference the
     inputs differ — the logits from there are not compared)
After the passes (the prefill-rule patches back at their start), with the drafter made at init as the server makes it:
  C. a draft round from row T − 1 (bonus = the engine's argmax there): drafts and draft logits against the reference's
     round at that row (.draft.safetensors rows / bonus / drafts / logits)
  D. greedy draft rounds from the prompt's end against plain greedy decoding (the same tokens: identical or the gate
     fails), draft acceptance — without a drafter (--no-draft) D alone: rounds of no drafts (the verify / commit path,
     one row a round)
--pf: the prefill-rule patches (engine/tests/pf_rule.py), switched in this one process (E.patch, both ranks alike):
  both (default) A and B with them off, then on (judged against a noise floor with ERNIE's thresholds: the
  KL rise bound in proportion to the floor, max(0.02, (KL_X − 1) · floor KL); an NLL up to the reference's not a rise,
  n_on − max(n_floor, n_ref). The floor is the off arm — but when a switched-on patch changes the reference with it
  (pf_rule.REF_CHANGE: the official arithmetic, the dump made in that form) the last verified gate of the engine
  against its own reference, per prompt and world (pf_rule.ref_floor, gate_floor.json); every line says which) · off ·
  on · as-is. With no prefill-rule patch (pf_rule.PF_RULE empty) every mode is one as-is pass.
The engine binding's taps (S3): E.set_taps(rows) before a step, E.taps() after it → dict {dump key: tensor [rows, …]}
(the reference's key names; a key the engine does not tap is skipped, a key it taps is compared).
The rank that finds the dumps compares and writes <ref>/gate-<name><tag>.txt (the other needs prompts.json only)."""
import argparse
import json
import os
import sys
import time

import torch
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402
import iface  # noqa: E402  # (server/, on the path through ext)
import pf_rule  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ref", required=True)
ap.add_argument("--names", default="short,ko_short,doc_long")
ap.add_argument("--model", default="/models")
TABLE = "/work/cache/table.tsv"
ap.add_argument("--table", default=TABLE, help="world ≠ 2, left at this default: this rank's table (ext.rank_table)")
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", default="", help="the head's address (world 2; world 1 has no bootstrap)")
ap.add_argument("--port", type=int, default=29611)
ap.add_argument("--pf", choices=["both", "off", "on", "as-is"], default="both")
ap.add_argument("--pf-only", default="", help="--pf switches only these prefill-rule patches (comma-separated; the "
                "others stay as they start — e.g. a new one against the defaults: its off arm is the floor)")
ap.add_argument("--chunk", type=int, default=8192, help="A: prefill rows a step for prompts over 4096 tokens")
ap.add_argument("--tag", default="", help="suffix of the summary files")
ap.add_argument("--no-draft", action="store_true", help="no drafter at init: D without drafts, no C")
ap.add_argument("--only-d", action="store_true", help="D alone (the passes A, B, G and C skipped: measured before)")
ap.add_argument("--gen", type=int, default=16, help="G: greedy tokens after the first (the reference's --decode; every "
                "rank decodes them — a rank without the dumps too, so the ranks' steps stay paired)")
a = ap.parse_args()
WORLD, LINKS = ext.run_world()  # (M5N_WORLD=1: one GPU; else the pair)
if WORLD not in (1, 2) or (WORLD == 2 and not a.head_ip):
    raise SystemExit(f"[gate] world {WORLD}: 2 needs --head-ip (tools/tp2.sh), 1 runs alone (M5N_WORLD=1)")
if WORLD != 2 and a.table == TABLE:
    a.table = ext.rank_table(a.model, a.rank, WORLD, "gate")
R0 = a.rank == 0
PF = pf_rule.names()
if a.pf_only:
    bad = [n for n in a.pf_only.split(",") if n not in PF]
    if bad:
        raise SystemExit(f"[gate] --pf-only: not prefill-rule patches: {bad}")
    PF = a.pf_only.split(",")
ONE = 4096
BLOCKS = 40
TAPS = ("mix.in", "mix.out", "ffn.in", "ffn.out", "res", "moe.c", "moe.lat", "moe.routed", "moe.shared", "gdp.o",
        "gdp.y", "dsa.o")
# the noise-floor judgement of --pf both (ERNIE's gate, 12-14)
KL_X, KL_PAIR, KL_ABS, KL_RISE, TOP1_DROP, NLL_UP, NLL_REL = 1.5, 2.0, 0.005, 0.02, 0.02, 0.05, 0.01


def sel_positions(T):
    """the rows the reference saves (tools/ref/m5n_ref.py sel_positions; the dump's pos_sel is checked against it)"""
    if T <= 128:
        return list(range(T))
    if T <= 16384:
        return sorted(set(range(0, T, 16)) | set(range(T - 32, T)))
    return sorted(set(range(0, T, 4096)) | set(range(T // 2, T, 64)) | set(range(T - 32, T)))


t0 = time.time()
prompts = json.load(open(os.path.join(a.ref, "prompts.json")))
names = [n for n in a.names.split(",") if n in prompts]
have = {n: os.path.exists(os.path.join(a.ref, f"{n}.safetensors")) for n in names}
CMP = any(have.values())


def say(*x):
    if CMP or R0:
        print(*x, flush=True)


for n in a.names.split(","):
    if n not in prompts:
        say(f"[gate] {n}: not in prompts.json")


def steps_of(T):
    n = T if T <= ONE else a.chunk
    return [(c0, min(T, c0 + n)) for c0 in range(0, T, n)]


def rows_in(sel, c0, c1):
    return [p - c0 for p in sel if c0 <= p < c1]


Tmax = max([len(prompts[n]) for n in names] + [1])
ctx = -(-(Tmax + 128) // 1024) * 1024
max_rows = ONE if Tmax <= ONE else max(ONE, a.chunk)
LR = max([512] + [len(rows_in(sel_positions(len(prompts[n])), c0, c1)) for n in names
                  for c0, c1 in steps_of(len(prompts[n]))])
LR = -(-LR // 64) * 64
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
say(f"[gate] rank {a.rank} · engine built · {time.time() - t0:.0f} s · compares: {CMP}")
import model as M  # noqa: E402  # (server/model.py)
DRAFT = bool(M.DRAFTS) and not a.no_draft
E.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, 2, ctx, max_rows, LR, draft=DRAFT, world=WORLD,
                    links=LINKS))
ext.after_init(E, M, draft=DRAFT)
start = {n: E.patch_on(n) for n in PF}
PASSES = ([("asis", None)] if not PF else
          {"both": [("off", False), ("on", True)], "off": [("off", False)], "on": [("on", True)],
           "as-is": [("asis", None)]}[a.pf])
FLOOR = pf_rule.ref_floor(WORLD, PF)  # (the on arm switches every prefill-rule patch on)
say(f"[gate] world {WORLD} · ctx {ctx} · max rows {max_rows} · logit rows {LR} · prefill-rule patches "
    f"{start or 'none'} · passes {[p for p, _ in PASSES]} · on-arm floor "
    f"{'off' if FLOOR is None else f'verified record {FLOOR[0]}: {sorted(FLOOR[1])}'}")


def set_pf(on):
    if on is not None:
        for n in PF:
            E.patch(n, on)


def rel(x, y):
    x, y = x.float(), y.float()
    return ((x - y).norm() / y.norm().clamp_min(1e-30)).item()


def logit_stats(lg, ref_lg):
    """top-1 agreement, KL(ref ‖ lg) mean / max, max |Δ|"""
    lp, lq = torch.log_softmax(ref_lg.float(), -1), torch.log_softmax(lg.float(), -1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    top = (lg.argmax(-1) == ref_lg.argmax(-1)).float()
    return top.mean().item(), kl.mean().item(), kl.max().item(), (lg - ref_lg).abs().max().item()


def nll_stats(lg, ref_lg, nxt):
    lp, lq = torch.log_softmax(ref_lg.float(), -1), torch.log_softmax(lg.float(), -1)
    t = torch.tensor(nxt, device=lg.device)[:, None]
    conf = lp.max(-1).values.exp() >= 0.5
    agree = (lg.argmax(-1) == ref_lg.argmax(-1))[conf].float()
    return (-lq.gather(1, t).mean().item(), -lp.gather(1, t).mean().item(), agree.mean().item() if conf.any() else
            float("nan"), int(conf.sum()))


def sets_equal(x, y):
    return (x.long().sort(-1).values == y.long().sort(-1).values).all(-1).float().mean().item()


def overlap(x, y):
    """mean over rows of |x ∩ y| / |y| (index rows, −1 = none), without float atomics"""
    out = []
    for xr, yr in zip(x.long().tolist(), y.long().tolist()):
        ys = {v for v in yr if v >= 0}
        out.append(len(ys & {v for v in xr if v >= 0}) / max(1, len(ys)))
    return sum(out) / max(1, len(out))


def read_A(ids, sel):
    """the prompt as prefill steps, taps and logits at sel → (logits [P, V], taps {key: [P, …]}, s)"""
    T = len(ids)
    E.reset(0)
    lgs, tps = [], []
    t = time.time()
    for c0, c1 in steps_of(T):
        rows = rows_in(sel, c0, c1)
        E.set_taps(rows)
        lg = E.step(iface.LAST, ids[c0:c1], list(range(c0, c1)), [0], [0, c1 - c0], False, rows)
        if rows:
            lgs.append(lg)
            tps.append(E.taps())
    torch.cuda.synchronize()
    dt = time.time() - t
    E.set_taps([])
    taps = {k: torch.cat([d[k] for d in tps]) for k in tps[0]} if tps and tps[0] else {}
    return torch.cat(lgs), taps, dt


def read_B(ids):
    """prefill in chunks of 1000 (the rest less 32 as one), then the last 32 positions as decode steps"""
    T = len(ids)
    E.reset(0)
    tail = min(32, T - 1)
    cut = T - tail
    pos = 0
    t = time.time()
    while pos < cut:
        n = min(1000, cut - pos)
        E.fill(iface.PROMPT, ids[pos:pos + n], list(range(pos, pos + n)), [0], [0, n], [])
        pos += n
    outs = [E.step(iface.DECODE, [ids[p]], [p], [0], [0, 1], False)[0] for p in range(cut, T)]
    torch.cuda.synchronize()
    return torch.stack(outs), cut, time.time() - t


def block_lines(taps, D, sel, T):
    """one line a block: every tap both sides have"""
    out, worst = [], {}
    for b in range(BLOCKS):
        parts = []
        for k in TAPS:
            key = f"b{b}.{k}"
            if key in taps and key in D:
                r = rel(taps[key], D[key])
                parts.append(f"{k} {r:.1e}")
                worst[k] = max(worst.get(k, 0.0), r)
        key = f"b{b}.moe.ids"
        if key in taps and key in D:
            ref_ids = D[key][torch.tensor(sel, device=D[key].device)] if D[key].shape[0] == T else D[key]
            s = sets_equal(taps[key], ref_ids)
            parts.append(f"experts {s:.3f}")
            worst["experts"] = min(worst.get("experts", 1.0), s)
        key = f"b{b}.idx.topk"
        if key in taps and key in D:
            o = overlap(taps[key], D[key])
            parts.append(f"picks {o:.3f}")
            worst["picks"] = min(worst.get("picks", 1.0), o)
        key = f"b{b}.idx.nsel"
        if key in taps and key in D:
            parts.append("counts " + ("=" if torch.equal(taps[key].long().flatten(), D[key].long().flatten()) else "≠"))
        if parts:
            out.append(f"  b{b:02d} " + " · ".join(parts))
    if worst:
        out.append("  worst over blocks: " + " · ".join(f"{k} {v:.2e}" if k not in ("experts", "picks") else
                                                         f"{k} {v:.3f}" for k, v in worst.items()))
    return out


def one_pass(name, ids, sel, D, lab, on):
    T = len(ids)
    out = {"lines": []}
    L = out["lines"]
    lg, taps, dt = read_A(ids, sel)
    out["lg"] = lg
    L.append(f"[{lab}] A: {T} tokens as {len(steps_of(T))} prefill step(s) · {dt:.2f} s")
    say(L[-1])
    if D is not None:
        L += block_lines(taps, D, sel, T)
        if "hidden" in taps:
            L.append(f"[{lab}] A final hidden rel {rel(taps['hidden'], D['hidden']):.2e}")
        top1, kl, klmax, dmax = logit_stats(lg, D["logits_sel"])
        L.append(f"[{lab}] A logits at {len(sel)} positions: top-1 agree {top1:.3f} · KL mean {kl:.2e} max "
                 f"{klmax:.2e} · max |Δ| {dmax:.3f}")
        k = [i for i, p in enumerate(sel) if p + 1 < T]
        if k:
            ne, nr, ca, nc = nll_stats(lg[k], D["logits_sel"][k], [ids[sel[i] + 1] for i in k])
            L.append(f"[{lab}] A prompt next-token NLL at {len(k)} positions: engine {ne:.3f} · reference {nr:.3f} · "
                     f"top-1 agree where the reference is sure {ca:.3f} ({nc} positions)")
    del taps
    lgB, cut, dtb = read_B(ids)
    idx = [sel.index(p) for p in range(cut, T)]
    dA = (lgB - lg[idx]).abs().max().item()
    bits = torch.equal(lgB.view(torch.int32), lg[idx].view(torch.int32))
    note = ("A's rows took the prefill-rule kernels" if on else
            "prefill and decode kernels may differ in the last bits: then judged by the reference columns")
    line = (f"[{lab}] B cached path (chunks of 1000, then {T - cut} decode steps, {dtb:.1f} s): against A max |Δ| "
            f"{dA:.3g} · KL {logit_stats(lgB, lg[idx])[1]:.2e} · bitwise {bits} ({note})")
    if D is not None:
        top1, kl, klmax, dmax = logit_stats(lgB, D["logits_sel"][idx])
        line += f" · against the reference top-1 {top1:.3f} · KL mean {kl:.2e} max {klmax:.2e} · max |Δ| {dmax:.3f}"
    L.append(line)
    say(L[-1])
    return out


def judge(what, sub, off, on, R, ids, sel, rec=None):
    """on against the floor: the off arm, or rec = (source, the prompt's gate_floor.json record or None) when a
    switched-on patch changes the reference (a record over other positions is no record)"""
    T = len(ids)
    t_off, kl_off = logit_stats(off[sub], R[sub])[:2]
    t_on, kl_on = logit_stats(on[sub], R[sub])[:2]
    kl_pair = logit_stats(on[sub], off[sub])[1]
    k = [i for i in sub if sel[i] + 1 < T]
    if k:
        nxt = [ids[sel[i] + 1] for i in k]
        n_off, n_ref = nll_stats(off[k], R[k], nxt)[:2]
        n_on = nll_stats(on[k], R[k], nxt)[0]
    f = rec[1] if rec is not None and rec[1] and rec[1]["positions"] == len(sub) else None
    if f is not None:
        kl_f, t_f, n_f = f["kl"], round(f["top1"] * len(sub)) / len(sub), f["nll_engine"]
        fl = (f"floor verified record ({rec[0]}): KL {kl_f:.3e} top-1 {t_f:.3f} NLL engine {n_f:.3f} ref "
              f"{f['nll_ref']:.3f} · off KL(ref‖off) {kl_off:.3e} top-1 {t_off:.3f}")
    else:
        kl_f, t_f, n_f = kl_off, t_off, n_off if k else None
        fl = ("floor off" + ("" if rec is None else " (the reference changed but no verified record for this prompt)") +
              f": KL(ref‖off) {kl_off:.3e} top-1 {t_off:.3f}")
    chk = [("KL(ref‖on)", kl_on, KL_X * kl_f + KL_ABS), ("KL(off‖on)", kl_pair, KL_PAIR * kl_f + KL_ABS),
           ("KL rise", kl_on - kl_f, max(KL_RISE, (KL_X - 1) * kl_f)),
           ("top-1 drop", t_f - t_on, max(TOP1_DROP, 2 / len(sub)))]
    nl = ""
    if k:
        chk.append(("NLL rise", n_on - max(n_f, n_ref), max(NLL_UP, NLL_REL * n_ref)))
        nl = f" · NLL off {n_off:.3f} on {n_on:.3f} ref {n_ref:.3f}"
    ok = all(v <= lim for _, v, lim in chk)
    return ok, (f"{what}: {'PASS' if ok else 'FAIL'} at {len(sub)} positions · {fl} · on top-1 {t_on:.3f}{nl} · " +
                " · ".join(f"{nm} {v:.3e} ≤ {lim:.3e}" + ("" if v <= lim else " ✗") for nm, v, lim in chk))


def prefill_last(ids):
    E.reset(0)
    lg = None
    for c0, c1 in steps_of(len(ids)):
        lg = E.step(iface.LAST, ids[c0:c1], list(range(c0, c1)), [0], [0, c1 - c0], False)
    return lg


def greedy_G(name, ids):
    """plain greedy decoding against the reference's .gen.safetensors → lines. Every rank makes the same steps (--gen
    tokens; a rank with the dump checks that it holds that many) — only the comparing rank compares."""
    f = os.path.join(a.ref, f"{name}.gen.safetensors")
    G = load_file(f, device="cuda") if os.path.exists(f) else None
    ref = G["gen_ids"].tolist() if G is not None else [-1] * (a.gen + 1)
    T, N = len(ids), a.gen
    if len(ref) - 1 != N:
        raise SystemExit(f"[gate] {name}: the reference has {len(ref) - 1} greedy tokens, --gen {N}")
    lg = prefill_last(ids)
    toks, lgs = [int(lg[-1].argmax())], []
    for i in range(N):
        lg = E.step(iface.DECODE, [toks[-1]], [T + i], [0], [0, 1], False)
        lgs.append(lg[0])
        toks.append(int(lg[0].argmax()))
    first = next((i for i, (x, y) in enumerate(zip(toks, ref)) if x != y), None)
    n = N if first is None else max(0, first)  # decode rows fed the same inputs as the reference's
    line = (f"G greedy {N + 1} tokens: {'identical to the reference' if first is None else f'first difference at {first}'}"
            f" · engine {toks[:12]}… · reference {ref[:12]}…")
    if n:
        top1, kl, klmax, dmax = logit_stats(torch.stack(lgs[:n]), G["gen_logits"][:n])
        line += f" · decode logits of the {n} same-input steps: top-1 {top1:.3f} · KL mean {kl:.2e} max {klmax:.2e}"
    E.reset(0)
    return [line] if G is not None else []


def draft_cd(name, ids, draft=True):
    """C and D → (D identical, lines); without a drafter D alone: the round loop's verify / commit with no drafts (one
    verify row a round) against plain greedy decoding"""
    T, L = len(ids), []
    if not draft:
        return draft_d(ids, L)
    bonus = int(prefill_last(ids)[-1].argmax())
    dr = list(E.draft_at(0, bonus, T, M.DRAFTS)[0])
    line = f"C draft round at row {T - 1}: bonus {bonus} · drafts {dr}"
    fd = os.path.join(a.ref, f"{name}.draft.safetensors")
    if os.path.exists(fd):
        F = load_file(fd, device="cuda")
        rows = F["rows"].tolist()
        if T - 1 in rows:
            j = rows.index(T - 1)
            rb, rd = int(F["bonus"][j]), F["drafts"][j].tolist()
            n = 0
            while n < min(len(dr), len(rd)) and dr[n] == rd[n]:
                n += 1
            line += f" vs reference {rd} (first {n} equal)" + ("" if rb == bonus else f" · (reference bonus {rb}: "
                                                                                     "not comparable)")
            if hasattr(E, "draft_logits") and rb == bonus:
                top1, kl, klmax, _ = logit_stats(E.draft_logits()[:len(rd)], F["logits"][j][:len(rd)])
                line += f" · draft logits top-1 {top1:.3f} · KL mean {kl:.2e} max {klmax:.2e}"
    L.append(line)
    return draft_d(ids, L)


def draft_d(ids, L):
    T = len(ids)
    N = 32
    lg = prefill_last(ids)
    plain, t = [], int(lg[-1].argmax())
    for i in range(N):
        plain.append(t)
        t = int(E.step(iface.DECODE, [t], [T + i], [0], [0, 1], False)[0].argmax())
    plain.append(t)
    prefill_last(ids)
    E.spec_stats(True)
    spec = [E.spec_begin(0, 0.0, 1, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)]
    rounds = 0
    while len(spec) < N + 1:
        spec += E.spec_round([0], True, [])[0]
        rounds += 1
    st = E.spec_stats(True)
    same = spec[:N + 1] == plain
    L.append(f"D greedy draft rounds from the prompt end: {rounds} rounds, {len(spec)} tokens, identical to plain greedy "
             f"decoding {same}{'' if same else ' — FAIL'} · draft acceptance "
             f"{st['accepted'] / max(1, st['verified']):.3f} · {st['emitted'] / max(1, st['rounds']):.2f} tokens a round")
    E.reset(0)
    return same, L


summary, all_ok, draft_ok = [], True, True
for name in names:
    ids = prompts[name]
    T = len(ids)
    sel = sel_positions(T)
    D = load_file(os.path.join(a.ref, f"{name}.safetensors"), device="cuda") if have[name] else None
    if D is not None:
        assert D["ids"].tolist() == ids, f"{name}: the dump's ids are not prompts.json's"
        assert D["pos_sel"].tolist() == sel, f"{name}: the dump's rows are not sel_positions'"
    say(f"[gate] {name}: {T} tokens, {len(sel)} positions")
    got = {}
    if a.only_d:
        ok_d, dlines = draft_d(ids, [])
        draft_ok &= ok_d
        for x in dlines:
            say(f"[gate] {name}: {x}")
        if D is not None:
            open(os.path.join(a.ref, f"gate-{name}{a.tag}.txt"), "w").write("\n".join(dlines) + "\n")
        continue
    for lab, on in PASSES:
        set_pf(on)
        got[lab] = one_pass(name, ids, sel, D, lab, on)
    for n in PF:
        E.patch(n, start[n])
    glines = greedy_G(name, ids)  # (every rank: its steps pair with the other ranks')
    lines = [f"{name}: {T} tokens · passes {', '.join(got)}"]
    for g in got.values():
        lines += g["lines"]
    lines += glines
    if D is not None:  # (the passes so far written before C / D)
        say("\n".join(lines))
        open(os.path.join(a.ref, f"gate-{name}{a.tag}.txt"), "w").write("\n".join(lines) + "\n")
    ok_d, dlines = draft_cd(name, ids, DRAFT)
    draft_ok &= ok_d
    for x in dlines:
        say(f"[gate] {name}: {x}")
    if D is None:
        torch.cuda.empty_cache()
        continue
    lines += dlines
    if "off" in got and "on" in got:
        ok, line = judge(f"{name} all", list(range(len(sel))), got["off"]["lg"], got["on"]["lg"], D["logits_sel"], ids,
                         sel, None if FLOOR is None else (FLOOR[0], FLOOR[1].get(name)))
        all_ok &= ok
        lines.append("noise floor " + line)
        summary.append(line)
    open(os.path.join(a.ref, f"gate-{name}{a.tag}.txt"), "w").write("\n".join(lines) + "\n")
    del D, got
    torch.cuda.empty_cache()
if summary and CMP:
    open(os.path.join(a.ref, f"gate-pf{a.tag}.txt"), "w").write("\n".join(summary) + "\n")
E.close()
fails = ([] if all_ok else ["prefill rule"]) + ([] if draft_ok else ["D (drafts vs plain greedy)"])
say(f"[gate] done · {time.time() - t0:.0f} s" + (f" · FAILED: {', '.join(fails)}" if fails else ""))
sys.exit(1 if fails else 0)
