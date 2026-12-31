#!/usr/bin/env python3
"""pf_rule.py — the prefill-rule patches of Mistral 5 Nano: prefill-only kernels with their own accumulation order (the
reference's rounding points kept, deterministic, batch- and chunk-size invariant within prefill), chosen by the step's
kind (core/step_kind.h), never by M. Not bitwise the base, so gate.py --pf both runs every prompt with them off (the
noise floor: the engine's bitwise path against tools/ref/m5n_ref.py) and on, and passes on when it stays at that floor.
A new prefill-rule patch: its name goes into PF_RULE and its patches.def line says "prefill rule" (names() checks both
ways). It must be switchable at run time (E.patch), chosen at dispatch, with no load-time layout of its own.
12-23: P2966 gdp_pf_chunk — the official prefill arithmetic of the GDP core (cuDNN Frost's chunked form; its own rounding
points, matched by tools/ref/m5n_ref.py --gdp-pf frost): with it off the engine's prefill is the fp32 recurrence (the
decode kind's bits), so --pf both shows the old form's distance from the official reference as the floor.
A prefill-rule patch that changes the reference with it (REF_CHANGE: the official arithmetic, the reference dump made in
the same form) has no floor in the off arm — that is the old form against the new reference. Its on arm is judged against
the last verified gate of the engine against its own reference, the other settings the same (gate_floor.json: per world
and prompt KL, top-1, NLL engine · reference, the source log)."""
import json
import os
import re

PF_RULE = ("gdp_pf_chunk", "dsa_rsplit",  # (P4820: the DSA prompt rows in one pass over the whole list)
           "gdp_pf_safe", "dsa_rs_long", "gdp_owo")  # (12-31 nano-port: P4877 Frost's gate, P4886 the split to 262,144,
# P4887 the owner-wo's one chain — the reference is not changed by them: the off arm is their floor)
REF_CHANGE = ("gdp_pf_chunk",)  # P2966: the reference made with m5n_ref.py --gdp-pf frost
HERE = os.path.dirname(os.path.abspath(__file__))
DEFS = os.path.join(HERE, "..", "src", "model", "patches.def")
FLOOR = os.path.join(HERE, "gate_floor.json")


def names(defs=DEFS):
    """PF_RULE, checked against patches.def: every name listed there, every line saying "prefill rule" listed here"""
    if not os.path.exists(defs):
        return list(PF_RULE)
    rows = re.findall(r'^M5N_PATCH\(\s*(\d+),\s*(\w+),\s*\w+,\s*"(.*)"\)\s*$', open(defs, encoding="utf-8").read(), re.M)
    known = {n for _, n, _ in rows}
    gone = [n for n in PF_RULE if n not in known]
    if gone:
        raise SystemExit(f"[pf_rule] in pf_rule.PF_RULE but not in patches.def: {gone}")
    said = [f"P{k} {n}" for k, n, d in rows if "prefill rule" in d and n not in PF_RULE]
    if said:
        raise SystemExit(f"[pf_rule] patches.def says 'prefill rule' but pf_rule.PF_RULE lacks: {said}")
    return list(PF_RULE)


def ref_floor(world, on, path=FLOOR):
    """the floor of an on arm whose switched-on prefill-rule patches are `on`: None when none of them changes the
    reference (the off arm is the floor); else (source, {prompt: {kl, top1, positions, nll_engine, nll_ref}}) of the
    gate_floor.json entry of this world and exactly those reference-changing patches — (None, {}) when none is recorded"""
    assert set(REF_CHANGE) <= set(PF_RULE), "pf_rule.REF_CHANGE: prefill-rule patches only"
    rc = sorted(n for n in on if n in REF_CHANGE)
    if not rc:
        return None
    for e in json.load(open(path, encoding="utf-8"))["floors"] if os.path.exists(path) else []:
        if e["world"] == world and sorted(e["patches"]) == rc:
            return e["source"], e["prompts"]
    return None, {}


if __name__ == "__main__":
    print(" ".join(names()))
