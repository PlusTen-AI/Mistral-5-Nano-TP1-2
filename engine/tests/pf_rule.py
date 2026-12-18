#!/usr/bin/env python3
"""pf_rule.py — the prefill-rule patches of Mistral 5 Nano: prefill-only kernels with their own accumulation order (the
reference's rounding points kept, deterministic, batch- and chunk-size invariant within prefill), chosen by the step's
kind (core/step_kind.h), never by M. Not bitwise the base, so gate.py --pf both runs every prompt with them off (the
noise floor: the engine's bitwise path against tools/ref/m5n_ref.py) and on, and passes on when it stays at that floor.
A new prefill-rule patch: its name goes into PF_RULE and its patches.def line says "prefill rule" (names() checks both
ways). It must be switchable at run time (E.patch), chosen at dispatch, with no load-time layout of its own.
None yet (12-18): the kernel streams add theirs here."""
import os
import re

PF_RULE = ()
DEFS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "model", "patches.def")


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


if __name__ == "__main__":
    print(" ".join(names()))
