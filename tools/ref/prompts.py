#!/usr/bin/env python3
"""prompts.py — the reference's / correctness gate's prompts as token ids (v15 chat format, first user turn, thinking at
the template default "high"; tools/ref/m5n_tok.py). Encoding needs `regex` (the Mac's project .venv has it; the image
may not): run it where it is and copy prompts.json next to the dumps.
  python3 tools/ref/prompts.py <tekken.json or checkpoint dir> <out.json> [--readme <README.md>]
  short     a short statement and a question without tools (~64 tokens): S1's determinism run, the drafter's rounds
  ko_short  a short Korean question (~40 tokens)
  doc_long  the checkpoint's model card and a question about it (~3.5K tokens): past the DSA indexer's top 2,048, so its
            selection really selects (needs --readme: the checkpoint's README.md)"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m5n_tok import Tekken  # noqa: E402

SHORT = ("The town library opens at nine in the morning and closes at six in the evening, but on Saturdays it closes "
         "two hours earlier. A student arrives at a quarter past three on a Saturday. How many minutes does she have "
         "before it closes?")
KO = "서울에서 부산까지 KTX로 얼마나 걸려? 짧게 답해줘."

ap = argparse.ArgumentParser()
ap.add_argument("tekken")
ap.add_argument("out")
ap.add_argument("--readme", default="")
a = ap.parse_args()
tok = Tekken(a.tekken)
res = {"short": tok.user_turn(SHORT), "ko_short": tok.user_turn(KO)}
if a.readme:
    card = open(a.readme, encoding="utf-8").read()
    res["doc_long"] = tok.user_turn(card + "\n\nWhich speculative decoding method does this model card recommend, and "
                                           "with how many draft tokens? Answer in two sentences.")
for name, ids in res.items():
    assert tok.decode(ids[ids.index(3) + 1:-1]) in (SHORT, KO) or name == "doc_long", name  # the BPE round-trips
    print(f"{name}: {len(ids)} tokens · head {tok.decode(ids[:24])!r} · tail {tok.decode(ids[-12:])!r}")
json.dump(res, open(a.out, "w"))
