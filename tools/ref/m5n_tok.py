#!/usr/bin/env python3
"""m5n_tok.py — the checkpoint's tekken v15 tokenizer, as small as the reference forward needs it (stdlib; `regex`
only to encode). Written from mistral_common 2.0.0rc1 (tokens/tokenizers/tekken.py, instruct.py InstructTokenizerV15):
  · ids 0 … 999 are the special tokens (tekken.json special_tokens, rank = id), ids ≥ 1000 the BPE vocabulary
    (tekken.json vocab rank r ↔ id r + 1000); the pre-tokenizer is config.pattern, merges by rank (tiktoken's rule:
    the adjacent pair whose concatenation has the lowest rank first)
  · a user turn of the v15 chat format (first message, no tools): <s>[MODEL_SETTINGS]{"reasoning_effort": "high"}
    [/MODEL_SETTINGS][INST]text[/INST] — settings only before the first [INST], keys sorted, json.dumps(ensure_ascii=False)
Full chat rendering (tools, system prompt, history, images) is the server's hook (server/chat_model.py); this file only
builds the gate's fixed prompts and decodes ids for a log line."""
import base64
import json
import os

NSPECIAL = 1000
BOS, EOS = 1, 2
INST, END_INST = 3, 4
THINK, END_THINK = 34, 35
SETTINGS, END_SETTINGS = 36, 37


class Tekken:
    def __init__(self, path):
        t = json.load(open(os.path.join(path, "tekken.json") if os.path.isdir(path) else path, encoding="utf-8"))
        self.pattern = t["config"]["pattern"]
        assert t["config"]["default_num_special_tokens"] == NSPECIAL, t["config"]
        self.vocab = [base64.b64decode(v["token_bytes"]) for v in t["vocab"]]
        self.special = {s["rank"]: s["token_str"] for s in t["special_tokens"]}
        self.rank = {b: r for r, b in enumerate(self.vocab)}
        self._re = None

    # ---- encode (ordinary text: never a special id) ------------------------------------------------------------------
    def _bpe(self, piece):
        r = self.rank.get(piece)
        if r is not None:
            return [r]
        parts = [piece[i:i + 1] for i in range(len(piece))]
        while len(parts) > 1:
            best, at = None, -1
            for i in range(len(parts) - 1):
                x = self.rank.get(parts[i] + parts[i + 1])
                if x is not None and (best is None or x < best):
                    best, at = x, i
            if best is None:
                break
            parts[at:at + 2] = [parts[at] + parts[at + 1]]
        return [self.rank[p] for p in parts]

    def encode(self, text):
        if self._re is None:
            import regex  # (the server image may lack it: encode on the Mac, prompts.json carries the ids)
            self._re = regex.compile(self.pattern)
        out = []
        for m in self._re.finditer(text):
            out += [r + NSPECIAL for r in self._bpe(m.group(0).encode("utf-8"))]
        return out

    # ---- decode -----------------------------------------------------------------------------------------------------
    def decode(self, ids):
        b = bytearray()
        for i in ids:
            b += self.special.get(i, f"<{i}>").encode() if i < NSPECIAL else self.vocab[i - NSPECIAL]
        return b.decode("utf-8", errors="replace")

    def user_turn(self, text, effort="high"):
        """<s>[MODEL_SETTINGS]{json}[/MODEL_SETTINGS][INST]text[/INST] (first user message, no tools, no system)"""
        settings = json.dumps({"reasoning_effort": effort}, ensure_ascii=False)
        return [BOS, SETTINGS] + self.encode(settings) + [END_SETTINGS, INST] + self.encode(text) + [END_INST]
