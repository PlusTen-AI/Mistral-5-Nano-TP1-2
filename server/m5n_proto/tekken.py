# SPDX-License-Identifier: Apache-2.0
# Portions: Copyright Mistral AI (Apache-2.0) — the tekken file format and its id layout follow mistral_common 2.0.0rc1
# tokens/tokenizers/tekken.py (Tekkenizer, _reload_mergeable_ranks); see NOTICE.
"""tekken.json (the checkpoint's tokenizer, mistral_common's Tekkenizer, tiktoken BPE) → a Hugging Face `tokenizers`
Tokenizer with the same ids, built in memory at start (no tokenizer.json in the checkpoint; the weights folder stays
read-only) — `tools/tekken_to_hf.py` writes the same as a tokenizer.json file for tools that want one.

Ids (Tekkenizer): 0 … n_special−1 are the special tokens (tekken.json special_tokens, filler <SPECIAL_i> up to
default_num_special_tokens), a regular token of tiktoken rank r is r + n_special; the regular vocabulary is the first
default_vocab_size − n_special ranks. Encoding (Tekkenizer.encode → tiktoken encode_ordinary): the text is split by the
file's pattern, a piece that is a whole token is that token, else byte-pair merged by rank — here a BPE model of the same
ranks: vocabulary = the tokens' bytes as GPT-2 byte characters, merges = each token's split as tiktoken's merge loop
makes it (ordered by rank), ignore_merges = the whole-piece lookup, pre-tokenizer = Split(pattern, isolated) then
ByteLevel without its own regex. Client text never becomes a special id (tiktoken's encode_ordinary has none): the
`ordinary` tokenizer has no added tokens; `full` has the specials as added tokens (special) for decoding and /detokenize."""
from __future__ import annotations

import base64
import json

from tokenizers import Tokenizer


def bytes_to_unicode():
    """GPT-2's byte → character table (the ByteLevel pre-tokenizer's alphabet)"""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


class Tekken:
    """tekken.json read as Tekkenizer.from_file reads it (version, specials with fillers, the vocabulary cut)."""

    def __init__(self, path: str):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        c = d["config"]
        self.version = c["version"]
        self.pattern = c["pattern"]
        self.vocab_size = c["default_vocab_size"]
        self.n_special = c["default_num_special_tokens"]
        sp = list(d.get("special_tokens") or [])
        if not sp:
            raise ValueError(f"{path}: no special_tokens (tekken {self.version} must list them)")
        if len({t["token_str"] for t in sp}) != len(sp) or len(sp) > self.n_special:
            raise ValueError(f"{path}: special tokens not unique or more than {self.n_special}")
        sp += [{"rank": i, "token_str": f"<SPECIAL_{i}>", "is_control": True} for i in range(len(sp), self.n_special)]
        if any(t["rank"] != i for i, t in enumerate(sp)):
            raise ValueError(f"{path}: special token ranks are not 0 … {self.n_special - 1}")
        self.specials = [t["token_str"] for t in sp]
        inner = self.vocab_size - self.n_special
        voc = d["vocab"][:inner]
        if len(voc) != inner:
            raise ValueError(f"{path}: {len(voc)} regular tokens, {inner} needed")
        self.ranks = {}
        for i, x in enumerate(voc):
            b = base64.b64decode(x["token_bytes"])
            if x["rank"] != i or (i < 256 and b != bytes([i])):
                raise ValueError(f"{path}: vocab entry {i} out of order")
            self.ranks[b] = i
        if len(self.ranks) != inner:
            raise ValueError(f"{path}: duplicate token bytes")
        self.image = d.get("image")
        self.model_settings_builder = d.get("model_settings_builder")
        self.special_id = {s: i for i, s in enumerate(self.specials)}

    def merges(self):
        """each multi-byte token's last merge as tiktoken's byte-pair loop makes it (ranks below the token's own),
        in rank order"""
        if getattr(self, "_merges", None) is not None:
            return self._merges
        ranks, out = self.ranks, []
        for tok, r in sorted(self.ranks.items(), key=lambda kv: kv[1]):
            if len(tok) < 2:
                continue
            parts = [tok[i:i + 1] for i in range(len(tok))]
            while len(parts) > 2:
                best, at = None, -1
                for i in range(len(parts) - 1):
                    q = ranks.get(parts[i] + parts[i + 1])
                    if q is not None and q < r and (best is None or q < best):
                        best, at = q, i
                if at < 0:
                    break
                parts[at:at + 2] = [parts[at] + parts[at + 1]]
            if len(parts) == 2:
                out.append((parts[0], parts[1]))
        self._merges = out
        return out

    def hf(self, specials=False) -> Tokenizer:
        """the HF tokenizer: the ordinary BPE (specials=False: no special id can come out of it), or with the specials
        at their ids 0 … n_special−1 in the vocabulary and as added tokens marked special (decoding, /detokenize; the
        added vocabulary keeps a token's id only when the model's vocabulary has it)"""
        b2u = bytes_to_unicode()

        def u(b):
            return "".join(b2u[x] for x in b)
        vocab = {u(b): r + self.n_special for b, r in self.ranks.items()}
        if specials:
            if any(s in vocab for s in self.specials):
                raise ValueError("tekken → tokenizers: a special token's text is also a regular token")
            vocab.update({s: i for i, s in enumerate(self.specials)})
        merges = [[u(a), u(b)] for a, b in self.merges()]
        js = {"version": "1.0", "truncation": None, "padding": None, "normalizer": None, "post_processor": None,
              "added_tokens": [{"id": i, "content": s, "single_word": False, "lstrip": False, "rstrip": False,
                                "normalized": False, "special": True} for i, s in enumerate(self.specials)]
              if specials else [],
              "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                  {"type": "Split", "pattern": {"Regex": self.pattern}, "behavior": "Isolated", "invert": False},
                  {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}]},
              "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
              "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                        "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": True,
                        "vocab": vocab, "merges": merges}}
        return Tokenizer.from_str(json.dumps(js, ensure_ascii=False))


def build(path: str):
    """(Tekken, ordinary tokenizer, full tokenizer) — the ordinary one never makes a special id"""
    tk = Tekken(path)
    ordinary, full = tk.hf(), tk.hf(specials=True)
    for i, s in enumerate(tk.specials):
        if full.token_to_id(s) != i:
            raise ValueError(f"tekken → tokenizers: special {s!r} is id {full.token_to_id(s)}, not {i}")
    return tk, ordinary, full


def tokenizer_json(path: str) -> str:
    """the full tokenizer as tokenizer.json text"""
    return build(path)[2].to_str()
