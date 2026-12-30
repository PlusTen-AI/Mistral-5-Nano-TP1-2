#!/usr/bin/env python3
"""tensor_table.py — loader tensor table (TSV) for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview, the Mistral-format
consolidated-0000N-of-00004.safetensors + params.json). Stdlib only.
  python3 tools/tensor_table.py <checkpoint dir> <out.tsv> [--world W] [--headers DIR]
  --world W     ranks (default 2; server/model.py WORLDS: 1 or 2)
  --headers DIR every shard's header from a header cache (<file>.hdr.json + .len (the 8-byte header length) + .size;
                tools/newmodel/fetch.py's form) instead of the shards; params.json and the index still from <checkpoint
                dir> (a folder with those two files is enough: the table needs no tensor bytes)

The checkpoint's files: consolidated.safetensors.index.json's weight_map, as Mistral's and Hugging Face's loaders read
it — each tensor from the file the index names and from no other: a sidecar shard the index re-points some keys to
replaces them (tools/ablit.py's uncensored folder; their old copies in the shards stay unread), a *.safetensors the
index never names is not read; a header tensor the index does not list, or an index entry no header holds, stops.

Reads the shard headers and writes one row per tensor, sorted by (file, offset):
  name file offset nbytes dtype shape layer block part tp lin load
  offset  absolute byte offset of the data in `file` (8 + header_len + data_offsets[0])
  shape   dims joined by 'x', scalar '-'
  layer   the sublayer of hybrid_layer_pattern the tensor sits under (0 … 71: an MoE's tensors sit under its mixer's
          index, a dense FFN's under its own — docs/model.md), 72 = the MTP layer, −1 = model-global / vision
  block   embed lm_head norm conn gdp dsa indexer router latent shared expert dense mtp mtp_expert vision
  tp      TP = W placement, read by engine/src/core/weights.cc (rules in weights.h): rep · own:k · d<k> (dim k in W
          parts)
  lin     a linear stored as several tensors (a weight + its scales: FORMAT_PARTS): its split — out | in | rep
  load    the form the loader keeps (engine/src/model/load.cc):
            bf16           as stored
            f32            as stored (router_biases)
            f32<bf16       BF16 stored, held fp32 (exact): A_log, dt_bias, the wide residual's read / write / retention
                           logits — the fork's fp32 parameters
            e4m3<bf16      a qscale linear's BF16 weight, rounded once at load: e4m3_rne(clamp(W / s, ±448)) (the
                           official load, F/model.py:152-181) — MXFP8 W8A8 (activations MXFP8 at run time)
            ue8m0<f32      its qscale_weight [N, K/32] (powers of two, checked at load) as UE8M0 bytes
            e2m1           a routed expert's MXFP4 codes as stored (U8, two a byte, element 2j the low nibble)
            ue8m0          a routed expert's E8M0 block scales as stored (U8 [N, K/32])

TP2 placement (plan.md §4; docs/model.md):
- vocabulary halves: tok_embeddings and output by rows (d0: 131,072 a rank; the embedding a lookup on the owning rank
  + a combine, the logits fp32 gathered)
- GDP 12 / 12 heads: wq / wk / wv / wo_gate, w_decay / w_beta, A_log / dt_bias, the three conv filters and o_norm by
  rows (d0 — every one of them head-major: wk [h][j][128], wv [h][j][64], w_beta [h][j], so the halves are heads
  0–11 / 12–23); wo by input columns (d1: the rank's 768 → a partial, all-reduced)
- DSA: every head on every rank (wq / wk / wv / wo and their qscales rep) — its KV and indexer keys split by position
  (the cache, not the table); the indexer rep (wq_b + qscale, wk, weights_proj, both LayerNorms)
- MoE: router (gate, router_biases), the latent down / up projections and routed_expert_norm rep; routed experts by
  their hidden: w1 (codes [4096, 384] and scales [4096, 24]) by rows (d0: 2048 a rank), w2 (codes [768, 2048] and
  scales [768, 128]) by input columns (d1: 2048 values = 1024 bytes / 64 scales a rank — whole 32-blocks), so a rank's
  latent sum is a partial (all-reduced, bf16); shared expert w1 out (d0), w2 in (d1)
- dense FFN (sublayers 1, 3, 69, 71): w1 out (d0: 6144 a rank), w2 in (d1)
- norms, connection scalars, final norm, readout: rep
- MTP: mtp_linear [3072, 6144] by input columns (d1: rank 0 the e half of [e ‖ h], rank 1 the h half — the fork's
  RowParallel input_is_parallel); its DSA, indexer, router, latent, norms rep; its experts and shared expert as the
  trunk's
- vision tower (12-30 m5n-vis; was rank 0 only): every layer's linears by output rows — attention.wq / wk / wv (d0: 8
  heads a rank), wo, feed_forward.w1 / w3 / w2 (d0) —, the layer norms, patch_conv and ln_pre rep; pre_mm_projector_norm,
  the patch merger and the adapter rank 0 (own:0). The engine (model/vision.h) runs it by P4818 vis_csplit, read at
  load: on — each rank computes its heads and its output columns from whole rows, row gathers put the halves together
  (bit for bit the one-rank tower at half its FLOPs a rank; 1.52 GiB of it a rank + rank 0's 0.06); off — rank 0 reads
  the d0 tensors whole (Weights::raw: the whole tower, 3.11 GiB bf16, as before) and rank 1 none, so the byte lines
  below (halves) hold only with P4818 on. Either way rank 0 holds the output rows; rank 1 writes zero rows for the
  images and the vocabulary-split embedding's all-reduce adds them
World 1 (--world 1, cluster.world 1: one GB10): the same rules in one part — every tensor whole on the one rank (the
vision tower's d0 / own:0 there too); the table's rows are the same as TP2's (the rules are world-free: the loader,
core/weights.cc, cuts by the world it is given), so --world only changes the per-rank byte lines.
The qscale linears' scale tensors follow their weight's split: [N, K/32] by rows with d0, by its K/32 columns with d1
(every split a whole number of 32-blocks: checked)."""
import glob
import json
import math
import os
import re
import struct
import sys
from collections import defaultdict

WORLD = 2  # ranks (--world)
HEADERS = ""  # --headers DIR

COLS = "name file offset nbytes dtype shape layer block part tp lin load".split()
ISZ = {"BF16": 2, "F16": 2, "I16": 2, "F32": 4, "I32": 4, "U32": 4, "F64": 8, "I64": 8, "U64": 8, "U8": 1, "I8": 1,
       "F8_E4M3": 1, "F8_E5M2": 1}
# the parts of a linear stored as several tensors: a qscale linear (BF16 weight + F32 qscale_weight) or a routed
# expert projection (U8 MXFP4 weight + U8 E8M0 weight_scale); a plain tensor's rule ('tp:…') wins over this
FORMAT_PARTS = ("weight", "qscale_weight", "weight_scale")
PATTERN = ""  # params.json hybrid_layer_pattern (main)
MTP_LAYER = 72


def _gdp(q):
    """attention.<q> of a GDP sublayer → (part, rule)"""
    if re.fullmatch(r"(wq|wk|wv|wo_gate|w_beta|w_decay)\.weight|[qkv]_conv1d\.weight|decay\.(A_log|dt_bias)|"
                    r"o_norm\.weight", q):
        return "gdp", q.rsplit(".weight", 1)[0], "tp:d0"
    if q == "wo.weight":
        return "gdp", "wo", "tp:d1"
    raise SystemExit(f"unclassified GDP tensor attention.{q}")


def _dsa(q):
    """attention.<q> of a DSA sublayer (or the MTP layer's) → (block, part, rule)"""
    m = re.fullmatch(r"(wq|wk|wv|wo)\.(weight|qscale_weight)", q)
    if m:
        return "dsa", m.group(1), "rep"
    m = re.fullmatch(r"indexer\.wq_b\.(weight|qscale_weight)", q)
    if m:
        return "indexer", "wq_b", "rep"
    if re.fullmatch(r"indexer\.(wk|weights_proj)\.weight|indexer\.(q_input_norm|k_norm)\.(weight|bias)", q):
        return "indexer", q.split(".")[1], "tp:rep"
    raise SystemExit(f"unclassified DSA tensor attention.{q}")


def _ffn(q, mtp=False):
    """an FFN tensor (MoE: under the mixer's index; dense: under its own) → (block, part, rule)"""
    m = re.fullmatch(r"experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)", q)
    if m:
        if int(m.group(1)) >= 512:
            raise SystemExit(f"expert index {m.group(1)}")
        return ("mtp_expert" if mtp else "expert"), m.group(2), "out" if m.group(2) == "w1" else "in"
    m = re.fullmatch(r"(shared_experts|ffn\.ffn)\.(w1|w2)\.(weight|qscale_weight)", q)
    if m:
        return ("shared" if m.group(1) == "shared_experts" else "dense"), m.group(2), \
            "out" if m.group(2) == "w1" else "in"
    if q in ("gate.weight", "router_biases"):
        return "router", q.split(".")[0], "tp:rep"
    if re.fullmatch(r"routed_expert_(down_proj|up_proj|norm)\.weight", q):
        return "latent", q.split(".")[0], "tp:rep"
    raise SystemExit(f"unclassified FFN tensor {q}")


def classify(name):
    """→ (layer, block, part, rule): rule 'out' | 'in' | 'rep' for a FORMAT_PARTS linear's parts, or 'tp:<rule>'"""
    if name in ("tok_embeddings.weight", "output.weight"):
        return "-1", ("embed" if name[0] == "t" else "lm_head"), name.split(".")[0], "tp:d0"
    if name in ("norm.weight", "wide_residual_readout.read_logit"):
        return "-1", ("norm" if name[0] == "n" else "conn"), name.rsplit(".", 1)[0], "tp:rep"
    if name.startswith(("vision_encoder.", "vision_language_adapter.", "patch_merger.", "pre_mm_projector_norm.")):
        return "-1", "vision", name, vision_rule(name)
    if name.startswith("mtp_"):
        if name.startswith("mtp_linear."):
            return str(MTP_LAYER), "mtp", "mtp_linear", "in"
        if re.fullmatch(r"mtp_norm(_e|_h)?\.weight", name):
            return str(MTP_LAYER), "mtp", name.split(".")[0], "tp:rep"
        m = re.fullmatch(r"mtp_layers\.0\.(.+)", name)
        if not m:
            raise SystemExit(f"unclassified MTP tensor {name}")
        q = m.group(1)
        if q in ("attention_norm.weight", "ffn_norm.weight", "shortcut_moe_pre_norm.weight"):
            return str(MTP_LAYER), "mtp", q.split(".")[0], "tp:rep"
        if q.startswith("attention."):
            blk, part, rule = _dsa(q[len("attention."):])
        else:
            blk, part, rule = _ffn(q, mtp=True)
        return str(MTP_LAYER), ("mtp" if blk != "mtp_expert" else blk), part, rule
    m = re.fullmatch(r"layers\.(\d+)\.(.+)", name)
    if not m:
        raise SystemExit(f"unclassified tensor {name}")
    L, q = int(m.group(1)), m.group(2)
    if L >= len(PATTERN):
        raise SystemExit(f"{name}: sublayer {L} past the pattern")
    ch = PATTERN[L]
    if re.fullmatch(r"(attention|ffn)_connection\.(reader\.read_logit|writer\.write_logit|"
                    r"writer\.discount\.retention_logit)|shortcut_moe_reader\.read_logit", q):
        return str(L), "conn", q.rsplit(".", 1)[0], "tp:rep"
    if q in ("attention_norm.weight", "ffn_norm.weight", "shortcut_moe_pre_norm.weight"):
        return str(L), "norm", q.split(".")[0], "tp:rep"
    if q.startswith("attention."):
        if ch == "M":
            blk, part, rule = _gdp(q[len("attention."):])
        elif ch == "*":
            blk, part, rule = _dsa(q[len("attention."):])
        else:
            raise SystemExit(f"{name}: a mixer tensor under sublayer {L} ({ch!r})")
        return str(L), blk, part, rule
    blk, part, rule = _ffn(q)
    want = "-" if blk == "dense" else ("*M" if blk in ("expert", "router", "latent", "shared") else "")
    if ch not in want:
        raise SystemExit(f"{name}: a {blk} tensor under sublayer {L} ({ch!r}; docs/model.md)")
    return str(L), blk, part, rule


def vision_rule(name):
    """the vision tower's rule (module doc): every layer's linears by output rows (d0), its norms, patch_conv and ln_pre
    rep, pre_mm_projector_norm, the merger and the adapter rank 0 — every tensor of the tower checked by name"""
    m = re.fullmatch(r"vision_encoder\.transformer\.layers\.\d+\.(.+)", name)
    if m:
        q = m.group(1)
        if re.fullmatch(r"attention\.w[qkvo]\.weight|feed_forward\.w[123]\.weight", q):
            return "tp:d0"
        if re.fullmatch(r"(attention|ffn)_norm\.weight", q):
            return "tp:rep"
    elif name in ("vision_encoder.patch_conv.weight", "vision_encoder.ln_pre.weight"):
        return "tp:rep"
    elif name in ("vision_language_adapter.w_in.weight", "vision_language_adapter.w_out.weight",
                  "pre_mm_projector_norm.weight", "patch_merger.merging_layer.weight"):
        return "tp:own:0"
    raise SystemExit(f"unclassified vision tensor {name}")


def format_tp(name, lin, shapes):
    """tp of a FORMAT_PARTS part: out → d0, in → d1, rep → rep — the halves whole 32-blocks (MXFP8 / MXFP4)"""
    d = shapes[name]
    if lin == "rep":
        return "rep"
    if len(d) != 2:
        raise SystemExit(f"{name}: {d} is not a matrix")
    if lin == "out":
        if d[0] % WORLD:
            raise SystemExit(f"{name}: {d[0]} rows in {WORLD}")
        return "d0"
    leaf = name.rsplit(".", 1)[-1]
    per = {"weight": 32, "qscale_weight": 1, "weight_scale": 1}[leaf]  # columns a 32-block takes
    if re.search(r"experts\.\d+\.w2\.weight$", name):
        per = 16  # MXFP4 codes: two a byte
    if d[1] % (WORLD * per):
        raise SystemExit(f"{name}: {d[1]} columns do not split in {WORLD} parts of whole 32-blocks")
    return "d1"


def load_form(r):
    """the loader's form of one tensor (module doc)"""
    leaf, dt, blk = r["name"].rsplit(".", 1)[-1], r["dtype"], r["block"]
    if blk in ("expert", "mtp_expert"):
        return {"weight": "e2m1", "weight_scale": "ue8m0"}[leaf]
    if r["lin"] != "-":
        return {"weight": "e4m3<bf16", "qscale_weight": "ue8m0<f32"}[leaf]
    if dt == "F32":
        return "f32"
    if leaf in ("A_log", "dt_bias", "read_logit", "write_logit", "retention_logit"):
        return "f32<bf16"
    if dt != "BF16":
        raise SystemExit(f"{r['name']}: dtype {dt}")
    return "bf16"


LOAD_ISZ = {"bf16": 2, "f32": 4, "f32<bf16": 4, "e4m3<bf16": 1, "ue8m0<f32": 1, "e2m1": 1, "ue8m0": 1}


def headers(ckpt, only=None):
    """[(file, header dict, data base)] of the shards `only` names (None: every one) — the checkpoint, or --headers'
    cache"""
    out = []
    if HEADERS:
        for hp in sorted(glob.glob(os.path.join(HEADERS, "*.safetensors.hdr.json"))):
            b = hp[:-len(".hdr.json")]
            if only is not None and os.path.basename(b) not in only:
                continue
            n = struct.unpack("<Q", open(b + ".len", "rb").read(8))[0]
            out.append((os.path.basename(b), json.load(open(hp)), 8 + n))
        return out
    for path in sorted(glob.glob(os.path.join(ckpt, "*.safetensors"))):
        if only is not None and os.path.basename(path) not in only:
            continue
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            out.append((os.path.basename(path), json.loads(fh.read(n)), 8 + n))
    return out


NOTE = ""  # build(): what the index re-pointed or left unread ("" for a plain checkpoint)


def build(ckpt):
    global NOTE
    idx = os.path.join(ckpt, "consolidated.safetensors.index.json")
    if not os.path.exists(idx):
        raise SystemExit(f"{idx}: missing")
    wm = json.load(open(idx))["weight_map"]
    named = set(wm.values())
    hs = headers(ckpt, named)
    gone = sorted(named - {f for f, _, _ in hs})
    if gone:
        raise SystemExit(f"index and shards differ: the index names {gone[0]}, not in the folder")
    rows, over = [], defaultdict(int)
    for f, hdr, base in hs:
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            if k not in wm:
                raise SystemExit(f"index and shards differ: {f} holds {k}, not in the index")
            if wm[k] != f:
                over[wm[k]] += 1  # the index reads it from another file (a sidecar)
                continue
            a, b = v["data_offsets"]
            rows.append(dict(name=k, file=f, offset=base + a, nbytes=b - a, dtype=v["dtype"], dims=v["shape"],
                             shape="x".join(map(str, v["shape"])) or "-"))
    if HEADERS:  # the shard sizes of the cache: every tensor inside its file
        for f, _, _ in hs:
            size = int(open(os.path.join(HEADERS, f + ".size")).read())
            if any(r["offset"] + r["nbytes"] > size for r in rows if r["file"] == f):
                raise SystemExit(f"{f}: a tensor past the file's {size} bytes")
    have = {r["name"]: r["file"] for r in rows}
    miss = [k for k, f in wm.items() if have.get(k) != f]
    if miss or len(wm) != len(rows):
        raise SystemExit(f"index and shards differ: {len(wm)} vs {len(rows)} tensors, e.g. {miss[:1]}")
    files = ([os.path.basename(p)[:-len(".hdr.json")] for p in glob.glob(os.path.join(HEADERS, "*.safetensors.hdr.json"))]
             if HEADERS else [os.path.basename(p) for p in glob.glob(os.path.join(ckpt, "*.safetensors"))])
    unread = sorted(f for f in files if f not in named)
    NOTE = " · ".join([f"{n} tensors from {f} (their other copies unread)" for f, n in sorted(over.items())] +
                      ([f"{len(unread)} file(s) not in the index unread ({unread[0]}…)"] if unread else []))
    names = [r["name"] for r in rows]
    if len(set(names)) != len(names):
        raise SystemExit("a tensor name appears in two files")
    shapes = {r["name"]: r["dims"] for r in rows}
    for r in rows:
        layer, block, part, rule = classify(r["name"])
        r.update(layer=layer, block=block, part=part)
        is_part = r["name"].rsplit(".", 1)[-1] in FORMAT_PARTS
        if rule.startswith("tp:"):
            r["tp"], r["lin"] = rule[3:], "-"
        elif is_part:
            r["tp"], r["lin"] = format_tp(r["name"], rule, shapes), rule
        else:
            raise SystemExit(f"{r['name']}: linear rule {rule} on a plain tensor")
        r["load"] = load_form(r)
    return rows


def check(rows):
    """gate 1: every tensor has one rule; the splits divide; the parts of a linear agree. → per-rank bytes by block,
    stored and in the load form."""
    G = defaultdict(lambda: [0] * WORLD)
    GL = defaultdict(lambda: [0] * WORLD)
    lin = defaultdict(set)
    for r in rows:
        tp, d = r["tp"], r["dims"]
        if r["lin"] != "-":
            lin[r["name"].rsplit(".", 1)[0]].add(r["lin"])
        if r["nbytes"] != ISZ[r["dtype"]] * math.prod(d):
            raise SystemExit(f"{r['name']}: nbytes ≠ shape × dtype")
        for rk in range(WORLD):
            if tp == "rep":
                b = r["nbytes"]
            elif re.fullmatch(r"own:\d+", tp):
                if int(tp[4:]) >= WORLD:
                    raise SystemExit(f"{r['name']}: {tp} past world {WORLD}")
                b = r["nbytes"] if int(tp[4:]) == rk else 0
            elif re.fullmatch(r"d\d", tp):
                k = int(tp[1:])
                if k >= len(d) or d[k] % WORLD:
                    raise SystemExit(f"{r['name']}: {tp} of {d}")
                b = r["nbytes"] // WORLD
            else:
                raise SystemExit(f"{r['name']}: rule {tp}")
            G[r["block"]][rk] += b
            GL[r["block"]][rk] += b // ISZ[r["dtype"]] * LOAD_ISZ[r["load"]]
    for k, s in lin.items():
        if len(s) != 1:
            raise SystemExit(f"{k}: the parts of one linear disagree {s}")
    return G, GL


def check_model(rows, params):
    """the checkpoint against params.json: every block's tensors present with the model's shapes"""
    by = {r["name"]: r for r in rows}
    p = params
    Hd = p["dim"]
    g, d, m = p["gdp"], p["dsa"], p["moe"]
    qk, vv, nh, hh = g["qk_head_dim"], g["v_head_dim"], g["n_qk_heads"], g["num_householder"]
    want = {"tok_embeddings.weight": [p["vocab_size"], Hd], "output.weight": [p["vocab_size"], Hd],
            "norm.weight": [Hd], "wide_residual_readout.read_logit": [3]}

    def dsa(a):
        nd, ih, idd = p["n_heads"] * p["head_dim"], d["n_heads"], d["head_dim"]
        w = {a + "wq.weight": [nd, Hd], a + "wk.weight": [p["head_dim"], Hd], a + "wv.weight": [p["head_dim"], Hd],
             a + "wo.weight": [Hd, nd], a + "indexer.wq_b.weight": [ih * idd, Hd], a + "indexer.wk.weight": [idd, Hd],
             a + "indexer.weights_proj.weight": [ih, Hd], a + "indexer.k_norm.weight": [idd],
             a + "indexer.k_norm.bias": [idd], a + "indexer.q_input_norm.weight": [Hd],
             a + "indexer.q_input_norm.bias": [Hd]}
        for n in ("wq", "wk", "wv", "wo", "indexer.wq_b"):
            w[a + n + ".qscale_weight"] = [w[a + n + ".weight"][0], w[a + n + ".weight"][1] // 32]
        return w

    def moe(q):
        ei, lat = m["expert_hidden_dim"], m["expert_latent_dim"]
        w = {q + "gate.weight": [m["num_experts"], Hd], q + "router_biases": [m["num_experts"]],
             q + "routed_expert_down_proj.weight": [lat, Hd], q + "routed_expert_up_proj.weight": [Hd, lat],
             q + "routed_expert_norm.weight": [lat], q + "shortcut_moe_pre_norm.weight": [Hd],
             q + "shared_experts.w1.weight": [ei, Hd], q + "shared_experts.w1.qscale_weight": [ei, Hd // 32],
             q + "shared_experts.w2.weight": [Hd, ei], q + "shared_experts.w2.qscale_weight": [Hd, ei // 32]}
        for e in range(m["num_experts"]):
            x = f"{q}experts.{e}."
            w.update({x + "w1.weight": [ei, lat // 2], x + "w1.weight_scale": [ei, lat // 32],
                      x + "w2.weight": [lat, ei // 2], x + "w2.weight_scale": [lat, ei // 32]})
        return w

    mix = None
    for i, ch in enumerate(PATTERN):
        x = f"layers.{i}."
        if ch in "M*":
            mix = i
            for n in ("attention_connection.reader.read_logit", "attention_connection.writer.write_logit",
                      "attention_connection.writer.discount.retention_logit"):
                want[x + n] = [3]
            want[x + "attention_norm.weight"] = [Hd]
        if ch == "M":
            a = x + "attention."
            want.update({a + "wq.weight": [nh * qk, Hd], a + "wk.weight": [nh * hh * qk, Hd],
                         a + "wv.weight": [nh * hh * vv, Hd], a + "wo_gate.weight": [nh * vv, Hd],
                         a + "wo.weight": [Hd, nh * vv], a + "w_beta.weight": [nh * hh, Hd],
                         a + "w_decay.weight": [nh, Hd], a + "decay.A_log": [nh], a + "decay.dt_bias": [nh],
                         a + "o_norm.weight": [nh * vv], a + "q_conv1d.weight": [nh * qk, g["conv_kernel_size"]],
                         a + "k_conv1d.weight": [nh * hh * qk, g["conv_kernel_size"]],
                         a + "v_conv1d.weight": [nh * hh * vv, g["conv_kernel_size"]]})
        elif ch == "*":
            want.update(dsa(x + "attention."))
        elif ch in "-E":
            f = x if ch == "-" else f"layers.{mix}."
            for n in ("ffn_connection.reader.read_logit", "ffn_connection.writer.write_logit",
                      "ffn_connection.writer.discount.retention_logit"):
                want[f + n] = [3]
            want[f + "ffn_norm.weight"] = [Hd]
            if ch == "-":
                hd = p["hidden_dim"]
                want.update({f + "ffn.ffn.w1.weight": [hd, Hd], f + "ffn.ffn.w1.qscale_weight": [hd, Hd // 32],
                             f + "ffn.ffn.w2.weight": [Hd, hd], f + "ffn.ffn.w2.qscale_weight": [Hd, hd // 32]})
            else:
                want.update(moe(f))
                want[f + "shortcut_moe_reader.read_logit"] = [3]
    q = "mtp_layers.0."
    want.update({"mtp_linear.weight": [Hd, 2 * Hd], "mtp_linear.qscale_weight": [Hd, 2 * Hd // 32],
                 "mtp_norm.weight": [Hd], "mtp_norm_e.weight": [Hd], "mtp_norm_h.weight": [Hd],
                 q + "attention_norm.weight": [Hd], q + "ffn_norm.weight": [Hd]})
    want.update(dsa(q + "attention."))
    want.update(moe(q))
    text = {n for n in by if by[n]["block"] != "vision"}
    bad = [n for n, s in want.items() if n not in by or by[n]["dims"] != s]
    extra = sorted(text - set(want))
    if bad or extra:
        raise SystemExit(f"the checkpoint against params.json: {len(bad)} missing / misshapen (e.g. {bad[:3]}), "
                         f"{len(extra)} unexpected (e.g. {extra[:3]})")
    nv = sum(1 for n in by if re.fullmatch(r"vision_encoder\.transformer\.layers\.\d+\.attention\.wq\.weight", n))
    if nv != p["vision_encoder"]["num_hidden_layers"]:
        raise SystemExit(f"vision: {nv} layers")
    return len(want)


def main():
    global WORLD, HEADERS, PATTERN
    args = sys.argv[1:]
    for flag in ("--world", "--headers"):
        if flag in args:
            i = args.index(flag)
            if flag == "--world":
                WORLD = int(args[i + 1])
            else:
                HEADERS = args[i + 1]
            del args[i:i + 2]
    ckpt, out = args[0], args[1]
    params = json.load(open(os.path.join(ckpt, "params.json")))
    PATTERN = params["hybrid_layer_pattern"]
    rows = build(ckpt)
    G, GL = check(rows)
    nt = check_model(rows, params)
    rows.sort(key=lambda r: (r["file"], r["offset"]))
    with open(out, "w") as fo:
        fo.write("\t".join(COLS) + "\n")
        for r in rows:
            fo.write("\t".join(str(r[c]) for c in COLS) + "\n")

    def line(D):
        tot = [sum(v[k] for v in D.values()) for k in range(WORLD)]
        return (f"{' / '.join(f'{t / 2**30:.2f}' for t in tot)} GiB: " +
                " · ".join(f"{k} {v[0] / 2**30:.2f}" + ("" if len(set(v)) == 1 else "/" + "/".join(
                    f"{x / 2**30:.2f}" for x in v[1:])) for k, v in sorted(D.items(), key=lambda x: -x[1][0]) if any(v)))
    print(f"[table] TP{WORLD} · {len(rows)} tensors ({nt} text tensors checked against params.json) → {out}")
    if NOTE:
        print(f"[table] index · {NOTE}")
    print(f"[table] stored, per rank {line(G)}")
    print(f"[table] as loaded, per rank {line(GL)}")


if __name__ == "__main__":
    main()
