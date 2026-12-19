#!/usr/bin/env python3
"""ablit.py — the uncensored folder of Mistral 5 Nano beside your checkpoint: the original's files as hard links, the
uncensored sidecar shard from Hugging Face, the index re-pointed (Python 3.8+, stdlib only: nothing is installed, the
original folder is only read).

  python3 tools/ablit.py <checkpoint folder> [--out <new folder>] [--sidecar <model-ablit.safetensors>]
  python3 tools/ablit.py --check <new folder>

The sidecar (tools/ablit.json: Plus-Ten/Mistral-5-Nano-Uncensored-Sidecar, model-ablit.safetensors, 1.04 GB, sha256
checked) holds OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored @ 541ca7db's edited tensors as they published them:
mistralai/NemoChonk-Nano-95B-A7B-Preview @ 734979ee with its refusals removed by directional ablation — the dense
residual writers of blocks 8–35 (attention.wo, shared_experts.w2, routed_expert_up_proj: 72 weights, W' = W − B diag(s)
Bᵀ W) and the qscale_weight of the 27 MXFP8 ones (their weights on the FP8 grid of the scale, a block's scale doubled
where an edited value would pass 448). Every other tensor is the original's. The new folder:
  <new folder>/                     beside the original by default (<checkpoint>-Uncensored), on the same disk
    every file of the original      a hard link (no copy; nothing is ever written through it)
    model-ablit.safetensors         the 99 tensors
    consolidated.safetensors.index.json   the original's with those 99 keys pointing at model-ablit.safetensors
    ABLIT.json, SHA256SUMS          what was made from what; the new files' sums (+ the original's lines)
Point paths.weights at the new folder (serve.local.toml) and start as usual: the engine reads each tensor from the file
the index names (tools/tensor_table.py) — the 99 from the sidecar, the rest from the original shards. Two machines:
make the folder on each one that holds the checkpoint (--sidecar takes a copy of the file instead of the network).

  --out DIR        the new folder (refused if it exists; built in DIR.part and renamed when complete)
  --sidecar FILE   a local copy of model-ablit.safetensors (checked against the same sha256) instead of downloading
  --check DIR      an existing new folder: the sidecar's sha256, the index re-pointed for exactly its 99 tensors
A download resumes from a partial <new folder>.part/model-ablit.safetensors.part. HF_ENDPOINT (a mirror) and HF_TOKEN
(the Authorization header, never printed) are taken from the environment.

Refusals are removed: what you generate with this model and how you use it is your own responsibility."""
import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, "ablit.json")
INDEX = "consolidated.safetensors.index.json"
CHUNK = 8 << 20


def say(msg):
    print(f"[ablit] {msg}", flush=True)


def stop(msg):
    print(f"[ablit] stopped: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(1)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                return h.hexdigest()
            h.update(b)


def header(path):
    """a safetensors file → (header dict without __metadata__, data base)"""
    with open(path, "rb") as f:
        raw = f.read(8)
        n = struct.unpack("<Q", raw)[0] if len(raw) == 8 else 0
        if not 0 < n < (64 << 20):
            stop(f"{path}: not a safetensors file")
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h, 8 + n


def download(repo, rev, name, dst, want_sha, size, tries=8):
    """the file `name` of repo @ rev into dst (resuming a partial dst.part), its sha256 checked"""
    ep = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = f"{ep}/{repo}/resolve/{rev}/{name}"
    hdr = {"User-Agent": "plus-ablit/1.0"}
    if os.environ.get("HF_TOKEN"):
        hdr["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    part = dst + ".part"
    t0, last = time.time(), 0.0
    for t in range(tries):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have == size:
            break
        try:
            req = urllib.request.Request(url, headers=dict(hdr, Range=f"bytes={have}-") if have else hdr)
            with urllib.request.urlopen(req, timeout=300) as r:
                if have and r.status != 206:
                    have = 0  # (the server ignored the range: from the start)
                with open(part, "ab" if have else "wb") as fo:
                    while True:
                        b = r.read(CHUNK)
                        if not b:
                            break
                        fo.write(b)
                        if time.time() - last > 60:
                            last = time.time()
                            say(f"{name}: {fo.tell() / 1e9:.2f} of {size / 1e9:.2f} GB · {time.time() - t0:.0f} s")
        except Exception as e:  # noqa: BLE001 (any network failure: resumed, then stop)
            if t + 1 == tries:
                stop(f"{url}: {e}")
            say(f"retry {t + 1} ({e})")
            time.sleep(5 * (t + 1))
    if os.path.getsize(part) != size:
        stop(f"{name}: {os.path.getsize(part)} bytes, want {size}")
    got = sha256_file(part)
    if got != want_sha:
        os.remove(part)
        stop(f"{name}: sha256 {got[:16]}, want {want_sha[:16]} (the partial file is removed; run again)")
    os.rename(part, dst)
    return got


def check_source(src, man):
    """the original checkpoint: its index byte for byte, every shard it names present, the sidecar's tensors in their
    shards with the same dtype / shape / size"""
    ip = os.path.join(src, INDEX)
    if not os.path.isfile(ip):
        stop(f"{ip} not found — give the folder of {man['base']['repo']}")
    if sha256_file(ip) != man["base"]["index_sha256"]:
        stop(f"{ip} is not {man['base']['repo']} @ {man['base']['revision'][:8]}'s index (sha256 differs) — the sidecar "
             "is for that checkpoint only")
    if not os.path.isfile(os.path.join(src, "params.json")):
        stop(f"{src}: params.json missing")
    wm = json.load(open(ip))["weight_map"]
    heads = {}
    for f in sorted(set(wm.values())):
        p = os.path.join(src, f)
        if not os.path.isfile(p):
            stop(f"{p} not found (the checkpoint is incomplete)")
        heads[f] = header(p)[0]
    return wm, heads


def check_sidecar(path, man, wm, heads):
    """the sidecar's tensors: exactly the manifest's keys, each one of the original's (same dtype / shape)"""
    h, _ = header(path)
    if sorted(h) != sorted(man["keys"]):
        stop(f"{path}: not the {len(man['keys'])} tensors tools/ablit.json lists")
    for k, d in h.items():
        o = heads.get(wm.get(k), {}).get(k) if heads else None
        if heads and (not o or o["dtype"] != d["dtype"] or o["shape"] != d["shape"]):
            stop(f"{k}: the sidecar's dtype / shape is not the original's")


def build(a, man):
    src = os.path.realpath(a.checkpoint.rstrip("/"))
    dst = os.path.realpath(a.out.rstrip("/")) if a.out else src + "-Uncensored"
    if dst == src or dst.startswith(src + os.sep):
        stop("the new folder is the original (or inside it)")
    if os.path.exists(dst):
        stop(f"{dst} exists")
    t0 = time.time()
    wm, heads = check_source(src, man)
    say(f"{src}: {man['base']['repo']} @ {man['base']['revision'][:8]}")
    if a.sidecar and (not os.path.isfile(a.sidecar) or os.path.getsize(a.sidecar) != man["sidecar_bytes"]
                      or sha256_file(a.sidecar) != man["sidecar_sha256"]):
        stop(f"{a.sidecar}: not the sidecar tools/ablit.json names (size / sha256)")
    part = dst + ".part"
    os.makedirs(part, exist_ok=True)  # (an earlier unfinished run: its files are made again, a partial download resumed)
    for root, dirs, files in os.walk(part, topdown=False):
        for f in files:
            p = os.path.join(root, f)
            if os.path.relpath(p, part) != man["sidecar"] + ".part":
                os.remove(p)
        for d in dirs:
            os.rmdir(os.path.join(root, d))
    old = {}
    sp = os.path.join(src, "SHA256SUMS")
    if os.path.isfile(sp):
        for line in open(sp):
            if line.strip():
                v, rel = line.rstrip("\n").split("  ", 1)
                old[rel] = v
    linked = []
    for root, dirs, files in os.walk(src):
        rr = os.path.relpath(root, src)
        for d in dirs:
            os.makedirs(os.path.join(part, rr, d), exist_ok=True)
        for f in files:
            rel = os.path.normpath(os.path.join(rr, f))
            if rel in (INDEX, "SHA256SUMS", "ABLIT.json", man["sidecar"]):
                continue
            try:
                os.link(os.path.join(src, rel), os.path.join(part, rel))
            except OSError as e:
                stop(f"hard link of {rel}: {e} — the new folder must be on the same disk as the original")
            linked.append(rel)
    side = os.path.join(part, man["sidecar"])
    if a.sidecar:
        shutil.copyfile(a.sidecar, side)
        if sha256_file(side) != man["sidecar_sha256"]:
            stop(f"{side}: the copy's sha256 differs")
        say(f"sidecar from {a.sidecar}")
    else:
        say(f"{man['repo']} @ {man['revision'][:8]}: {man['sidecar']} ({man['sidecar_bytes'] / 1e9:.2f} GB)")
        download(man["repo"], man["revision"], man["sidecar"], side, man["sidecar_sha256"], man["sidecar_bytes"])
    check_sidecar(side, man, wm, heads)
    idx = json.load(open(os.path.join(src, INDEX)))
    for k in man["keys"]:
        idx["weight_map"][k] = man["sidecar"]
    with open(os.path.join(part, INDEX), "w") as f:
        json.dump(idx, f, indent=2)
        f.write("\n")
    meta = {"what": man["what"], "sidecar_repo": f"{man['repo']}@{man['revision']}", "source": man["source"],
            "base": man["base"], "original_folder": src, "sidecar": man["sidecar"], "sidecar_sha256": man["sidecar_sha256"],
            "keys": man["keys"], "made": time.strftime("%Y-%m-%d %H:%M:%S"), "by": "tools/ablit.py"}
    with open(os.path.join(part, "ABLIT.json"), "w") as f:
        json.dump(meta, f, indent=1)
    sums = dict(old)
    sums[man["sidecar"]] = man["sidecar_sha256"]
    for rel in (INDEX, "ABLIT.json"):
        sums[rel] = sha256_file(os.path.join(part, rel))
    sums = {k: v for k, v in sums.items() if os.path.exists(os.path.join(part, k))}
    with open(os.path.join(part, "SHA256SUMS"), "w") as f:
        f.write("".join(f"{sums[k]}  {k}\n" for k in sorted(sums)))
    for rel in linked:  # the original is untouched: every linked file still its own
        if os.stat(os.path.join(part, rel)).st_ino != os.stat(os.path.join(src, rel)).st_ino:
            stop(f"{rel}: not a hard link of the original")
    os.rename(part, dst)
    say(f"{dst}: {len(linked)} files linked from the original, {man['sidecar']} (sha256 {man['sidecar_sha256'][:16]}), "
        f"the index re-pointed for {len(man['keys'])} tensors · {time.time() - t0:.0f} s")
    say(f"next: paths.weights = \"{dst}\" (serve.local.toml). Refusals are removed — your own responsibility")


def check(folder, man):
    folder = folder.rstrip("/")
    ip, sp = os.path.join(folder, INDEX), os.path.join(folder, man["sidecar"])
    for p in (ip, sp):
        if not os.path.isfile(p):
            stop(f"{p} not found")
    wm = json.load(open(ip))["weight_map"]
    bad = [k for k in man["keys"] if wm.get(k) != man["sidecar"]]
    if bad or sum(1 for v in wm.values() if v == man["sidecar"]) != len(man["keys"]):
        stop(f"{ip}: the index does not point exactly the {len(man['keys'])} at {man['sidecar']}")
    check_sidecar(sp, man, wm, None)
    if sha256_file(sp) != man["sidecar_sha256"]:
        stop(f"{sp}: sha256 is not the one tools/ablit.json names")
    say(f"{folder}: the index points the {len(man['keys'])} at {man['sidecar']} (sha256 {man['sidecar_sha256'][:16]}) — ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("checkpoint", nargs="?")
    ap.add_argument("--out", default="")
    ap.add_argument("--sidecar", default="")
    ap.add_argument("--check", default="")
    a = ap.parse_args()
    man = json.load(open(MANIFEST))
    if a.check:
        return check(a.check, man)
    if not a.checkpoint:
        ap.error("the checkpoint folder")
    return build(a, man)


if __name__ == "__main__":
    sys.exit(main())
