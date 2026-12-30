#!/usr/bin/env python3
"""test_lr_fetch.py — P3306 / P3307's draft factor at a start, without a GPU (server/lrbuild.py with this model's hooks,
server/model.py: LR_RELEASE, lr_key, lr_release_ok, lr_tool_args) on a small fake checkpoint and factor, a local HTTP
server in the Hugging Face resolve layout and a stand-in engine (draft_lr / mem_reclaim / patch_on):
  key      lr_key: the same for the same head, another for another rank / world / head (its first and last 16 MiB)
  fetch    an empty cache: the factor downloaded (HF_ENDPOINT), each file's sha256 checked, attached (draft_lr gets the
           cache folder and lr_b.bin's tag)
  cache    the next start: attached from the cache, no request to the server
  local    paths.weights/nano-lr256/ (./start.sh download's place): copied from there, no request
  sha      a file whose sha256 is not the release's: not attached, nothing left in the cache, a warning
  head     a checkpoint whose head differs from the release's: nothing fetched
  nofetch  M5N_LR_NO_FETCH=1: no request — the build starts (here it stops at the calibration contents: no tokenizer),
           one warning, nothing attached
  tool     lr_tool_args: the hook's dump beside lrbuild's (gd.dfl.r<rank>.bin) when it is there
  python3 engine/tests/test_lr_fetch.py      (the engine tree's root; stdlib only — any python ≥ 3.9)
Exit 1 on a failure."""
import hashlib
import http.server
import io
import json
import os
import shutil
import struct
import sys
import tempfile
import threading
from contextlib import redirect_stdout

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "server"), os.path.join(ROOT, "tools")]
import lrbuild  # noqa: E402
import model as M  # noqa: E402
import names  # noqa: E402

bad = []


def say(name, ok, msg):
    print(f"[lrf] {'ok  ' if ok else 'FAIL'} {name}: {msg}", flush=True)
    if not ok:
        bad.append(name)


def sha(b):
    return hashlib.sha256(b).hexdigest()


T = tempfile.mkdtemp(prefix="m5n-lrf-")
try:
    def ckpt(d, seed):  # a checkpoint folder: its index and one shard with output.weight [8192][3072] bf16 (48 MiB)
        os.makedirs(d)
        n = 8192 * 3072 * 2
        body = (hashlib.sha256(seed).digest() * (n // 32 + 1))[:n]
        hdr = json.dumps({"output.weight": {"dtype": "BF16", "shape": [8192, 3072], "data_offsets": [0, n]}}).encode()
        with open(os.path.join(d, "consolidated-00001-of-00001.safetensors"), "wb") as f:
            f.write(struct.pack("<Q", len(hdr)) + hdr + body)
        with open(os.path.join(d, M.CKPT_INDEX), "w") as f:
            json.dump({"weight_map": {"output.weight": "consolidated-00001-of-00001.safetensors"}}, f)
    md, md2 = os.path.join(T, "ckpt"), os.path.join(T, "ckpt2")
    ckpt(md, b"a"), ckpt(md2, b"b")
    M._HEAD_ID.clear()
    k0, k1 = M.lr_key(md, 0, 2, 1), M.lr_key(md, 1, 2, 1)
    say("key", k0 == M.lr_key(md, 0, 2, 1) and k0 != k1 and k0 != M.lr_key(md, 0, 1, 1) and
        M.lr_key(md2, 0, 2, 1) != k0, "same head → same key; rank, world, head → another")

    # the published factor (fake): files, their sha256, lr.json naming them
    files = {"lr_a.bin": os.urandom(1 << 20), "lr_b.bin": os.urandom(1 << 16)}
    meta = {"rank": 256, **{f: sha(b) for f, b in files.items()}}
    files["lr.json"] = json.dumps(meta).encode()
    rel = ("Plus-Ten/fake", "f" * 40, "nano-lr256", {f: (len(b), sha(b)) for f, b in files.items()}, M._head_ident(md))
    hits = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            f = self.path.rsplit("/", 1)[-1]
            ok = self.path.startswith(f"/{rel[0]}/resolve/{rel[1]}/{rel[2]}/") and f in files
            self.send_response(200 if ok else 404)
            self.end_headers()
            if ok:
                self.wfile.write(served.get(f, files[f]))

        def log_message(self, *a):
            pass
    served = {}
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    os.environ["HF_ENDPOINT"] = f"http://127.0.0.1:{srv.server_port}"
    lrbuild.CACHE = os.path.join(T, "cache")
    M.LR_RELEASE = rel

    class Eng:  # the binding's part lrbuild uses
        def __init__(self):
            self.calls = []

        def patch_on(self, n):
            return True

        def draft_lr(self, d, tag):
            self.calls.append((d, tag))
            return "" if d else "no factor files"

        def mem_reclaim(self):
            return 0.0

    S = {"cluster": {"world": 2}, "server": {"memory_floor_gib": 8}}
    tag = int(meta["lr_b.bin"][:6], 16)

    import qlog

    def start(E, d=md):
        qlog._warn_counts.clear()  # (its warnings print once a process: every start here says its own)
        buf = io.StringIO()
        with redirect_stdout(buf):
            lrbuild.run(E, 0, S, d)
        return buf.getvalue()

    E = Eng()
    out = start(E)
    fin = os.path.join(lrbuild.CACHE, hashlib.sha256(k0.encode()).hexdigest()[:16])
    got = E.calls[-1] if E.calls else ("", 0)
    say("fetch", got == (fin, tag) and len(hits) == 3 and all(open(os.path.join(fin, f), "rb").read() == b
                                                             for f, b in files.items()),
        f"{len(hits)} requests, attached {got[0] == fin} (tag {got[1]:06x}) · {out.strip().splitlines()[-1][:90]}")
    n = len(hits)
    E = Eng()
    out = start(E)
    say("cache", E.calls == [(fin, tag)] and len(hits) == n, f"{len(hits) - n} requests, draft_lr calls {len(E.calls)}")

    shutil.rmtree(lrbuild.CACHE)
    os.makedirs(os.path.join(md, rel[2]))
    for f, b in files.items():
        open(os.path.join(md, rel[2], f), "wb").write(b)
    E = Eng()
    start(E)
    say("local", E.calls[-1] == (fin, tag) and len(hits) == n, f"{len(hits) - n} requests (from {rel[2]}/)")
    shutil.rmtree(os.path.join(md, rel[2]))

    shutil.rmtree(lrbuild.CACHE)
    served["lr_a.bin"] = files["lr_a.bin"][:-1] + b"\0"
    E = Eng()
    out = start(E)
    say("sha", E.calls[-1][0] == "" and not os.path.exists(fin) and "sha256 differs" in out,
        f"attached {bool(E.calls[-1][0])}, cache folder {os.path.exists(fin)}, warned {'sha256 differs' in out}")
    served.clear()

    n = len(hits)
    E = Eng()
    start(E, md2)
    say("head", len(hits) == n and E.calls[-1][0] == "", f"{len(hits) - n} requests for another head")

    os.environ[names.env("LR_NO_FETCH")] = "1"
    n = len(hits)
    E = Eng()
    out = start(E)
    del os.environ[names.env("LR_NO_FETCH")]
    say("nofetch", len(hits) == n and E.calls[-1][0] == "" and "skipped" in out and "serving without it" in out,
        f"{len(hits) - n} requests · {' | '.join(x[:60] for x in out.strip().splitlines()[-2:])}")

    st = os.path.join(T, "gd.r1.bin")
    a0 = M.lr_tool_args(st)
    open(os.path.join(T, "gd.dfl.r1.bin"), "wb").write(b"\0" * 6144)
    a1 = M.lr_tool_args(st)
    say("tool", "--dstates" not in a0 and a1[:2] == ["--dstates", os.path.join(T, "gd.dfl.r1.bin")],
        f"without the hook's dump {a0} · with it {a1[:2]}")
    srv.shutdown()
finally:
    shutil.rmtree(T, ignore_errors=True)
print(f"[lrf] {'PASS' if not bad else 'FAIL ' + ', '.join(bad)}", flush=True)
sys.exit(1 if bad else 0)
