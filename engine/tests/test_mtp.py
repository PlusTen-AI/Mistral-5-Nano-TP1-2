#!/usr/bin/env python3
"""test_mtp.py — the MTP drafter (engine/src/model/mtp.{h,cc}, kernels/mtp) on the checkpoint's `mtp_*` weights against
the S1 reference (tools/ref/m5n_ref.py, prompt `short`: its prompt rows, 16 greedy decode rows and the 17 draft rounds of
3), both TP2 ranks on one GPU (tests/bind/mtp_test.cpp, eager). One run:
  A  target head (the official bf16 lm_head, fp32 logits), whole chain of 3, greedy — the reference's arithmetic:
       taps of round 0 (u, att, r, g of steps 0 … 2, chain steps while the drafts agree): relative L2 ≤ 1e-2
       logits of every draft (while the round's drafts agree): relative L2 ≤ 1e-2
       drafts: equal, or at a reference near-tie (its logit of our draft within 0.1 of its top) — the round's later
       drafts then follow other inputs (not compared)
       ranks: drafts and logit rows bitwise the same on both ranks
  B  the NVFP4 head copy (draft-only), whole chain: draft agreement with the reference (reported, no bar: the drafter's
     precision is free)
  C  the NVFP4 head under P684 / P809 (the pieces path: the chain cut by core/spec SpecRule): every kept draft bitwise
     B's at the same place
  D  T 1.0, round 0, NVFP4 head: drawn drafts, core/spec's q rows of the slot bitwise the draft logit rows (the path)
  E  lengths() with a cost table (host rule, mtp_len.h) — the bind's call path (its cases: tests/cpu/test_mtp_len.cpp)
  python3 engine/tests/test_mtp.py [--build] [--model /models] [--ref /work/ref/s1] [--table /work/dev/mtp/table.tsv]
Exit 1 on any failure (B reported only)."""
import argparse
import os
import subprocess
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/models")
ap.add_argument("--ref", default="/work/ref/s1")
ap.add_argument("--table", default="/work/dev/mtp/table.tsv" if os.path.isdir("/work/dev/mtp") else "/tmp/m5n-table.tsv")
ap.add_argument("--build", action="store_true", help="compile the binding only (no GPU work)")
a = ap.parse_args()
SRC = ["src/model/mtp.cc", "src/model/patches.cc", "src/model/moe_load.cc", "src/kernels/mtp/mtp_k.cu",
       "src/kernels/moe/moe.cu", "src/kernels/dsa/dsa.cu", "src/kernels/gemm/gemm.cu", "src/kernels/linear/linear.cu",
       "src/kernels/misc/misc.cu", "src/kernels/dsk/dsk.cu", "src/kernels/sample/sample.cu",
       "src/kernels/sample/penalty.cu", "src/kernels/sample/p809_greedy_conf.cu", "src/kernels/comm/rdma_ar.cu",
       "src/kernels/comm/ring.cu", "src/core/cache.cc", "src/core/kv_pool.cc", "src/core/step.cc", "src/core/stage.cc",
       "src/core/spec.cc", "src/core/weights.cc", "src/core/comm.cc", "src/core/program.cc", "src/core/lanes.cc"]
HEAD_T, HEAD_FP4 = 0, 1
bad = []


def say(name, ok, msg):
    print(f"[mtp] {'ok  ' if ok else 'FAIL'} {name}: {msg}", flush=True)
    if not ok:
        bad.append(name)


def rel(x, y):
    x, y = x.float(), y.float()
    return float((x - y).norm() / y.norm().clamp_min(1e-30))


t0 = time.time()
log = "/tmp/mtp-build.log"
try:
    M = ext.load("mtp_test", SRC, log=log, ldflags=ext.ENGINE_LDFLAGS)
except Exception:
    print("".join(open(log).readlines()[-80:]), flush=True)
    raise
print(f"[mtp] built in {time.time() - t0:.0f} s", flush=True)
if a.build:
    sys.exit(0)
if not os.path.exists(a.table):
    os.makedirs(os.path.dirname(a.table), exist_ok=True)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools/tensor_table.py"), a.model, a.table, "--world", "2"],
                   check=True, stdout=subprocess.DEVNULL)

# ---- the reference ----------------------------------------------------------------------------------------------------
P = load_file(os.path.join(a.ref, "short.safetensors"), device="cuda")
G = load_file(os.path.join(a.ref, "short.gen.safetensors"), device="cuda")
D = load_file(os.path.join(a.ref, "short.draft.safetensors"), device="cuda")
ids = P["ids"].tolist()
T = len(ids)
assert P["pos_sel"].tolist() == list(range(T)), "short: every prompt row saved"
hp = P["hidden"].to(torch.bfloat16).contiguous()
gen = G["gen_ids"].tolist()
gh = G["gen_hidden"].to(torch.bfloat16).contiguous()
want = D["drafts"].tolist()
NR, ND = len(want), len(want[0])
assert D["rows"].tolist() == list(range(T - 1, T - 1 + NR)) and D["bonus"].tolist() == gen[:NR]
nxt = ids[1:] + [-1]
print(f"[mtp] reference: prompt {T} rows, {NR} rounds of {ND} drafts", flush=True)

t0 = time.time()
M.setup(a.model, a.table, 1, 4096)
print(f"[mtp] ranks ready in {time.time() - t0:.0f} s", flush=True)

# ---- A: target head, the reference's arithmetic ----------------------------------------------------------------------
A = M.rounds(hp, nxt, gen, gh, NR, HEAD_T, ND, 0.0, 0)
say("A ranks", A["ranks_same"], "drafts and logit rows of both ranks bitwise the same" if A["ranks_same"] else "differ")
eq = ties = 0
worst_lg = 0.0
fails = []
for i in range(NR):
    ours = A["drafts0"][i]
    for k in range(ND):
        rl = D["logits"][i, k]
        worst_lg = max(worst_lg, rel(A["logits"][i, k], rl))
        if ours[k] == want[i][k]:
            eq += 1
            continue
        gap = float(rl.max() - rl[ours[k]])
        if gap < 0.1:
            ties += 1
        else:
            fails.append((i, k, ours[k], want[i][k], gap))
        break  # later drafts of the round follow other inputs
say("A drafts", not fails, f"{eq} equal, {ties} at a reference near-tie, {len(fails)} other" +
    (f" — first (round, step, ours, ref, ref gap): {fails[:3]}" if fails else ""))
say("A logits", worst_lg <= 1e-2, f"relative L2 at most {worst_lg:.2e} over the compared drafts (≤ 1e-2)")
n0 = 0
while n0 < ND and A["drafts0"][0][n0] == want[0][n0]:
    n0 += 1
worst = []
for k in range(min(ND, n0 + 1)):
    for name in ("u", "att", "r", "g"):
        ref = D[f"step{k}.{name}"].reshape(-1)
        worst.append((rel(A[name][k], ref), f"step{k}.{name}"))
w = max(worst)
say("A taps", w[0] <= 1e-2, f"round 0 steps 0…{min(ND, n0 + 1) - 1}: relative L2 at most {w[0]:.2e} ({w[1]}); " +
    " ".join(f"{n} {v:.1e}" for v, n in worst))

# ---- B: the NVFP4 head copy ------------------------------------------------------------------------------------------
B = M.rounds(hp, nxt, gen, gh, NR, HEAD_FP4, ND, 0.0, 0)
agree = sum(int(B["drafts0"][i][k] == want[i][k]) for i in range(NR) for k in range(ND))
first = sum(int(B["drafts0"][i][0] == want[i][0]) for i in range(NR))
same_t = sum(int(B["drafts0"][i][k] == A["drafts0"][i][k]) for i in range(NR) for k in range(ND))
print(f"[mtp] info B NVFP4 head: drafts equal to the reference {agree}/{NR * ND} (first drafts {first}/{NR}), "
      f"to the bf16 head's {same_t}/{NR * ND}; ranks {'same' if B['ranks_same'] else 'DIFFER'}", flush=True)
if not B["ranks_same"]:
    bad.append("B ranks")

# ---- C: P684 / P809 pieces -------------------------------------------------------------------------------------------
C = M.rounds(hp, nxt, gen, gh, NR, HEAD_FP4, 0, 0.0, 0)
okc = all(C["drafts0"][i] == B["drafts0"][i][:len(C["drafts0"][i])] and len(C["drafts0"][i]) >= 1 for i in range(NR))
cnt = [len(x) for x in C["drafts0"]]
say("C pieces", okc and C["ranks_same"], f"drafts a round {cnt} (round 0: rule.fixed), each kept draft = B's")

# ---- D: drawn drafts -------------------------------------------------------------------------------------------------
Dd = M.rounds(hp, nxt, gen, gh, 1, HEAD_FP4, ND, 1.0, 7)
okd = Dd["qs_ok"] and Dd["ranks_same"] and len(Dd["drafts0"][0]) == ND and all(0 <= t < 262144 for t in Dd["drafts0"][0])
say("D drawn", okd, f"drafts {Dd['drafts0'][0]} q {[round(x, 3) for x in Dd['qp0'][0]]}; q rows = draft logits, ranks same")

# ---- E: lengths() ----------------------------------------------------------------------------------------------------
ms = [20.0 + 3.0 * R for B_ in range(4) for R in range(17)]
k = M.lengths([[0.9, 0.8, 0.7], [0.95, 0.3, 0.9]], ms, 16, [0.8, 0.7, 0.65])
say("E lengths", k == [3, 2], f"{k} (the host rule on these numbers: [3, 2])")

M.close()
print(f"[mtp] {'OK' if not bad else 'FAILED: ' + ', '.join(bad)}", flush=True)
sys.exit(1 if bad else 0)
