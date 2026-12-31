#!/usr/bin/env python3
"""test_gdp_forms.py — P4876 gdp_dec_cake / P4877 gdp_pf_safe: the GDP gate forms of the fork's own kernels
(no weights; one GPU; tests/bind/gdp.cpp + kernels/gdp gdp_test_gates):
  forms  on 2^20 inputs (the decay input over [−110, 40] with the threshold's edges, dt_bias / A_log of the checkpoint's
         range, β logits over [−40, 40], sums of squares and q values) —
         decode / verify (P4876): our DecCake policy's e^g and β == the Cake kernel's statements (FlashInfer 0.7.6.post1
         cake_gdp_backend, copied as written) bitwise; q̂'s factor v · (rsqrt · 128^-½) == Cake's; today's forms (IEEE
         expf / logf, 1 / (1 + expf), (q / sqrt) · s): how many differ.
         prefill (P4877): our PfcSafe log2 gate == cuDNN Frost's safe_gate formula (gdn_prefill_f16.py + softplus2, its
         fastmath exp / log as CUDA's __expf / __logf) bitwise; today's (A · softplus) · log2 e: how many differ.
  rules  with P4876 on (the binding's run / verify / commit, random states and rows, B 4 × 4 rows): verify core == the
         plain decode's bitwise, verify + commit n == plain on n rows (states) bitwise, c = 1 rows == the same rows at c = 4
  node, dev container:  python3 engine/tests/test_gdp_forms.py"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

dev = torch.device("cuda")
m = ext.load("gdp", ["src/kernels/gdp/gdp.cu", "src/core/weights.cc", "src/model/patches.cc"],
             log="/tmp/build-gdp-forms.log")
gen = torch.Generator(device=dev).manual_seed(1)
bad = 0


def bits(t):
    return t.contiguous().view(torch.int32)


def cmp(what, a, b, base=None):
    global bad
    ok = torch.equal(bits(a), bits(b))
    nd = int((bits(a) != bits(b)).sum())
    msg = f"[forms] {what}: {'bitwise equal' if ok else f'DIFFERS in {nd}'}"
    if base is not None:
        nb = int((bits(base) != bits(b)).sum())
        msg += f" · today's form differs in {nb} ({nb / b.numel():.3%})"
    if not ok:
        bad += 1
    print(msg)


# ---- elementwise forms --------------------------------------------------------------------------------------------
n = 1 << 20
edge = torch.tensor([19.999998, 20.0, 20.000002, -20.0, 0.0, -0.0, -87.5, -103.9], device=dev).repeat(512)
x = torch.cat([torch.linspace(-110.0, 40.0, n - edge.numel(), device=dev), edge])
x = x[torch.randperm(n, device=dev, generator=gen)].contiguous()
alog = ((torch.rand(n, generator=gen, device=dev) * 2 - 1) * 2).bfloat16().float()  # stored bf16 (exact in fp32)
dtb = (torch.rand(n, generator=gen, device=dev) * -6).bfloat16().float()
bl = ((torch.rand(n, generator=gen, device=dev) * 2 - 1) * 40).bfloat16().float()   # β logits (bf16 projection out)
qv = torch.randn(n, generator=gen, device=dev).bfloat16().float()
A = (-torch.exp(alog.double())).float()  # today's host −exp(A_log) (gdp_upload: std::exp, correctly rounded)
B = torch.cat([bl, qv, A]).contiguous()
eg0, be0 = m.gates(x, dtb, alog, B, 0)
eg1, be1 = m.gates(x, dtb, alog, B, 1)
eg2, be2 = m.gates(x, dtb, alog, B, 2)
cmp("decode e^g: P4876 (DecCake) == Cake's statements", eg1, eg2, eg0)
cmp("decode β: P4876 == Cake's approx_rcp(1 + __expf(−b))", be1, be2, be0)
g3, _ = m.gates(x, dtb, alog, B, 3)
g4, _ = m.gates(x, dtb, alog, B, 4)
g5, _ = m.gates(x, dtb, alog, B, 5)
cmp("prefill log2 gate: P4877 (PfcSafe) == Frost's safe_gate", g4, g5, g3)
ss = (torch.rand(n, generator=gen, device=dev) * 300 + 1e-3).contiguous()  # Σq² of a 128-wide bf16 row (≈ 128 at unit q)
Bq = torch.cat([bl, qv, A]).contiguous()
q6, _ = m.gates(ss, dtb, alog, Bq, 6)
q7, _ = m.gates(ss, dtb, alog, Bq, 7)
q8, _ = m.gates(ss, dtb, alog, Bq, 8)
cmp("decode q̂: P4876 (L2::cake) == Cake's q · (rsqrt · scale)", q7, q8, q6)

# ---- the policy's own contracts with P4876 on (run / verify / commit) -----------------------------------------------
GH, GU, GDK, GDV = 12, 3, 128, 64
GQKV = GH * GDK + GH * GU * GDK + GH * GU * GDV
GZ0, GD0 = GQKV, GQKV + GH * GDV
GB0, GN = GD0 + GH, GD0 + GH + GH * GU
GSB = GH * GDV * GDK * 4
cw = (torch.randn(GQKV, 4, generator=gen, device=dev) * 0.3).bfloat16()
al = (torch.rand(GH, generator=gen, device=dev) * 2 - 1).bfloat16().float()
dt = (torch.rand(GH, generator=gen, device=dev) * -6).bfloat16().float()
nw = (1 + torch.randn(GH * GDV, generator=gen, device=dev) * 0.1).bfloat16()
m.set_weights(cw, al, dt, nw)
dflt = m.patch_on("gdp_dec_cake")
m.set_patch("gdp_dec_cake", True)
sb, rb = m.state_bytes(), m.rec_bytes()
st = torch.zeros(8, sb, dtype=torch.uint8, device=dev)
for i in range(8):
    if i != 2:
        st[i, :GSB].view(torch.float32).copy_(torch.randn(GH * GDV * GDK, generator=gen, device=dev) * 0.05)
        st[i, GSB:].view(torch.bfloat16).copy_((torch.randn(3 * GQKV, generator=gen, device=dev) * 0.5).bfloat16())


def ys(T):
    y = torch.empty(T, GN, device=dev)
    y[:, :GQKV] = torch.randn(T, GQKV, generator=gen, device=dev) * 0.5
    y[:, GZ0:GD0] = torch.randn(T, GH * GDV, generator=gen, device=dev)
    y[:, GD0:GB0] = torch.randn(T, GH, generator=gen, device=dev)
    y[:, GB0:] = torch.randn(T, GH * GU, generator=gen, device=dev) * 1.5
    return y.bfloat16()


def emp(M):
    return torch.empty(M, GH * GDV, dtype=torch.bfloat16, device=dev)


rows, cores = 4, {}
yV = ys(4 * rows)
for Bn, keep in ((1, [2]), (4, [1, 4, 2, 3])):
    M, sl = Bn * rows, list(range(Bn))
    ss_ = [rows * b for b in range(Bn + 1)]
    y = yV[:M]
    stv, rec, cv = st.clone(), torch.zeros(8, rb, dtype=torch.uint8, device=dev), emp(M)
    m.verify(y, stv, rec, sl, sl, sl, [0] * Bn, ss_, cv)
    cores[Bn] = cv
    stp, cp = st.clone(), emp(M)
    m.run(0, y, stp, sl, ss_, cp)
    cmp(f"P4876 on, M {M}: verify core == plain decode", cv, cp)
    m.commit(stv, rec, sl, sl, keep)
    stn = st.clone()
    for b in range(Bn):
        m.run(0, y[ss_[b]:ss_[b] + keep[b]], stn, [b], [0, keep[b]], emp(keep[b]))
    cmp(f"P4876 on, M {M}: verify + commit n {keep} == plain on n rows (states)", stv[:Bn].float(), stn[:Bn].float())
cmp("P4876 on: c = 1 rows == the same rows at c = 4 (verify core)", cores[1], cores[4][:rows])
m.set_patch("gdp_dec_cake", dflt)
print(f"[forms] {'ALL OK' if bad == 0 else f'{bad} FAILED'}")
sys.exit(1 if bad else 0)
