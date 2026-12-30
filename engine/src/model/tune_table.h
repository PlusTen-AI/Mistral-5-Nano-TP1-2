// tune_table.h — Mistral 5 Nano: P900 tune's table (core/tune.h), read by the build. The calls below are this model's
// linear / format GEMM calls a rank makes (TP2; the MTP layer's shapes the trunk shares are not repeated — its kv view
// [512] takes wq_b's key) that a library family chooses for: MXFP8 W8A8 (the BF16 + qscale trunk, kernels/gemm with the
// fork's ActMxBc and the clamped ReLU² c 16 — PLUS_TUNE_GEMM) and bf16 kernels/linear (P004 prefill tile, P115 / P165
// decode warps). The routed experts (kernels/moe, lat_a8.cuh) have one schedule: no family. tools/tune.py measures the
// same-bit candidates on one GPU with random weights and rewrites the rows after its mark (edit the calls only).
// PLUS_TUNE_CALL(name, lib, fmt, "parts", k, epi, "kinds", w12, split) — fields: tools/tune.py
PLUS_TUNE_GEMM(1, 16)
PLUS_TUNE_CALL("dsa.qkv", gemm, a8, "4608", 3072, bf16, "dec pf", -, 0)
PLUS_TUNE_CALL("dsa.wq_b / mtp.kv", gemm, a8, "512", 3072, bf16, "dec pf", -, 0)
PLUS_TUNE_CALL("dsa.wo", gemm, a8, "3072", 4096, bf16, "dec pf", -, 0)
PLUS_TUNE_CALL("dense.w1", gemm, a8, "6144", 3072, relu2, "dec pf", -, 0)
PLUS_TUNE_CALL("dense.w2", gemm, a8, "3072", 6144, bf16, "dec pf", -, 0)
PLUS_TUNE_CALL("shared.w1", gemm, a8, "2048", 3072, relu2, "dec pf", -, 0)
PLUS_TUNE_CALL("shared.w2", gemm, a8, "3072", 2048, bf16, "dec pf", -, 0)
PLUS_TUNE_CALL("mtp_linear", gemm, a8, "3072", 3072, bf16, "dec pf", -, 0)
PLUS_TUNE_CALL("mtp.q", gemm, a8, "4096", 3072, bf16, "dec", -, 0)
PLUS_TUNE_CALL("gdp.in", lin, bf16, "9264", 3072, bf16, "dec pf", none, 0)
PLUS_TUNE_CALL("gdp.wo / moe.up", lin, bf16, "3072", 768, bf16, "dec pf", none, 0)
PLUS_TUNE_CALL("moe.down", lin, bf16, "768", 3072, bf16, "dec pf", none, 0)
PLUS_TUNE_CALL("dsa.ikw", lin, bf16, "132", 3072, bf16, "dec pf", none, 0)
PLUS_TUNE_CALL("moe.router", lin, bf16, "512", 3072, f32, "dec pf", none, 0)
PLUS_TUNE_CALL("moe.down half (P4804)", lin, bf16, "384", 3072, bf16, "dec", dec, 2)
PLUS_TUNE_CALL("lm_head half", lin, bf16, "131072", 3072, f32, "dec", none, 0)
// rows — tools/tune.py on NVIDIA GB10 (family, fmt, n, k, epi, M lo, M hi, pick)
PLUS_TUNE(3, 3, 4608, 3072, 0, 129, 512, 5)
PLUS_TUNE(2, 3, 512, 3072, 0, 33, 64, 64)
PLUS_TUNE(3, 3, 512, 3072, 0, 513, 1024, 1)
PLUS_TUNE(3, 3, 3072, 4096, 0, 257, 512, 5)
PLUS_TUNE(2, 3, 6144, 3072, 9, 17, 24, 8)
PLUS_TUNE(2, 3, 6144, 3072, 9, 65, 128, 32)
PLUS_TUNE(3, 3, 6144, 3072, 9, 129, 512, 5)
PLUS_TUNE(3, 3, 3072, 6144, 0, 257, 512, 5)
PLUS_TUNE(3, 3, 2048, 3072, 9, 257, 512, 5)
PLUS_TUNE(3, 3, 3072, 2048, 0, 129, 512, 5)
PLUS_TUNE(3, 3, 3072, 3072, 0, 257, 512, 5)
PLUS_TUNE(1, 0, 3072, 768, 0, 129, 256, 0)
PLUS_TUNE(0, 3, 384, 3072, 0, 1, 4, 4)
PLUS_TUNE(0, 3, 384, 3072, 0, 5, 32, 2)
