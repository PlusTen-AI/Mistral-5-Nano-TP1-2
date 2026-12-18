# fork_dsa.py — the DSA Triton kernels of Mistral's vLLM fork, verbatim (the op reference of engine/tests/test_dsa.py):
# Mistral5-NemoChonk-Preview @16916ca8d880553d3fa46e40715654c1b6d2f2c3 (Apache-2.0; NOTICE),
# vllm/models/mistral/mistral_large5/nvidia/ sparse_mqa_fp8_cache.py 16–67, indexer.py 92–362 (the four kernels),
# sparse_mqa_triton.py 28–302, 394–484, 674–714. Only the imports are this file's (vllm.triton_utils → triton; LOG2E /
# LOGE2 as vllm defines them; pack_ue8m0_x4 is referenced only under MX_SCALE, which the tests leave False).
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math

import triton
import triton.language as tl

LOG2E = math.log2(math.e)
LOGE2 = math.log(2)


@triton.jit
def pack_ue8m0_x4(x):  # (stand-in: MX scales are not used by the tests)
    return x


# ---- sparse_mqa_fp8_cache.py ----
FP8_ROW_BYTES = 528
_HEAD_SIZE = 256
_GROUP = 128


@triton.jit
def _write_fp8_rows_kernel(
    key_ptr: tl.tensor,
    value_ptr: tl.tensor,
    key_stride: tl.tensor,
    value_stride: tl.tensor,
    cache_ptr: tl.tensor,
    block_stride: tl.tensor,
    slot_mapping_ptr: tl.tensor,
    block_size: tl.tensor,
    amax_floor: tl.tensor,
    HEAD_SIZE: tl.constexpr,
    GROUP: tl.constexpr,
    ROW_BYTES: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slot_mapping_ptr + token).to(tl.int64)
    if slot < 0:
        return
    row = (
        cache_ptr
        + (slot // block_size) * block_stride
        + (slot % block_size) * ROW_BYTES
    )
    scales = (row + 2 * HEAD_SIZE).to(tl.pointer_type(tl.float32))
    cols = tl.arange(0, GROUP)
    for part in tl.static_range(2):
        if part == 0:
            src = key_ptr + token * key_stride
        else:
            src = value_ptr + token * value_stride
        for group in tl.static_range(HEAD_SIZE // GROUP):
            x = tl.load(src + group * GROUP + cols).to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(x), axis=0), amax_floor.to(tl.float32))
            scale = amax / 448.0
            tl.static_assert(scale.dtype == tl.float32)
            scale = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(
                tl.float32, bitcast=True
            )
            quant_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
            quant = tl.clamp(x * quant_scale, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(
                row + part * HEAD_SIZE + group * GROUP + cols,
                quant.to(tl.uint8, bitcast=True),
            )
            tl.store(scales + part * (HEAD_SIZE // GROUP) + group, scale)


# ---- indexer.py ----
@triton.jit
def _ue8m0_scale_from_amax(
    amax: tl.tensor,
    amax_floor: tl.tensor,
    fp8_max: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor]:
    """Compute upward power-of-two FP32 scale and zero-safe reciprocal."""
    amax = tl.maximum(amax, amax_floor.to(tl.float32))
    scale = amax / fp8_max
    tl.static_assert(scale.dtype == tl.float32)
    scale_bits = (scale.to(tl.uint32, bitcast=True) + 0x007FFFFF) & 0x7F800000
    scale = scale_bits.to(tl.float32, bitcast=True)
    quant_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
    return scale, quant_scale


@triton.jit
def _fused_indexer_q_quant_scale_kernel(
    q_ptr: tl.tensor,
    q_s0: tl.tensor,
    q_s1: tl.tensor,
    weights_ptr: tl.tensor,
    weights_s0: tl.tensor,
    q_fp8_ptr: tl.tensor,
    q_fp8_s0: tl.tensor,
    q_fp8_s1: tl.tensor,
    weights_out_ptr: tl.tensor,
    weights_out_s0: tl.tensor,
    topk_indices_ptr: tl.tensor,
    topk_indices_s0: tl.tensor,
    weights_scale: tl.tensor,
    amax_floor: tl.tensor,
    N_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_BLOCK_SIZE: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    CLEAR_TOPK: tl.constexpr,
    TOPK_TOKENS: tl.constexpr,
    TOPK_CLEAR_BLOCK_SIZE: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)

    offsets = tl.arange(0, HEAD_BLOCK_SIZE)
    mask = offsets < HEAD_DIM
    out_base = q_fp8_ptr + token * q_fp8_s0 + head * q_fp8_s1

    if head < N_HEADS:
        vals = tl.load(
            q_ptr + token * q_s0 + head * q_s1 + offsets, mask=mask, other=0.0
        ).to(tl.float32)
        q_scale, quant_scale = _ue8m0_scale_from_amax(
            tl.max(tl.abs(vals)), amax_floor, FP8_MAX
        )
        quant = tl.clamp(vals * quant_scale, FP8_MIN, FP8_MAX).to(
            q_fp8_ptr.dtype.element_ty
        )
        tl.store(out_base + offsets, quant, mask=mask)
        weight = tl.load(weights_ptr + token * weights_s0 + head).to(tl.float32)
        tl.store(
            weights_out_ptr + token * weights_out_s0 + head,
            weight * q_scale * weights_scale,
        )
    else:
        zeros = tl.zeros((HEAD_BLOCK_SIZE,), dtype=q_fp8_ptr.dtype.element_ty)
        tl.store(out_base + offsets, zeros, mask=mask)
        tl.store(weights_out_ptr + token * weights_out_s0 + head, 0.0)

    if CLEAR_TOPK and head == 0:
        topk_row = topk_indices_ptr + token * topk_indices_s0
        neg_one = tl.full((TOPK_CLEAR_BLOCK_SIZE,), -1, dtype=tl.int32)
        for start in tl.static_range(0, TOPK_TOKENS, TOPK_CLEAR_BLOCK_SIZE):
            t_offs = start + tl.arange(0, TOPK_CLEAR_BLOCK_SIZE)
            tl.store(topk_row + t_offs, neg_one, mask=t_offs < TOPK_TOKENS)


@triton.jit
def _fp8_quant_and_cache_write(
    vals: tl.tensor,
    mask: tl.tensor,
    slot_idx: tl.tensor,
    kv_cache_ptr: tl.tensor,
    kv_cache_scale_ptr: tl.tensor,
    cache_block_size: tl.tensor,
    cache_block_stride: tl.tensor,
    offsets: tl.tensor,
    amax_floor: tl.tensor,
    HEAD_DIM: tl.constexpr,
    MX_SCALE: tl.constexpr,
    FP8_MAX: tl.constexpr,
    USE_FNUZ: tl.constexpr,
) -> None:
    vals = vals.to(tl.float32)
    scale, quant_scale = _ue8m0_scale_from_amax(
        tl.max(tl.abs(vals)), amax_floor, FP8_MAX
    )
    fp8_dtype = tl.float8e4b8 if USE_FNUZ else tl.float8e4nv
    k_fp8 = tl.clamp(vals * quant_scale, -FP8_MAX, FP8_MAX).to(fp8_dtype)

    slot_idx = slot_idx.to(tl.int64)
    block_idx = slot_idx // cache_block_size
    block_offset = slot_idx % cache_block_size
    block_start = block_idx * cache_block_stride

    tl.store(
        kv_cache_ptr + block_start + block_offset * HEAD_DIM + offsets,
        k_fp8,
        mask=mask,
    )
    scale_byte_off = block_start + cache_block_size * HEAD_DIM + block_offset * 4
    if MX_SCALE:
        scale = pack_ue8m0_x4(scale)
    tl.store(kv_cache_scale_ptr + scale_byte_off // 4, scale)


@triton.jit
def _fused_indexer_k_norm_cache_kernel(
    index_k_ptr: tl.tensor,
    index_k_stride: tl.tensor,
    layer_norm_w_ptr: tl.tensor,
    layer_norm_b_ptr: tl.tensor,
    layer_norm_eps: tl.tensor,
    slot_mapping_ptr: tl.tensor,
    num_cache_tokens: tl.tensor,
    indexer_cache_ptr: tl.tensor,
    indexer_cache_scale_ptr: tl.tensor,
    indexer_cache_block_size: tl.tensor,
    indexer_cache_block_stride: tl.tensor,
    amax_floor: tl.tensor,
    INDEX_K_DIM: tl.constexpr,
    INDEX_K_BLOCK_SIZE: tl.constexpr,
    INDEXER_CACHE_MX_SCALE: tl.constexpr,
    FP8_MAX: tl.constexpr,
    USE_FNUZ: tl.constexpr,
) -> None:
    tok_idx = tl.program_id(0).to(tl.int64)
    slot_idx = tl.load(
        slot_mapping_ptr + tok_idx, mask=tok_idx < num_cache_tokens, other=-1
    )
    if slot_idx < 0:
        return

    index_k_block = tl.arange(0, INDEX_K_BLOCK_SIZE)
    index_k_mask = index_k_block < INDEX_K_DIM
    index_k = tl.load(
        index_k_ptr + tok_idx * index_k_stride + index_k_block,
        mask=index_k_mask,
        other=0.0,
    ).to(tl.float32)
    index_k_w = tl.load(layer_norm_w_ptr + index_k_block, mask=index_k_mask).to(
        tl.float32
    )
    index_k_b = tl.load(layer_norm_b_ptr + index_k_block, mask=index_k_mask).to(
        tl.float32
    )

    mean = tl.sum(index_k, axis=0) / INDEX_K_DIM
    diff = tl.where(index_k_mask, index_k - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / INDEX_K_DIM
    rstd = tl.rsqrt(var + layer_norm_eps)
    normed = (index_k - mean) * rstd * index_k_w + index_k_b
    normed = normed.to(index_k_ptr.dtype.element_ty).to(tl.float32)

    _fp8_quant_and_cache_write(
        normed,
        index_k_mask,
        slot_idx,
        indexer_cache_ptr,
        indexer_cache_scale_ptr,
        indexer_cache_block_size,
        indexer_cache_block_stride,
        index_k_block,
        amax_floor,
        INDEX_K_DIM,
        INDEXER_CACHE_MX_SCALE,
        FP8_MAX,
        USE_FNUZ,
    )


# ---- sparse_mqa_triton.py ----
_HEAD_DIM = 256
_GROUP_SIZE = 128
_MAX_NUM_HEADS = 128

_BLOCK_N = 64
_MERGE_BLOCK_DV = 128
_KV_SPLITS_CANDIDATES = (1, 2, 4, 8, 16)
_MIN_TOPK_PER_SPLIT = 128
_MIN_TOPK_PER_EXTRA_SPLIT = 256


@triton.jit
def _online_softmax_update(
    qk: tl.tensor,
    mask_h: tl.tensor,
    mask_kv: tl.tensor,
    e_max: tl.tensor,
    e_sum: tl.tensor,
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    """Exact online-softmax step in base-2 without a finite logit sentinel."""
    qk = tl.where(mask_h[:, None] & mask_kv[None, :], qk, -float("inf"))
    tile_max = tl.max(qk, axis=1)
    n_e_max = tl.maximum(tile_max, e_max)
    # Guard `-inf - (-inf) = NaN` when both `e_max` and the entire tile are -inf.
    safe_max = tl.where(n_e_max == -float("inf"), 0.0, n_e_max)
    re_scale = tl.exp2(e_max - safe_max)
    p = tl.where(
        mask_h[:, None] & mask_kv[None, :], tl.exp2(qk - safe_max[:, None]), 0.0
    )
    e_sum = e_sum * re_scale + tl.sum(p, axis=1)
    return p, re_scale, n_e_max, e_sum


@triton.jit
def _compute_bf16_tile(
    q_ptr: tl.tensor,
    kv_ptr: tl.tensor,
    indices_ptr: tl.tensor,
    cur_q: tl.tensor,
    cur_head: tl.tensor,
    mask_h: tl.tensor,
    split_start: tl.tensor,
    loop_end: tl.tensor,
    seq_kv: tl.tensor,
    stride_q_token: tl.tensor,
    stride_q_head: tl.tensor,
    stride_kv_token: tl.tensor,
    stride_indices_token: tl.tensor,
    sm_scale_log2: tl.tensor,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor, tl.tensor]:
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(
        q_ptr
        + cur_q * stride_q_token
        + cur_head[:, None] * stride_q_head
        + offs_d[None, :],
        mask=mask_h[:, None],
        other=0.0,
    )

    e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, HEAD_DIM], dtype=tl.float32)

    idx_base = indices_ptr + cur_q * stride_indices_token
    for start in range(split_start, loop_end, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < loop_end
        indices = tl.load(idx_base + offs_n, mask=mask_n, other=-1)
        mask_kv = mask_n & (indices >= 0) & (indices < seq_kv)
        row_offs = indices.to(tl.int64) * stride_kv_token

        k = tl.load(
            kv_ptr + row_offs[None, :] + offs_d[:, None],
            mask=mask_kv[None, :],
            other=0.0,
        )
        qk = tl.dot(q, k) * sm_scale_log2
        p, re_scale, e_max, e_sum = _online_softmax_update(
            qk, mask_h, mask_kv, e_max, e_sum
        )

        v = tl.load(
            kv_ptr + row_offs[:, None] + (HEAD_DIM + offs_d)[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        )
        acc = acc * re_scale[:, None] + tl.dot(p.to(q.dtype), v)

    return acc, e_max, e_sum


@triton.jit
def _compute_fp8_tile(
    q_ptr: tl.tensor,
    kv_fp8_ptr: tl.tensor,
    kv_u8_ptr: tl.tensor,
    indices_ptr: tl.tensor,
    cur_q: tl.tensor,
    cur_head: tl.tensor,
    mask_h: tl.tensor,
    split_start: tl.tensor,
    loop_end: tl.tensor,
    seq_kv: tl.tensor,
    stride_q_token: tl.tensor,
    stride_q_head: tl.tensor,
    stride_kv_token: tl.tensor,
    stride_indices_token: tl.tensor,
    sm_scale_log2: tl.tensor,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    """Direct FP8 `fp8_ds_mla` sparse MQA loop.

    Each 528-byte row holds `[K0(128) | K1(128) | V0(128) | V1(128) | 4 fp32
    power-of-two scales]`. Factoring each 128-element group's scalar scale out
    of the dot product avoids per-element dequantization of K and V tiles while
    preserving exact power-of-two scaling.
    """
    offs_g = tl.arange(0, GROUP_SIZE)
    q_base = q_ptr + cur_q * stride_q_token + cur_head[:, None] * stride_q_head
    q0 = tl.load(q_base + offs_g[None, :], mask=mask_h[:, None], other=0.0)
    q1 = tl.load(
        q_base + (GROUP_SIZE + offs_g)[None, :], mask=mask_h[:, None], other=0.0
    )

    e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_H, GROUP_SIZE], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_H, GROUP_SIZE], dtype=tl.float32)

    idx_base = indices_ptr + cur_q * stride_indices_token
    for start in range(split_start, loop_end, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < loop_end
        indices = tl.load(idx_base + offs_n, mask=mask_n, other=-1)
        mask_kv = mask_n & (indices >= 0) & (indices < seq_kv)
        row_offs = indices.to(tl.int64) * stride_kv_token

        scale_base = kv_u8_ptr + row_offs + 4 * GROUP_SIZE
        sk0 = tl.load(
            scale_base.to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0
        )
        sk1 = tl.load(
            (scale_base + 4).to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0
        )
        sv0 = tl.load(
            (scale_base + 8).to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0
        )
        sv1 = tl.load(
            (scale_base + 12).to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0
        )

        k0 = tl.load(
            kv_fp8_ptr + row_offs[None, :] + offs_g[:, None],
            mask=mask_kv[None, :],
            other=0.0,
        ).to(q0.dtype)
        k1 = tl.load(
            kv_fp8_ptr + row_offs[None, :] + (GROUP_SIZE + offs_g)[:, None],
            mask=mask_kv[None, :],
            other=0.0,
        ).to(q0.dtype)
        qk = (tl.dot(q0, k0) * sk0[None, :] + tl.dot(q1, k1) * sk1[None, :]) * (
            sm_scale_log2
        )
        p, re_scale, e_max, e_sum = _online_softmax_update(
            qk, mask_h, mask_kv, e_max, e_sum
        )

        v0 = tl.load(
            kv_fp8_ptr + row_offs[:, None] + (2 * GROUP_SIZE + offs_g)[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        ).to(q0.dtype)
        v1 = tl.load(
            kv_fp8_ptr + row_offs[:, None] + (3 * GROUP_SIZE + offs_g)[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        ).to(q0.dtype)
        acc0 = acc0 * re_scale[:, None] + tl.dot((p * sv0[None, :]).to(q0.dtype), v0)
        acc1 = acc1 * re_scale[:, None] + tl.dot((p * sv1[None, :]).to(q0.dtype), v1)

    return acc0, acc1, e_max, e_sum


@triton.jit(
    do_not_specialize=["seq_kv", "h_q", "index_topk", "sm_scale_log2"],
    do_not_specialize_on_alignment=["topk_length_ptr"],
)
def _sparse_mqa_bf16_final_kernel(
    q_ptr: tl.tensor,
    kv_ptr: tl.tensor,
    indices_ptr: tl.tensor,
    topk_length_ptr: tl.tensor,
    out_ptr: tl.tensor,
    max_logits_ptr: tl.tensor,
    lse_ptr: tl.tensor,
    seq_kv: tl.tensor,
    h_q: tl.tensor,
    index_topk: tl.tensor,
    stride_q_token: tl.tensor,
    stride_q_head: tl.tensor,
    stride_kv_token: tl.tensor,
    stride_indices_token: tl.tensor,
    stride_out_token: tl.tensor,
    stride_out_head: tl.tensor,
    stride_lse_token: tl.tensor,
    stride_lse_head: tl.tensor,
    sm_scale_log2: tl.tensor,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_TOPK_LENGTH: tl.constexpr,
    LOGE2_VAL: tl.constexpr,
) -> None:
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head_group = tl.program_id(1)
    cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < h_q

    loop_end = index_topk
    if HAS_TOPK_LENGTH:
        loop_end = tl.minimum(tl.load(topk_length_ptr + cur_q), index_topk)

    acc, e_max, e_sum = _compute_bf16_tile(
        q_ptr,
        kv_ptr,
        indices_ptr,
        cur_q,
        cur_head,
        mask_h,
        0,
        loop_end,
        seq_kv,
        stride_q_token,
        stride_q_head,
        stride_kv_token,
        stride_indices_token,
        sm_scale_log2,
        BLOCK_H=BLOCK_H,
        BLOCK_N=BLOCK_N,
        HEAD_DIM=HEAD_DIM,
    )

    has_valid = e_sum > 0.0
    e_sum_safe = tl.where(has_valid, e_sum, 1.0)

    offs_d = tl.arange(0, HEAD_DIM)
    out_vals = tl.where(has_valid[:, None], acc / e_sum_safe[:, None], 0.0).to(
        out_ptr.dtype.element_ty
    )
    tl.store(
        out_ptr
        + cur_q * stride_out_token
        + cur_head[:, None] * stride_out_head
        + offs_d[None, :],
        out_vals,
        mask=mask_h[:, None],
    )
    lse = tl.where(
        has_valid,
        (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL,
        float("inf"),
    )
    max_l = tl.where(has_valid, e_max * LOGE2_VAL, -float("inf"))
    lse_off = cur_q * stride_lse_token + cur_head * stride_lse_head
    tl.store(lse_ptr + lse_off, lse, mask=mask_h)
    tl.store(max_logits_ptr + lse_off, max_l, mask=mask_h)



@triton.jit(
    do_not_specialize=["seq_kv", "h_q", "index_topk", "sm_scale_log2"],
    do_not_specialize_on_alignment=["topk_length_ptr"],
)
def _sparse_mqa_fp8_final_kernel(
    q_ptr: tl.tensor,
    kv_fp8_ptr: tl.tensor,
    kv_u8_ptr: tl.tensor,
    indices_ptr: tl.tensor,
    topk_length_ptr: tl.tensor,
    out_ptr: tl.tensor,
    max_logits_ptr: tl.tensor,
    lse_ptr: tl.tensor,
    seq_kv: tl.tensor,
    h_q: tl.tensor,
    index_topk: tl.tensor,
    stride_q_token: tl.tensor,
    stride_q_head: tl.tensor,
    stride_kv_token: tl.tensor,
    stride_indices_token: tl.tensor,
    stride_out_token: tl.tensor,
    stride_out_head: tl.tensor,
    stride_lse_token: tl.tensor,
    stride_lse_head: tl.tensor,
    sm_scale_log2: tl.tensor,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HAS_TOPK_LENGTH: tl.constexpr,
    LOGE2_VAL: tl.constexpr,
) -> None:
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head_group = tl.program_id(1)
    cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < h_q

    loop_end = index_topk
    if HAS_TOPK_LENGTH:
        loop_end = tl.minimum(tl.load(topk_length_ptr + cur_q), index_topk)

    acc0, acc1, e_max, e_sum = _compute_fp8_tile(
        q_ptr,
        kv_fp8_ptr,
        kv_u8_ptr,
        indices_ptr,
        cur_q,
        cur_head,
        mask_h,
        0,
        loop_end,
        seq_kv,
        stride_q_token,
        stride_q_head,
        stride_kv_token,
        stride_indices_token,
        sm_scale_log2,
        BLOCK_H=BLOCK_H,
        BLOCK_N=BLOCK_N,
        GROUP_SIZE=GROUP_SIZE,
    )

    has_valid = e_sum > 0.0
    e_sum_safe = tl.where(has_valid, e_sum, 1.0)

    offs_g = tl.arange(0, GROUP_SIZE)
    out_base = out_ptr + cur_q * stride_out_token + cur_head[:, None] * stride_out_head
    tl.store(
        out_base + offs_g[None, :],
        tl.where(has_valid[:, None], acc0 / e_sum_safe[:, None], 0.0).to(
            out_ptr.dtype.element_ty
        ),
        mask=mask_h[:, None],
    )
    tl.store(
        out_base + (GROUP_SIZE + offs_g)[None, :],
        tl.where(has_valid[:, None], acc1 / e_sum_safe[:, None], 0.0).to(
            out_ptr.dtype.element_ty
        ),
        mask=mask_h[:, None],
    )
    lse = tl.where(
        has_valid,
        (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL,
        float("inf"),
    )
    max_l = tl.where(has_valid, e_max * LOGE2_VAL, -float("inf"))
    lse_off = cur_q * stride_lse_token + cur_head * stride_lse_head
    tl.store(lse_ptr + lse_off, lse, mask=mask_h)
    tl.store(max_logits_ptr + lse_off, max_l, mask=mask_h)



@triton.jit(
    do_not_specialize=["s_kv", "num_rows"],
    do_not_specialize_on_alignment=["rows_ptr"],
)
def _gather_mqa_fp8_rows_kernel(
    kv_fp8_ptr: tl.tensor,
    kv_u8_ptr: tl.tensor,
    kv_row_stride: tl.tensor,
    s_kv: tl.tensor,
    rows_ptr: tl.tensor,
    num_rows: tl.tensor,
    out_ptr: tl.tensor,
    out_row_stride: tl.tensor,
    GROUP_SIZE: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    if row >= num_rows:
        return
    idx = tl.load(rows_ptr + row)
    valid = (idx >= 0) & (idx < s_kv)
    src_off = idx.to(tl.int64) * kv_row_stride
    dst_base = out_ptr + row * out_row_stride
    cols = tl.arange(0, GROUP_SIZE)
    scale_base = kv_u8_ptr + src_off + 4 * GROUP_SIZE
    for g in tl.static_range(4):
        scale = tl.load(
            (scale_base + g * 4).to(tl.pointer_type(tl.float32)),
            mask=valid,
            other=0.0,
        )
        vals = tl.load(
            kv_fp8_ptr + src_off + g * GROUP_SIZE + cols,
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        tl.store(
            dst_base + g * GROUP_SIZE + cols,
            (vals * scale).to(tl.bfloat16),
        )


