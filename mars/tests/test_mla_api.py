# flash-mla-mars functional tests — flash_mla public API surface.
#
# Coverage category: function API (函数 API).
#   - get_mla_metadata: v32 call contract (shape/dtype/determinism), legacy
#     deprecated call (num_heads_per_head_k) equivalence + DeprecationWarning,
#     TypeError guards
#   - flash_mla_with_kvcache: dense + sparse (indices) decode paths vs fp32
#     reference; explicit softmax_scale; fp8 kvcache rejection; context-
#     parallel (cp_*) argument guards; dtype/shape contract errors
#   - flash_mla_sparse_fwd: sparse prefill kernel (bf16-only) vs fp32 reference
#     (out / max_logits / base-2 lse), invalid-index handling, all-valid flag
#
# Semantics notes (witnessed from csrc/ on the real card):
#   - sparse decode `indices` are DIRECT physical row indices into the
#     flattened paged kvcache (num_blocks * block_size rows); -1 = invalid;
#     block_table is not consulted on the sparse path.
#   - sparse prefill `indices` rows are taken from kv head 0 (h_kv must be 1
#     for well-defined behavior; MLA latent KV is single-head).
#   - sparse prefill: max_logits is in the base-2 domain (scores * sm_scale *
#     log2(e)); lse is the NATURAL-log logsumexp (the upstream docstring
#     claims base-2, but real-card measurement shows natural log — see
#     mars/docs/KNOWN-ISSUES.md). Sparse decode lse is natural log too.
#
# Conditions:
#   - Mars GPU real card required (skipped otherwise)
#   - Run via mars/tests/run_all.sh (one-click) or: pytest mars/tests/test_mla_api.py

import random

import pytest
import torch

from flash_mla import (
    get_mla_metadata,
    flash_mla_with_kvcache,
    flash_mla_sparse_fwd,
)
import flash_mla

CUDA_OK = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not CUDA_OK, reason="requires Mars GPU")

COS_TOL = 1e-5
D, DV = 576, 512
TILE_SCHED_META_SIZE = 8  # csrc/flash_api/flash_mla.h TileSchedulerMetaDataSize
DEVICE = torch.device("cuda:0") if CUDA_OK else None


def _cal_diff(x, y):
    x, y = x.double(), y.double()
    cos_diff = 1 - 2 * (x * y).sum().item() / max((x * x + y * y).sum().item(), 1e-12)
    amax = (x - y).abs().max().item()
    return cos_diff, amax


# ---------------------------------------------------------------------------
# get_mla_metadata
# ---------------------------------------------------------------------------

def test_get_mla_metadata_contract():
    torch.set_default_device(DEVICE)
    cache_seqlens = torch.tensor([4096, 8192, 1024, 512], dtype=torch.int32, device=DEVICE)
    meta, num_splits = get_mla_metadata(cache_seqlens, 16, 1)
    assert meta.dtype == torch.int32
    assert meta.dim() == 2 and meta.size(1) == TILE_SCHED_META_SIZE
    assert num_splits.dtype == torch.int32
    assert num_splits.shape == (cache_seqlens.size(0) + 1,)
    # determinism: repeated calls give identical schedules.
    # Contract scope: fields 0..4 (begin/end batch idx, block range, split idx)
    # are the scheduler payload; fields 5..7 are reserved and left uninitialized
    # by the metadata kernel (upstream lineage state, consumers read only 0..4 —
    # see mars/docs/KNOWN-ISSUES.md KI-MLA-08).
    meta2, num_splits2 = get_mla_metadata(cache_seqlens, 16, 1)
    assert torch.equal(meta[..., :5], meta2[..., :5])
    assert torch.equal(num_splits, num_splits2)
    # split counts per batch item must be >= 1
    diffs = (num_splits[1:] - num_splits[:-1])
    assert bool((diffs >= 1).all()), f"num_splits diffs must be >=1, got {diffs.tolist()}"


def test_get_mla_metadata_sparse_contract():
    torch.set_default_device(DEVICE)
    cache_seqlens = torch.tensor([2048, 4096], dtype=torch.int32, device=DEVICE)
    h_q, topk = 64, 64
    meta, num_splits = get_mla_metadata(cache_seqlens, 1 * h_q, 1, h_q, False, topk)
    assert meta.dtype == torch.int32 and meta.size(1) == TILE_SCHED_META_SIZE
    assert num_splits.shape == (3,)


def test_get_mla_metadata_legacy_call():
    torch.set_default_device(DEVICE)
    cache_seqlens = torch.tensor([1024, 2048], dtype=torch.int32, device=DEVICE)
    with pytest.warns(DeprecationWarning):
        meta_legacy, ns_legacy = get_mla_metadata(
            cache_seqlens, num_heads_per_head_k=16, num_heads_k=1)
    meta_new, ns_new = get_mla_metadata(cache_seqlens, 16, 1)
    assert torch.equal(meta_legacy[..., :5], meta_new[..., :5])  # fields 0..4 contract (KI-MLA-08)
    assert torch.equal(ns_legacy, ns_new)


def test_get_mla_metadata_type_errors():
    torch.set_default_device(DEVICE)
    cache_seqlens = torch.tensor([1024], dtype=torch.int32, device=DEVICE)
    with pytest.raises(TypeError):  # too many positional args
        get_mla_metadata(cache_seqlens, 16, 1, None, False, None, 99)
    with pytest.raises(TypeError):  # unrecognized keyword
        get_mla_metadata(cache_seqlens, bogus_kw=1)
    with pytest.raises(TypeError):  # legacy call rejects new-style params
        with pytest.warns(DeprecationWarning):
            get_mla_metadata(cache_seqlens, num_heads_per_head_k=16,
                             num_heads_k=1, topk=8)


# ---------------------------------------------------------------------------
# flash_mla_with_kvcache — argument contract / guards
# ---------------------------------------------------------------------------

def _paged_inputs(b=4, s_q=1, h_q=64, mean_sk=2048, block_size=64,
                  dtype=torch.bfloat16, seed=3):
    torch.manual_seed(seed)
    random.seed(seed)
    torch.set_default_dtype(dtype)
    torch.set_default_device(DEVICE)
    max_pad = ((mean_sk + 255) // 256) * 256
    q = torch.randn(b, s_q, h_q, D)
    cache_seqlens = torch.full((b,), mean_sk, dtype=torch.int32, device=DEVICE)
    block_table = torch.arange(b * max_pad // block_size,
                               dtype=torch.int32).view(b, max_pad // block_size)
    k_cache = torch.randn(block_table.numel(), block_size, 1, D)
    for i in range(b):
        k_cache.view(b, max_pad, 1, D)[i, mean_sk:] = float("nan")
    return q, k_cache, block_table, cache_seqlens


@torch.inference_mode()
def test_explicit_softmax_scale_matches_default():
    q, k_cache, block_table, cache_seqlens = _paged_inputs()
    meta, num_splits = get_mla_metadata(cache_seqlens, 1 * 64, 1)
    out_def, lse_def = flash_mla_with_kvcache(
        q, k_cache, block_table, cache_seqlens, DV, meta, num_splits, causal=True)
    out_sc, lse_sc = flash_mla_with_kvcache(
        q, k_cache, block_table, cache_seqlens, DV, meta, num_splits,
        softmax_scale=D ** -0.5, causal=True)
    assert torch.equal(out_def, out_sc) and torch.equal(lse_def, lse_sc)


@torch.inference_mode()
def test_fp8_kvcache_rejected():
    q, k_cache, block_table, cache_seqlens = _paged_inputs()
    meta, num_splits = get_mla_metadata(cache_seqlens, 64, 1)
    with pytest.raises(RuntimeError):  # kernel-level fp8 rejection
        flash_mla_with_kvcache(
            q, k_cache, block_table, cache_seqlens, DV, meta, num_splits,
            is_fp8_kvcache=True)
    with pytest.raises(RuntimeError):  # metadata-level fp8 rejection
        get_mla_metadata(cache_seqlens, 64, 1, None, True, None)
    with pytest.raises(RuntimeError):  # sparse fp8 rejection
        get_mla_metadata(cache_seqlens, 64, 1, 64, True, 64)


@torch.inference_mode()
def test_cp_argument_guards():
    q, k_cache, block_table, cache_seqlens = _paged_inputs()
    meta, num_splits = get_mla_metadata(cache_seqlens, 64, 1)
    base = dict(q=q, k_cache=k_cache, block_table=block_table,
                cache_seqlens=cache_seqlens, head_dim_v=DV,
                tile_scheduler_metadata=meta, num_splits=num_splits)
    with pytest.raises(RuntimeError):  # cp_rank must be 0 when cp disabled
        flash_mla_with_kvcache(**base, cp_world_size=1, cp_rank=1)
    with pytest.raises(RuntimeError):  # cp_tot_seqlen_k required when cp on
        flash_mla_with_kvcache(**base, cp_world_size=2, cp_rank=0)
    with pytest.raises(RuntimeError):  # cp_world_size must be positive
        flash_mla_with_kvcache(**base, cp_world_size=0, cp_rank=0)


@torch.inference_mode()
def test_dtype_shape_contract_errors():
    q, k_cache, block_table, cache_seqlens = _paged_inputs()
    meta, num_splits = get_mla_metadata(cache_seqlens, 64, 1)
    # fp32 query rejected (bf16/fp16 only)
    q32 = q.float()
    with pytest.raises(RuntimeError):
        flash_mla_with_kvcache(
            q32, k_cache, block_table, cache_seqlens, DV, meta, num_splits)
    # kcache dtype mismatch
    with pytest.raises(RuntimeError):
        flash_mla_with_kvcache(
            q, k_cache.float(), block_table, cache_seqlens, DV, meta, num_splits)
    # head size must be 576
    q64 = torch.randn(4, 1, 64, 64)
    with pytest.raises(RuntimeError):
        flash_mla_with_kvcache(
            q64, k_cache, block_table, cache_seqlens, DV, meta, num_splits)
    # block_table must be int32
    with pytest.raises(RuntimeError):
        flash_mla_with_kvcache(
            q, k_cache, block_table.to(torch.int64), cache_seqlens, DV,
            meta, num_splits)
    # head_dim_v must be multiple of 32
    with pytest.raises(RuntimeError):
        flash_mla_with_kvcache(
            q, k_cache, block_table, cache_seqlens, 500, meta, num_splits)


@torch.inference_mode()
def test_sparse_requires_non_causal_and_indices_contract():
    q, k_cache, block_table, cache_seqlens = _paged_inputs(h_q=64)
    meta, num_splits = get_mla_metadata(cache_seqlens, 64, 1, 64, False, 64)
    indices = torch.randint(0, k_cache.size(0) * k_cache.size(1),
                            (4, 1, 64), dtype=torch.int32, device=DEVICE)
    with pytest.raises(AssertionError):  # causal + sparse rejected at interface
        flash_mla_with_kvcache(
            q, k_cache, block_table, cache_seqlens, DV, meta, num_splits,
            causal=True, indices=indices)
    # indices must be int32
    with pytest.raises(RuntimeError):
        flash_mla_with_kvcache(
            q, k_cache, block_table, cache_seqlens, DV, meta, num_splits,
            indices=indices.to(torch.int64))


# ---------------------------------------------------------------------------
# flash_mla_with_kvcache — sparse decode numerical path
# ---------------------------------------------------------------------------

def _sparse_decode_reference(q, k_cache, indices, softmax_scale, dv):
    """fp32 reference for sparse decode (physical-row indices, -1 invalid)."""
    b, s_q, h_q, _ = q.shape
    topk = indices.size(-1)
    flat = k_cache.reshape(-1, k_cache.size(2), k_cache.size(3)).float()
    out = torch.empty(b, s_q, h_q, dv, dtype=torch.float32, device=q.device)
    lse = torch.empty(b, h_q, s_q, dtype=torch.float32, device=q.device)
    for i in range(b):
        for s in range(s_q):
            idx = indices[i, s]
            valid = idx >= 0
            rows = idx[valid].long()
            k = flat[rows, 0, :]              # (n_valid, d)
            v = k[:, :dv]
            qi = q[i, s].float()              # (h_q, d)
            scores = (qi @ k.T) * softmax_scale   # (h_q, n_valid)
            l = torch.logsumexp(scores, dim=-1)
            p = torch.softmax(scores, dim=-1)
            out[i, s] = p @ v                 # (h_q, dv)
            lse[i, :, s] = l
    return out, lse


@torch.inference_mode()
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("s_q,all_valid", [(1, False), (1, True), (2, False)])
def test_sparse_decode_vs_reference(dtype, s_q, all_valid):
    torch.set_default_dtype(dtype)
    torch.set_default_device(DEVICE)
    torch.manual_seed(5)
    b, h_q, topk = 4, 64, 64
    num_blocks, block_size = 64, 64
    q = torch.randn(b, s_q, h_q, D)
    k_cache = torch.randn(num_blocks, block_size, 1, D)
    cache_seqlens = torch.full((b,), num_blocks * block_size,
                               dtype=torch.int32, device=DEVICE)
    block_table = torch.arange(
        b * num_blocks * block_size // block_size,
        dtype=torch.int32).view(b, num_blocks * block_size // block_size)
    total_rows = num_blocks * block_size
    indices = torch.stack([
        torch.randperm(total_rows, device=DEVICE)[:topk].to(torch.int32)
        for _ in range(b * s_q)
    ]).view(b, s_q, topk)
    if not all_valid:
        # mark ~1/8 of the slots invalid (-1)
        mask = torch.rand(b, s_q, topk, device=DEVICE) < 0.125
        indices[mask] = -1
    flags = torch.full((b, s_q, 1), all_valid, dtype=torch.bool, device=DEVICE)

    meta, num_splits = get_mla_metadata(
        cache_seqlens, s_q * h_q, 1, h_q, False, topk)
    out_f, lse_f = flash_mla_with_kvcache(
        q, k_cache, block_table, cache_seqlens, DV, meta, num_splits,
        causal=False, indices=indices, indices_all_valid_per_q=flags)
    out_r, lse_r = _sparse_decode_reference(q, k_cache, indices, D ** -0.5, DV)

    assert torch.isfinite(out_f).all()
    cos_o, amax_o = _cal_diff(out_f.float(), out_r)
    cos_l, amax_l = _cal_diff(lse_f, lse_r)
    assert cos_o < COS_TOL, f"sparse out cos_diff={cos_o:.3e} amax={amax_o:.3e}"
    assert cos_l < COS_TOL, f"sparse lse cos_diff={cos_l:.3e} amax={amax_l:.3e}"


# ---------------------------------------------------------------------------
# flash_mla_sparse_fwd — sparse prefill (bf16 only)
# ---------------------------------------------------------------------------

def _sparse_prefill_reference(q, kv, indices, sm_scale, dv):
    """fp32 reference for sparse prefill (kv head 0).

    Empirical contract (real card): max_logits in base-2 domain
    (scores * sm_scale * log2(e)); lse natural-log logsumexp.
    """
    log2e = 1.4426950408889634
    s_q, h_q, _ = q.shape
    topk = indices.size(-1)
    kv0 = kv[:, 0, :].float()                 # (s_kv, d)
    out = torch.empty(s_q, h_q, dv, dtype=torch.float32, device=q.device)
    max_logits = torch.empty(s_q, h_q, dtype=torch.float32, device=q.device)
    lse = torch.empty(s_q, h_q, dtype=torch.float32, device=q.device)
    for i in range(s_q):
        idx = indices[i, 0]
        valid = (idx >= 0) & (idx < kv.size(0))
        rows = idx[valid].long()
        k = kv0[rows]                          # (n_valid, d)
        v = k[:, :dv]
        qi = q[i].float()                      # (h_q, d)
        scores = (qi @ k.T) * sm_scale         # (h_q, n_valid)
        max_logits[i] = scores.max(dim=-1).values * log2e   # base-2 domain
        l = torch.logsumexp(scores, dim=-1)
        lse[i] = l                             # natural-log lse
        p = torch.softmax(scores, dim=-1)
        out[i] = p @ v
    return out, max_logits, lse


@torch.inference_mode()
@pytest.mark.parametrize("h_q,topk", [(64, 64), (128, 128)])
def test_sparse_prefill_vs_reference(h_q, topk):
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device(DEVICE)
    torch.manual_seed(9)
    s_q, h_kv, s_kv = 128, 1, 4096
    q = torch.randn(s_q, h_q, D)
    kv = torch.randn(s_kv, h_kv, D)
    indices = torch.stack([
        torch.randperm(s_kv, device=DEVICE)[:topk].to(torch.int32)
        for _ in range(s_q)
    ]).view(s_q, h_kv, topk)
    flags = torch.zeros(s_q, 1, dtype=torch.bool, device=DEVICE)  # all valid

    out_f, max_l_f, lse_f = flash_mla_sparse_fwd(q, kv, indices, D ** -0.5, DV, flags)
    assert out_f.shape == (s_q, h_q, DV) and out_f.dtype == torch.bfloat16
    assert max_l_f.shape == (s_q, h_q) and lse_f.shape == (s_q, h_q)
    out_r, max_r, lse_r = _sparse_prefill_reference(q, kv, indices, D ** -0.5, DV)

    assert torch.isfinite(out_f.float()).all()
    cos_o, amax_o = _cal_diff(out_f.float(), out_r)
    cos_m, amax_m = _cal_diff(max_l_f, max_r)
    cos_l, amax_l = _cal_diff(lse_f, lse_r)
    assert cos_o < COS_TOL, f"prefill out cos_diff={cos_o:.3e} amax={amax_o:.3e}"
    assert cos_m < COS_TOL, f"prefill max_logits cos_diff={cos_m:.3e} amax={amax_m:.3e}"
    assert cos_l < COS_TOL, f"prefill lse(cosine) cos_diff={cos_l:.3e} amax={amax_l:.3e}"


@torch.inference_mode()
def test_sparse_prefill_invalid_indices():
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device(DEVICE)
    torch.manual_seed(13)
    s_q, h_q, h_kv, s_kv, topk = 64, 64, 1, 2048, 64
    q = torch.randn(s_q, h_q, D)
    kv = torch.randn(s_kv, h_kv, D)
    indices = torch.stack([
        torch.randperm(s_kv, device=DEVICE)[:topk].to(torch.int32)
        for _ in range(s_q)
    ]).view(s_q, h_kv, topk)
    # invalidate ~1/4 of slots (flag False -> per-slot masking)
    mask = torch.rand(s_q, topk, device=DEVICE) < 0.25
    indices = indices.masked_fill(mask.reshape(s_q, 1, topk), -1)
    flags = torch.zeros(s_q, 1, dtype=torch.bool, device=DEVICE)

    out_f, max_l_f, lse_f = flash_mla_sparse_fwd(q, kv, indices, D ** -0.5, DV, flags)
    out_r, max_r, lse_r = _sparse_prefill_reference(q, kv, indices, D ** -0.5, DV)
    assert torch.isfinite(out_f.float()).all()
    cos_o, amax_o = _cal_diff(out_f.float(), out_r)
    cos_l, amax_l = _cal_diff(lse_f, lse_r)
    assert cos_o < COS_TOL, f"invalid-idx out cos_diff={cos_o:.3e} amax={amax_o:.3e}"
    assert cos_l < COS_TOL, f"invalid-idx lse cos_diff={cos_l:.3e} amax={amax_l:.3e}"


@torch.inference_mode()
def test_sparse_prefill_contract_errors():
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device(DEVICE)
    s_q, h_q, s_kv, topk = 64, 64, 1024, 64
    q = torch.randn(s_q, h_q, D)
    kv = torch.randn(s_kv, 1, D)
    indices = torch.zeros(s_q, 1, topk, dtype=torch.int32, device=DEVICE)
    flags = torch.zeros(s_q, 1, dtype=torch.bool, device=DEVICE)
    # fp16 query rejected (bf16 only)
    with pytest.raises(RuntimeError):
        flash_mla_sparse_fwd(q.half(), kv.half(), indices, D ** -0.5, DV, flags)
    # h_q must be a multiple of 64 and >= 64
    with pytest.raises(RuntimeError):
        flash_mla_sparse_fwd(torch.randn(s_q, 32, D), kv, indices, D ** -0.5, DV, flags)
