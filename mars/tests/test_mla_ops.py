# flash-mla-mars functional tests — MLA dense decode forward kernel (paged kvcache).
#
# Coverage category: ops (算子).
#   - MLA paged-kvcache decode forward kernel vs fp32 torch reference (SDPA-style)
#   - dtypes: bf16 / fp16
#   - MTP path: s_q (query tokens per head) = 1 / 2 (MTP>=1); extended probe s_q = 4
#   - paged kvcache: block size = 2^n (1/4/16/64/128/256), page-table permutation,
#     tail partial block, NaN padding beyond cache_seqlens must not leak
#   - causal / varlen modes
#
# Conditions:
#   - Mars GPU real card required (skipped otherwise)
#   - Run via mars/tests/run_all.sh (one-click) or: pytest mars/tests/test_mla_ops.py
#   - Numerical contract (upstream tests/test_flash_mla.py): cos_diff < 1e-5 on out & lse
#     where cos_diff = ||x-y||^2 / (||x||^2 + ||y||^2), fp32 accumulation.

import math
import random

import pytest
import torch

from flash_mla import get_mla_metadata, flash_mla_with_kvcache

CUDA_OK = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not CUDA_OK, reason="requires Mars GPU")

COS_TOL = 1e-5          # upstream check-in tolerance (out & lse)
D, DV = 576, 512        # MLA latent head dims (q/k d_qk=576, v=dv=512 slice of same latent)
DEVICE = torch.device("cuda:0") if CUDA_OK else None


def _cal_diff(x: torch.Tensor, y: torch.Tensor):
    """Return (cos_diff, rmse, amax) with fp32/fp64 accumulation."""
    x, y = x.double(), y.double()
    rmse = ((x - y) * (x - y)).mean().sqrt().item()
    cos_diff = 1 - 2 * (x * y).sum().item() / max((x * x + y * y).sum().item(), 1e-12)
    amax = (x - y).abs().max().item()
    return cos_diff, rmse, amax


def _ref_dense_mla(q, k_cache, block_table, cache_seqlens, h_q, h_kv, dv,
                   causal, softmax_scale):
    """fp32 reference for dense paged-kvcache MLA decode.

    Gathers logical KV rows through the page table (works for identity or
    permuted page tables), expands h_kv -> h_q heads, SDPA per batch item.
    Causal alignment follows upstream: query token r attends keys
    [0, seqlen_k - s_q + r].
    """
    b, s_q, _, d = q.shape
    block_size = k_cache.size(1)
    # flatten paged kvcache to token rows (num_blocks*block_size, h_kv, d):
    # token-row indices must index the FLATTENED layout; indexing the 4-d
    # cache's block dimension with token-row indices is semantically wrong and
    # can go out of range (OOB -> ATU trap). See KNOWN-ISSUES KI-MLA-07.
    kflat = k_cache.reshape(-1, k_cache.size(2), k_cache.size(3))
    out = torch.empty(b, s_q, h_q, dv, dtype=torch.float32, device=q.device)
    lse = torch.empty(b, h_q, s_q, dtype=torch.float32, device=q.device)
    g = h_q // h_kv
    for i in range(b):
        seqlen_k = int(cache_seqlens[i].item())
        n_blocks = (seqlen_k + block_size - 1) // block_size
        blk = block_table[i, :n_blocks].long()
        rows = (blk[:, None] * block_size
                + torch.arange(block_size, device=q.device)[None, :]).reshape(-1)[:seqlen_k]
        k = kflat[rows].float()                        # (s_k, h_kv, d)
        v = k[..., :dv]
        k = k.repeat_interleave(g, dim=1)             # (s_k, h_q, d)
        v = v.repeat_interleave(g, dim=1)
        qi = q[i].float()                             # (s_q, h_q, d)
        scores = torch.einsum('qhd,khd->hqk', qi, k) * softmax_scale
        if causal:
            s_idx = torch.arange(s_q, device=q.device)[:, None]
            k_idx = torch.arange(seqlen_k, device=q.device)[None, :]
            keep = k_idx <= (seqlen_k - s_q + s_idx)
            scores = scores.masked_fill(~keep[None], float("-inf"))
        l = torch.logsumexp(scores, dim=-1)           # (h_q, s_q)
        p = torch.softmax(scores, dim=-1)
        o = torch.einsum('hqk,khd->qhd', p, v)
        out[i] = o
        lse[i] = l
    return out, lse


def _build_paged_case(b, s_q, h_q, mean_sk, varlen, block_size, dtype, seed=0):
    """Build q / paged k_cache / block_table / cache_seqlens (upstream construction).

    K_cache rows beyond cache_seqlens are filled with NaN: the kernel must not
    read or propagate them (numerical contract witness).
    """
    torch.manual_seed(seed)
    random.seed(seed)
    cache_seqlens = torch.full((b,), mean_sk, dtype=torch.int32, device=DEVICE)
    if varlen:
        for i in range(b):
            cache_seqlens[i] = max(random.normalvariate(mean_sk, mean_sk / 2), s_q)
    max_seqlen = cache_seqlens.max().item()
    max_seqlen_pad = ((max_seqlen + 255) // 256) * 256

    q = torch.randn(b, s_q, h_q, D)
    block_table = torch.arange(b * max_seqlen_pad // block_size,
                               dtype=torch.int32).view(b, max_seqlen_pad // block_size)
    blocked_k = torch.randn(block_table.numel(), block_size, 1, D)
    for i in range(b):
        blocked_k.view(b, max_seqlen_pad, 1, D)[i, cache_seqlens[i].item():] = float("nan")
    return q, blocked_k, block_table, cache_seqlens


# (dtype, b, s_q, h_q, mean_sk, causal, varlen, block_size)
DENSE_SCENARIOS = (
    # dtype x block-size(2^n) sweep, MTP s_q=1/2, mid head count
    *[("bf16", 8, sq, 64, 2048, True, False, bs)
      for sq in (1, 2) for bs in (1, 4, 16, 64, 128, 256)],
    *[("fp16", 8, sq, 64, 2048, True, False, bs)
      for sq in (1, 2) for bs in (1, 4, 16, 64, 128, 256)],
    # head-count / tile sweep (htcore1000 dense decode tiles m16/m32/m64)
    *[("bf16", 8, sq, hq, 2048, True, False, 16)
      for hq in (16, 32, 64, 128) for sq in (1, 2)],
    # MTP extended probe: s_q=4
    ("bf16", 8, 4, 16, 2048, True, False, 16),
    ("bf16", 8, 4, 64, 2048, True, False, 64),
    # causal x varlen x dtype (s_q=1 decode)
    *[("bf16", 8, 1, 64, 2048, c, v, 64) for c in (True, False) for v in (True, False)],
    *[("fp16", 8, 1, 64, 2048, c, v, 64) for c in (True, False) for v in (True, False)],
    # scale points (larger batch / seqlen)
    ("bf16", 32, 2, 128, 8192, True, False, 64),
    ("fp16", 32, 1, 128, 8192, True, True, 16),
    ("bf16", 16, 1, 64, 16384, True, False, 256),
)

_DT = {"bf16": torch.bfloat16, "fp16": torch.float16}


def _ids(v):
    # pytest >=9 calls the ids callable per parameter value; tolerate tuples too
    if isinstance(v, (tuple, list)):
        return "-".join(str(x) for x in v)
    return str(v)


@torch.inference_mode()
@pytest.mark.parametrize("dtype,b,s_q,h_q,mean_sk,causal,varlen,block_size",
                         DENSE_SCENARIOS, ids=_ids)
def test_dense_mla_paged_kvcache(dtype, b, s_q, h_q, mean_sk, causal, varlen, block_size):
    torch.set_default_dtype(_DT[dtype])
    torch.set_default_device(DEVICE)
    q, blocked_k, block_table, cache_seqlens = _build_paged_case(
        b, s_q, h_q, mean_sk, varlen, block_size, _DT[dtype])

    meta, num_splits = get_mla_metadata(cache_seqlens, s_q * h_q, 1)
    out_f, lse_f = flash_mla_with_kvcache(
        q, blocked_k, block_table, cache_seqlens, DV, meta, num_splits, causal=causal)
    out_r, lse_r = _ref_dense_mla(
        q, blocked_k, block_table, cache_seqlens, h_q, 1, DV, causal,
        q.shape[-1] ** -0.5)

    assert torch.isfinite(out_f).all(), "NaN padding beyond cache_seqlens leaked into output"
    cos_o, rmse_o, amax_o = _cal_diff(out_f.float(), out_r)
    cos_l, rmse_l, amax_l = _cal_diff(lse_f, lse_r)
    assert cos_o < COS_TOL, f"out cos_diff={cos_o:.3e} rmse={rmse_o:.3e} amax={amax_o:.3e}"
    assert cos_l < COS_TOL, f"lse cos_diff={cos_l:.3e} rmse={rmse_l:.3e} amax={amax_l:.3e}"


@torch.inference_mode()
@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_paged_block_table_permutation(dtype):
    """Same logical KV content in two physical page layouts -> identical outputs.

    Verifies the page-table indirection contract: outputs must depend only on
    the logical (block_table-resolved) KV rows, not on physical block order.
    """
    dt = _DT[dtype]
    torch.set_default_dtype(dt)
    torch.set_default_device(DEVICE)
    b, s_q, h_q, block_size = 4, 1, 64, 64
    seqlens = [300, 512, 100, 777]
    max_pad = ((max(seqlens) + 255) // 256) * 256
    torch.manual_seed(7)
    q = torch.randn(b, s_q, h_q, D)
    cache_seqlens = torch.tensor(seqlens, dtype=torch.int32, device=DEVICE)
    block_table_a = torch.arange(b * max_pad // block_size,
                                 dtype=torch.int32).view(b, max_pad // block_size)
    k_cache_a = torch.randn(block_table_a.numel(), block_size, 1, D)
    for i in range(b):
        k_cache_a.view(b, max_pad, 1, D)[i, seqlens[i]:] = float("nan")

    # physical permutation of blocks; remap page table accordingly.
    # perm: old physical id -> new physical id. Data move: new[q] = old[inv[q]]
    # (inv = argsort(perm)); page table: new_table = perm[old_table]. Then the
    # kernel read new[perm[old]] == old[old] — same logical content.
    perm = torch.randperm(k_cache_a.size(0), device=DEVICE)
    inv = torch.argsort(perm)
    k_cache_b = k_cache_a[inv]
    block_table_b = perm[block_table_a.long()].to(torch.int32)

    meta, num_splits = get_mla_metadata(cache_seqlens, s_q * h_q, 1)
    out_a, lse_a = flash_mla_with_kvcache(
        q, k_cache_a, block_table_a, cache_seqlens, DV, meta, num_splits, causal=True)
    out_b, lse_b = flash_mla_with_kvcache(
        q, k_cache_b, block_table_b, cache_seqlens, DV, meta, num_splits, causal=True)

    assert torch.isfinite(out_a).all() and torch.isfinite(out_b).all()
    diff_o = (out_a.float() - out_b.float()).abs().max().item()
    diff_l = (lse_a - lse_b).abs().max().item()
    assert diff_o < 1e-4, f"page permutation changed outputs (max|dO|={diff_o:.3e})"
    assert diff_l < 1e-4, f"page permutation changed lse (max|dLSE|={diff_l:.3e})"


@torch.inference_mode()
@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_tail_partial_block(dtype):
    """Sequences whose length is not a multiple of block size (tail partial block).

    Deterministic lengths [100, 63, 128, 1] with block_size=64 exercise tail
    blocks with 36/63/0/1 valid rows; rows beyond length are NaN-filled.
    """
    dt = _DT[dtype]
    torch.set_default_dtype(dt)
    torch.set_default_device(DEVICE)
    b, s_q, h_q, block_size = 4, 1, 64, 64
    seqlens = [100, 63, 128, 1]
    max_pad = ((max(seqlens) + 255) // 256) * 256
    torch.manual_seed(11)
    q = torch.randn(b, s_q, h_q, D)
    cache_seqlens = torch.tensor(seqlens, dtype=torch.int32, device=DEVICE)
    block_table = torch.arange(b * max_pad // block_size,
                               dtype=torch.int32).view(b, max_pad // block_size)
    k_cache = torch.randn(block_table.numel(), block_size, 1, D)
    for i in range(b):
        k_cache.view(b, max_pad, 1, D)[i, seqlens[i]:] = float("nan")

    meta, num_splits = get_mla_metadata(cache_seqlens, s_q * h_q, 1)
    out_f, lse_f = flash_mla_with_kvcache(
        q, k_cache, block_table, cache_seqlens, DV, meta, num_splits, causal=True)
    out_r, lse_r = _ref_dense_mla(
        q, k_cache, block_table, cache_seqlens, h_q, 1, DV, True, D ** -0.5)

    assert torch.isfinite(out_f).all()
    cos_o, _, amax_o = _cal_diff(out_f.float(), out_r)
    cos_l, _, amax_l = _cal_diff(lse_f, lse_r)
    assert cos_o < COS_TOL, f"tail out cos_diff={cos_o:.3e} amax={amax_o:.3e}"
    assert cos_l < COS_TOL, f"tail lse cos_diff={cos_l:.3e} amax={amax_l:.3e}"
