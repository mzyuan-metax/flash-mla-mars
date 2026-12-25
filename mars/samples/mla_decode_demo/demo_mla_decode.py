#!/usr/bin/env python3
"""flash-mla-mars demo — MLA paged-kvcache decode (single case).

Runnable end-to-end demo: builds a paged KV cache for a batch of decode
sequences, runs flash_mla_with_kvcache (fp16 & bf16), verifies against a
fp32 torch reference, and prints a short report. This is the "one case, one
folder" demo for the repo (mars/samples/mla_decode_demo/).

Usage (real card, GPU lock advised):
    CUDA_VISIBLE_DEVICES=1 python mars/samples/mla_decode_demo/demo_mla_decode.py
"""
import os
import random
import sys

import torch

from flash_mla import get_mla_metadata, flash_mla_with_kvcache

D, DV = 576, 512          # MLA latent dims
DEVICE = torch.device("cuda:0")


def build_case(b, s_q, h_q, mean_sk, block_size, dtype, seed=0):
    torch.manual_seed(seed)
    random.seed(seed)
    cache_seqlens = torch.full((b,), mean_sk, dtype=torch.int32, device=DEVICE)
    max_pad = ((mean_sk + 255) // 256) * 256
    q = torch.randn(b, s_q, h_q, D, dtype=dtype, device=DEVICE)
    block_table = torch.arange(b * max_pad // block_size, dtype=torch.int32,
                               device=DEVICE).view(b, max_pad // block_size)
    k_cache = torch.randn(block_table.numel(), block_size, 1, D, dtype=dtype,
                          device=DEVICE)
    # rows beyond cache_seqlens are NaN: the kernel must not read them
    for i in range(b):
        k_cache.view(b, max_pad, 1, D)[i, mean_sk:] = float("nan")
    return q, k_cache, block_table, cache_seqlens, max_pad


def reference_out(q, k_cache, block_table, cache_seqlens, h_q, dv, causal,
                  block_size, max_pad):
    b, s_q, _, _ = q.shape
    kflat = k_cache.reshape(-1, k_cache.size(2), k_cache.size(3))
    scale = q.shape[-1] ** -0.5
    out = torch.empty(b, s_q, h_q, dv, dtype=torch.float32, device=DEVICE)
    lse = torch.empty(b, h_q, s_q, dtype=torch.float32, device=DEVICE)
    g = h_q // 1
    for i in range(b):
        sk = int(cache_seqlens[i].item())
        n_blocks = (sk + block_size - 1) // block_size
        blk = block_table[i, :n_blocks].long()
        rows = (blk[:, None] * block_size
                + torch.arange(block_size, device=DEVICE)[None, :]).reshape(-1)[:sk]
        k = kflat[rows].float().repeat_interleave(g, dim=1)   # (sk, h_q, D)
        v = k[..., :dv]
        qi = q[i].float()                                     # (s_q, h_q, D)
        scores = torch.einsum('qhd,khd->hqk', qi, k) * scale
        if causal:
            s_idx = torch.arange(s_q, device=DEVICE)[:, None]
            k_idx = torch.arange(sk, device=DEVICE)[None, :]
            scores = scores.masked_fill(~(k_idx <= sk - s_q + s_idx)[None],
                                        float("-inf"))
        lse[i] = torch.logsumexp(scores, dim=-1)
        out[i] = torch.einsum('hqk,khd->qhd', torch.softmax(scores, dim=-1), v)
    return out, lse


def cos_diff(x, y):
    x, y = x.double(), y.double()
    return 1 - 2 * (x * y).sum().item() / max((x * x + y * y).sum().item(), 1e-12)


@torch.inference_mode()
def run_dtype(dtype, b=8, s_q=1, h_q=64, mean_sk=4096, block_size=64, causal=True):
    torch.set_default_dtype(dtype)
    torch.set_default_device(DEVICE)
    q, k_cache, block_table, cache_seqlens, max_pad = build_case(
        b, s_q, h_q, mean_sk, block_size, dtype)
    meta, num_splits = get_mla_metadata(cache_seqlens, s_q * h_q, 1)
    out, lse = flash_mla_with_kvcache(
        q, k_cache, block_table, cache_seqlens, DV, meta, num_splits,
        causal=causal)
    assert torch.isfinite(out).all(), "NaN padding leaked (kernel contract broken)"
    out_r, lse_r = reference_out(q, k_cache, block_table, cache_seqlens, h_q, DV,
                                 causal, block_size, max_pad)
    cd_o = cos_diff(out.float(), out_r)
    cd_l = cos_diff(lse, lse_r)
    status = "PASS" if (cd_o < 1e-5 and cd_l < 1e-5) else "FAIL"
    print(f"[demo] {str(dtype).replace('torch.', '')}: b={b} s_q={s_q} h_q={h_q} "
          f"sk={mean_sk} block={block_size} causal={causal} -> {status} "
          f"(cos_out={cd_o:.2e}, cos_lse={cd_l:.2e})")
    return status == "PASS"


def _sanitize_device_name(name):
    # test artifacts must not carry X-series model identifiers (workspace red line)
    import re
    return re.sub(r"(Mars )?X\d{3}", "Mars GPU", name)


def main():
    assert torch.cuda.is_available(), "requires Mars GPU"
    print(f"[demo] device: {_sanitize_device_name(torch.cuda.get_device_name(0))}"
          f" | torch {torch.__version__}")
    ok = True
    ok &= run_dtype(torch.bfloat16)
    ok &= run_dtype(torch.float16)
    ok &= run_dtype(torch.bfloat16, s_q=2)          # MTP=2
    ok &= run_dtype(torch.bfloat16, block_size=16, causal=False)
    print(f"[demo] RESULT: {'ALL PASS' if ok else 'FAILURES'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()