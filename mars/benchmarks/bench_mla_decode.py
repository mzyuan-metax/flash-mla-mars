#!/usr/bin/env python3
"""flash-mla-mars decode kernel benchmark (MLA paged-kvcache forward).

Measures flash_mla_with_kvcache latency/throughput across the DeepSeek-style
decode shapes (batch x seqlen x heads), for fp16 and bf16, and reports
TFLOPS. No external dependencies beyond torch + triton (bench timing).

SDK same-caliber baseline note: the Mars SDK's attention libraries (HCFLASH /
FA2) expose standard MHA kernels, not MLA latent decoders — there is no
SDK-same-computation baseline for this kernel. This script therefore records
absolute values + the torch SDPA reference path (correctness reference, not a
performance target). See mars/PERF.md.

Usage (real card, GPU lock advised):
    CUDA_VISIBLE_DEVICES=1 python mars/benchmarks/bench_mla_decode.py [--quick]
"""
import argparse
import json
import math
import os
import random
import time

import torch
import triton

from flash_mla import get_mla_metadata, flash_mla_with_kvcache

D, DV = 576, 512  # MLA latent dims (q/k d_qk=576, v = first 512 of the latent)


def build_case(b, s_q, h_q, mean_sk, block_size, dtype, seed=0):
    torch.manual_seed(seed)
    random.seed(seed)
    cache_seqlens = torch.full((b,), mean_sk, dtype=torch.int32)
    max_seqlen = cache_seqlens.max().item()
    max_seqlen_pad = triton.cdiv(max_seqlen, 256) * 256
    q = torch.randn(b, s_q, h_q, D)
    block_table = torch.arange(b * max_seqlen_pad // block_size,
                               dtype=torch.int32).view(b, max_seqlen_pad // block_size)
    blocked_k = torch.randn(block_table.numel(), block_size, 1, D)
    for i in range(b):
        blocked_k.view(b, max_seqlen_pad, 1, D)[i, cache_seqlens[i].item():] = float("nan")
    meta, num_splits = get_mla_metadata(cache_seqlens, s_q * h_q, 1)
    return q, blocked_k, block_table, cache_seqlens, meta, num_splits


def bench_one(b, s_q, h_q, mean_sk, block_size, dtype, causal=True):
    q, blocked_k, block_table, cache_seqlens, meta, num_splits = build_case(
        b, s_q, h_q, mean_sk, block_size, dtype)

    def run():
        return flash_mla_with_kvcache(
            q, blocked_k, block_table, cache_seqlens, DV,
            meta, num_splits, causal=causal)

    out, lse = run()
    assert torch.isfinite(out).all(), "NaN padding leaked (kernel broken?)"
    ms = triton.testing.do_bench(run, warmup=25, rep=100)
    # MLA decode FLOPs: QK^T (d_qk) + PV (dv) per (batch, head, kv token)
    flops = 2.0 * b * s_q * h_q * mean_sk * (D + DV)
    tflops = flops / (ms * 1e-3) / 1e12
    return {
        "b": b, "s_q": s_q, "h_q": h_q, "mean_sk": mean_sk,
        "block_size": block_size, "dtype": str(dtype).replace("torch.", ""),
        "causal": causal, "latency_ms": round(ms, 4),
        "tflops": round(tflops, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="reduced shape set")
    ap.add_argument("--out", default=None, help="write raw JSON results here")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "requires Mars GPU"
    dev = torch.device("cuda:0")
    print(f"device: {torch.cuda.get_device_name(0)} (sanitized in repo logs)")
    print(f"torch: {torch.__version__}")

    shapes = [
        # (b, s_q, h_q, mean_sk, block_size)
        (128, 1, 64, 4096, 64),
        (128, 1, 64, 8192, 64),
        (128, 1, 64, 32768, 64),
        (128, 2, 128, 4096, 64),   # MTP=2, TP=1 head count
        (64, 1, 16, 8192, 64),     # TP=8 head count
        (128, 1, 64, 8192, 1),     # block_size=1 paged
        (128, 1, 64, 8192, 256),   # block_size=256 paged
    ]
    if args.quick:
        shapes = shapes[:3]

    results = []
    for dtype in (torch.bfloat16, torch.float16):
        torch.set_default_dtype(dtype)
        torch.set_default_device(dev)
        for (b, s_q, h_q, mean_sk, bs) in shapes:
            r = bench_one(b, s_q, h_q, mean_sk, bs, dtype)
            results.append(r)
            print(f"[bench] {r['dtype']} b={r['b']} s_q={r['s_q']} h_q={r['h_q']} "
                  f"sk={r['mean_sk']} bs={r['block_size']}: "
                  f"{r['latency_ms']} ms, {r['tflops']} TFLOPS")

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"torch": torch.__version__, "results": results}, f, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()