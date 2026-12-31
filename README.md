# flash-mla-mars

[中文版](README_CN.md)

## 1. Overview

FlashMLA is DeepSeek's library of optimized MLA (Multi-head Latent Attention)
decode kernels, powering inference of DeepSeek-V3/R1-style models with
paged-KV-cache organization. This repository is its Mars HTHPCC (hpcc) source
port:

1. Keeps the FlashMLA algorithm and Python interfaces
   (`get_mla_metadata` / `flash_mla_with_kvcache` / `flash_mla_sparse_fwd`).
2. Carries the implementation on the FlashAttention-2 (2.6.3) kernel base +
   hctlass (the CUTLASS port of the SDK).
3. Adapted to the hpcc toolchain (`htcc` compiler + `cu-bridge` CUDA
   compatibility layer).
4. Compiled and functionally verified on real Mars GPUs.

> Upstream source: [deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA) (MIT).
> This port's source baseline is the FlashAttention-2 2.6.3 + hctlass lineage
> of that project; see [AGENTS.md](AGENTS.md) and `mars/docs/PORT-DIFF.md`.

### Versions

| Branch | Upstream version | Highlights |
|---|---|---|
| `main` | 1.0.1 | MLA paged-KV decode kernels (dense + sparse), fp16/bf16, MTP ≥ 1, paged kvcache block size = 2^n; real-card functional verification complete |

> Version line and release identifiers (incl. SDK version) live in
> [AGENTS.md](AGENTS.md) and tags; this section records upstream versions only.

## 2. Features

**Supported**:

- MLA decode kernels with paged KV cache (block size = 2^n, n ≥ 0; verified
  1/4/16/64/128/256)
- Dense paged-KV decode forward (`flash_mla_with_kvcache`), fp16 and bf16
- Sparse decode (`flash_mla_with_kvcache` with `indices`: physical-row top-k
  selection, -1 = invalid)
- Sparse prefill (`flash_mla_sparse_fwd`, bf16 only)
- Multi-Token Prediction (MTP) ≥ 1 (s_q = 1/2/4 verified)
- causal / varlen modes; page-table permutation invariance; tail partial
  blocks; NaN padding beyond `cache_seqlens` never read
- Tile-scheduler metadata API (`get_mla_metadata`, incl. legacy deprecated
  call form)
- Vendored hctlass in `csrc/` — no external download needed to build

**Not supported / known limitations**:

- Decode-only path; for general prefill attention use the FlashAttention
  family ([flash-attention-mars](https://github.com/mzyuan-metax/flash-attention-mars))
- No backward pass (upstream lineage is inference-forward only)
- No fp8/int8 KV cache path (explicitly rejected by the API;
  baseline-generation feature surface)
- Sparse prefill is bf16-only (upstream instantiates bf16 only)
- Context-parallel (`cp_world_size` > 1) functional path not verified
  (single-card environment; argument guards verified)
- The `.gitmodules` NVIDIA cutlass entry is a legacy placeholder, unused by
  the build

## 3. Functionality

Core capabilities:

1. High-performance MLA decode attention over paged KV caches for LLM
   inference (DeepSeek-V3/R1-style latent attention: d_qk = 576 absorbed
   latent, d_v = 512)
2. Token-level sparse attention (DSA-style) for both decode and prefill
3. Split-KV scheduling with tile-scheduler metadata for long-context decode

**Test coverage** (lists in [mars/reports/](mars/reports/); reproduce with
`bash mars/tests/run_all.sh`):

1. Operators: 6/9 supported (66.7%) — dense/sparse decode fp16+bf16, sparse
   prefill bf16, tile-scheduler metadata all pass real-card cross-checks
   (vs fp32 torch reference cos_diff < 1e-5); unsupported items are
   upstream-lineage feature surface (sparse prefill fp16, backward, fp8
   kvcache), no platform capability gap
2. Function API: 7/12 supported (58.3%) — all three public entry points (incl.
   legacy deprecated surface, sparse surface, argument-contract guards) pass
   real-card checks; unsupported items are fp8 / CP functional path /
   reserved interface parameters (per-item reasons in the list files)

## 4. Prompt

```text
On a Mars HTHPCC real card, build and verify flash-mla-mars:
1. Env: export HPCC_PATH before importing torch; CUDA_HOME -> cu-bridge wrapper
   dir; hpcc torch/triton in venv; ninja MUST be on PATH.
2. Build: cd FlashMLA && python setup.py bdist_wheel (taskset -c 0-7 nice -n 10,
   MAX_JOBS=8; nohup setsid + log polling for the heavy hctlass TUs).
3. Install: pip install --no-deps dist/flash_mla-*.whl
4. Verify: bash mars/tests/run_all.sh (GPU lock + ops/API/env suites).
Pass criteria: cos_diff < 1e-5 vs fp32 torch reference (out & lse); NaN padding
never leaks; runner all green. Details: mars/QUICK_START.md, mars/PROMPT.md.
```

Full version and constraints: [mars/PROMPT.md](mars/PROMPT.md).

## 5. Build

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HPCC_PATH/tools/cu-bridge   # or a cu-bridge wrapper dir (bin/nvcc, bin/gnu -> cucc)
export PYTORCH_NVCC=$CUDA_HOME/bin/nvcc
export HPCC_CLANG_PATH=$HPCC_PATH/htgpu_llvm/bin
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH
export PATH=$HOME/fa-venv/bin:$PATH          # ninja must be visible (else distutils fallback loses --offload-arch)
cd FlashMLA && python setup.py bdist_wheel
pip install --no-deps dist/flash_mla-*.whl
```

> Detailed environment, pitfalls and troubleshooting:
> [mars/QUICK_START.md](mars/QUICK_START.md); dependencies: section 8.

## 6. Verify

```bash
bash mars/tests/run_all.sh        # one-click: env probe + ops + API suites (GPU1 + flock)
python tests/test_flash_mla.py    # upstream full checkin grid (long)
```

> Test conditions and per-item data: [AGENTS.md](AGENTS.md) and
> [mars/reports/](mars/reports/).

## 7. Run (Demo)

```bash
CUDA_VISIBLE_DEVICES=1 python mars/samples/mla_decode_demo/demo_mla_decode.py
```

```python
from flash_mla import get_mla_metadata, flash_mla_with_kvcache

tile_scheduler_metadata, num_splits = get_mla_metadata(
    cache_seqlens, s_q * h_q // h_kv, h_kv)
out, lse = flash_mla_with_kvcache(
    q, kvcache, block_table, cache_seqlens, dv,
    tile_scheduler_metadata, num_splits, causal=True)
```

> Demo case list: [mars/samples/README.md](mars/samples/README.md); detailed
> run instructions: [mars/QUICK_START.md](mars/QUICK_START.md).

## 8. Requirements

- **Hardware**: Mars GPU
- **Software baseline**: HTHPCC SDK ≥ 3.10.2 (htcc + cu-bridge +
  hcblas/hcruntime; driver as prerequisite)
- **Key dependencies**:

| Dependency | Version | Notes |
|---|---|---|
| PyTorch (hpcc build) | 2.13 | hpcc toolchain wheel channel |
| Triton (hcTriton) | 3.6 | hpcc toolchain wheel channel |
| Python | 3.12 | — |
| einops / packaging / ninja / wheel | see dependency file | build & runtime |
| pytest | see dependency file | testing |

> Dependency single source of truth:
> [mars/requirements.txt](mars/requirements.txt); offline install script:
> [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh). hctlass is
> vendored under `csrc/hctlass/` — no external download needed to build.

## 9. Release

1. Each version is published as a tag (source release; the wheel is built
   from source via `setup.py`).
2. Releases page:
   [Releases](https://github.com/mzyuan-metax/flash-mla-mars/releases).
3. License and citation: [LICENSE](LICENSE) (MIT). The FlashMLA algorithm
   lineage is © DeepSeek; upstream source
   [deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA); inspired
   by [FlashAttention](https://github.com/Dao-AILab/flash-attention) and
   CUTLASS.

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
