# flash-mla-mars

[中文版](README_CN.md)

## 1. 概述

FlashMLA is DeepSeek's library of optimized MLA (Multi-head Latent Attention)
decode kernels, powering inference of DeepSeek-V3/R1-style models with
paged-KV-cache organization. This repository is its Mars HTHPCC (hpcc) source
port: it keeps the FlashMLA algorithm and Python interfaces
(`get_mla_metadata` / `flash_mla_with_kvcache` / `flash_mla_sparse_fwd`), and
carries the implementation on the FlashAttention-2 (2.6.3) kernel base +
hctlass (the CUTLASS port of the SDK), adapted to the hpcc toolchain
(`htcc` compiler + `cu-bridge` CUDA compatibility layer) and verified on real
Mars GPUs.

> Upstream: [deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA) (MIT).
> This port's source baseline is the FlashAttention-2 2.6.3 + hctlass lineage
> of that project; see [AGENTS.md](AGENTS.md) and `mars/docs/PORT-DIFF.md`.

### Versions

| Branch | Upstream version | Highlights |
|---|---|---|
| `main` | 1.0.1 | MLA paged-KV decode kernels (dense + sparse), fp16/bf16, MTP ≥ 1, paged kvcache block size = 2^n; real-card functional verification complete |

## 2. 特性

**支持**：

- MLA decode kernels with paged KV cache (block size = 2^n, n ≥ 0; verified 1/4/16/64/128/256)
- Dense paged-KV decode forward (`flash_mla_with_kvcache`), fp16 and bf16
- Sparse decode (`flash_mla_with_kvcache` with `indices`: physical-row top-k selection, -1 = invalid)
- Sparse prefill (`flash_mla_sparse_fwd`, bf16 only)
- Multi-Token Prediction (MTP) ≥ 1 (s_q = 1/2/4 verified)
- causal / varlen modes; page-table permutation invariance; tail partial blocks; NaN padding beyond `cache_seqlens` never read
- Tile-scheduler metadata API (`get_mla_metadata`, incl. legacy deprecated call form)
- Vendored hctlass in `csrc/` — no external download needed to build

**不支持 / 已知限制**：

- Decode-only path; for general prefill attention use the FlashAttention family ([flash-attention-mars](https://github.com/mzyuan-metax/flash-attention-mars))
- No backward pass (upstream lineage is inference-forward only)
- No fp8/int8 KV cache path (explicitly rejected by the API; baseline-generation feature surface)
- Sparse prefill is bf16-only (upstream instantiates bf16 only)
- Context-parallel (`cp_world_size` > 1) functional path not verified (single-card environment; argument guards verified)
- The `.gitmodules` NVIDIA cutlass entry is a legacy placeholder, unused by the build

## 3. 功能

Core capabilities:

- High-performance MLA decode attention over paged KV caches for LLM inference
  (DeepSeek-V3/R1-style latent attention: d_qk = 576 absorbed latent, d_v = 512)
- Token-level sparse attention (DSA-style) for both decode and prefill
- Split-KV scheduling with tile-scheduler metadata for long-context decode

**测试覆盖情况**（清单见 [mars/reports/](mars/reports/)；复现 `bash mars/tests/run_all.sh`）：

- 算子：6/9 支持（66.7%）——dense/sparse decode fp16+bf16、sparse prefill bf16、
  tile 调度元数据真卡对拍全过（vs fp32 torch 参考 cos_diff < 1e-5）；不支持项为
  上游谱系功能面（sparse prefill fp16、backward、fp8 kvcache），无平台能力缺口
- 函数 API：7/12 支持（58.3%）——公开三入口（含 legacy 弃用面、sparse 面、参数
  契约守卫）真卡全过；不支持项为 fp8/CP 功能路径/接口预留参数（原因逐条见清单）

## 4. 提示词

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

完整版与约束见 [mars/PROMPT.md](mars/PROMPT.md)。

## 5. 编译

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

详细环境、坑与排错见 [mars/QUICK_START.md](mars/QUICK_START.md)；依赖见第 8 节。

## 6. 验证

```bash
bash mars/tests/run_all.sh        # one-click: env probe + ops + API suites (GPU1 + flock)
python tests/test_flash_mla.py    # upstream full checkin grid (long)
```

测试条件与逐项数据见 [AGENTS.md](AGENTS.md) 与 [mars/reports/](mars/reports/)。

## 7. 运行（Demo）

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

Demo 案例清单见 [mars/samples/README.md](mars/samples/README.md)；详细运行说明见
[mars/QUICK_START.md](mars/QUICK_START.md)。

## 8. Requirements

- **硬件**：Mars GPU
- **软件门槛**：HTHPCC SDK ≥ 3.10.2（htcc + cu-bridge + hcblas/hcruntime；驱动前置）
- **关键依赖**：

| 依赖 | 版本 | 说明 |
|---|---|---|
| PyTorch (hpcc build) | 2.13 | hpcc 工具链 wheel 渠道 |
| Triton (hcTriton) | 3.6 | hpcc 工具链 wheel 渠道 |
| Python | 3.12 | — |
| einops / packaging / ninja / wheel | 见依赖文件 | 构建与运行 |
| pytest | 见依赖文件 | 测试 |

依赖单一事实源：[mars/requirements.txt](mars/requirements.txt)；离线安装脚本：
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)。hctlass 已 vendored
于 `csrc/hctlass/`，构建无需外部下载。

## 9. Release 情况

各版本以 tag 发布（源码发布，wheel 由 setup.py 构建产出）；见
[Releases](https://github.com/mzyuan-metax/flash-mla-mars/releases) 页。
许可与引用：[LICENSE](LICENSE)（MIT）。FlashMLA 算法谱系 © DeepSeek；上游出处
[deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA)，灵感来源
[FlashAttention](https://github.com/Dao-AILab/flash-attention) 与 CUTLASS。

## 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.