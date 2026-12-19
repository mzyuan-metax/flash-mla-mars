# AGENTS.md — flash-mla-mars

> 面向 AI agent 与开发者：本仓库是什么、如何编译与测试、以及实机关键坑。
> 本文件不含厂商源码细节与运维凭据。

## 1. 仓库概述

- **项目**：**FlashMLA**（MLA，Multi-head Latent Attention 的高效解码 kernel 库）的 Mars HTHPCC（hpcc）源码移植版：面向 htcore 架构 GPU 的 MLA paged-KV 解码实现，配套 `get_mla_metadata` / `flash_mla_with_kvcache` 接口。
- **Mars 版本**：`flash-mla1.0.1-hpcc3.10.2.6`（对应 torch 2.13 / HPCC SDK 3.10.2.6；历史 wheel 为 `flash_mla-1.0.1+torch2.13`，只存量保留、不回填）。
- **上游源**：FlashMLA（[deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA) 谱系，MIT；本仓源码基线为其厂商适配谱系 commit `b246af1`）。上游署名与出处保留于 LICENSE 与源码版权头。
- **迁移概要**：命名空间/工具链迁移移植（563 文件）——GPU 核族名、tile 库目录与文件名、布局标签、运行时头文件名、编译器内建函数前缀全部转换为 hpcc 目标栈口径（与 hpcc 工具链一一对应）；编译链经 cu-bridge（`nvcc→cucc→htcc`）。
- **分支**：`main`（孤儿单提交）+ tag `v1.0.1`。

## 2. 迁移规则与工具（固化在技能，本文件不赘列）

- 转换 CLI 与权威规则表见本地技能 `mars-hpcc-convert`（scan / apply / verify）；离线真机构建流程见 `mars-hpcc-offline-build`。

## 3. 目录结构

- `csrc/` — CUDA/C++ 内核源码，自带 vendored hctlass（SDK 的 CUTLASS 移植库，无需外部下载）
- `flash_mla/` — Python 包（`get_mla_metadata` / `flash_mla_with_kvcache` 接口）
- `tests/` — `test_flash_mla.py`（真卡验证入口）
- `benchmark/` — 性能基准
- `setup.py` — 构建入口（torch 扩展）
- `.gitmodules` — 遗留 `csrc/cutlass→NVIDIA` 条目，**未使用**（见 §5）

## 4. 构建指南

### 4.1 前置（SDK / torch / 工具链）

- HPCC SDK 3.10.2.6（`/opt/hpcc`，含 htcc + cu-bridge + hcblas/hcruntime/hctlass）+ torch 2.13.0+mars（cp312）+ Python 3.12 离线真卡机（Mars X201）。
- 依赖：torch（hpcc 构建）；`csrc/` 自带 vendored hctlass（无需外部下载）；构建工具 cmake/ninja/gcc。

### 4.2 编译链要点与构建步骤

编译链经 cu-bridge：`nvcc→cucc→htcc`。htcc 拒绝 nvcc 专属 flag，须经 cu-bridge 的 `cucc` 翻译——`PYTORCH_NVCC` 指向 `nvcc→cucc` 包装器而非裸 htcc（见 §5）。

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_PATH=$HPCC_PATH/tools/cu-bridge
export HPCC_CLANG_PATH=$HPCC_PATH/htgpu_llvm/bin
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH
export PYTORCH_NVCC=<cu-bridge nvcc 包装器路径>   # 见 §5 坑 1
python setup.py install    # 或 python setup.py bdist_wheel
```

## 5. 已知问题与规避（实机编译总结）

1. **htcc 拒绝 nvcc 专属 flag**（`--expt-relaxed-constexpr` / `--use_fast_math` / `-gencode` / `--threads`）→ 须经 cu-bridge 的 `cucc` 翻译；`PYTORCH_NVCC` 指向 `nvcc→cucc` 包装器而非裸 htcc。
2. **`.gitmodules` 遗留 `csrc/cutlass→NVIDIA` 条目** → **未使用**（子模块无需 checkout，`csrc/` 自带 vendored hctlass）；勿被误导去拉取该子模块。

## 6. 验证状态（真卡已完成）

- ✅ 真卡 X201 验证：`flash_mla` vs 参考 SDPA，**bf16 + fp16 多 shape（causal/varlen、block 1/16/64）cos < 1e-5 全部通过**。
- ✅ 复现：`python tests/test_flash_mla.py`。

## 7. 已知限制 / 边界

- 仅解码（decode）路径的 MLA kernel；prefill 通用注意力请用 FlashAttention 系（见 flash-attention-mars）。
- 支持 fp16 / bf16 激活（真卡验证覆盖两者）；MLA 解码 kernel 无 fp8/int8 权重量化路径（未纳入、未实测）。KV cache 以 paged block（block size 2^n）组织，属显存布局优化而非量化。
- `csrc/` 自带 vendored hctlass（SDK 的 CUTLASS 移植库），构建无需外部下载。
- `.gitmodules` 的 NVIDIA cutlass 条目为遗留占位，未参与构建。

## 8. 相关技能

- `mars-hpcc-convert` / `mars-hpcc-offline-build` / `mars-hpcc-github`（仅名字，技能不随仓推送）