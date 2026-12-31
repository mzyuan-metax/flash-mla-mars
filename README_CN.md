# flash-mla-mars

[English](README.md)

## 1. 概述

FlashMLA 是 DeepSeek 的 MLA（Multi-head Latent Attention）高效解码 kernel 库，
为 paged-KV 缓存组织的大模型推理（DeepSeek-V3/R1 系）提供高性能 MLA 解码注意力。
本仓库是其 Mars HTHPCC（hpcc）源码移植版：

1. 保持 FlashMLA 算法与 Python 接口
   （`get_mla_metadata` / `flash_mla_with_kvcache` / `flash_mla_sparse_fwd`）。
2. 实现承载于 FlashAttention-2（2.6.3）内核基座 + hctlass（SDK 的 CUTLASS 移植库）。
3. 适配 hpcc 工具链（`htcc` 编译器 + `cu-bridge` CUDA 兼容层）。
4. 已在真实 Mars GPU 上完成编译与功能验证。

> 上游源：[deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA)（MIT）。
> 本移植源码基线为该谱系的 FlashAttention-2 2.6.3 + hctlass 实现线；详见
> [AGENTS.md](AGENTS.md) 与 `mars/docs/PORT-DIFF.md`。

### 版本

| 分支 | 上游版本 | 特性要点 |
|---|---|---|
| `main` | 1.0.1 | MLA paged-KV 解码 kernel（dense + sparse）、fp16/bf16、MTP ≥ 1、paged kvcache block size = 2^n；真卡功能验证完成 |

> 版本线与发布标识（含 SDK 版本）见 [AGENTS.md](AGENTS.md) 与 tags；本节只记上游版本。

## 2. 特性

**支持**：

- MLA 解码 kernel + paged KV cache（block size = 2^n，n ≥ 0；实测 1/4/16/64/128/256）
- dense paged-KV 解码前向（`flash_mla_with_kvcache`），fp16 与 bf16
- sparse 解码（`flash_mla_with_kvcache` + `indices`：物理行 top-k 选择，-1 = 无效）
- sparse prefill（`flash_mla_sparse_fwd`，仅 bf16）
- Multi-Token Prediction（MTP）≥ 1（s_q = 1/2/4 实测）
- causal / varlen 模式；页表置换不变性；尾块部分有效；cache_seqlens 之外的 NaN
  padding 不被读取
- tile 调度元数据 API（`get_mla_metadata`，含 legacy 弃用调用面）
- `csrc/` 自带 vendored hctlass——构建无需外部下载

**不支持 / 已知限制**：

- 仅解码路径；prefill 通用注意力请用 FlashAttention 系
  （[flash-attention-mars](https://github.com/mzyuan-metax/flash-attention-mars)）
- 无反向传播（上游谱系为推理前向 kernel）
- 无 fp8/int8 KV cache 路径（API 显式拒绝；基线代际功能面）
- sparse prefill 仅 bf16（上游仅实例化 bf16）
- context-parallel（`cp_world_size` > 1）功能路径未实测（单卡环境；参数守卫已验证）
- `.gitmodules` 的 NVIDIA cutlass 条目为遗留占位，未参与构建

## 3. 功能

核心能力：

1. 面向 LLM 推理的高性能 MLA 解码注意力（DeepSeek-V3/R1 式 latent attention：
   d_qk = 576 吸收式 latent，d_v = 512）
2. token 级稀疏注意力（DSA 式），覆盖 decode 与 prefill
3. split-KV 调度 + tile 调度元数据，支撑长上下文解码

**测试覆盖情况**（清单见 [mars/reports/](mars/reports/)；复现 `bash mars/tests/run_all.sh`）：

- 算子：6/9 支持（66.7%）——dense/sparse decode fp16+bf16、sparse prefill bf16、
  tile 调度元数据真卡对拍全过（vs fp32 torch 参考 cos_diff < 1e-5）；不支持项为
  上游谱系功能面（sparse prefill fp16、backward、fp8 kvcache），无平台能力缺口
- 函数 API：7/12 支持（58.3%）——公开三入口（含 legacy 弃用面、sparse 面、参数
  契约守卫）真卡全过；不支持项为 fp8/CP 功能路径/接口预留参数（原因逐条见清单）

## 4. 提示词

```text
在 Mars HTHPCC 真机上编译并验证 flash-mla-mars：
1. 环境：HPCC_PATH 先于 import torch 设置；CUDA_HOME 指向 cu-bridge 包装目录；
   venv 内 hpcc 版 torch/triton；ninja 必须在 PATH（否则 distutils 回退丢
   --offload-arch）。
2. 编译：cd FlashMLA && python setup.py bdist_wheel（taskset -c 0-7 nice -n 10，
   MAX_JOBS=8；hctlass 重 TU 用 nohup setsid + 日志轮询）。
3. 安装：pip install --no-deps dist/flash_mla-*.whl
4. 验证：bash mars/tests/run_all.sh（GPU 排队 + 算子/API/环境套件）。
判据：vs fp32 torch 参考 cos_diff < 1e-5（out 与 lse）；NaN padding 不泄漏；
runner 全绿。详见 mars/QUICK_START.md、mars/PROMPT.md。
```

完整版与约束见 [mars/PROMPT.md](mars/PROMPT.md)。

## 5. 编译

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HPCC_PATH/tools/cu-bridge   # 或 cu-bridge 包装目录（bin/nvcc、bin/gnu -> cucc）
export PYTORCH_NVCC=$CUDA_HOME/bin/nvcc
export HPCC_CLANG_PATH=$HPCC_PATH/htgpu_llvm/bin
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH
export PATH=$HOME/fa-venv/bin:$PATH          # ninja 必须可见（否则 distutils 回退丢 --offload-arch）
cd FlashMLA && python setup.py bdist_wheel
pip install --no-deps dist/flash_mla-*.whl
```

详细环境、坑与排错见 [mars/QUICK_START.md](mars/QUICK_START.md)；依赖见第 8 节。

## 6. 验证

```bash
bash mars/tests/run_all.sh        # 一键：环境探针 + 算子 + API 套件（GPU1 + flock 排队）
python tests/test_flash_mla.py    # 上游全量 checkin 网格（耗时长）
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
| PyTorch（hpcc 构建） | 2.13 | hpcc 工具链 wheel 渠道 |
| Triton（hcTriton） | 3.6 | hpcc 工具链 wheel 渠道 |
| Python | 3.12 | — |
| einops / packaging / ninja / wheel | 见依赖文件 | 构建与运行 |
| pytest | 见依赖文件 | 测试 |

依赖单一事实源：[mars/requirements.txt](mars/requirements.txt)；离线安装脚本：
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)。hctlass 已 vendored
于 `csrc/hctlass/`，构建无需外部下载。

## 9. Release 情况

1. 各版本以 tag 发布（源码发布，wheel 由 setup.py 构建产出）；见
   [Releases](https://github.com/mzyuan-metax/flash-mla-mars/releases) 页。
2. 许可与引用：[LICENSE](LICENSE)（MIT）。FlashMLA 算法谱系 © DeepSeek；上游出处
   [deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA)，灵感来源
   [FlashAttention](https://github.com/Dao-AILab/flash-attention) 与 CUTLASS。

## 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
