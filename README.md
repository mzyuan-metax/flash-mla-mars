# flash-mla-mars

## 概述

FlashMLA 是 MLA（Multi-head Latent Attention）的高效解码 kernel 库，为paged-KV 缓存组织的大模型推理提供高性能 MLA 解码注意力。本仓库是其 Mars HTHPCC（hpcc）源码移植版：保持 FlashMLA 算法与接口（`get_mla_metadata` / `flash_mla_with_kvcache`），完成到 hpcc 工具链（`htcc` 编译器 + `cu-bridge` CUDA 兼容层）的适配，并已在真实 Mars GPU 上完成编译与功能验证。

> 上游源：[deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA)（MIT）。
> **Mars 版本**：`flash-mla1.0.1-hpcc3.10.2.6` ——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- MLA 解码 kernel：paged-KV 解码注意力，KV cache 以 paged block（block size 2^n）组织
- `get_mla_metadata` / `flash_mla_with_kvcache` Python 接口（与上游一致）
- fp16 / bf16 激活（真卡验证均覆盖）
- causal / varlen 模式、多种 block size
- `csrc/` 自带 vendored hctlass（SDK 的 CUTLASS 移植库），构建无需外部下载

**不支持 / 已知限制**：
- 仅解码（decode）路径；prefill 通用注意力请使用 FlashAttention 系（flash-attention-mars）
- 无 fp8 / int8 权重量化路径（未纳入、未实测）
- `.gitmodules` 的 NVIDIA cutlass 条目为遗留占位，未参与构建

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 1.0.1 | 当前基线：MLA paged-KV 解码 kernel，真卡功能验证通过 |

## 编译

前置条件：HPCC SDK（`htcc` + `cu-bridge` + hcblas/hcruntime/hctlass）与 hpcc 平台 torch；编译链经 cu-bridge（`nvcc→cucc→htcc`），完整环境与构建变量见 AGENTS.md。

```bash
python setup.py install    # 或 python setup.py bdist_wheel
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
python tests/test_flash_mla.py
```

测试条件：Mars GPU 真卡；`flash_mla` 对比参考 SDPA 实现，bf16/fp16 多 shape（causal/varlen、多 block size）在精度内一致；逐项测试数据见 [AGENTS.md](AGENTS.md)。

## 运行

安装后在 Python 中调用 `flash_mla` 包接口：

```python
from flash_mla import get_mla_metadata, flash_mla_with_kvcache
```

- Demo 案例：`benchmark/bench_flash_mla.py`（性能基准）
- 模型：kernel 库，面向 MLA 解码场景；模型级验证未单独记录，详见 [AGENTS.md](AGENTS.md)
- 算子性能：基准脚本见 `benchmark/`；验证数据与已知限制见 [AGENTS.md](AGENTS.md)

## Release 情况

各版本以 tag 发布（源码发布，wheel 由 setup.py 构建产出）；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（MIT）。FlashMLA 算法谱系 © DeepSeek；上游出处 [deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA)，灵感来源 [FlashAttention](https://github.com/Dao-AILab/flash-attention) 与 CUTLASS。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
