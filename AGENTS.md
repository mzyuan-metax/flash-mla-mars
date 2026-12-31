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
- `mars/` — 移植项目文件统一目录（README/QUICK_START/ENV/PERF/docs/reports/tests/benchmarks/samples/scripts；见 `mars/README.md`）

## 4. 构建指南

### 4.1 前置（SDK / torch / 工具链）

- HPCC SDK 3.10.2.6（`/opt/hpcc`，含 htcc + cu-bridge + hcblas/hcruntime/hctlass）+ torch 2.13.1+hpcc（cp312；验证基线 2.13.0→2.13.1 均实测可构建可运行）+ Python 3.12 离线真卡机（Mars GPU）。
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
3. **ninja 不在 PATH → distutils 回退丢 per-file `--offload-arch`** → torch 找不到 ninja 时回退 distutils 后端，该路径不经过 setup.py monkey-patch 的 `_write_ninja_file`，全部 kernel 丢 `--offload-arch`，cucc 按默认目标编译 → cute 模板 rank-mismatch 编译失败（2026-12-25 实测复现并修复）。规避：venv `bin/`（ninja 所在）入 PATH，构建前 `command -v ninja` 自检。详见 `mars/docs/KNOWN-ISSUES.md` KI-MLA-01。
4. 其余实机坑（sparse 语义契约、metadata 未初始化字段、测试参考索引口径等）集中登记于 `mars/docs/KNOWN-ISSUES.md`（KI-MLA-02..08）。

## 6. 验证状态（真卡已完成）

- ✅ 初始验证（2026-12-19，tag v1.0.1）：真卡 Mars GPU，`flash_mla` vs 参考 SDPA，bf16 + fp16 多 shape（causal/varlen、block 1/16/64）cos < 1e-5 全部通过（`python tests/test_flash_mla.py`）。
- ✅ **功能测试闭环（2026-12-25，main 增量）**：HEAD 重建 wheel（22 TU，修 ninja PATH 坑）+ `mars/tests/` 三套件 **71/71 全过**：
  - `test_00_env.py` 3/3（导入/版本/设备冒烟）；
  - `test_mla_ops.py` 49/49（dense paged-kvcache 算子对拍：fp16/bf16 × block size 1/4/16/64/128/256 × MTP s_q=1/2/4 × causal/varlen × 页表置换不变性 × 尾块部分有效 × NaN padding 不泄漏；vs fp32 torch 参考 cos_diff < 1e-5）；
  - `test_mla_api.py` 19/19（get_mla_metadata 契约/legacy 弃用面/错误面；flash_mla_with_kvcache dense+sparse 数值对拍、显式 scale、fp8 拒绝、cp 守卫、dtype/shape 契约；flash_mla_sparse_fwd bf16 三输出对拍 + 无效索引 + 契约错误）。
  - 复现：`bash mars/tests/run_all.sh`（一键：GPU 排队 + HPCC_PATH 自动 export + 日志设备名泛称化；runner 改动后实跑门禁已执行——全绿）。
- ✅ 性能基线（2026-12-25）：dense decode 65–71 TFLOPS（h_q=64/128，bf16/fp16，sk 4096–32768；≈29% 峰值），block size 1/64/256 性能差 <1%，MTP s_q=2 无惩罚——详见 `mars/PERF.md` + `mars/benchmarks/data/`。
- ✅ Demo：`mars/samples/mla_decode_demo/`（ALL PASS，结果文件在案）。

### 测试覆盖明细

- 算子清单（四态）：`mars/reports/ops-coverage.md` — **6/9 支持（66.7%）**；不支持项为上游谱系功能面（sparse prefill fp16 / backward / fp8 kvcache），无平台能力缺口。
- 函数 API 清单（四态）：`mars/reports/api-coverage.md` — **7/12 支持（58.3%）**；不支持项为 fp8 / CP 功能路径（单卡未实测）/ 接口预留参数。
- 无「初判不支持」与「转支持」条目（转支持记录表见 `mars/docs/PORT-HISTORY.md`）。
- 测试代码：`mars/tests/`（可复现，一键 runner）；逐项数据与方法：本文件 + `mars/QUICK_START.md` §2。

### 审计记录

| 日期 | 场景 | 对象 | 结论 | 命中/误报定性 | 处理 |
|---|---|---|---|---|---|
| 2026-12-25 | 推送前全树红线审计（audit.sh 全树模式） | main 增量树（含 mars/ 扩展） | 初扫 FAIL → 清理后 **AUDIT PASS** | 初扫 2 处真命中：`mars/docs/UPSTREAM-TRACK.md` 对上游厂商小节的提法、`mars/docs/PORT-DIFF.md` 引用旧 RTC 宏名（均含禁串子串）——改写为无厂商标识表述后重扫通过；复扫余留命中均为 `mzyuan-metax` org 名（判例库白名单误报，git URL 必含） | 已清理重扫通过；记录于本表 |
| 2026-12-31 | 推送前全树红线审计 + README 红线自查（对齐令 item 105 批 4） | `docs/readme-align-105`（README 英文默认重写 + CN 同步） | **AUDIT PASS**（全树 + --text + PR 文本） | 粗扫 3 处红线模式逐条定性均误报/豁免：`mzyuan-metax` URL（org 白名单）、`HTHPCC SDK ≥ 3.10.2`（§5.2 例外①最低约束形式）、FA2 2.6.3 与版本表 1.0.1（专有名词含数字 + 上游版本，判例库豁免）；无真命中、零清理 | 已提交 PR（不自行合并），记录于本表 |

（审计结论以推送前实跑 audit.sh 输出为准，追加于本表；README 不承载审计记录。）

## 7. 已知限制 / 边界

- 仅解码（decode）路径的 MLA kernel；prefill 通用注意力请用 FlashAttention 系（见 flash-attention-mars）。
- 支持 fp16 / bf16 激活（真卡验证覆盖两者）；MLA 解码 kernel 无 fp8/int8 权重量化路径（未纳入、未实测）。KV cache 以 paged block（block size 2^n）组织，属显存布局优化而非量化。
- `csrc/` 自带 vendored hctlass（SDK 的 CUTLASS 移植库），构建无需外部下载。
- `.gitmodules` 的 NVIDIA cutlass 条目为遗留占位，未参与构建。
- sparse 路径语义契约（实测）：decode/prefill `indices` 为扁平 kvcache **物理行索引**（-1 无效，不走页表）；prefill 仅 bf16、取 kv head 0（h_kv=1 良定义）；prefill `lse` 为自然对数、`max_logits` 为 base-2 域（docstring "2-based" 与实测不符，KI-MLA-02）。
- `get_mla_metadata` 返回元数据字段 5–7 未初始化（上游 kernel 卫生问题，消费端仅读 0–4；KI-MLA-08）。
- htcore1500 架构 kernel 已编入 wheel，运行时验证待 htcore1500 真卡（验证硬件为 htcore1000）。

## 8. 相关技能

- `mars-hpcc-flash-mla`（项目专属）/ `mars-hpcc-convert` / `mars-hpcc-offline-build` / `mars-hpcc-github` / `mars-hpcc-audit`（仅名字，技能不随仓推送）
- 平台底座：`mars-hpcc-dev-cpp` / `mars-hpcc-gpu-specs` / `mars-hpcc-flash-attention`（FA2 2.6.3 基线）
