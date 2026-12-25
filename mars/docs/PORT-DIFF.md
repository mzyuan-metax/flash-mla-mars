# PORT-DIFF — 相对上游的移植差异

> 上游基线：FlashMLA 1.0.1（[deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA) 谱系，MIT）。
> 本仓源码基线为厂商适配谱系 commit `b246af1`（2026-07），其实现承载在
> **FlashAttention-2 2.6.3 内核基座 + hctlass（CUTLASS 移植库）** 之上——这是与纯
> FlashMLA（原生 CUDA/CUTLASS 直接面向 NVIDIA GPU）的关键差异：内核模板与执行模型
> 已经过 FA2 移植谱系的 htcore 适配，本仓移植工作 = 工具链/构建/发布适配 + 真卡验证，
> 而非逐 kernel 重写。

## 1. 构建系统差异（相对上游 setup.py）

| 项 | 上游 | 本仓（Mars HTHPCC） |
|---|---|---|
| 编译链 | nvcc（NVIDIA CUDA） | cu-bridge：`nvcc → cucc → htcc`（`PYTORCH_NVCC`/`CUDA_HOME` 指向包装目录） |
| 目标架构 | sm90/sm100 等 | `htcore1000` / `htcore1500`（按文件名后缀 `*_htcore1000.cu` / `*_htcore1500.cu` 分配 `--offload-arch`） |
| ninja 规则 | 单 `cuda_compile` 规则 | setup.py monkey-patch `torch.utils.cpp_extension._write_ninja_file`，追加 `hpcc_compile_htcore1000/1500` 规则（per-file offload-arch） |
| instantiations | 单目录 | `csrc/instantiations/htcore1000/` 与 `csrc/instantiations/htcore1500/` 分目录（kernel tile 配置按架构选择：htcore1000 dense m16/m32/m64×n16，htcore1500 dense 推荐 m64×n32） |
| 链接库 | cudart 等 | `libhcblas.so`（`lib_dir` 随 `CUDA_HOME` 层级解析，需指向 SDK lib 目录，见 AGENTS.md §5） |
| 构建宏 | — | `-DUSE_HPCC -DNV_ARCH_A100`（torch 扩展基线宏）+ `FLASHATTN_BUILD_PROJECTS`（默认 `C500:C600` → 双架构） |

**构建关键坑（本仓实测）**：runner/构建环境必须让 `ninja` 在 PATH 中可见——torch 找不到
ninja 会回退 distutils 后端，**distutils 路径不经过 monkey-patched `_write_ninja_file`**，
所有 kernel 丢失 per-file `--offload-arch`，cucc 按默认目标编译导致 cute 模板
rank-mismatch 编译失败（htcore1000 的 m64n16 kernel 被按 htcore1500 编）。
venv 的 `bin/`（ninja 所在）必须加入 PATH。

## 2. hctlass 依赖（与纯 FA2 移植的关键差异）

- `csrc/hctlass/` **vendored**（SDK 的 CUTLASS 移植库随树分发）——构建无需外部下载。
  上游/厂商口径中 hctlass 需从 SDK 分发渠道单独获取；本仓已内置。
- `.gitmodules` 的 `csrc/cutlass → NVIDIA/cutlass` 条目为**遗留占位**，未参与构建
  （无需 checkout 该子模块）。
- 规范化提交（`4f5dcc6`，2026-12-25）修复 hctlass `sm90_builder.inl` 中一处
  RTC 守卫宏的命名（厂商谱系命名 → hpcc 口径命名）——该宏在离线构建中从不定义
  （走 `#else` 分支），**对已编译产物无行为影响**；属红线审计修复。

## 3. 内核面（相对上游功能谱系）

| 面 | 状态 | 说明 |
|---|---|---|
| dense paged-kvcache decode（`flash_mla_with_kvcache`） | ✅ 双架构 | htcore1000：m16n16（1stage/split）、m32n16、m64n16（split），bf16+fp16；htcore1500：m64n32（split），bf16+fp16 |
| sparse decode（`flash_mla_with_kvcache` + `indices`） | ✅ 双架构 | m64n16（split），bf16+fp16；`indices` 为扁平 kvcache **物理行索引**（-1 无效），不走 block_table |
| sparse prefill（`flash_mla_sparse_fwd`） | ✅ 双架构 | m64n16（split），**仅 bf16**（fp16 实例化在上游谱系即被裁剪）；`indices` 取 kv head 0 切片（h_kv=1 良定义） |
| `get_mla_metadata` | ✅ | tile 调度元数据（TileSchedulerMetaDataSize=8）+ num_splits；v32 调用面 + legacy `num_heads_per_head_k` 弃用面 |
| fp8/int8 kvcache | ❌ 未纳入 | API 显式拒绝（`TORCH_CHECK` "not support fp8"）；paged kvcache 的 block size=2^n 属显存布局优化而非量化 |
| prefill 通用注意力 | ❌ 不在范围 | 仅解码路径；prefill 用 FlashAttention 系（flash-attention-mars） |

**平台注记（与 FA2 底座的差异点）**：flash-attention-mars 已实证 FA2 的
`flash_fwd_splitkv_kernel` 在 htcore1000 全 config ATU trap；**FlashMLA 的
split-KV MLA 内核族（`compute_attn_1rowblock_splitkv_mla` / `flash_fwd_splitkv_mla_kernel`）
不 trap**——真卡 dense/sparse decode（num_splits>1 调度路径）实测正常。两者属不同
内核模板谱系与 launch 参数面，FA2 splitkv 的结论不外推到 MLA splitkv。

## 4. Python API 面

与上游一致，零签名改动：`get_mla_metadata` / `flash_mla_with_kvcache` /
`flash_mla_sparse_fwd`（`flash_mla/__init__.py` 导出面）。文档字符串与上游谱系
保持一致（含 sparse prefill lse 的 "2-based" 表述——**实测为自然对数**，见
KNOWN-ISSUES.md KI-MLA-01；max_logits 实测为 base-2 域）。

## 5. 相对上游的文件级差异

- 新增：`AGENTS.md`、`mars/`（本目录树）、`.gitignore` 扩充（build 产物/日志）。
- 修改：`setup.py`（hpcc 构建规则、架构分目录、libhcblas 链接）、`README.md`
  （十节规范重写，上游 README 备份见 `mars/README.orig.md`——源树 README 备份，
  其中一处厂商下载 URL 已泛化以过禁串审计）。
- 保留：`csrc/` 全部内核源码（含 vendored hctlass）、`flash_mla/`、`tests/`
  （上游 test_flash_mla.py 原样保留）、`benchmark/`（上游基准，依赖 flashinfer
  对比路径，Mars 上不可直接运行——性能测量用 `mars/benchmarks/bench_mla_decode.py`）、
  `LICENSE`（MIT，上游署名保留）。
- 删除/裁剪：无（上游文件全保留）。

## 6. FA2 2.6.3 + hctlass 基线结论（2026-12-25 功能测试轮）

- 基座有效性：FA2 2.6.3 移植谱系的 htcore 内核模板 + hctlass 在 Mars GPU 上
  完整承载 MLA dense/sparse 前向——本轮真卡功能测试（fp16/bf16、MTP s_q=1/2、
  paged block size 1..256、causal/varlen、页表置换、尾块、NaN 填充契约）全部通过
  （清单见 `mars/reports/`）。
- 与 flash-attention-mars 的关系：MLA 解码内核**不依赖** flash-attention-mars 的
  预生成 kernel 库（442 kernel），自带 instantiations；二者共享 FA2 2.6.3 谱系的
  工具链适配经验（cu-bridge 链、ninja monkey-patch、架构分目录）。
- 调优面（未启动，登记为后续）：MLA 解码的 host dispatch config / grid 布局调优
  模式（flash-attention-mars 已实证 +38% 级收益）理论上适用于本仓 instantiations
  的多 tile 配置（m16/m32/m64 × n16/n32），需按 per-shape 表方法另行评估。