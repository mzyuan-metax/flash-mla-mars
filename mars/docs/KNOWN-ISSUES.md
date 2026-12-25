# KNOWN-ISSUES — 已知问题与规避

> 格式：现象 → 根因 → 规避 → 影响版本 → 是否上游缺陷 → 状态。
> 与「不支持项」（能力缺口，见 `mars/reports/` 四态清单）分开记录。

## KI-MLA-01 构建：ninja 不在 PATH → distutils 回退丢失 per-file --offload-arch

- **现象**：`python setup.py bdist_wheel` 编译失败，hctlass cute 模板报
  `CopyAtom rank-mismatch` / `Mismatched Ranks`（htcore1000 的 m64n16 kernel），
  诊断行显示 `compiling for htcore1500`；构建日志含
  `could not find ninja.. Falling back to using the slow distutils backend`。
- **根因**：setup.py 的 per-file `--offload-arch` 依赖 monkey-patch
  `torch.utils.cpp_extension._write_ninja_file`（ninja 规则路径）。torch 找不到
  ninja 时回退 distutils 后端，**该路径不经过 _write_ninja_file**，所有 kernel
  丢失 `--offload-arch`，cucc 按默认目标（htcore1500）编译 htcore1000 专用
  tile 配置 → 模板 rank 不匹配。
- **规避**：构建环境 PATH 必须包含 venv `bin/`（ninja 所在目录）；构建前
  `command -v ninja` 自检。
- **影响版本**：main（v1.0.1）；2026-12-25 功能测试轮实测复现并修复。
- **是否上游缺陷**：否（构建环境配置问题）。
- **状态**：已规避（runner 与 QUICK_START 均固化 PATH 口径）。

## KI-MLA-02 文档：sparse prefill lse 的 docstring 与实测不符

- **现象**：`flash_mla_sparse_fwd` docstring 称返回 lse 为 "2-based log-sum-exp"；
  真卡实测 lse = **自然对数** logsumexp（vs 自然对数参考差 ~1e-6，vs base-2 参考差 ~2.0）。
  另：`max_logits` 实测为 **base-2 域**（scores × sm_scale × log2(e) 的行最大值，
  与自然对数域参考差 ≈ 0.4427×max）。
- **根因**：内核内部以 base-2 域计算（sm_scale × log2(e)），最终 lse 转换回
  自然对数输出；max_logits 未做转换（保留 base-2 域）。docstring 表述与实现
  不一致（上游谱系遗留）。
- **规避**：以实测契约为准——lse 按自然对数消费；max_logits 按 base-2 域消费
  （或乘 ln2 转换）。`mars/tests/test_mla_api.py` 的参考实现已按实测契约编写。
- **影响版本**：main（v1.0.1）；上游谱系同样存在。
- **是否上游缺陷**：是（文档缺陷；内核行为自洽）。
- **状态**：已定界（实测契约入测试与 PORT-DIFF；未改上游 docstring——移植保真）。

## KI-MLA-03 sparse decode/prefill 的 indices 语义为物理行索引（非页表逻辑位置）

- **现象/契约**：sparse 路径 `indices` 的取值是扁平 kvcache
  （num_blocks × block_size 行）的**物理行索引**，-1 表示无效；**不经过
  block_table 页表解析**（dense 路径才走页表）。sparse prefill 的 indices
  只取 kv head 0 切片（h_kv>1 时 head>0 切片被忽略——h_kv=1 良定义，MLA
  latent KV 本就单头）。
- **根因**：内核 `copy_b32_sparse` 直接以 `topk_sparse_idx * row_stride` 从
  k_cache 基址 gather（csrc/utils/utils.h）；真卡双假设对拍实证（物理行索引
  假设 bf16 量化级一致，页表逻辑位置假设差 ~3.0）。
- **规避**：调用方保证 indices 指向期望 token 所在的物理行（paged 布局下即
  「先按页表放置数据、再给物理行号」）；h_kv=1。
- **影响版本**：main（v1.0.1）；上游谱系行为一致。
- **是否上游缺陷**：否（设计如此，docstring 未明说）。
- **状态**：已定界（契约入测试头注释与 PORT-DIFF）。

## KI-MLA-04 benchmark/bench_flash_mla.py 依赖 flashinfer（Mars 不可直接运行）

- **现象**：上游基准脚本 `import flashinfer`（flash_infer 对比路径），Mars 环境
  无该依赖，脚本无法直接运行。
- **根因**：上游基准面向 NVIDIA 生态对比（flashinfer），非本栈依赖。
- **规避**：性能测量用 `mars/benchmarks/bench_mla_decode.py`（仅依赖
  torch + triton bench）；上游脚本原样保留（源码原始结构）。
- **影响版本**：main（v1.0.1）。
- **是否上游缺陷**：否。
- **状态**：已规避。

## KI-MLA-05 fp8/int8 kvcache 未纳入（API 显式拒绝）

- **现象**：`is_fp8_kvcache=True` 在 metadata 与 kernel 两层均
  `TORCH_CHECK` 拒绝（"FP8 KV Cache is not supported" / "Sparse fp8 MLA is not
  supported"）；无 fp8/int8 权重量化路径。
- **根因**：上游 1.0.1 谱系的 Mars 适配面即不含 fp8 kvcache（2026-09 上游大改版
  才引入 FP8/FP4 KV cache 格式，本仓基线在其之前）；本平台亦无对应硬件量化路径。
- **规避**：无需规避（API 诚实拒绝，不产生静默错误）。paged kvcache 的
  block size=2^n 属显存布局优化而非量化。
- **影响版本**：main（v1.0.1）。
- **是否上游缺陷**：否（基线代际功能面）。
- **状态**：已定界（四态清单记「不支持」）。

## KI-MLA-06 .gitmodules 遗留 NVIDIA cutlass 条目

- **现象**：`.gitmodules` 含 `csrc/cutlass → NVIDIA/cutlass` 条目。
- **根因**：源树遗留占位；本仓 `csrc/hctlass/` 已 vendored，构建不读取该子模块。
- **规避**：勿 checkout 该子模块；构建无需任何外部下载。
- **影响版本**：main（v1.0.1）。
- **是否上游缺陷**：否。
- **状态**：已定界（保留条目以维持源码原始结构，README/AGENTS 注明未使用）。

## KI-MLA-07 测试参考侧：paged kvcache 必须以展平 token 行布局索引（OOB → ATU trap）

- **现象**：测试参考实现对 4 维 paged kvcache（num_blocks × block_size × h_kv × d）
  用 **token 行索引**直接索引第 0 维（block 维）时，部分用例触发
  `Xnack Error/ATU Fault (0x8)`（torch `index_elementwise_kernel`），随后
  hcruntime api 被禁用、后续 CUDA 操作全灭。
- **根因**：token 行索引（block_id × block_size + offset）对 4 维缓存的 block 维
  索引是**语义错误**的（索引的是 block 而非 token 行），且当
  b × max_pad > num_blocks × block_size 关系不满足时**越界**（OOB）→ illegal
  memory access → ATU trap（与 CUDA OOB 行为同类，非平台特有缺陷）。真卡对照
  实证：界内 4 维花式索引正常（置换构造 (a)==(b) 逐元素一致）；越界即 trap。
- **规避**：先 `reshape(-1, h_kv, d)` 展平为 token 行布局再 `[rows]` 索引
  （`mars/tests/test_mla_ops.py` / `test_mla_api.py` / samples demo 参考实现
  均固化此口径）。块置换构造用 `new[q] = old[argsort(perm)[q]]` +
  `new_table = perm[old_table]`（双重置换会错置数据、误读 NaN 区）。
- **影响版本**：测试参考实现侧（kernel 本体无此问题）。
- **是否上游缺陷**：否（测试侧口径问题；初判「平台索引 kernel 缺陷」经真卡对照
  实证推翻——界内索引正常，实证闸拦下错误归因）。
- **状态**：已规避（参考实现固化展平口径；教训登记防复发）。

## KI-MLA-08 get_mla_metadata 返回的 tile_scheduler_metadata 字段 5–7 未初始化

- **现象**：`get_mla_metadata` 返回的 tile_scheduler_metadata（[num_sm_parts, 8]）
  中字段 5–7 为未初始化值（torch::empty 残留，两次调用间可不一致）；字段 0–4
  确定性一致。
- **根因**：metadata kernel（`get_mla_metadata_kernel`）仅写字段 0–4（int4 =
  字段 0–3 + 字段 4 = begin_n_split_idx）；字段 5–7 为保留位，kernel 不写。
  消费端（dense/sparse decode kernel）仅读字段 0–4——功能无影响。
- **影响**：确定性卫生问题（返回张量含未初始化显存残留；若未来消费端读保留位
  将踩非确定值）。上游谱系状态（非本移植引入）。
- **规避**：消费/比对仅限字段 0–4（测试断言已固化此口径）。
- **是否上游缺陷**：是（上游 kernel 卫生问题，轻微）。
- **状态**：已定界；后续候选：kernel 侧对字段 5–7 零填充（一行改动，消除非
  确定性；需重编 wheel + 回归，登记为下轮迭代/上游回馈项）。
