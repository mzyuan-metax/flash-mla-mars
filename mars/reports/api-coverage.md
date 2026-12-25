# 函数 API 覆盖率清单（api-coverage）

> 覆盖类别：函数 API（`flash_mla` 包公开入口）。状态四态：支持 ✅ / 不支持 ❌ /
> 初判不支持 ⏳ / 转支持 ⬆️。
> **覆盖率 = (支持 + 转支持) / (支持 + 转支持 + 不支持) = 7/12 = 58.3%**
> （「初判不支持」不计入分母；本清单无此类条目。）
>
> 验证硬件：Mars GPU（htcore1000）真卡，2026-12-25 功能测试轮。
> 复现：`bash mars/tests/run_all.sh`（test_mla_api.py 19 例全过）。

## 支持清单（7）

| API 面 | 说明 | 验证方式/结果 |
|---|---|---|
| `get_mla_metadata`（dense 调度元数据） | v32 调用面（cache_seqlens, num_q_tokens_per_head_k, num_heads_k）；返回 (tile_scheduler_metadata [num_sm_parts, 8] int32, num_splits [b+1] int32) | 契约/确定性/num_splits≥1 全过 |
| `get_mla_metadata`（sparse topk 元数据） | 带 num_heads_q/is_fp8_kvcache/topk 的 v32 全参面 | sparse 元数据 shape/dtype 全过 |
| `get_mla_metadata`（legacy 弃用调用面） | `num_heads_per_head_k` 弃用路径：DeprecationWarning + 与 v32 结果一致；新式参数混入 legacy 调用报 TypeError | 全过 |
| `flash_mla_with_kvcache`（dense paged decode） | 主入口：q/k_cache/block_table/cache_seqlens/head_dim_v/metadata/num_splits；causal（s_q>1；s_q=1 上游语义强制非 causal）/varlen/显式 softmax_scale（与默认逐位一致） | 数值对拍 + 参数变体全过 |
| `flash_mla_with_kvcache`（sparse decode） | `indices`（物理行索引，-1 无效）+ `indices_all_valid_per_q`；causal+sparse 接口层拒绝；indices 非 int32 拒绝 | 数值对拍（gather+SDPA 参考）+ 契约拒绝全过 |
| `flash_mla_sparse_fwd`（sparse prefill，bf16） | q/kv/indices/sm_scale/d_v=512/flags；无效索引按槽屏蔽；max_logits base-2 域、lse 自然对数（实测契约，docstring 不符见 KNOWN-ISSUES KI-MLA-02） | out/max_logits/lse 三输出对拍 + 无效索引用例全过 |
| 参数契约守卫（跨入口） | dtype 契约（fp32 拒绝、kcache 同 dtype）、head_size==576、head_dim_v%32==0、block_table int32、cp_* 守卫（cp_rank/cp_world_size/cp_tot_seqlen_k 三条件拒绝路径）、descale 配对断言 | 全部拒绝路径实证（RuntimeError/AssertionError） |

## 不支持清单（5）

| 项 | 不支持原因（具体） |
|---|---|
| `flash_mla_with_kvcache` fp8 kvcache | API 显式拒绝（"flash mla with kvcache api not support fp8 now"）；基线代际功能面（上游 2026-09 大改版才引入 FP8/FP4 KV） |
| `get_mla_metadata`/sparse fp8 | API 显式拒绝（"Sparse fp8 MLA is not supported."） |
| `flash_mla_sparse_fwd` fp16 | API 显式拒绝（仅 bf16）；上游仅实例化 bf16 sparse prefill |
| `flash_mla_with_kvcache` cp_world_size>1（context parallel 功能路径） | 单卡验证环境未实测多 GPU CP 功能路径；守卫参数面（cp_rank/cp_tot_seqlen_k 校验）已实证，功能路径待多卡环境 |
| `flash_mla_with_kvcache` 独立 vcache 张量 / descale_q/descale_k | Python 接口固定 vcache=None（MLA latent：V=K 前 512 维切片）；descale_* 为 fp8 预留参数、接口未透传 kernel（死参数，上游谱系状态） |

## 初判不支持（待深挖）

（无）

## 转支持记录

（无——见 `mars/docs/PORT-HISTORY.md` 转支持记录表）

## 备注

- 公开导出面（`flash_mla/__init__.py`）：`get_mla_metadata` / `flash_mla_with_kvcache` /
  `flash_mla_sparse_fwd` 三函数 + `flash_mla_cuda` 扩展模块（内部入口
  fwd_kvcache_mla / sparse_prefill_fwd / get_mla_decoding_metadata，经公开 API 覆盖）。
- 不支持项均为「上游谱系功能面 / 验证环境约束」，无平台能力缺口
  （无「初判不支持→转支持」候选）。