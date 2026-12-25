# 算子覆盖率清单（ops-coverage）

> 覆盖类别：算子（MLA 前向 kernel）。状态四态：支持 ✅ / 不支持 ❌ /
> 初判不支持 ⏳ / 转支持 ⬆️。
> **覆盖率 = (支持 + 转支持) / (支持 + 转支持 + 不支持) = 6/9 = 66.7%**
> （「初判不支持」不计入分母；本清单无此类条目。）
>
> 验证硬件：Mars GPU（htcore1000）真卡，2026-12-25 功能测试轮。
> 复现：`bash mars/tests/run_all.sh`（test_mla_ops.py 49 例全过）。
> htcore1500 架构 kernel 已编入 wheel（FLASHATTN_BUILD_PROJECTS=C500:C600），
> 运行时验证待 htcore1500 真卡（见 KNOWN-ISSUES 待验证项），不计入本清单分母。

## 支持清单（6）

| 算子/kernel 面 | 说明 | 验证方式/结果 |
|---|---|---|
| dense paged-kvcache decode（fp16） | `flash_mla_with_kvcache` 主路径；htcore1000 tile m16n16（1stage/split）/m32n16/m64n16（split）；MTP s_q=1/2/4；causal/varlen；block size 1/4/16/64/128/256（2^n） | test_mla_ops.py：vs fp32 torch 参考 cos_diff<1e-5（out/lse）全过；NaN padding 不泄漏；页表置换不变性；尾块部分有效 |
| dense paged-kvcache decode（bf16） | 同上 | 同上 |
| sparse decode（fp16） | `flash_mla_with_kvcache` + `indices`（物理行索引，-1 无效）；m64n16 split；约束 h_q≥64（s_q>1 时） | test_mla_api.py：vs fp32 gather+SDPA 参考全过（含无效索引、all-valid 标志两路径） |
| sparse decode（bf16） | 同上 | 同上 |
| sparse prefill（bf16） | `flash_mla_sparse_fwd`；m64n16 split；h_q%64==0 且 ≥64；kv head 0；max_logits base-2 域、lse 自然对数（实测契约） | test_mla_api.py：out/max_logits/lse 三输出 vs fp32 参考全过（含无效索引） |
| tile 调度元数据 | `get_mla_metadata`（dense/sparse 两形态；TileSchedulerMetaDataSize=8；num_splits 契约；确定性） | test_mla_api.py：shape/dtype/确定性/num_splits≥1 全过 |

## 不支持清单（3）

| 项 | 不支持原因（具体） |
|---|---|
| sparse prefill（fp16） | 上游谱系仅实例化 bf16（setup.py 中 fp16 实例化注释「sparse prefill only supports bf16」）；API 层 `TORCH_CHECK(q.dtype() == kBFloat16)` 显式拒绝 |
| MLA decode 反向（backward） | 上游未实现——FlashMLA 1.0.1 谱系为推理解码 kernel，仅前向；训练反向不在功能面 |
| fp8 kvcache 算子 | 基线代际功能面缺失（上游 2026-09 大改版才引入 FP8/FP4 KV cache 格式，本仓基线在其之前）；API 两层显式拒绝（metadata + kernel），不产生静默错误 |

## 初判不支持（待深挖）

（无）

## 转支持记录

（无——见 `mars/docs/PORT-HISTORY.md` 转支持记录表）

## 备注

- MTP 覆盖：s_q=1（MTP=1）/2（MTP=2）/4（扩展探针）实测通过；更大 s_q 走同一
  m64n16 迭代路径（get_tile_size 按 seqlen_q 选 tile），未逐一实测。
- 数值契约：cos_diff = ‖x−y‖²/(‖x‖²+‖y‖²) < 1e-5（fp64 累加），out 与 lse 双输出。
- paged 契约：block size=2^n（n≥0）实测 1/4/16/64/128/256；页表置换（物理块重排）
  输出不变；尾块部分有效 + NaN padding 不泄漏。