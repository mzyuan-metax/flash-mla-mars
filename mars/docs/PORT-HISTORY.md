# PORT-HISTORY — 版本移植记录

## 版本线

| 日期 | 上游版本/基线 | SDK 版本 | 适配改动 | 性能优化项 | 真卡验证结论 | 对应分支/tag |
|---|---|---|---|---|---|---|
| 2026-12-17 | FlashMLA 1.0.1 谱系（源树基线 b246af1，FA2 2.6.3 + hctlass 基座） | 3.10.2.6 | 孤儿单提交初始发布（setup.py hpcc 适配：cu-bridge 链、架构分目录 instantiations、libhcblas 链接） | — | 真卡 bf16+fp16 多 shape（causal/varlen、block 1/16/64）cos<1e-5 通过（上游 tests/test_flash_mla.py 口径） | main / v1.0.1 |
| 2026-12-25 | 同上（基线不变） | 3.10.2.6 | ① 远端规范化重写对齐（孤儿单提交信息 `Port FlashMLA to Mars HTHPCC`，hctlass RTC 守卫宏命名修复——离线构建不激活、无行为影响）；② HEAD 重建 wheel（22 TU，修 ninja PATH 缺失致 distutils 回退丢 --offload-arch 的构建坑，KI-MLA-01）；③ mars/ 目录扩展（docs/reports/tests/benchmarks/samples/scripts）；④ 功能测试闭环（mars/tests 三文件 51+19+3 例）；⑤ README 中英双版十节 | 无（功能测试轮；dispatch 调优登记为后续，见 PORT-DIFF §6） | 真卡全过：dense paged-kvcache（fp16/bf16 × block 1..256 × MTP s_q=1/2/4 × causal/varlen × 页表置换 × 尾块 × NaN 契约）+ sparse decode/prefill 数值对拍 + API 契约面，详见 mars/reports/ | main（增量提交） |

## 转支持记录

| 项名 | 初判日期/版本 | 转支持日期/版本 | 根因 | 适配方案 | 验证结果 | 提交 |
|---|---|---|---|---|---|---|
| （无） | — | — | — | — | — | — |

> 本轮无「初判不支持 → 转支持」条目。fp8/int8 kvcache 为基线代际功能面缺失
> （上游 2026-09 大改版才引入 FP8/FP4 KV cache 格式），非平台缺口，按「不支持」
> 记录（KI-MLA-05），不适用转支持机制。

## 反哺去向（§0.10 三类反哺登记）

| 日期 | 类别 | 目标技能 | 经验摘要 |
|---|---|---|---|
| 2026-12-25 | ① 项目技能 | `mars-hpcc-flash-mla` | 功能测试闭环口径（mars/tests 三文件 + runner）；sparse 语义契约（物理行索引/head-0 切片/lse 自然对数/max_logits base-2）；ninja PATH 构建坑；FA2 splitkv trap 结论不外推 MLA splitkv；hctlass vendored 口径 |
| 2026-12-25 | ② 平台技能 | `mars-hpcc-offline-build` | torch 扩展构建 ninja 缺失 → distutils 回退绕过 monkey-patched ninja 规则（per-file offload-arch 丢失）的通用坑（跨 torch-extension 项目可复用） |
| 2026-12-25 | ③ 项目规范技能 | `mars-hpcc-github` | （仅记录，无新规范提案：runner 相对路径自检与 §5A 教训一致，无增量） |

> 技能稿产物：`/home/yuanmingzhuo/dsh-space/flash-mla-mars-work/skill-update-SKILL.md`
> （双写由 lead 执行：`mars-hpcc-agents/skills/` 权威源 → `~/.dsh/skills/` 生效副本）。