# UPSTREAM-TRACK — 上游追踪

> 上游：[deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA)（MIT）。
> 本仓基线 = FlashMLA 1.0.1 谱系（源树基线 commit `b246af1`，2026-07-06），
> 实现承载于 FlashAttention-2 2.6.3 + hctlass 基座。

## 追踪记录

| 日期 | 上游 commit/tag | 本次同步/取舍 | 对拍结论 | 对应分支 |
|---|---|---|---|---|
| 2026-12-25 | main（2026-12 勘察） | **不同步**：上游 main 已演进至 2026-09 大改版（breaking change：移除 Hopper 及更早模型支持、FP8/FP4 KV cache 格式、新增 fused norm+RoPE+attn kernel、Ascend NPU 支持），与本仓 1.0.1 谱系（bf16/fp16 dense/sparse decode + sparse prefill）API 面与内核基座均不同代；本仓定位为该谱系的 Mars 移植，不跟随上游 breaking 改版 | 不适用（未同步） | main |

## 上游版本态势（2026-12-25 勘察）

- 上游无 git tag（`git ls-remote --tags` 空）；版本以 README/Release 公告承载。
- 上游 main 的厂商适配小节指向厂商谱系仓库——本仓源码基线（b246af1）即属该
  谱系，与本仓「FA2 2.6.3 + hctlass 基座」的实现路线一致。
- 若未来需要升级基线（如引入上游 FP8/FP4 KV cache 或 fused kernel 面），属新移植
  版本决策（需上游版本分支 + 内核基座重评估），不在 main 增量范围。

## 待追踪项

- [ ] 上游 1.0.1 谱系后续修复（若有 patch 级更新）：按增量提交同步，重跑 mars/tests 门禁