# flash-mla-mars 文档索引

| 文件 | 内容 |
|---|---|
| [PORT-DIFF.md](PORT-DIFF.md) | 相对上游（FlashMLA 1.0.1 谱系，FA2 2.6.3 + hctlass 基座）的移植差异清单 |
| [PORT-HISTORY.md](PORT-HISTORY.md) | 版本移植记录（表格化）+ 转支持记录 + 反哺去向 |
| [KNOWN-ISSUES.md](KNOWN-ISSUES.md) | 已知问题与规避（现象 → 根因 → 规避 → 影响版本 → 状态） |
| [UPSTREAM-TRACK.md](UPSTREAM-TRACK.md) | 上游 main / tag 新版本追踪 |

测试相关：

- 覆盖率四态清单：`mars/reports/ops-coverage.md`（算子）、`mars/reports/api-coverage.md`（函数 API）
- 测试代码与一键 runner：`mars/tests/`（`bash mars/tests/run_all.sh`）
- 性能基准与台账：`mars/PERF.md` + `mars/benchmarks/`