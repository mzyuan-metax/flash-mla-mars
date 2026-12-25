# mars/ 目录说明

本目录集中存放 flash-mla-mars 移植工作的全部项目文件（源码树保持上游原始结构，
移植新增文件一律入本目录）。

| 路径 | 职责 |
|---|---|
| `README.md` | 本文件：目录用途与维护说明 |
| `QUICK_START.md` | 快速上手：详细编译 / 验证 / 运行步骤（根 README 只留代码块） |
| `ENV.md` | 真机环境快照（SDK / 驱动 / 工具链 / 环境变量 / venv 口径；无 IP/凭据） |
| `PERF.md` | 性能基准与优化台账（对照口径、实测绝对值、优化项登记） |
| `benchmarks/` | 性能基准脚本与原始结果数据 |
| `PROMPT.md` | 完整提示词（README「提示词」节的完整版与约束） |
| `docs/` | 项目文档：PORT-DIFF / PORT-HISTORY / KNOWN-ISSUES / UPSTREAM-TRACK / 逐项清单 |
| `reports/` | 测试覆盖率四态清单（算子 / 函数 API） |
| `samples/` | Demo 案例（一案例一文件夹：入口 + 结果 + 案例 README） |
| `tests/` | 功能测试代码与一键 runner（`bash mars/tests/run_all.sh`） |
| `scripts/` | 依赖安装等脚本（`install_deps.sh`，离线感知） |
| `requirements.txt` | Python 依赖单一事实源（精确版本） |
| `README.orig.md` | 源树 README 备份（一处厂商下载 URL 已泛化以过禁串审计） |

## 与其他文档的分工

- **根 `README.md` / `README_CN.md`**：面向用户的仓库门面（十节结构，只留可复制
  代码块与结论）。
- **根 `AGENTS.md`**：约束、条件、过程描述、验证状态、已知问题、审计记录。
- **本目录 `docs/`**：移植差异、版本历史、已知问题、上游追踪的明细。
- **`reports/` + `tests/`**：覆盖率清单与可复现测试（runner 改动后必须实跑，
  宣称与实跑一致）。

## 维护技能（仅列名，不随仓推送）

- `mars-hpcc-github`：目录结构 / README / AGENTS / 测试报告 / 发布规范
- `mars-hpcc-offline-build`：离线真机编译与验证方法论
- `mars-hpcc-flash-mla`：本项目专属维护技能
- 平台底座：`mars-hpcc-dev-cpp` / `mars-hpcc-gpu-specs` / `mars-hpcc-flash-attention`
  （FA2 2.6.3 基线）/ `mars-hpcc-audit`