# PROMPT — 完整提示词

> 根 README「提示词」节为精简可复制版；本文件是完整版与约束说明（结构化文档，
> 不命名"技能"）。适用于：让 agent 在 Mars HTHPCC 真机上完成 flash-mla-mars 的
> 编译、安装、验证与基准。

## 精简版（可直接复制）

```text
在 Mars HTHPCC 真机上完成 flash-mla-mars 的编译与功能验证：
1. 环境：HPCC_PATH=/opt/hpcc（先于 import torch 设置）；CUDA_HOME 指向 cu-bridge
   编译器包装目录；venv 内 hpcc 版 torch/triton 就位；ninja 在 PATH（必须）。
2. 编译：cd FlashMLA && python setup.py bdist_wheel（taskset -c 0-7 nice -n 10，
   MAX_JOBS=8；hctlass 模板 kernel 较重，nohup setsid detached + 轮询日志）。
3. 安装：pip install --no-deps dist/flash_mla-*.whl
4. 验证：bash mars/tests/run_all.sh（GPU1 + flock 排队；算子对拍 + API 契约 +
   环境探针；日志在 mars/tests/logs/）。
5. 基准（可选）：python mars/benchmarks/bench_mla_decode.py --quick
判据：数值契约 cos_diff < 1e-5（out/lse vs fp32 torch 参考）；NaN  padding 不
泄漏；runner 全绿。详细约束见 mars/QUICK_START.md 与 mars/ENV.md。
```

## 完整版约束

### 环境检测

- `ht-smi` 查目标卡空闲（Process 段无进程）；GPU0 外部服务勿动。
- `command -v ninja` 自检（distutils 回退会丢 per-file --offload-arch，KI-MLA-01）。
- `python -c "import torch; print(torch.__version__)"` 确认 hpcc torch（版本串含
  hpcc 标识）。

### 源码获取

- 仓库：`https://github.com/mzyuan-metax/flash-mla-mars.git`（main 分支，单分支）。
- 无需拉取 `.gitmodules` 子模块（遗留占位；`csrc/hctlass/` 已 vendored）。

### 编译

- 环境变量全集见 `ENV.md`；构建步骤与坑见 `QUICK_START.md` §1。
- 长任务纪律：`nohup setsid … &` detached + 独立轮询（ssh 短命令，防超时）。

### 安装

- `pip install --no-deps`（离线机禁联网解析依赖）；依赖见 `requirements.txt`，
  安装脚本 `scripts/install_deps.sh`（离线感知）。

### 验证与基准

- 一键 runner：`bash mars/tests/run_all.sh`（相对路径自检 + flock + 日志泛称化）。
- 数值契约与 sparse 语义契约见 `QUICK_START.md` §2.3；四态清单见 `reports/`。

### 红线（agent 行为约束）

- 测试产物设备名泛称化（Mars GPU，禁 X 系型号入仓内任何文件）。
- 禁 pkill -f（精确 PID）；测试毕释放 GPU（ht-smi 复核 no process found）。
- 推送前过 audit.sh 门禁（禁串/型号/SDK 版本号/CI 文件）。