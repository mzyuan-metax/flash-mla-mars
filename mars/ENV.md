# ENV — 真机环境快照

> 离线真卡机环境口径（air-gapped，共享真机）。**不含内网 IP / 凭据 / SSH 信息**。
> GPU 一律泛称 Mars GPU（型号红线）；架构编号（htcore1000/1500）属编译目标技术
> 口径，仅构建资料保留。

## 硬件

- GPU：Mars GPU ×2（64 GB HBM，htcore1000 架构）；GPU0 常有外部服务，测试用
  GPU1（`CUDA_VISIBLE_DEVICES=1`）+ flock 排队（锁文件 `~/.gpu-test.lock`）。
- 主机：16 核；编译限核 `taskset -c 0-7 nice -n 10`、`MAX_JOBS=8`。

## 软件栈

| 项 | 版本 / 口径 |
|---|---|
| HTHPCC SDK | 3.10.2.6（`/opt/hpcc`：htcc、cu-bridge、hcblas、hcruntime、hctlass 头、htgpu_llvm） |
| 编译器链 | cu-bridge：`nvcc → cucc → htcc`（`/opt/hpcc/tools/cu-bridge/bin/cucc`） |
| Python | 3.12（conda base `/opt/conda`；项目用独立 venv） |
| PyTorch | 2.13.1+torch2.13.1-hpcc3.10.2.6（hpcc 构建，cp312） |
| Triton | 3.6.0+mars3.10.2.6（hcTriton） |
| 测试 venv | `~/fa-venv`（torch/triton/einops/pytest/ninja/wheel/packaging 齐备；flash_mla 安装于此） |
| 编译器包装目录 | `~/fa-cudir`（`bin/nvcc`、`bin/gnu` → cucc 包装脚本，注入 HPCC_PATH/CUCC_PATH/HPCC_CLANG_PATH/CUDA_PATH） |
| wheel 存档 | `~/flash-mla-wheels/`（历史 wheel）；HEAD 重建产物 `~/flash-mla-wheels-head/` |
| 依赖安装来源 | 离线（`pip install --no-index --find-links <wheelhouse>`；air-gapped 无外网） |

## 环境变量（编译 + 运行全集）

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=/home/test/fa-cudir          # 编译器包装目录（bin/nvcc、bin/gnu）
export PYTORCH_NVCC=$CUDA_HOME/bin/nvcc
export HPCC_CLANG_PATH=$HPCC_PATH/htgpu_llvm/bin
export CUCC_PATH=$HPCC_PATH/tools/cu-bridge
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH
export PATH=$HOME/fa-venv/bin:$HOME/fa-cudir/bin:$PATH   # ninja 必须可见（KI-MLA-01）
export MAX_JOBS=8
# 可选：FLASHATTN_BUILD_PROJECTS=C500:C600（默认，双架构）；CORE_MODULE_HPCC_VERSION（wheel 版本后缀用）
```

**时序铁律**：`HPCC_PATH` 必须先于 `import torch`（hpcc torch 按它定位集成）；
`mars/tests/run_all.sh` 已自动 export。运行期 `libhtomp.so` 解析依赖
`$HPCC_PATH/htgpu_llvm/lib` 在 `LD_LIBRARY_PATH`（非交互 shell 不读 ~/.bashrc）。

## 构建产物口径

- wheel：`flash_mla-1.0.1+torch2.13-cp312-cp312-linux_x86_64.whl`（本地版本段
  `+torch2.13` 为历史口径，只存量保留、不回填；新标识口径见根 AGENTS.md §1）。
- 扩展：`flash_mla_cuda.cpython-312-x86_64-linux-gnu.so`（链接 `libhcblas.so`，
  `lib_dir` 随 `CUDA_HOME` 层级解析，见 QUICK_START §1.2 坑 2）。
- 架构：htcore1000 + htcore1500 双目标（22 TU：6 host + 16 kernel）。

## 验证环境（2026-12-25 功能测试轮）

- 真卡 Mars GPU（GPU1），torch 2.13.1+torch2.13.1-hpcc3.10.2.6，hcTriton 3.6。
- wheel 与仓库 HEAD（`4f5dcc6` 之后的增量）对应：HEAD 重建（22 TU 全量，
  per-file `--offload-arch` 生效），构建日志 `~/flash-mla-head-build.log`。