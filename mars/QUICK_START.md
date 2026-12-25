# QUICK_START — 编译 / 验证 / 运行

> 根 README 的「编译 / 验证 / 运行」三节只保留可复制代码块；完整步骤、环境
> 变量、注意事项与排错在本文件。真机环境快照见 `ENV.md`。

## 1. 编译（真机，air-gapped）

### 1.1 前置

- HTHPCC SDK（`/opt/hpcc`：htcc + cu-bridge + hcblas/hcruntime + hctlass 头）
- hpcc 版 PyTorch 与 Triton（venv 内；验证基线 torch 2.13 + hcTriton 3.6）
- Python 3.12 venv，内含构建工具：`ninja`（**必须在 PATH 中可见**，见下）、
  `packaging`、`wheel`；运行依赖 `einops`
- `csrc/hctlass/` 已随树 vendored，**无需外部下载**；`.gitmodules` 的 NVIDIA
  cutlass 条目为遗留占位，勿 checkout

### 1.2 环境变量

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HPCC_PATH/tools/cu-bridge   # 或编译器包装目录（内含 bin/nvcc、bin/gnu → cucc 包装器）
export PYTORCH_NVCC=$CUDA_HOME/bin/nvcc
export HPCC_CLANG_PATH=$HPCC_PATH/htgpu_llvm/bin
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH
```

**坑（必读）**：

1. **ninja 必须在 PATH**：torch 找不到 ninja 会回退 distutils 后端，该路径不经过
   setup.py monkey-patch 的 `_write_ninja_file`，所有 kernel 丢失 per-file
   `--offload-arch`，cucc 按默认目标编译导致 cute 模板编译失败（详见
   `docs/KNOWN-ISSUES.md` KI-MLA-01）。构建前 `command -v ninja` 自检；
   venv 的 `bin/` 目录加入 PATH。
2. **lib_dir 解析**：setup.py 以 `Path(CUDA_HOME).parent.parent/"lib"` 定位
   `libhcblas.so`——`CUDA_HOME` 的层级决定解析结果（如 `CUDA_HOME=/…/fa-cudir`
   → `/home/lib/libhcblas.so`）；确保解析位置存在 SDK 的 libhcblas.so（必要时
   软链至 `/opt/hpcc/lib`）。
3. **htcc 拒绝 nvcc 专属 flag**：编译链必须经 cu-bridge（`nvcc→cucc→htcc`），
   `PYTORCH_NVCC` 指向 nvcc 包装器而非裸 htcc。
4. 编译限核：共享真机建议 `taskset -c 0-7 nice -n 10`、`MAX_JOBS=8`；
   hctlass 模板 kernel 编译较重（22 TU 全量约 10–20 分钟），长任务用
   `nohup setsid … &` detached + 轮询日志。

### 1.3 构建

```bash
cd FlashMLA
python setup.py bdist_wheel        # 产物在 dist/；双架构 htcore1000+htcore1500
# 或仅单架构冒烟：FLASHATTN_BUILD_PROJECTS=C500 python setup.py bdist_wheel
pip install --no-deps dist/flash_mla-*.whl
```

构建环境完整口径见 `ENV.md`；依赖安装见 `scripts/install_deps.sh` 与
`requirements.txt`。

## 2. 验证（真卡）

### 2.1 一键 runner（推荐）

```bash
bash mars/tests/run_all.sh          # 默认 GPU1 + flock 排队 + HPCC_PATH 自动 export
```

- 默认 `CUDA_VISIBLE_DEVICES=1`、GPU 锁 `~/.gpu-test.lock`（flock -w 7200）；
  可用 `MLA_GPU_LOCK_FILE` / `MLA_PYTHON` / `MLA_PER_FILE_TIMEOUT` 覆盖。
- 套件：`test_00_env.py`（环境探针）→ `test_mla_ops.py`（dense paged-kvcache
  算子对拍：fp16/bf16 × block size 1..256 × MTP s_q=1/2/4 × causal/varlen ×
  页表置换 × 尾块 × NaN 契约）→ `test_mla_api.py`（公开 API 面：metadata
  契约 / sparse decode / sparse prefill / 参数契约守卫）。
- 日志落 `mars/tests/logs/`（设备名已泛称化）；`MLA_INCLUDE_UPSTREAM=1` 可加跑
  上游全量 checkin 网格（耗时长）。

### 2.2 上游测试（单测口径）

```bash
python tests/test_flash_mla.py      # 上游全量网格（b=128、sk 至 32768，耗时长）
pytest tests/test_flash_mla.py -k "checkin"   # pytest 口径
```

### 2.3 判读

- 数值契约：out / lse 与 fp32 torch 参考 `cos_diff < 1e-5`
  （cos_diff = ‖x−y‖²/(‖x‖²+‖y‖²)，fp64 累加）。
- NaN 契约：cache_seqlens 之外的 kvcache 填 NaN，kernel 不得读取/传播
  （输出必须全有限）。
- sparse 契约（实测）：decode/prefill `indices` 为物理行索引（-1 无效）；
  prefill lse 为自然对数、max_logits 为 base-2 域（`docs/KNOWN-ISSUES.md`
  KI-MLA-02/03）。

## 3. 运行（Demo / 基准）

```bash
# Demo：MLA paged-kvcache 解码（含参考对拍自检）
python mars/samples/mla_decode_demo/demo_mla_decode.py

# 性能基准（延迟 / TFLOPS，fp16+bf16 多形状）
CUDA_VISIBLE_DEVICES=1 python mars/benchmarks/bench_mla_decode.py --quick
```

Python 调用示例（解码服务集成）：

```python
from flash_mla import get_mla_metadata, flash_mla_with_kvcache

tile_scheduler_metadata, num_splits = get_mla_metadata(
    cache_seqlens, s_q * h_q // h_kv, h_kv)
out, lse = flash_mla_with_kvcache(
    q, kvcache, block_table, cache_seqlens, dv,
    tile_scheduler_metadata, num_splits, causal=True)
```

注意事项：

- `HPCC_PATH` 必须先于 `import torch` 设置（runner 已自动 export）。
- 运行期 `libhtomp.so` 解析：`LD_LIBRARY_PATH` 需含 `$HPCC_PATH/htgpu_llvm/lib`
  （非交互 shell 不读 ~/.bashrc，runner 已处理）。
- 上游 `benchmark/bench_flash_mla.py` 依赖 flashinfer 对比路径，Mars 上不可直接
  运行（KI-MLA-04）；性能测量用 `mars/benchmarks/bench_mla_decode.py`。