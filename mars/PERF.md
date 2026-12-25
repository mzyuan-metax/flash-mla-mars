# PERF — 性能基准与优化台账

## 对照口径（基线定义）

**第一基线原则**：性能基线 = Mars SDK 自带算子库在同等 shape/dtype/精度/卡数下的
实测。对本项目（MLA latent decode）的如实定界：

- SDK 注意力库（HCFLASH / FA2 路线）提供的是**标准 MHA** 内核（mha_fwd 等），
  与 MLA latent decode（d_qk=576 吸收式 KV、d_v=512、paged kvcache）**不是同一
  计算**——不存在 SDK 同计算基线可对照；跨计算口径的数字对比无意义，不造假对照。
- 上游基准脚本的 flashinfer 对比路径在 Mars 不可用（KI-MLA-04）。
- 因此本台账记录：**真实绝对值 + 完整测试条件**（卡/dtype/shape/命令/SDK），
  数值参考 = torch fp32 SDPA（正确性参考，非性能目标）。
- **基线不是上限**：h_q=64 档实测 ~29% 峰值利用率（见下），存在 host dispatch /
  tile 配置调优空间（flash-attention-mars 同谱系实证 +38% 级收益模式），登记为
  后续优化项（本轮为功能测试轮，未启动调优）。

## 实测数据（2026-12-25，真卡 Mars GPU，单卡）

- 环境：torch 2.13.1+torch2.13.1-hpcc3.10.2.6，hcTriton 3.6，SDK 3.10.2.6；
  共享卡空闲态，`CUDA_VISIBLE_DEVICES=1`。
- 命令：`python mars/benchmarks/bench_mla_decode.py --out <json>`
  （triton.testing.do_bench，warmup=25 rep=100；FLOPs = 2·b·s_q·h_q·sk·(d_qk+d_v)）。
- 原始数据：`benchmarks/data/bench_mla_decode_20261225.json`。

### dense paged-kvcache decode（causal，block_size=64 除注明外）

| dtype | b | s_q | h_q | sk | 延迟 (ms) | TFLOPS |
|---|---|---|---|---|---|---|
| bf16 | 128 | 1 | 64 | 4096 | 1.110 | 65.79 |
| bf16 | 128 | 1 | 64 | 8192 | 2.131 | 68.54 |
| bf16 | 128 | 1 | 64 | 32768 | 8.242 | 70.87 |
| bf16 | 128 | 2 | 128 | 4096 | 4.217 | 69.26 |
| bf16 | 64 | 1 | 16 | 8192 | 0.746 | 24.48 |
| bf16 | 128 | 1 | 64 | 8192 (bs=1) | 2.121 | 68.84 |
| bf16 | 128 | 1 | 64 | 8192 (bs=256) | 2.132 | 68.50 |
| fp16 | 128 | 1 | 64 | 4096 | 1.119 | 65.28 |
| fp16 | 128 | 1 | 64 | 8192 | 2.145 | 68.08 |
| fp16 | 128 | 1 | 64 | 32768 | 8.304 | 70.34 |
| fp16 | 128 | 2 | 128 | 4096 | 4.248 | 68.76 |
| fp16 | 64 | 1 | 16 | 8192 | 0.747 | 24.45 |
| fp16 | 128 | 1 | 64 | 8192 (bs=1) | 2.139 | 68.28 |
| fp16 | 128 | 1 | 64 | 8192 (bs=256) | 2.148 | 67.99 |

### 观察

1. **h_q 主导利用率**：h_q=64/128 档 65–71 TFLOPS（≈29% 峰值，峰值 240 TFLOPS
   bf16/fp16）；h_q=16（TP=8 头数）档 24.5 TFLOPS——小 head 数下 tile
   （m16n16）利用率下降，属 decode 小并行度场景特征。
2. **seqlen 扩展性良好**：sk 4096→32768 利用率缓升（65.8→70.9），长序列摊薄
   调度开销。
3. **paged block size 中性**：bs=1/64/256 性能差 <1%（68.3–68.8 TFLOPS）——
   页表间接寻址无显著开销，block size=2^n 契约的自由度不带来性能代价。
4. **MTP 路径效率**：s_q=2/h_q=128 与 s_q=1/h_q=64 同级（~69 TFLOPS）——
   MTP≥1 路径无额外惩罚。
5. **fp16 ≈ bf16**（差 <1%）。

## 平台特性优化台账

| 优化项 | 依托平台特性 | 优化前 | 优化后 | 收益 | 回退条件 | 对应技能/提交 |
|---|---|---|---|---|---|---|
| （未启动——功能测试轮） | — | — | — | — | — | — |

### 候选优化项（登记，未实施）

- **host dispatch config selector + per-shape 表**：本仓 instantiations 含多 tile
  配置（htcore1000：m16n16 1stage/split、m32n16、m64n16；htcore1500：m64n32），
  当前按 seqlen_q 阈值固定选 tile（`get_tile_size`）；flash-attention-mars 同谱系
  实证该模式 +18%~+38%（纯 host 改动，不重编 kernel）。验证条件：24 形状网格 +
  重复取中位扫描；风险：未实例化 config 会链接期 undefined symbol（selector 分支
  须严格匹配已生成 TU）。
- **grid 布局默认档**（block_type 顺序）：同上谱系经验（均值 +9%）。
- 回退条件：任一形状点回归 >2% 即回退默认档。

## 测量纪律

- 测量前 `ht-smi` 确认目标卡空闲；钉卡（CUDA_VISIBLE_DEVICES）；复跑核对。
- 共享卡争用可夸大延迟——入库数据与同口径吞吐交叉核对后方可采信。