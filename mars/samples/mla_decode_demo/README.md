# Demo — MLA paged-kvcache 解码

MLA（Multi-head Latent Attention）paged-kvcache 解码的端到端 demo：构造
paged KV cache（block size=64/16，cache_seqlens 之外填 NaN），运行
`flash_mla_with_kvcache`，与 fp32 torch 参考对拍（数值契约 cos_diff < 1e-5），
覆盖 fp16/bf16、MTP（s_q=1/2）、causal/varlen。

## 运行

```bash
# 真卡 + 已安装 flash_mla（环境见 mars/ENV.md / mars/QUICK_START.md）
CUDA_VISIBLE_DEVICES=1 python mars/samples/mla_decode_demo/demo_mla_decode.py
```

## 预期输出

```text
[demo] device: Mars GPU | torch 2.13.1+torch2.13.1-hpcc3.10.2.6
[demo] bfloat16: b=8 s_q=1 h_q=64 sk=4096 block=64 causal=True -> PASS (cos_out=..., cos_lse=...)
[demo] float16:  b=8 s_q=1 h_q=64 sk=4096 block=64 causal=True -> PASS (...)
[demo] bfloat16: b=8 s_q=2 h_q=64 sk=4096 block=64 causal=True -> PASS (...)   # MTP=2
[demo] bfloat16: b=8 s_q=1 h_q=64 sk=4096 block=16 causal=False -> PASS (...)
[demo] RESULT: ALL PASS
```

退出码 0 = 全部 PASS。NaN 契约：cache_seqlens 之外的 kvcache 行为 NaN，
输出必须全有限（demo 内 assert）。

## 文件

- `demo_mla_decode.py` — 可运行入口（无第三方依赖，仅 torch）
- `result_20261225.txt` — 一次真机运行的真实输出（设备名已泛称化）