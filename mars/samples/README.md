# samples — Demo 案例总述

| 案例 | 说明 | 运行 |
|---|---|---|
| [mla_decode_demo/](mla_decode_demo/) | MLA paged-kvcache 解码端到端 demo（fp16/bf16、MTP、块尺寸、causal/varlen，含 fp32 参考对拍自检） | `python mars/samples/mla_decode_demo/demo_mla_decode.py` |

运行条件：Mars GPU 真卡 + 已安装 flash_mla（见 `mars/QUICK_START.md`）；
共享真机建议 GPU 排队（`CUDA_VISIBLE_DEVICES=1` + flock）。

每个案例文件夹自带 README（运行说明 + 预期输出）与一次真机运行的真实结果文件。