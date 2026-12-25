# FlashMLA on HTHPCC
We provide the implementation of FlashMLA from FlashAttention-2(version 2.6.3), based on HPCC toolkit and C500 and C600 chips.

FlashAttention-2 currently supports:
1. Datatype fp16 and bf16.
2. Multi-Token Prediction greater or equal to 1.
3. Paged kvcache with block size equal to 2^n (n >= 0).

## How to run on HTHPCC Device
## Installation

Requirements:
- HTHPCC GPUs.
- HPCC development toolkit.
- Hctlass source code.
- Pytorch2.1 and Triton2.1 from hpcc toolkit wheel package and above.

To install in conda env:
1. Make sure that hpcc pyTorch2.1 and Triton2.1 are installed.
2. Obtain the hctlass source code from the SDK distribution channel (URL redacted for publishing hygiene).

### Set environment variables
```bash
export HPCC_PATH=/your/hpcc/path
export CUDA_PATH=$HPCC_PATH/tools/cu-bridge
export HPCC_CLANG_PATH=$HPCC_PATH/htgpu_llvm/bin
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH
```

### Install

```bash
python setup.py install
```

### Benchmark

```bash
python tests/test_flash_mla.py
```

### Usage

```python
from flash_mla import get_mla_metadata, flash_mla_with_kvcache

tile_scheduler_metadata, num_splits = get_mla_metadata(cache_seqlens, s_q * h_q // h_kv, h_kv)

for i in range(num_layers):
    ...
    o_i, lse_i = flash_mla_with_kvcache(
        q_i, kvcache_i, block_table, cache_seqlens, dv,
        tile_scheduler_metadata, num_splits, causal=True,
    )
    ...
```

## Requirements

- HTHPCC 2.27 and above
- PyTorch 2.0 and above

## Acknowledgement

FlashMLA is inspired by [FlashAttention 2&3](https://github.com/dao-AILab/flash-attention/) and [cutlass](https://github.com/nvidia/cutlass) projects.



## Citation

```bibtex
@misc{flashmla2025,
      title={FlashMLA: Efficient MLA decoding kernel},
      author={Jiashi Li},
      year={2025},
      publisher = {GitHub},
      howpublished = {\url{https://github.com/deepseek-ai/FlashMLA}},
}
```
