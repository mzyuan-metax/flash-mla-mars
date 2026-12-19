// Adapted from Dao-AILab/flash-attention (https://github.com/Dao-AILab/flash-attention/tree/v2.6.3)

#include "flash_mla.h"
#include "flash_fwd_run_template.h"
#include <hctlass/numeric_types.h>

template void run_flash_splitkv_fwd_sparse_mla_template<
                576,
                64,
                16,
                8,
                true,
                true,
                hctlass::bfloat16_t,
                true,
                512,
                2,
                Arch::htcore1500
            >(Flash_fwd_mla_params &params, cudaStream_t stream);