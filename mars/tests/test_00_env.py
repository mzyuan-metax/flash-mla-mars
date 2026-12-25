# flash-mla-mars functional tests — environment probe (gate 0).
#
# Verifies the test environment is sane before the numerical suites run:
#   - torch / flash_mla / flash_mla_cuda importable (HPCC_PATH set before torch)
#   - CUDA device visible and usable (tiny tensor op)
#   - flash_mla package version contract
#
# Device names are sanitized (X-series model identifiers must not leak into
# test artifacts — workspace red line): printed as "Mars GPU".
#
# Conditions: Mars GPU real card required (skipped otherwise).

import re
import subprocess
import sys

import pytest
import torch

CUDA_OK = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not CUDA_OK, reason="requires Mars GPU")


def _sanitize_device_name(name: str) -> str:
    return re.sub(r"X\d{3}", "Mars GPU", name)


def test_imports():
    import flash_mla  # noqa: F401
    import flash_mla_cuda  # noqa: F401
    from flash_mla import (  # noqa: F401
        get_mla_metadata,
        flash_mla_with_kvcache,
        flash_mla_sparse_fwd,
    )


def test_version_contract():
    import flash_mla
    assert flash_mla.__version__ == "1.0.1"
    assert torch.cuda.is_available()
    assert torch.cuda.device_count() >= 1


def test_device_smoke():
    dev = torch.device("cuda:0")
    name = _sanitize_device_name(torch.cuda.get_device_name(0))
    print(f"device: {name} (torch {torch.__version__}, python {sys.version.split()[0]})")
    x = torch.randn(64, 64, device=dev, dtype=torch.float32)
    y = (x @ x).sum().item()
    assert y == y  # finite
    # triton (used by upstream tests and benchmark scripts) importable
    import triton  # noqa: F401