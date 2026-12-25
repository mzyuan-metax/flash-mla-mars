#!/usr/bin/env bash
# flash-mla-mars 依赖安装脚本（离线感知）。
#
# 用法：
#   bash mars/scripts/install_deps.sh [wheelhouse_dir]
#
# - 给定 wheelhouse（含 torch/triton/einops/... 的 whl）→ 离线安装：
#     pip install --no-index --find-links <wheelhouse> -r mars/requirements.txt
#   其中 torch/triton 为 hpcc 构建包（版本串含 hpcc 标识），仅存在于 wheelhouse。
# - 未给定 wheelhouse → 回退普通 pip 解析（仅联网环境可用；air-gapped 真机
#   必须走 wheelhouse 路径）。
# - hpcc 版 torch/triton 通常随 SDK/venv 预装：先探测，已装且版本匹配则跳过。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
REQ="$REPO_ROOT/mars/requirements.txt"
WHEELHOUSE="${1:-}"
PY="${PYTHON:-python3}"

echo "[install_deps] python:  $PY"
echo "[install_deps] reqfile: $REQ"

# 探测 hpcc torch（已装则跳过 torch/triton 行）
if "$PY" - <<'EOF' 2>/dev/null
import torch, sys
v = torch.__version__
sys.exit(0 if "hpcc" in v or "mars" in v else 1)
EOF
then
  echo "[install_deps] hpcc torch 已装，跳过 torch/triton（其余依赖继续）"
  grep -v -E '^(torch|triton)==' "$REQ" > /tmp/_req_notorch.txt
  if [ -n "$WHEELHOUSE" ]; then
    "$PY" -m pip install --no-index --find-links "$WHEELHOUSE" -r /tmp/_req_notorch.txt
  else
    "$PY" -m pip install -r /tmp/_req_notorch.txt
  fi
  rm -f /tmp/_req_notorch.txt
else
  echo "[install_deps] 未检测到 hpcc torch"
  if [ -n "$WHEELHOUSE" ]; then
    "$PY" -m pip install --no-index --find-links "$WHEELHOUSE" -r "$REQ"
  else
    echo "[install_deps] WARN: 无 wheelhouse——torch/triton 为 hpcc 构建包，PyPI 无同名包；"
    echo "[install_deps]        air-gapped 真机请提供 wheelhouse 目录后重跑。"
    "$PY" -m pip install -r "$REQ"
  fi
fi

echo "[install_deps] done"