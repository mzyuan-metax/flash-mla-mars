#!/usr/bin/env bash
# flash-mla-mars functional test runner (one-click).
#
# Usage:
#   bash mars/tests/run_all.sh              # full suite (Mars GPU required)
#
# Environment (all overridable):
#   HPCC_PATH              HTHPCC SDK root (default /opt/hpcc) — exported
#                          before torch import (hpcc torch keys integrations off it)
#   CUDA_VISIBLE_DEVICES   GPU to use (default 1)
#   MLA_GPU_LOCK_FILE      GPU lock file (default $HOME/.gpu-test.lock)
#   MLA_GPU_LOCK_WAIT      flock wait seconds (default 7200)
#   MLA_PYTHON             explicit python interpreter (default: venv with
#                          flash_mla installed, else python3)
#   MLA_PER_FILE_TIMEOUT   per-test-file timeout seconds (default 3600)
#   MLA_INCLUDE_UPSTREAM   "1" also runs the upstream full checkin grid
#                          tests/test_flash_mla.py (long: batch/seqlen sweep)
#
# The runner takes the shared GPU lock (flock) around the whole suite via
# re-exec so it never collides with other GPU work on the shared machine;
# the re-exec preserves all arguments. HPCC_PATH is exported before any
# torch import. Device names in logs are sanitized (workspace red line).
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# runner lives in <repo>/mars/tests -> repo root is two levels up
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
LOG_DIR="$HERE/logs"
mkdir -p "$LOG_DIR"
SUMMARY="$LOG_DIR/SUMMARY.txt"
: > "$SUMMARY"

# sanity: relative path self-check (runner must sit in <repo>/mars/tests)
if [ ! -f "$REPO_ROOT/setup.py" ] || [ ! -f "$REPO_ROOT/flash_mla/__init__.py" ]; then
  echo "ERROR: repo root self-check failed (no setup.py / flash_mla at $REPO_ROOT)" >&2
  exit 2
fi

# --------------------------------------------------------------------------
# GPU lock (re-exec under flock; keeps all args)
# --------------------------------------------------------------------------
LOCK_FILE="${MLA_GPU_LOCK_FILE:-$HOME/.gpu-test.lock}"
LOCK_WAIT="${MLA_GPU_LOCK_WAIT:-7200}"
if [ "${MLA_GPU_LOCKED:-0}" != "1" ]; then
  if command -v flock >/dev/null 2>&1 && [ -e "$LOCK_FILE" ]; then
    export MLA_GPU_LOCKED=1
    echo "[run_all] acquiring GPU lock: $LOCK_FILE (wait ${LOCK_WAIT}s)"
    exec flock -w "$LOCK_WAIT" "$LOCK_FILE" bash "$0" "$@"
  else
    echo "[run_all] WARN: no GPU lock file ($LOCK_FILE) or flock unavailable — running without lock"
  fi
fi

# --------------------------------------------------------------------------
# environment (HPCC_PATH before torch import)
# --------------------------------------------------------------------------
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export LD_LIBRARY_PATH="$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/lib:${LD_LIBRARY_PATH:-}"
export PYTHONDONTWRITEBYTECODE=1
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT="${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-1200}"

PY="${MLA_PYTHON:-}"
if [ -z "$PY" ]; then
  for cand in "$HOME/fa-venv" "$HOME/venv-flashmla"; do
    if [ -x "$cand/bin/python" ]; then PY="$cand/bin/python"; break; fi
  done
  [ -z "$PY" ] && PY="python3"
fi
# ninja must be visible on PATH for the torch extension build path used by
# setup.py (distutils fallback would bypass per-file --offload-arch rules)
export PATH="$(dirname "$PY"):$PATH"

echo "[run_all] repo:      $REPO_ROOT"
echo "[run_all] python:    $PY"
echo "[run_all] HPCC_PATH: $HPCC_PATH"
echo "[run_all] GPU:       CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "[run_all] logs:      $LOG_DIR"

# environment probe (informational; device name sanitized)
"$PY" - <<'EOF' 2>&1 | sed -E 's/(Mars )?X[0-9]{3}/Mars GPU/g' || true
import torch, flash_mla
print(f"[probe] torch {torch.__version__} | flash_mla {flash_mla.__version__} | "
      f"cuda_available {torch.cuda.is_available()} | devices {torch.cuda.device_count()}")
if torch.cuda.is_available():
    print(f"[probe] device: {torch.cuda.get_device_name(0)}")
EOF

# GPU idle pre-check (informational; the lock serializes actual access)
if command -v ht-smi >/dev/null 2>&1; then
  echo "[run_all] GPU status:"
  ht-smi 2>/dev/null | tail -14 | sed -E 's/(Mars )?X[0-9]{3}/Mars GPU/g' || true
fi

# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------
TESTS=(
  "$HERE/test_00_env.py"
  "$HERE/test_mla_ops.py"
  "$HERE/test_mla_api.py"
)
if [ "${MLA_INCLUDE_UPSTREAM:-0}" = "1" ]; then
  TESTS+=("$REPO_ROOT/tests/test_flash_mla.py")
fi
PER_FILE_TIMEOUT="${MLA_PER_FILE_TIMEOUT:-3600}"

declare -a RESULTS
OVERALL_RC=0
for t in "${TESTS[@]}"; do
  tname="$(basename "$t")"   # log file name
  log="$LOG_DIR/${tname%.py}.log"
  echo ""
  echo "[run_all] === $tname (timeout ${PER_FILE_TIMEOUT}s) ==="
  timeout "$PER_FILE_TIMEOUT" "$PY" -m pytest "$t" \
    -q --tb=short -p no:cacheprovider --color=no 2>&1 \
    | sed -E 's/(Mars )?X[0-9]{3}/Mars GPU/g' > "$log"
  rc=${PIPESTATUS[0]}
  line="$(grep -E 'passed|failed|error' "$log" | tail -1)"
  [ -z "$line" ] && line="(no summary line; rc=$rc)"
  echo "[run_all] $tname -> rc=$rc | $line"
  echo "$tname | rc=$rc | $line" >> "$SUMMARY"
  RESULTS+=("$tname: rc=$rc | $line")
  if [ $rc -ne 0 ]; then
    OVERALL_RC=1
    echo "[run_all] --- tail of $log ---"
    tail -25 "$log" | sed -E 's/(Mars )?X[0-9]{3}/Mars GPU/g'
  fi
done

echo ""
echo "[run_all] ===== SUMMARY ====="
for r in "${RESULTS[@]}"; do echo "  $r"; done
if [ $OVERALL_RC -eq 0 ]; then
  echo "[run_all] ALL TEST FILES PASSED"
else
  echo "[run_all] FAILURES PRESENT — see $LOG_DIR"
fi
exit $OVERALL_RC
