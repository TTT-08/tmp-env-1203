#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/common.sh"
export NPROC_PER_NODE="${GPUS_PER_NODE:-${NPROC_PER_NODE:-8}}"
export MODEL_PATH_14B="${MODEL_PATH:-${MODEL_PATH_14B:-$MODEL_DIR/14b}}"
export RESULTS_DIR="${H20_RESULTS_DIR:-$WORK_ROOT/rebuttal_h20/results}"
configure_launcher
exec "$PYTHON" "$WORK_ROOT/rebuttal_h20/run.py" "$@"
