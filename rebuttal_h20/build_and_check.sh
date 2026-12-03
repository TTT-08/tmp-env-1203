#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/common.sh"
bash "$WORK_ROOT/setup_h20.sh"
mkdir -p "$WORK_ROOT/build/checks"
"${CXX:-g++}" -std=c++17 -I"$WORK_ROOT/runtime/src/coccl-extend" \
  "$WORK_ROOT/scripts/test_selector.cc" -o "$WORK_ROOT/build/checks/selector"
"$WORK_ROOT/build/checks/selector"
export GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
bash "$WORK_ROOT/rebuttal_h20/run_all.sh" smoke --run-id "${SMOKE_RUN_ID:-smoke01}"
