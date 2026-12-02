#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/scripts/common.sh"
for argument in "$@"; do
  case "$argument" in
    --dry-run|--help|-h) exec "$PYTHON" "$WORK_ROOT/scripts/suite.py" --experiment all "$@" ;;
  esac
done
configure_launcher
if [[ ! -e "$WORK_ROOT/build/lib/libdevice_trace.so" ]]; then
  echo 'Run bash setup_h20.sh to build the communication libraries and device tracer.' >&2
  exit 2
fi
bash "$WORK_ROOT/scripts/launch.sh" "$WORK_ROOT/env/verify_h20_env.py" --distributed
exec "$PYTHON" "$WORK_ROOT/scripts/suite.py" --experiment all "$@"
