#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
configure_launcher
exec "$PYTHON" "$WORK_ROOT/scripts/suite.py" --experiment smoke "$@"
