#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -e "$root/configs/cluster_h20.env" ]]; then
  cp "$root/configs/cluster_h20.env.example" "$root/configs/cluster_h20.env"
fi
source "$root/scripts/common.sh"

if [[ -n "${BUILD_ROOT:-}" ]]; then
  mkdir -p "$BUILD_ROOT"
  build_path="$(realpath "$BUILD_ROOT")"
  if [[ ! -e "$WORK_ROOT/build" && ! -L "$WORK_ROOT/build" ]]; then
    ln -s "$build_path" "$WORK_ROOT/build"
  elif [[ "$(realpath "$WORK_ROOT/build")" != "$build_path" ]]; then
    echo 'The existing build path differs from BUILD_ROOT.' >&2
    exit 2
  fi
fi
toolkit="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
cupti="${CUPTI_ROOT:-$toolkit/extras/CUPTI}"
if [[ ! -f "$cupti/include/cupti.h" ]]; then
  echo 'Install CUDA Toolkit with CUPTI or set CUPTI_ROOT to its prefix.' >&2
  exit 2
fi

revision=309ffca6a40553362d44fd17efc56b772fa1aa44
if [[ ! -e "$MEGATRON_ROOT" ]]; then
  mkdir -p "$(dirname "$MEGATRON_ROOT")"
  git clone --filter=blob:none --no-checkout https://github.com/NVIDIA/Megatron-LM.git "$MEGATRON_ROOT"
  git -C "$MEGATRON_ROOT" checkout --detach "$revision"
fi
if [[ "$(git -C "$MEGATRON_ROOT" rev-parse HEAD)" != "$revision" ]]; then
  echo 'MEGATRON_ROOT must point to the pinned Megatron source revision.' >&2
  exit 2
fi
PYTHONPATH="$MEGATRON_ROOT:$PYTHONPATH" "$PYTHON" -c 'import torch, apex, transformer_engine.pytorch; from megatron.core.datasets.utils import compile_helpers; compile_helpers()'
bash "$WORK_ROOT/scripts/build_all.sh"
