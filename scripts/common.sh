#!/usr/bin/env bash
set -euo pipefail
export WORK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO_ROOT="$WORK_ROOT"
if [[ ${SUITE_CONFIG_LOADED:-0} != 1 && -f "$REPO_ROOT/configs/cluster_h20.env" ]]; then
  declare -A suite_overrides=()
  for key in PYTHON LAUNCHER NNODES NPROC_PER_NODE NODE_RANK MASTER_ADDR MASTER_PORT HOSTFILE NCCL_SOCKET_IFNAME NCCL_IB_HCA NCCL_IB_GID_INDEX GLOO_SOCKET_IFNAME CUDA_ARCHS BUILD_JOBS BUILD_ROOT CUPTI_ROOT MEGATRON_ROOT MODEL_DIR TOKENIZER_PATH MODEL_PATH_8B MODEL_PATH_14B MODEL_PATH_32B DATA_DIR DATA_PATH MOCK_DATA RESULTS_DIR SUITE_CASE_TIMEOUT; do
    if [[ -v $key ]]; then suite_overrides[$key]="${!key}"; fi
  done
  set -a
  source "$REPO_ROOT/configs/cluster_h20.env"
  set +a
  for key in "${!suite_overrides[@]}"; do export "$key=${suite_overrides[$key]}"; done
  unset suite_overrides
fi
export SUITE_CONFIG_LOADED=1
export PYTHON="${PYTHON:-python3}"
export MEGATRON_ROOT="${MEGATRON_ROOT:-$WORK_ROOT/deps/Megatron-LM}"
export MODEL_DIR="${MODEL_DIR:-$WORK_ROOT/mounts/models}"
export DATA_DIR="${DATA_DIR:-$WORK_ROOT/mounts/data}"
export DATA_PATH="${DATA_PATH:-$DATA_DIR/train_text_document}"
export TOKENIZER_PATH="${TOKENIZER_PATH:-$MODEL_DIR/tokenizer}"
export MOCK_DATA="${MOCK_DATA:-1}"
export RESULTS_DIR="${RESULTS_DIR:-$REPO_ROOT/results}"
export PYTHONPATH="$REPO_ROOT/training_adapters:$REPO_ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}"
for key in NCCL_SOCKET_IFNAME NCCL_IB_HCA NCCL_IB_GID_INDEX GLOO_SOCKET_IFNAME; do
  [[ -n "${!key:-}" ]] || unset "$key"
done
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
mkdir -p "$RESULTS_DIR"

configure_launcher() {
  if [[ "${LAUNCHER:-auto}" == auto ]]; then
    if [[ -n "${SLURM_JOB_ID:-}" ]]; then
      export LAUNCHER=slurm
    elif [[ -r "${HOSTFILE:-$WORK_ROOT/configs/hosts}" ]]; then
      export LAUNCHER=ssh
    else
      export LAUNCHER=manual
    fi
  fi
  if [[ "$LAUNCHER" == slurm && -z "${MASTER_ADDR:-}" ]]; then
    local nodes
    nodes="$(scontrol show hostnames "${SLURM_JOB_NODELIST:?Start a two-node allocation}")"
    export MASTER_ADDR="${nodes%%$'\n'*}"
  elif [[ "$LAUNCHER" == ssh && -z "${MASTER_ADDR:-}" ]]; then
    export HOSTFILE="${HOSTFILE:-$WORK_ROOT/configs/hosts}"
    MASTER_ADDR="$(awk 'NF && $1 !~ /^#/ {print $1; exit}' "$HOSTFILE")"
    export MASTER_ADDR
  fi
}
