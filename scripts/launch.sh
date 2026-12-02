#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
configure_launcher
nnodes="${CASE_NNODES:-${NNODES:-2}}"
nproc="${NPROC_PER_NODE:-8}"
: "${MASTER_PORT:=29531}"
if [[ "$nnodes" == 1 ]]; then
  export MASTER_ADDR=127.0.0.1
else
  : "${MASTER_ADDR:?Set MASTER_ADDR in configs/cluster_h20.env}"
fi
args=(--nnodes="$nnodes" --nproc-per-node="$nproc" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT")
case "${LAUNCHER:-manual}" in
  manual)
    [[ "${NODE_RANK:-0}" -lt "$nnodes" ]] || exit 0
    exec "$PYTHON" -m torch.distributed.run "${args[@]}" --node-rank="${NODE_RANK:-0}" "$@";;
  slurm)
    srun --nodes="$nnodes" --ntasks="$nnodes" --ntasks-per-node=1 --kill-on-bad-exit=1 \
      bash -c 'exec "$PYTHON" -m torch.distributed.run --node-rank="$SLURM_NODEID" "$@"' _ "${args[@]}" "$@";;
  ssh)
    exec "$PYTHON" "$REPO_ROOT/scripts/ssh_launch.py" "$nnodes" "${args[@]}" "$@";;
  *) echo 'LAUNCHER must be manual, slurm or ssh' >&2;exit 2;;
esac
