#!/usr/bin/env bash
#SBATCH --job-name=tb-grpo
#SBATCH --constraint=gpu
#SBATCH --qos=debug
#SBATCH --nodes=1
#SBATCH --gpus=2
#SBATCH --cpus-per-task=32
#SBATCH --time=00:30:00

# Paper-shaped veRL GRPO on Perlmutter. Pass the GPU account at submit time:
#   sbatch -A "$GPU_ACCOUNT" scripts/gpu/run_tb_grpo_nersc.sbatch
# tvcache-rust and the container-manager server stay up for the whole job.
# Tiny defaults fit a debug slot. Paper scale:
#   EPOCHS=10 BATCH_SIZE=4 GROUP_SIZE=8 MAX_TASKS=0
set -euo pipefail
root="${SYSML_REMOTE_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the team repo root}}"
cd "$root"
: "${TB_CONTAINER_MANAGER:?Set TB_CONTAINER_MANAGER to the container-manager checkout}"
module load python/3.13-26.11.0
export CARGO_HOME="${CARGO_HOME:-$PSCRATCH/.cargo}"
export CARGO_TARGET_DIR="$root/vendor/tvcache-rust/target"
mkdir -p "$CARGO_HOME"
binary="$CARGO_TARGET_DIR/release/tvcache"
if [[ ! -x "$binary" ]]; then
  (cd "$root/vendor/tvcache-rust" && cargo build --release)
fi

export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export TVCACHE_HOST=127.0.0.1
export TVCACHE_PORT="${TVCACHE_PORT:-7878}"
export CONTAINER_MGR_URL="${CONTAINER_MGR_URL:-http://127.0.0.1:9901}"
export TASKS_ROOT="${TASKS_ROOT:-$TB_CONTAINER_MANAGER/tasks_easy_network_skip}"
export FLASK_PORT="${FLASK_PORT:-9901}"
export EPOCHS="${EPOCHS:-2}"
export BATCH_SIZE="${BATCH_SIZE:-1}"
export GROUP_SIZE="${GROUP_SIZE:-2}"
export MAX_TASKS="${MAX_TASKS:-2}"
export TB_CACHE_BACKEND=tvcache
export GPUS="${GPUS:-2}"
export OUT_DIR="${OUT_DIR:-$root/runs/tb-grpo-$SLURM_JOB_ID}"
mkdir -p "$(dirname "$OUT_DIR")"

# tvcache-rust listens on :7878 for the life of the job.
"$binary" >"$OUT_DIR.tvcache.log" 2>&1 &
tvcache_pid=$!
(
  cd "$TB_CONTAINER_MANAGER/rlhf_server"
  python server.py
) >"$OUT_DIR.rlhf.log" 2>&1 &
rlhf_pid=$!
cleanup() {
  kill "$tvcache_pid" "$rlhf_pid" 2>/dev/null || true
}
trap cleanup EXIT

# The servers outlive every epoch. train does not restart them.
ready=0
for _ in $(seq 1 60); do
  if python -c "import socket; s=socket.create_connection(('127.0.0.1', int('${TVCACHE_PORT}')), 1); s.close()"; then
    ready=1
    break
  fi
  sleep 1
done
if [[ "$ready" -ne 1 ]]; then
  echo "tvcache did not listen on ${TVCACHE_PORT}" >&2
  exit 1
fi

bash "$root/scripts/gpu/run_tb_grpo.sh"
echo "Wrote $OUT_DIR"
