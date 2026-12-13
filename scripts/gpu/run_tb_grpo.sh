#!/usr/bin/env bash
# GPU GRPO only. veRL samples the model and steps the weights.
# Perlmutter: scripts/gpu/run_tb_grpo_nersc.sbatch
# The Apple run is scripts/mlx/run_tb_grpo.sh.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
# shellcheck disable=SC1091
if [[ -f "$ROOT/.venv/bin/activate" ]]; then
  source "$ROOT/.venv/bin/activate"
fi
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

OUT_ROOT="${OUT_DIR:-$ROOT/runs/tb_grpo_$(date +%Y%m%d_%H%M%S)}"
CACHE_BACKEND="${TB_CACHE_BACKEND:-tvcache}"
EPOCHS="${EPOCHS:-2}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GROUP_SIZE="${GROUP_SIZE:-2}"
MAX_TASKS="${MAX_TASKS:-1}"
TASKS_ROOT="${TASKS_ROOT:-$ROOT/vendor/container-manager/tasks_medium_network_skip}"
GPUS="${GPUS:-2}"

mkdir -p "$OUT_ROOT"
echo "[tb-grpo-gpu] cache_backend=$CACHE_BACKEND out=$OUT_ROOT"

run_arm() {
  local arm="$1"
  local cache_flag=()
  if [[ "$arm" == "without" ]]; then
    cache_flag=(--no-cache)
  fi
  python -m terminal_bench_grpo.gpu.train \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --group-size "$GROUP_SIZE" \
    --max-tasks "$MAX_TASKS" \
    --tasks-root "$TASKS_ROOT" \
    --gpus "$GPUS" \
    --out-dir "$OUT_ROOT/$arm" \
    ${cache_flag[@]+"${cache_flag[@]}"}
  if [[ -f "$OUT_ROOT/$arm/trajectories.jsonl" ]]; then
    python -m terminal_bench_grpo.analyze "$OUT_ROOT/$arm/trajectories.jsonl" --out-dir "$OUT_ROOT/$arm"
  fi
}

run_arm without
run_arm with
echo "[tb-grpo-gpu] done → $OUT_ROOT"
