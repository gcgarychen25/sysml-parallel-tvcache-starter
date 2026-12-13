#!/usr/bin/env bash
# Apple MLX GRPO. Defaults are a short local check and do not reload the 10-epoch run.
# That run was: 13 tasks, group 8, 10 epochs, 2 turns, container sandboxes,
# model mlx-community/Qwen3-4B-Instruct-2507-4bit, with --grpo-update.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
# shellcheck disable=SC1091
if [[ -f "$ROOT/.venv/bin/activate" ]]; then
  source "$ROOT/.venv/bin/activate"
fi
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
OUT_DIR="${OUT_DIR:-$ROOT/runs/tb-grpo-mlx}"
mkdir -p "$OUT_DIR"
python -m terminal_bench_grpo.mlx.train \
  --out-dir "$OUT_DIR" \
  --task-id "${TASK_ID:-hello-world}" \
  --epochs "${EPOCHS:-1}" \
  --group-size "${GROUP_SIZE:-2}" \
  --max-turns "${MAX_TURNS:-2}" \
  --sandbox "${SANDBOX:-local}" \
  ${GRPO_UPDATE:+--grpo-update}
