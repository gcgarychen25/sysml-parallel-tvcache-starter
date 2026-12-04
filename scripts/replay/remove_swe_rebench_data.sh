#!/usr/bin/env bash
# Remove the SWE-rebench / Qwen3-Coder-480B replay data (superseded by the Terminal-Bench trajectories).
# Code stays in the repo; this deletes only downloaded and generated data.
#
#   bash scripts/replay/remove_swe_rebench_data.sh          # list what would be deleted
#   bash scripts/replay/remove_swe_rebench_data.sh --yes    # delete it
#
# Keeps results/replay/latency_table.json and our own extracts (tmax8-*, A0–A2c): the new pipeline reuses them.
set -euo pipefail
LABEL=${LABEL:-swe-rebench-480b}
CACHE_DIR=${CACHE_DIR:-${PSCRATCH:-$HOME}/hf/swe-rebench-openhands}
TARGETS=(
  "results/replay/${LABEL}"
  "results/replay/${LABEL}-rebatched"
  "results/replay/regime_with_${LABEL}"
  "results/replay/raw/${LABEL}.jsonl"
  "$CACHE_DIR"
)
found=0
for t in "${TARGETS[@]}"; do
  if [[ -e "$t" ]]; then du -sh "$t" 2>/dev/null || echo "     $t"; found=1; fi
done
[[ "$found" == 1 ]] || { echo "nothing to remove"; exit 0; }
if [[ "${1:-}" != "--yes" ]]; then
  echo; echo "dry run: re-run with --yes to delete the paths above"; exit 0
fi
for t in "${TARGETS[@]}"; do [[ -e "$t" ]] && rm -rf -- "$t" && echo "removed $t"; done
