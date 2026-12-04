#!/usr/bin/env bash
# Simulated replay of one slice (harness + model) of a public trajectory dataset.
#
#   INPUT=data/roller HARNESS="deepseek" MODEL="kimi k3.1 pro" LABEL=wildclaw-kimi31-dsh \
#       bash scripts/replay/run_trajectory_replay.sh
#
# Needs results/replay/latency_table.json (built by run_larger_model_replay.sh, or:
#   python scripts/replay/latency_table.py results/replay/tmax8-none results/replay/A1 results/replay/A2b --out results/replay/latency_table.json)
#
# Steps: inspect the slice → import (tasks with ≥MIN_RUNS runs) → parallel headroom → replay with ablations → regime map.
set -euo pipefail
: "${INPUT:?set INPUT to the downloaded dataset folder or file}"
: "${LABEL:?set LABEL, e.g. wildclaw-kimi31-dsh}"
HARNESS=${HARNESS:-}
MODEL=${MODEL:-}
MIN_RUNS=${MIN_RUNS:-2}
LAT=${LAT:-results/replay/latency_table.json}
PROFILE=${PROFILE:-tmax8-mac}
PY=${PY:-python}
PATH_REGEX=${PATH_REGEX:-} # e.g. '(?P<harness>[^/]+)/(?P<model>[^/]+)/(?P<task>[^/]+)/run(?P<run>\d+)'
FIELDS=${FIELDS:-}         # e.g. "task=instance_id run=rollout_idx"
OUT=results/replay/$LABEL
[[ -f "$LAT" ]] || { echo "missing $LAT — build it first (see header)"; exit 1; }
FILTER=()
[[ -n "$HARNESS" ]] && FILTER+=(--harness "$HARNESS")
[[ -n "$MODEL" ]] && FILTER+=(--model "$MODEL")
[[ -n "$PATH_REGEX" ]] && FILTER+=(--path-regex "$PATH_REGEX")
for f in $FIELDS; do FILTER+=(--field "$f"); done

echo "== 1/5 inspect slice"
$PY scripts/replay/import_trajectories.py "$INPUT" "${FILTER[@]}" --inspect
echo "== 2/5 import → $OUT"
$PY scripts/replay/import_trajectories.py "$INPUT" "${FILTER[@]}" --min-runs "$MIN_RUNS" \
    --latency-table "$LAT" --label "$LABEL" --out "$OUT" | tail -12
echo "== 3/5 parallel headroom"
$PY scripts/replay/parallel_headroom.py "$OUT"
echo "== 4/5 replay"
$PY scripts/replay/simulate.py "$OUT" --ablations --profile "$PROFILE"
echo "== 5/5 regime map"
WL=(--workload "$LABEL (sim)=$OUT")
for d in results/replay/tmax8-none results/replay/A1; do [[ -f "$d/calls.jsonl" ]] && WL+=(--workload "$(basename "$d")=$d"); done
$PY scripts/replay/latency_regime.py "${WL[@]}" --profile "$PROFILE" --out "$OUT/regime" >/dev/null
echo
echo "done: $OUT/sim/report.md · $OUT/regime/regime.md · $OUT/characterization.json"
