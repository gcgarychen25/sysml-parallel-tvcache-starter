#!/usr/bin/env bash
# Larger-model replay from Terminal-Bench 2.0 trajectories (yoonholee/terminalbench-trajectories):
# harnesses with native parallel tool calls, ~5 trials per task, several models per harness.
#
# Run from the repo root on a NERSC login node (the first run downloads the parquet files):
#   module load python
#   pip install --user huggingface_hub pyarrow
#   unzip -o artifacts/tmax8-matched-traces-none-seq-desA.zip -d . && unzip -o artifacts/expA-traces-A0-A2.zip -d .
#   bash scripts/replay/run_tbench_replay.sh
#
# Steps (outputs are reused unless an input changed; FORCE=1 redoes everything):
#   0 extract our own runs under jobs/ and build the latency table (TMax + DeepSWE test/install/build calls)
#   1 inspect: multi-call share, tool names and trials per task for every harness → $ROOT/inspect.md
#   2 import AGENTS, one workload per (harness, model)
#   3 capability curve across models within each harness
#   4 full replay + ablations for the strongest model of each harness, and the regime map
set -euo pipefail

AGENTS=${AGENTS:-"codex,claude-code,gemini-cli,Factory Droid"}   # comma-separated, names as in inspect.md
MODELS=${MODELS:-}                                                 # optional comma-separated model substrings
ROOT=${ROOT:-results/replay/tbench}
CACHE_DIR=${CACHE_DIR:-${PSCRATCH:-$HOME}/hf/terminalbench-trajectories}
LAT=${LAT:-results/replay/latency_table.json}
TOOL_MAP=${TOOL_MAP:-}                                             # optional JSON fixing the tool mapping
PROFILE=${PROFILE:-tmax8-mac}
SEEDS=${SEEDS:-5}
CACHE_RUN=${CACHE_RUN:-}
FORCE=${FORCE:-0}
PY=${PY:-python}

OWN_RUNS=(
  "tmax8-none|tmax-qwen38-27b-easy10-t100-xh|--tasks configs/experiment-tasks-tmax-easy8.txt"
  "A0|char-setup-10t-k5|"
  "A1|char-setup-10t-ctx256k-t100|"
  "A2a|char-pilot1-clack-t500|"
  "A2b|char-think1b-clack-t250|"
  "A2c|char-kvpack-tp2-think-high-n10|"
)
newer() { [[ "$FORCE" == 1 || ! -e "$1" ]] && return 0; local t=$1; shift; for s in "$@"; do [[ "$s" -nt "$t" ]] && return 0; done; return 1; }
TM=(); [[ -n "$TOOL_MAP" ]] && TM=(--tool-map "$TOOL_MAP")

echo "== 0/4 our own runs + latency table"
OWN=""
for spec in "${OWN_RUNS[@]}"; do
  IFS='|' read -r name prefix extra <<<"$spec"
  d=results/replay/$name
  if [[ ! -f "$d/calls.jsonl" || "$FORCE" == 1 ]] && compgen -G "jobs/${prefix}-*" >/dev/null; then
    # shellcheck disable=SC2086
    $PY scripts/replay/extract_calls.py --jobs-root jobs --prefix "$prefix" $extra --label "$name" --out "$d" >/dev/null \
      || echo "   (could not extract $prefix; skipped)"
  fi
  [[ -f "$d/calls.jsonl" ]] && OWN="$OWN $d"
done
[[ -n "${OWN// }" ]] || { echo "no own runs found: unzip the trace packs into the repo root (see header)"; exit 1; }
OWN_CALLS=(); for d in $OWN; do OWN_CALLS+=("$d/calls.jsonl"); done
if newer "$LAT" "${OWN_CALLS[@]}"; then $PY scripts/replay/latency_table.py $OWN --out "$LAT"; fi

echo "== 1/4 inspect (downloads the dataset to $CACHE_DIR on first use)"
if [[ "$FORCE" == 1 || ! -e "$ROOT/inspect.md" || -n "$TOOL_MAP" ]]; then
  $PY scripts/replay/import_tbench.py inspect --cache-dir "$CACHE_DIR" --out-dir "$ROOT" ${TM[@]+"${TM[@]}"} >/dev/null
fi
sed -n '1,30p' "$ROOT/inspect.md"

echo "== 2/4 import: $AGENTS"
MD=(); [[ -n "$MODELS" ]] && MD=(--models "$MODELS")
if newer "$ROOT/index.json" "$LAT" ${TOOL_MAP:+"$TOOL_MAP"}; then
  $PY scripts/replay/import_tbench.py import --cache-dir "$CACHE_DIR" --agents "$AGENTS" ${MD[@]+"${MD[@]}"} \
      --latency-table "$LAT" --out-root "$ROOT" ${TM[@]+"${TM[@]}"}
fi

echo "== 3/4 capability curve"
$PY scripts/replay/capability_curve.py "$ROOT" --profile "$PROFILE" --seeds "$SEEDS"

echo "== 4/4 full replay for the strongest model per harness + regime map"
BEST=$($PY - "$ROOT/index.json" <<'PYEOF'
import json, sys
idx = json.load(open(sys.argv[1]))
best = {}
for e in idx:
    if e.get("multi_call_fraction") is None: continue
    a = e["agent"]
    if a not in best or (e["pass_rate"] or 0) > (best[a]["pass_rate"] or 0): best[a] = e
print("\n".join(f"{e['agent']}|{e['model']}|{e['dir']}" for e in best.values()))
PYEOF
)
WL=()
for d in $OWN; do case "$(basename "$d")" in tmax8-none|A0|A1) WL+=(--workload "$(basename "$d")=$d");; esac; done
while IFS='|' read -r agent model dir; do
  [[ -z "$dir" ]] && continue
  $PY scripts/replay/simulate.py "$dir" --ablations --profile "$PROFILE" --seeds "$SEEDS" --out "$dir/sim" >/dev/null
  WL+=(--workload "$agent / $model (sim)=$dir")
done <<<"$BEST"
EXTRA=(); [[ -n "$CACHE_RUN" ]] && EXTRA+=(--cache-run "$CACHE_RUN")
$PY scripts/replay/latency_regime.py "${WL[@]}" ${EXTRA[@]+"${EXTRA[@]}"} --profile "$PROFILE" --out "$ROOT/regime" >/dev/null

echo
echo "done:"
echo "  $ROOT/inspect.md                which harnesses emit parallel turns; tool-name mapping to check"
echo "  $ROOT/curve/curve.md            capability curve per harness (+ fig_capability_*.png)"
echo "  $ROOT/<harness>__<model>/sim/report.md   paired Table 2 + ablations for the strongest model per harness"
echo "  $ROOT/regime/regime.md          our workloads next to the Terminal-Bench ones"
