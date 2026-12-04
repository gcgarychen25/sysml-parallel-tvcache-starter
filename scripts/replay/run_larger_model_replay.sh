#!/usr/bin/env bash
# Simulated replay for a larger model (TA request): Qwen3-Coder-480B-A35B on SWE-rebench,
# from public OpenHands trajectories, with tool latencies borrowed from our own runs.
#
# Run from the repo root on a NERSC login node (the download needs internet):
#   module load python
#   pip install --user huggingface_hub pyarrow
#   unzip -o artifacts/tmax8-matched-traces-none-seq-desA.zip -d . && unzip -o artifacts/expA-traces-A0-A2.zip -d .
#   CACHE_RUN=results/replay/tmax8-desA bash scripts/replay/run_larger_model_replay.sh
#
# Steps (outputs are reused unless an input changed; FORCE=1 redoes everything):
#   0 extract our own runs found under jobs/ (latency source: TMax + DeepSWE test/install/build calls)
#   1 latency table by command class from those runs
#   2 download + select tasks with repeated trajectories (TASKS tasks x TRIALS trajectories)
#   3 convert to calls.jsonl; parallelism headroom + re-batched counterfactual (C3)
#   4 replay: all presets + A1–A3 ablations, on the 480B workload and its re-batched version
#   5 regime map: our workloads next to the 480B workloads
set -euo pipefail

TASKS=${TASKS:-200}                                # tasks to sample
TRIALS=${TRIALS:-5}                                # trajectories per task (pass@5)
MIN_TRIALS=${MIN_TRIALS:-2}
SEED=${SEED:-0}
CACHE_DIR=${CACHE_DIR:-${PSCRATCH:-$HOME}/hf/swe-rebench-openhands}
LABEL=${LABEL:-swe-rebench-480b}
RAW=${RAW:-results/replay/raw/${LABEL}.jsonl}
OUT=${OUT:-results/replay/${LABEL}}
REB=${REB:-results/replay/${LABEL}-rebatched}
LAT=${LAT:-results/replay/latency_table.json}
CACHE_RUN=${CACHE_RUN:-}                           # optional cache-ON extract dir, for measured overhead o
MODE=${MODE:-full}                                 # full | stream
FORCE=${FORCE:-0}
PY=${PY:-python}
PROFILE=${PROFILE:-tmax8-mac}                      # cost profile (calibrated on our live runs)
SEQUENTIAL=${SEQUENTIAL:-1}                        # also replay with trials one after another

# name|job prefix|extra extract args  (only those present under jobs/ are used)
OWN_RUNS=(
  "tmax8-none|tmax-qwen38-27b-easy10-t100-xh|--tasks configs/experiment-tasks-tmax-easy8.txt"
  "A0|char-setup-10t-k5|"
  "A1|char-setup-10t-ctx256k-t100|"
  "A2a|char-pilot1-clack-t500|"
  "A2b|char-think1b-clack-t250|"
  "A2c|char-kvpack-tp2-think-high-n10|"
)

newer() { [[ "$FORCE" == 1 || ! -e "$1" ]] && return 0; local t=$1; shift; for s in "$@"; do [[ "$s" -nt "$t" ]] && return 0; done; return 1; }

echo "== 0/5 our own runs"
OWN=${OWN:-}
if [[ -z "$OWN" ]]; then
  for spec in "${OWN_RUNS[@]}"; do
    IFS='|' read -r name prefix extra <<<"$spec"
    d=results/replay/$name
    if [[ ! -f "$d/calls.jsonl" || "$FORCE" == 1 ]]; then
      if compgen -G "jobs/${prefix}-*" >/dev/null; then
        # shellcheck disable=SC2086
        $PY scripts/replay/extract_calls.py --jobs-root jobs --prefix "$prefix" $extra --label "$name" --out "$d" >/dev/null \
          || echo "   (could not extract $prefix; skipped)"
      fi
    fi
    [[ -f "$d/calls.jsonl" ]] && OWN="$OWN $d"
  done
fi
[[ -n "${OWN// }" ]] || { echo "no own runs found: unzip the trace packs into the repo root (see header)"; exit 1; }
echo "   using:$OWN"

echo "== 1/5 latency table"
OWN_CALLS=(); for d in $OWN; do OWN_CALLS+=("$d/calls.jsonl"); done
if newer "$LAT" "${OWN_CALLS[@]}"; then $PY scripts/replay/latency_table.py $OWN --out "$LAT"; fi

echo "== 2/5 download + select ($TASKS tasks x $TRIALS trajectories, mode=$MODE)"
if [[ "$FORCE" == 1 || ! -e "$RAW" ]]; then
  $PY scripts/replay/download_swe_rebench.py --mode "$MODE" --cache-dir "$CACHE_DIR" --max-tasks "$TASKS" \
      --trials-per-task "$TRIALS" --min-trials "$MIN_TRIALS" --seed "$SEED" --out "$RAW"
fi

echo "== 3/5 import → $OUT, headroom → $REB"
if newer "$OUT/calls.jsonl" "$RAW" "$LAT"; then
  $PY scripts/replay/import_public.py "$RAW" --latency-table "$LAT" --min-trials "$MIN_TRIALS" \
      --label "$LABEL" --out "$OUT"
fi
if newer "$REB/calls.jsonl" "$OUT/calls.jsonl"; then
  $PY scripts/replay/parallel_headroom.py "$OUT" --out "$REB"
fi

echo "== 4/5 replay"
$PY scripts/replay/simulate.py "$OUT" --ablations --profile "$PROFILE" --out "$OUT/sim"
$PY scripts/replay/simulate.py "$REB" --ablations --profile "$PROFILE" --out "$REB/sim"
if [[ "$SEQUENTIAL" == 1 ]]; then
  $PY scripts/replay/simulate.py "$OUT" --schedule sequential --profile "$PROFILE" --out "$OUT/sim_sequential"
fi

echo "== 5/5 regime map with our workloads"
WL=()
for d in $OWN; do case "$(basename "$d")" in tmax8-none|A0|A1) WL+=(--workload "$(basename "$d")=$d");; esac; done
WL+=(--workload "480B (sim)=$OUT" --workload "480B re-batched (sim)=$REB")
EXTRA=()
[[ -n "$CACHE_RUN" ]] && EXTRA+=(--cache-run "$CACHE_RUN")
$PY scripts/replay/latency_regime.py "${WL[@]}" ${EXTRA[@]+"${EXTRA[@]}"} --profile "$PROFILE" --out "results/replay/regime_with_${LABEL}"

echo
echo "done:"
echo "  $OUT/characterization.json            calls-per-turn CDF for the 480B workload"
echo "  $OUT/parallel_headroom.json           how much of it could have been batched (C3)"
echo "  $OUT/sim/report.md                    paired Table 2 + ablations (trials concurrent)"
echo "  $REB/sim/report.md                    same, on the re-batched (parallel) counterfactual"
[[ "$SEQUENTIAL" == 1 ]] && echo "  $OUT/sim_sequential/report.md         trials one after another"
echo "  results/replay/regime_with_${LABEL}/regime.md + fig_regime_map.png"
