#!/usr/bin/env bash
# Active monitor for OSWorld wave — poll every ~20s; print pivot signals.
# Watches: live-status.json, Harbor pool /status, NERSC GPU CSV (if tunnel+ssh), Mac log mtime.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SMOKE="${SYSML_OSWORLD_SMOKE:-$ROOT/.local-smoke/osworld-tvcache}"
STATUS="$SMOKE/wave/live-status.json"
LOG="${SYSML_OSWORLD_WAVE_LOG:-$SMOKE/osworld-wave-run.log}"
ENV_FILE="${SYSML_OSWORLD_ENV:-$SMOKE/env}"
INTERVAL="${SYSML_MONITOR_INTERVAL:-20}"

if [[ -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
fi

echo "[monitor] smoke=$SMOKE interval=${INTERVAL}s"
echo "[monitor] pivot if: pool ready<<40, GPU util flat~0 while episodes progress, or status stall >3min"

prev_done=""
prev_mtime=""
stall_ticks=0

while true; do
  ts="$(date -u +%H:%M:%SZ)"
  echo "-------- $ts --------"

  # 1) Eval live status
  if [[ -f "$STATUS" ]]; then
    python3 - "$STATUS" <<'PY'
import json,sys
p=sys.argv[1]
d=json.load(open(p))
tv=d.get("tvcache_so_far") or {}
print(f"phase={d.get('phase')} done={d.get('done_episodes')}/{d.get('total_episodes')} "
      f"elapsed={d.get('elapsed_s')}s rate={d.get('episodes_per_min')}/min")
if tv:
  print(f"  steps={tv.get('n_steps')} reuse={tv.get('n_reuse')} "
        f"hit_rate={tv.get('per_call_hit_rate')} saved_rate={tv.get('tool_wait_saved_rate')} "
        f"backend_rpc_s={tv.get('backend_rpc_seconds_total')}")
PY
    done="$(python3 -c "import json;print(json.load(open('$STATUS')).get('done_episodes',''))" 2>/dev/null || true)"
    if [[ "$done" == "$prev_done" && -n "$done" && "$done" != "0" ]]; then
      stall_ticks=$((stall_ticks + 1))
    else
      stall_ticks=0
    fi
    prev_done="$done"
    if (( stall_ticks >= 9 )); then
      echo "PIVOT_SIGNAL: live-status done_episodes stalled ~$((stall_ticks * INTERVAL))s"
    fi
  else
    echo "live-status: (not yet)"
  fi

  # 2) Log growth
  if [[ -f "$LOG" ]]; then
    mt="$(stat -f %m "$LOG" 2>/dev/null || stat -c %Y "$LOG" 2>/dev/null || echo 0)"
    sz="$(wc -c < "$LOG" | tr -d ' ')"
    echo "run.log bytes=$sz mtime=$mt"
    if [[ -n "$prev_mtime" && "$mt" == "$prev_mtime" ]]; then
      echo "PIVOT_SIGNAL: run.log mtime unchanged last interval"
    fi
    prev_mtime="$mt"
    tail -n 3 "$LOG" 2>/dev/null | sed 's/^/  log: /' || true
  fi

  # 3) Harbor pool status (ready/active/booting)
  if [[ -n "${SYSML_OSWORLD_POOL_URL:-}" && -n "${G1_POOL_AUTH_TOKEN:-}" ]]; then
    CA_ARGS=()
    [[ -n "${SYSML_OSWORLD_POOL_CA:-}" && -f "${SYSML_OSWORLD_POOL_CA}" ]] && CA_ARGS+=(--cacert "$SYSML_OSWORLD_POOL_CA")
    # pool may use self-signed; prefer CA if present else -k
    if [[ ${#CA_ARGS[@]} -eq 0 ]]; then CA_ARGS=(-k); fi
    pool_json="$(curl -fsS "${CA_ARGS[@]}" -H "Authorization: Bearer ${G1_POOL_AUTH_TOKEN}" \
      "${SYSML_OSWORLD_POOL_URL%/}/health" 2>/dev/null || true)"
    if [[ -n "$pool_json" ]]; then
      python3 -c "import json,sys;d=json.loads(sys.argv[1]);print('pool ready=%s active=%s booting=%s max_active=%s standby_target=%s'%(d.get('ready_standby'),d.get('active_sessions',d.get('active')),d.get('booting'),d.get('max_active'),d.get('standby_target')))" "$pool_json" 2>/dev/null \
        || echo "pool: $pool_json"
      python3 - "$pool_json" <<'PY' || true
import json,sys
d=json.loads(sys.argv[1])
ready=int(d.get("ready_standby") or 0)
active=int(d.get("active_sessions") or d.get("active") or 0)
boot=int(d.get("booting") or 0)
if active < 10 and ready < 5 and boot == 0:
    print("PIVOT_SIGNAL: pool nearly empty (ready+active+boot low) — desktops exhausted or crashed")
# Cap mode targets ≤40; sum mode can briefly sit near 40+buffer. Flag only if clearly runaway.
if ready + active + boot > 55:
    print("PIVOT_SIGNAL: pool oversubscribed >55 live containers — risk OOM on n2-32")
PY
    else
      echo "PIVOT_SIGNAL: pool /status unreachable"
    fi
  else
    echo "pool: (no SYSML_OSWORLD_POOL_URL in env yet)"
  fi

  # 4) NERSC GPU util via ssh if SYSML_ATTACH_NODE + job set
  if [[ -n "${SYSML_ATTACH_NODE:-}" && -n "${SYSML_ATTACH_JOB:-}" ]]; then
    ssh -o BatchMode=yes -o ConnectTimeout=8 "${SYSML_NERSC_SSH:-perlmutter}" \
      "srun --jobid=${SYSML_ATTACH_JOB} --overlap nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null | head -4" \
      2>/dev/null | sed 's/^/gpu: /' \
      || echo "PIVOT_SIGNAL: cannot sample NERSC GPU (ssh/srun)"
  else
    echo "gpu: (set SYSML_ATTACH_JOB + SYSML_ATTACH_NODE for live nvidia-smi)"
  fi

  # 5) Local tunnel / model ping
  if [[ -n "${SYSML_MODEL_BASE_URL:-}" ]]; then
    if curl -fsS -m 3 "${SYSML_MODEL_BASE_URL%/}/health" >/dev/null 2>&1 \
      || curl -fsS -m 3 -H "Authorization: Bearer ${OPENAI_API_KEY:-EMPTY}" "${SYSML_MODEL_BASE_URL%/}/v1/models" >/dev/null 2>&1; then
      echo "model: reachable ${SYSML_MODEL_BASE_URL}"
    else
      # S-LoRA router may only expose /generate — try OPTIONS/POST light probe skip
      echo "model: health probe inconclusive for ${SYSML_MODEL_BASE_URL} (CUA uses /generate)"
    fi
  fi

  sleep "$INTERVAL"
done
