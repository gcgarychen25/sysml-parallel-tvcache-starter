#!/usr/bin/env bash
# Run from an existing Terminal-Bench allocation with a model and Podman ready.
set -euo pipefail
mode=${1:?Usage: run_terminal_bench_live_cache.sh {none|sequential|parallel} [tb run flags]}
shift
case "$mode" in
  none|sequential|parallel) ;;
  *) echo "Unknown cache mode: $mode" >&2; exit 2 ;;
esac
root="$(cd "$(dirname "$0")/.." && pwd)"
python=${TB_PYTHON:-$root/vendor/container-manager/.venv/bin/python}
export PYTHONPATH="$root/vendor/tvclient:$root${PYTHONPATH:+:$PYTHONPATH}"
export TB_CACHE_MODE="$mode"
export TB_CACHE_NAMESPACE="${TB_CACHE_NAMESPACE:-terminal-bench-${SLURM_JOB_ID:-$$}}-$mode"
: "${TB_CACHE_READ_PATHS:?Set a JSON array of immutable, image-baked task files}"
: "${TB_CACHE_IMAGE_ID:?Set the task image digest once before launch; do not pass a live container id}"
: "${DOCKER_HOST:?Start the local Podman API socket before running Terminal-Bench}"
: "${OPENAI_BASE_URL:?Set the local vLLM URL}"
export TB_CACHE_MOUNTS="${TB_CACHE_MOUNTS:-[]}"
export TB_CACHE_USER="${TB_CACHE_USER:-}"

if [[ "$mode" != none ]]; then
  port=${TB_CACHE_PORT:-7878}
  export TB_CACHE_PORT="$port"
  if [[ "${TB_CACHE_EXTERNAL_SERVER:-0}" != 1 ]]; then
    [[ "$port" == 7878 ]] || { echo "The bundled Rust server listens on port 7878" >&2; exit 2; }
    binary=${TB_TVCACHE_BINARY:?Set the Linux TVCache executable}
    test -x "$binary"
    if (echo >/dev/tcp/127.0.0.1/"$port") >/dev/null 2>&1; then
      echo "TVCache port $port is already in use" >&2
      exit 1
    fi
    "$binary" > "${TB_TVCACHE_LOG:-terminal-bench-tvcache.log}" 2>&1 &
    cache_pid=$!
    trap 'kill "$cache_pid" 2>/dev/null || true' EXIT
  fi
  for _ in $(seq 1 40); do
    if (echo >/dev/tcp/127.0.0.1/"$port") >/dev/null 2>&1; then break; fi
    if [[ -n "${cache_pid:-}" ]]; then kill -0 "$cache_pid"; fi
    sleep .25
  done
  (echo >/dev/tcp/127.0.0.1/"$port") >/dev/null 2>&1
fi
# Give the patched CLI driver from the Perlmutter launcher when its strict
# model-output checks and detailed tmux tracing are desired.
if [[ -n "${TB_CLI_DRIVER:-}" ]]; then
  cli=("$TB_CLI_DRIVER")
else
  cli=(-m terminal_bench.cli.tb.main)
fi
"$python" "${cli[@]}" run --agent-import-path terminal_bench_grpo.terminal_bench_live_cache:LiveCachedTerminus2 \
  --agent-kwarg "api_base=$OPENAI_BASE_URL" "$@"
