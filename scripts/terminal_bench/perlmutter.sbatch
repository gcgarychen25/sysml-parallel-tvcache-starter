#!/bin/bash
set -euo pipefail
: "${TB_CONTAINER_MANAGER:?Set TB_CONTAINER_MANAGER to the container-manager checkout}"
export SYSML_REMOTE_ROOT="${SYSML_REMOTE_ROOT:-$SLURM_SUBMIT_DIR}"
runner_dir="$SLURM_SUBMIT_DIR/scripts/terminal_bench"
export SYSML_MODEL_ID="Qwen/Qwen3.8-27B" SYSML_TENSOR_PARALLEL_SIZE=4
export SYSML_MAX_MODEL_LEN=32768 SYSML_MAX_NUM_SEQS=3
export SYSML_ENABLE_THINKING=false SYSML_GPU_MEMORY_UTILIZATION=0.9
export SYSML_VLLM_EXTRA_ARGS="--reasoning-parser qwen3 --dtype bfloat16 --language-model-only"

umask 077
tasks=(hello-world heterogeneous-dates pandas-etl grid-pattern-transform mixed-integer-programming analyze-access-logs assign-seats countdown-game cpp-compatibility fix-git)
out="${TB_OUTPUT_DIR:-$SLURM_SUBMIT_DIR/runs/terminal_bench_perlmutter}"
run="tbench-easy10-k10-qwen38-27b-baseline-$SLURM_JOB_ID"
preflight="$out/$run-preflight"
mkdir -p "$preflight"
printf "%s\n" "${tasks[@]}" > "$preflight/task-list.txt"
: > "$preflight/container-images.tsv"
task_root="$TB_CONTAINER_MANAGER/tasks"
repair_dockerfile="$runner_dir/fix-git-recovered.Dockerfile"
replay_helper="$runner_dir/analyze_rollout_reuse.py"
task_args=()
for task in "${tasks[@]}"; do
  test -f "$task_root/$task/task.yaml"
  task_args+=(--task-id "$task")
  image="tb__${task}__client"
  build_args=()
  if [[ "$task" == fix-git ]]; then
    build_args=(--network=host -f "$repair_dockerfile")
  fi
  if [[ "$task" == fix-git ]] || ! podman-hpc image exists "$image"; then
    if ! podman-hpc build -t "$image" "${build_args[@]}" "$task_root/$task"; then
      printf 'Image build failed for %s. The harness will record any startup failure.\n' "$task" >&2
    fi
  fi
done
image=""
for task in "${tasks[@]}"; do
    candidate="tb__${task}__client"
    if podman-hpc image exists "$candidate"; then
        identity="$(podman-hpc image inspect --format '{{.Id}}' "$candidate")"
        printf '%s\t%s\n' "$task" "$identity" >> "$preflight/container-images.tsv"
        if [[ -z "$image" ]]; then image="$candidate"; fi
    fi
done
test -n "$image"
podman-hpc run --rm --pull=never "$image" bash -lc '
  set -eu
  mkdir -p /logs
  tmux new-session -d -s recording-probe
  tmux send-keys -t recording-probe "asciinema rec --stdin /logs/probe.cast" Enter
  for _ in $(seq 1 40); do
    if test -s /logs/probe.cast; then
      head -n 1 /logs/probe.cast
      exit 0
    fi
    sleep 0.25
  done
  tmux capture-pane -pt recording-probe
  exit 1
'
echo 'Terminal recording preflight passed'
bash "$SLURM_SUBMIT_DIR/scripts/nersc_serve_model.sbatch" &
serve_pid=$!
trap 'kill "$serve_pid" 2>/dev/null || true' EXIT
echo "Model setup started on $(hostname)"
for _ in $(seq 1 225); do
  if [[ -s "$SYSML_REMOTE_ROOT/logs/inference-$SLURM_JOB_ID/ready.json" ]]; then
    break
  fi
  kill -0 "$serve_pid"
  sleep 4
done
test -s "$SYSML_REMOTE_ROOT/logs/inference-$SLURM_JOB_ID/ready.json"
(
set -euo pipefail
cm="$TB_CONTAINER_MANAGER"
export TB_FAILED_TOOL_CALLS="$out/$run/failed-tool-calls.jsonl"
echo "Batch logs: $out/$run"
exec > >(tee -a "$out/$run-launch.log") 2>&1
export PATH="$HOME/bin:$HOME/.local/bin:$cm/.venv/bin:$PATH"
export OPENAI_BASE_URL=http://127.0.0.1:18080/v1
export OPENAI_API_KEY
OPENAI_API_KEY=$(<"$SYSML_REMOTE_ROOT/secrets/model-api-key")
printf 'header = "Authorization: Bearer %s"\n' "$OPENAI_API_KEY" |
  curl --max-time 10 -fsS --config - "$OPENAI_BASE_URL/models" >/dev/null
echo 'Model connection verified'
socket_dir=$(mktemp -d /tmp/tb-podman.XXXXXX)
export DOCKER_HOST="unix://$socket_dir/podman.sock"
podman-hpc system service --time=0 "$DOCKER_HOST" >"$out/$run-podman.log" 2>&1 &
podman_pid=$!
trap 'kill "$podman_pid" 2>/dev/null || true' EXIT
for _ in $(seq 1 25); do
  if curl -fsS --unix-socket "$socket_dir/podman.sock" http://localhost/_ping >/dev/null 2>&1; then
    break
  fi
  sleep 1
done
curl -fsS --unix-socket "$socket_dir/podman.sock" http://localhost/_ping
mkdir -p "$socket_dir/bin"
cat > "$socket_dir/bin/docker" <<'WRAPPER'
#!/bin/bash
if [[ "$1" == compose ]]; then
  shift
  exec "$HOME/.docker/cli-plugins/docker-compose" "$@"
fi
exec /usr/bin/podman-hpc "$@"
WRAPPER
chmod +x "$socket_dir/bin/docker"
export PATH="$socket_dir/bin:$PATH"
docker compose version
"$cm/.venv/bin/python" "$runner_dir/run_terminus.py" run --dataset-path "$cm/tasks" \
  "${task_args[@]}" --agent terminus-2 --model openai/Qwen/Qwen3.8-27B \
  --agent-kwarg "api_base=$OPENAI_BASE_URL" --n-attempts 10 --n-concurrent 3 \
  --global-agent-timeout-sec 900 --no-upload-results --no-cleanup --no-rebuild --output-path "$out" --run-id "$run"
find "$out/$run" -name results.json -print
)
cp "$preflight/task-list.txt" "$preflight/container-images.tsv" "$out/$run/"
"$TB_CONTAINER_MANAGER/.venv/bin/python" \
  "$replay_helper" "$out/$run"
