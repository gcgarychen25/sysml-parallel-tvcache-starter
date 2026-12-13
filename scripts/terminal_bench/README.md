<!-- Optional isolation track — not required for Tables 1–2. -->
# Terminal-Bench on Perlmutter

This runner uses Terminus 2 with Qwen3.8-27B BF16 on one four-A100 node. It runs ten easy tasks with ten attempts per task and three concurrent trials. Tool-result caching is disabled for baseline collection.

Submit from the team repository root. Set `TB_CONTAINER_MANAGER` to an installed container-manager checkout and `SYSML_REMOTE_ROOT` to the existing NERSC model runtime directory. The runner uses Podman-HPC and the Docker Compose plugin in `~/.docker/cli-plugins/`. The model runtime reads its API credential from `secrets/model-api-key`.

```bash
export TB_CONTAINER_MANAGER=/absolute/path/to/container-manager
export SYSML_REMOTE_ROOT=/absolute/path/to/model-runtime
GPU_ACCOUNT=your_gpu_account
sbatch -A "$GPU_ACCOUNT" -q regular -C gpu -N 1 -c 64 --gpus-per-node=4 \
  --time=08:00:00 scripts/terminal_bench/perlmutter.sbatch
```

Artifacts are written under `runs/terminal_bench_perlmutter`. They include verifier outcomes, terminal calls with episode IDs, failed JSON responses, and a fixed-trace reuse estimate for three, five, and ten rollouts. The replay estimates candidate reuse rather than measuring live cache hits.

The completion adapter is opt-in. Before submission, set `TB_COMPLETION_WAIT_COMMANDS` to a JSON array of exact, trusted foreground commands, for example `["python3 /app/solve.py"]`. A matching command returns when its unique tmux completion signal arrives or reports a timeout at the requested deadline. The completion suffix is visible in the transcript. Interactive, blank, and nonmatching actions retain the normal harness behavior.
