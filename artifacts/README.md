# Artifacts

Curated trace and metric archives for offline verification and replay (full live Harbor `jobs/` and `results/` stay local/gitignored). See [`docs/design_writeup.md`](../docs/design_writeup.md#5-documented-raw-log-schema) for the raw log schema.

| File | Contents | Reproduction |
| --- | --- | --- |
| `expA-traces-A0-A2.zip` | Exp A DeepSWE Pi sessions + characterization summaries (A0–A2) | Unzip at repo root → `python -m parallel_tvcache.replay.analysis jobs --prefix char-setup-10t-k5 --prefix char-setup-10t-ctx256k-t100` |
| `tmax8-matched-traces-none-seq-desA.zip` | Matched TMax-8 `none` / `sequential` / `Design A` Pi sessions + `tvcache-metrics.jsonl` + summaries | Unzip at repo root → `python scripts/analyze_tvcache_metrics.py results/characterization/<prefix>/tvcache-metrics.jsonl --jobs-dir jobs` |
| `sysml-tmax-qwen38-27b-replay-2026-12-03.zip` | TMax *k*=10 `sim-trace.jsonl` baseline + sequential traces for calibrated replay | Unzip into `results/replay/raw/tmax-k10` → see [`docs/replay_simulator.md`](../docs/replay_simulator.md) |
| `mlx-grpo-13x8x10-fix-logs.zip` | Terminal-Bench 10-epoch MLX-GRPO logs (`grpo_steps.json`, `train.log`, `trajectories.jsonl`, `server.log`; 13 tasks × 8 rollouts × 10 epochs; 46.4% hit rate / 7.09 h saved) | Unzip and inspect `grpo_steps.json` / `trajectories.jsonl` or analyze with `terminal_bench_grpo/analyze.py` |
