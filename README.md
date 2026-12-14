# CS5470 Systems for ML — Team 39: Parallel Tool-Value Caching

Cache tool results by stateful trajectory prefix across concurrent rollouts, then add **Parallel TVCache (Design A)** partial-batch reuse and in-flight coalescing (`HIT` / `WAIT` / `EXECUTE`) so concurrent callers do not re-run the same work.

| | |
| --- | --- |
| **Course** | CS5470 Systems for ML · Team 39 (Saifei Liao, Guohao Chen, Duc Anh Than, Troy Wu) |
| **Code** | This repository ([GitHub `main`](https://github.com/gcgarychen25/sysml-parallel-tvcache-starter)) |
| **Poster** | [`tvcache-final-poster-team39.pdf`](tvcache-final-poster-team39.pdf) |
| **Design & Log Schema** | [`docs/design_writeup.md`](https://github.com/gcgarychen25/sysml-parallel-tvcache-starter/blob/main/docs/design_writeup.md) |

**Terms:** DeepSWE / TMax / OSWorld / Terminal-Bench = benchmarks · Pi / CUA / Terminus-2 / MLX-GRPO = harnesses · Harbor = container/VM orchestrator · Exp A/B/C = `none` / `sequential` / `parallel` (Design A).

---

## Key Takeaways

1. **Coding agents already emit parallel tool turns naturally** — on matched TMax-8 (`Qwen3.8-27B` × Harbor + Pi), **15.0%** of assistant turns contain >1 tool call (**4.8%** on DeepSWE A3).
2. **Parallel TVCache shines on slow, concurrent steps** — on OSWorld-8 Impress (`session.step` RPC), Parallel TVCache reaches **14.4%** call reuse and **13.2%** estimated tool-wait saved vs. **1.2%** / **1.0%** for sequential TVCache.
3. **Reuse grows across training epochs and rollout count** — on 10-epoch Terminal-Bench MLX-GRPO (`Qwen3-4B`, 13 tasks, 8 concurrency), call reuse reaches **46.4%** (**43.6%** stored TVCache hits + **2.8%** Design A in-flight joins, **29.3%** / **7.09 h** tool time saved); in-flight joins fire mostly in epoch 0 while later epochs hit stored results. Offline trace replay shows single-epoch reuse is concentrated in the **first tool turn** (12–20% at *k*=5) and requires stateful history in the key to prevent wrong-content hits (0% wrong vs. 13% without history).
4. **Simulated replay confirms broad gains across harnesses** — across 8 public WildClawBench slices (534 attempts, 10.7k calls), Parallel TVCache matches or beats sequential TVCache on every slice (**3.7%** vs. **3.1%** pooled call reuse, with gains on higher-reuse harnesses driven by in-flight joins), and removing TVCache's global gateway lock cuts simulated tool-wait overhead from `8.0×` to `3.9×` of no-cache wait.

---

## Results

### Table 1 — Workload Characterization & Calls-per-Turn CDF (Exp A, Natural Emission)

![Natural parallel-turn fraction](https://raw.githubusercontent.com/gcgarychen25/sysml-parallel-tvcache-starter/main/docs/figures/fig_parallel_turn_fraction.png)

Matched Exp A natural emission (`Qwen/Qwen3.8-27B` · Harbor + Pi · 256K context · `xhigh` · no prompt forcing):

| Benchmark | Tool | Parallel-turn fraction (>1 call) | Calls-per-turn CDF (all assistant turns, incl. 0-call) |
| --- | --- | ---: | --- |
| **TMax-8** (40 sessions, 267 turns, 40/40 solved) | All tools | **15.0%** (40/267) | ≤0: `0.15` · ≤1: `0.85` · ≤2: `0.97` · ≤3: `0.99` · ≤4: `1.00` |
| TMax-8 | `bash` | **2.6%** (7/267) | ≤0: `0.28` · ≤1: `0.97` · ≤2: `1.00` |
| TMax-8 | `read` | **3.4%** (9/267) | ≤0: `0.88` · ≤1: `0.97` · ≤2: `0.98` · ≤3: `0.99` · ≤4: `1.00` |
| TMax-8 | `edit` | **0.0%** (0/267) | ≤0: `0.92` · ≤1: `1.00` |
| TMax-8 | `write` | **0.0%** (0/267) | ≤0: `0.97` · ≤1: `1.00` |
| **DeepSWE A3** (5 sessions, 397 turns, 0/5 solved) | All tools | **4.8%** (19/397) | ≤0: `0.01` · ≤1: `0.95` · ≤2: `1.00` |
| DeepSWE A3 | `bash` / `read` / `edit` / `write` | `2.3%` / `1.0%` / `0.0%` / `0.0%` | 5 sessions, 397 turns, 250-turn cap |

### Table 2 — Main Cache Comparison Across Benchmarks (Poster Table 1)

![TMax-8 hit rates and wait saved](https://raw.githubusercontent.com/gcgarychen25/sysml-parallel-tvcache-starter/main/docs/figures/fig_tmax_hit_rates.png)

![OSWorld hit rate and tool-wait saved](https://raw.githubusercontent.com/gcgarychen25/sysml-parallel-tvcache-starter/main/docs/figures/fig_osworld_hit_saved.png)

| Benchmark | Method | Call hit | Turn hit | Wait ↓ | pass@1 | pass@5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **TMax-8** (27B · Pi · k=5)† | No cache | — | — | — | **8/8** | **8/8** |
| | Sequential | **17.5%** | **15.4%** | **14.8%** | **8/8** | **8/8** |
| | Parallel (ours) | **13.3%** | **10.2%** | **18.8%** | **8/8** | **8/8** |
| **OSWorld-8** (4B+LoRA · CUA · k=5)‡ | No cache | — | — | — | **5/8** | **5/8** |
| | Sequential | **1.2%** | **1.2%** | **1.0%** | **4/8** | **6/8** |
| | Parallel (ours) | **14.4%** | **14.4%** | **13.2%** | **3/8** | **6/8** |
| **DeepSWE** (27B · 64K · k=5) | No cache | — | — | — | 0/10 | 0/10 |
| | Sequential | **3.9%** | **3.9%** | **1.3%** | 0/10 | 0/10 |
| | Parallel (ours) | **3.9%** | **3.9%** | **0.3%** | 0/10 | 0/10 |
| **Terminal-Bench** (10 easy, 3 medium)§ | No cache | — | — | — | 9/10 | 10/10 |
| | Sequential | **43.6%** | **43.6%** | **29.3%** | 8.0% | 9.1% |
| | Parallel (ours) | **46.4%** | **46.4%** | **29.3%** | 8.0% | 9.1% |

- Turn hit = turns with ≥1 cached/coalesced call; Wait ↓ = estimated tool-wait reduction vs. no-cache counterfactual.
- † Poster Table 1 reports the final post-warmup TMax evaluation (`pass@1 = pass@5 = 8/8` across all arms). The archived pre-warmup TMax-8 traces in [`artifacts/tmax8-matched-traces-none-seq-desA.zip`](https://github.com/gcgarychen25/sysml-parallel-tvcache-starter/tree/main/artifacts) reproduce `9.0%` / `8.7%` (sequential) and `9.5%` / `10.2%` / `+0.5%` (Design A), also at `8/8` pass@1 and pass@5.
- ‡ OSWorld Design A = `1.6%` durable hits + `12.8%` in-flight joins (`11` stored hits, `90` joined in flight, `602` executed steps; Harbor `session.step` RPC only).
- § Terminal-Bench baseline no-cache pass rates (`9/10` pass@1, `10/10` pass@5) are from the Qwen3.8-27B Terminus-2 runner ([`scripts/terminal_bench/`](scripts/terminal_bench/README.md)); the 10-epoch cache rows (`830` stored hits = `43.6%`, `54` in-flight joins = `2.8%`, `1021` misses, `7.09 h` saved; `83/1040 = 8.0%` pass@1, `9.1%` pass@5) are from the Apple MLX 4-bit Qwen3-4B GRPO run (`terminal_bench_grpo/mlx/`, raw logs in [`artifacts/mlx-grpo-13x8x10-fix-logs.zip`](https://github.com/gcgarychen25/sysml-parallel-tvcache-starter/tree/main/artifacts)).

### Simulated Replay & Reuse Analysis (Poster Figs. 3–5)

![First-turn reuse dominates](https://raw.githubusercontent.com/gcgarychen25/sysml-parallel-tvcache-starter/main/docs/figures/fig_reuse_by_turn.png)

- **WildClawBench replay (8 slices, 534 attempts, 10.7k calls):** Parallel TVCache achieves **3.7%** pooled call hit rate vs. **3.1%** for sequential TVCache across all slices (up to **8.7%** on DeepSeek harness / Kimi K3.1 Pro, with gains on higher-reuse harnesses driven by in-flight joins). In the single-factor latency ladder (Poster Fig. 5), removing TVCache's global gateway lock lowers simulated tool wait from `8.0×` to `3.9×` relative to no cache (`3.9×` with our keys and in-flight joins). Code: [`parallel_tvcache/replay_sim/`](parallel_tvcache/replay_sim/), [`scripts/replay/`](scripts/replay/), writeup: [`docs/replay_simulator.md`](https://github.com/gcgarychen25/sysml-parallel-tvcache-starter/blob/main/docs/replay_simulator.md).
- **Where reuse comes from & safety (DeepSWE traces):** First-turn reuse reaches **12–20%** at *k*=5 and grows linearly with rollout count *k*, dropping to **0%** after turn 3 as trajectories diverge. Keeping stateful mutation history in the cache key prevents **13%** wrong-content hits (51/404 calls) seen under an unsafe history-free cache. Code: [`parallel_tvcache/replay/`](parallel_tvcache/replay/), writeup: [`docs/replay_analysis.md`](https://github.com/gcgarychen25/sysml-parallel-tvcache-starter/blob/main/docs/replay_analysis.md).

---

## System Architecture

```text
Agent Rollouts ×k (Pi / CUA / GRPO) ──tool batch──▶ Host Tool Gateway (Design A: HIT / WAIT / EXECUTE) ──▶ tvcache-rust
                │                                                    │
                └── Chat Completions ──▶ Model Gateway ──SSH──▶ NERSC vLLM (or local MLX)
```

- **Design comparison & raw log schema:** [`docs/design_writeup.md`](https://github.com/gcgarychen25/sysml-parallel-tvcache-starter/blob/main/docs/design_writeup.md)
- **Live cache gateway & Design A coalescing:** [`parallel_tvcache/cache/tool_gateway.py`](parallel_tvcache/cache/tool_gateway.py), [`parallel_tvcache/cache/inflight.py`](parallel_tvcache/cache/inflight.py), [`parallel_tvcache/cache/prototype.py`](parallel_tvcache/cache/prototype.py)
- **OSWorld CUA `session.step` cache:** [`parallel_tvcache/cua/tvcache_session.py`](parallel_tvcache/cua/tvcache_session.py), [`scripts/osworld_tvcache/`](scripts/osworld_tvcache/README.md)
- **Terminal-Bench GRPO trainer (GPU veRL + local Apple MLX):** [`terminal_bench_grpo/`](terminal_bench_grpo/), `scripts/gpu/run_tb_grpo_nersc.sbatch`, `scripts/mlx/run_tb_grpo.sh`
- **Primary Harbor experiment runner:** `bash scripts/run_experiment.sh none|sequential|parallel`

---

## Repository Map

```text
README.md                        Grader entrypoint (this file)
tvcache-final-poster-team39.pdf  Final project poster (Team 39)
parallel_tvcache/
  cache/                  Host tool gateway, Design A InflightCoordinator, prototype, metrics, Harbor sandbox
  cua/                    OSWorld CUA CachingHarborSession (none / sequential / designA)
  evaluation/             Harbor Pi / TVCache Pi / Mini-SWE / Multitool adapters + Pi TS extension
  inference/              Socket-to-tunnel OpenAI Chat Completions transport
  measurement/            Trace parser, calls-per-turn CDF, reward & campaign summaries
  replay/                 First-turn reuse, scaling-with-k, and safety trace analysis
  replay_sim/             Calibrated trace-driven TVCache & WildClawBench replay simulator
terminal_bench_grpo/
  gpu/                    Perlmutter veRL GPU GRPO trainer
  mlx/                    Apple MLX 4-bit LoRA GRPO trainer (13 tasks × 8 rollouts × 10 epochs)
  grpo/                   Shared scoring, advantages, TCG, and in-flight cache runtime
scripts/
  run_experiment.sh       Primary Exp A/B/C runner (none | sequential | parallel)
  replay/                 WildClawBench + TMax replay simulator CLIs & poster figure scripts
  gpu/ · mlx/             Terminal-Bench GRPO launch scripts
  osworld_tvcache/        OSWorld Impress Harbor+CUA runners & NERSC S-LoRA serving scripts
  terminal_bench/         Terminal-Bench Terminus-2 Perlmutter runner & completion adapter
configs/                  Task lists, model .env.example templates, model-gateway Dockerfile
tests/                    Unit & integration tests across cache, replay, and GRPO modules
```

> **Note on Gradescope zip vs. GitHub:** The Gradescope submission zip includes all code, tests, configs, `README.md`, and the final poster PDF; extended reports (`docs/`), raw trace packs (`artifacts/`), generated Harbor task folders (`variants/`), and vendored third-party runtimes (`vendor/`) are hosted on [GitHub `main`](https://github.com/gcgarychen25/sysml-parallel-tvcache-starter).

---

## Install, Test & Reproduce

### 1. Local setup & unit tests (no GPU required)

```bash
uv venv && source .venv/bin/activate
uv pip install -e '.[dev,plotting]'
bash scripts/setup_repositories.sh
uv pip install -e vendor/tvclient
python -m pytest -q
```

### 2. Offline smoke & artifact verification (no GPU required)

```bash
# In-memory parallel batch cache demo (partial hits, call-ID remap, in-flight dedup)
python scripts/demo_cache.py

# Trace characterization demo (parallel-turn fraction + per-tool CDF)
python scripts/analyze_trace.py fixtures/pi_session.jsonl --benchmark DeepSWE

# Reproduce archived TMax-8 metrics & DeepSWE replay analysis from artifacts/
unzip -oq artifacts/tmax8-matched-traces-none-seq-desA.zip
python scripts/analyze_tvcache_metrics.py \
  results/characterization/tmax-qwen38-27b-easy8-tvcache-desA-t100-xh/tvcache-metrics.jsonl \
  --jobs-dir jobs

unzip -oq artifacts/expA-traces-A0-A2.zip
python -m parallel_tvcache.replay.analysis jobs \
  --prefix char-setup-10t-k5 --prefix char-setup-10t-ctx256k-t100
```

### 3. Live TVCache server smoke (requires Rust + Docker)

```bash
docker build -f configs/model-gateway.Dockerfile -t sysml-model-gateway:refactor-check .
bash scripts/tvcache_server.sh start
PYTHONPATH=vendor/tvclient:. python scripts/tvcache_client_smoke.py
bash scripts/tvcache_server.sh stop
```

### 4. Matched NERSC + Harbor wave & Terminal-Bench GRPO

- **Harbor + Pi wave (NERSC MFA + Docker Desktop):** set `SYSML_NERSC_USER`, `SYSML_REMOTE_ROOT`, `SYSML_SSH_HOST=perlmutter`, `SYSML_SLURM_ACCOUNT=m4999`, then:

```bash
set -a && source configs/models/qwen3.8-27b-tmax-easy8-tvcache-desA.env.example && set +a
screen -dmS desA bash scripts/run_experiment.sh parallel
```

- **Terminal-Bench GRPO:** GPU veRL via `sbatch -A "$GPU_ACCOUNT" scripts/gpu/run_tb_grpo_nersc.sbatch` (after setting `TB_CONTAINER_MANAGER`), or local Apple MLX via `bash scripts/mlx/run_tb_grpo.sh`.

---

## Replay simulator (offline Exp B/C, ablations, latency regime, larger model)

Replay cache-OFF logs through every cache design offline, as a paired Table 2 with no new NERSC wave. Validated against live Exp B/C (hit counts within the simulated 90% range) and calibrated on their gateway timings (`--profile tmax8-mac`). Full guide and results: [`docs/replay_simulator.md`](https://github.com/gcgarychen25/sysml-parallel-tvcache-starter/blob/main/docs/replay_simulator.md).

```bash
unzip -o artifacts/tmax8-matched-traces-none-seq-desA.zip -d .
python scripts/replay/extract_calls.py --prefix tmax-qwen38-27b-easy10-t100-xh \
    --tasks configs/experiment-tasks-tmax-easy8.txt --out results/replay/tmax8-none        # check: 15.0% (40/267)
python scripts/replay/extract_calls.py --prefix tmax-qwen38-27b-easy8-tvcache-desA-t100-xh --out results/replay/tmax8-desA
python scripts/replay/check_vs_live.py results/replay/tmax8-desA --preset design_a          # expect PASS
python scripts/replay/simulate.py results/replay/tmax8-none --ablations --profile tmax8-mac  # → sim/report.md
python scripts/replay/latency_regime.py --profile tmax8-mac --workload TMax-8=results/replay/tmax8-none \
    --cache-run results/replay/tmax8-desA --out results/replay/regime                       # N6 diagnostic
# k=10 sim-trace packs: scripts/replay/import_simtrace.py
```

## References

- Final poster: [`tvcache-final-poster-team39.pdf`](tvcache-final-poster-team39.pdf)
- Configs index: [`configs/README.md`](configs/README.md) · Extended docs & archived trace zips (GitHub): [`docs/`](https://github.com/gcgarychen25/sysml-parallel-tvcache-starter/tree/main/docs) · [`artifacts/`](https://github.com/gcgarychen25/sysml-parallel-tvcache-starter/tree/main/artifacts)
- TVCache upstream: https://github.com/abhivijay96/tvcache-rust · https://github.com/abhivijay96/tvclient
- Benchmarks & harnesses: https://github.com/harbor-framework/harbor · https://github.com/earendil-works/pi · https://github.com/datacurve-ai/deep-swe
