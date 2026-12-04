# Replay simulator and latency-regime diagnostic

Trace-driven replay for Exp B/C and the plan's §5–§7 analyses. Record a run once with the cache **off** (every tool executes, real latencies in the Pi sessions), then replay the same calls through each cache design offline. Every design sees the same trajectories, so Table 2 becomes a paired comparison, and changing the design no longer needs a new NERSC wave.

Code: `parallel_tvcache/replay/` · CLIs: `scripts/replay/` · tests: `tests/test_replay.py`.

## Quick start

```bash
# 0. data (repo root): the trace packs in artifacts/
unzip -o artifacts/tmax8-matched-traces-none-seq-desA.zip -d .        # TMax-8: no cache, Exp B, Exp C (Pi sessions)
unzip -o artifacts/expA-traces-A0-A2.zip -d .                          # DeepSWE A0–A2 (9B)
unzip -o artifacts/sysml-tmax-qwen38-27b-replay-2026-12-03.zip -d results/replay/raw/tmax-k10   # k=10 wave (sim-trace format)

# 1. extract one row per tool call
python scripts/replay/extract_calls.py --prefix tmax-qwen38-27b-easy10-t100-xh \
    --tasks configs/experiment-tasks-tmax-easy8.txt --label TMax-8 --out results/replay/tmax8-none   # check: 15.0% (40/267)
python scripts/replay/extract_calls.py --prefix tmax-qwen38-27b-easy8-tvcache-seq-t100-xh  --out results/replay/tmax8-seq
python scripts/replay/extract_calls.py --prefix tmax-qwen38-27b-easy8-tvcache-desA-t100-xh --out results/replay/tmax8-desA
python scripts/replay/extract_calls.py --prefix char-setup-10t-k5 --label DeepSWE-A0 --out results/replay/A0
#    k=10 wave: 4 tasks present in both arms
printf '%s\n' task_002284_acbf44a1 task_004019_52b6d9d0 task_004205_b4f9a6a8 task_004783_a0ba89ed > results/replay/raw/k10-tasks.txt
python scripts/replay/import_simtrace.py results/replay/raw/tmax-k10/baseline/sim-trace.jsonl \
    --tasks results/replay/raw/k10-tasks.txt --label TMax-k10 --out results/replay/tmax-k10-none
python scripts/replay/import_simtrace.py results/replay/raw/tmax-k10/sequential/sim-trace.jsonl \
    --metrics results/replay/raw/tmax-k10/sequential/tvcache-metrics.jsonl \
    --tasks results/replay/raw/k10-tasks.txt --label TMax-k10-seq --out results/replay/tmax-k10-seq

# 2. validate against the live cache-ON runs (expect PASS)
python scripts/replay/check_vs_live.py results/replay/tmax8-seq    --preset tvcache_seq
python scripts/replay/check_vs_live.py results/replay/tmax8-desA   --preset design_a
python scripts/replay/check_vs_live.py results/replay/tmax-k10-seq --preset tvcache_seq

# 3. paired Table 2 + A1–A3 ablations, with costs calibrated on the live runs
python scripts/replay/simulate.py results/replay/tmax8-none    --ablations --profile tmax8-mac
python scripts/replay/simulate.py results/replay/tmax-k10-none --ablations --profile tmax8-mac

# 4. latency-regime diagnostic (N6)
python scripts/replay/latency_regime.py --profile tmax8-mac \
    --workload TMax-8=results/replay/tmax8-none --workload TMax-k10=results/replay/tmax-k10-none \
    --workload DeepSWE-A0=results/replay/A0 --cache-run results/replay/tmax8-desA \
    --metrics results/characterization/tmax-qwen38-27b-easy8-tvcache-seq-t100-xh/tvcache-metrics.jsonl \
    --out results/replay/regime

# 5. larger models (TA request): Terminal-Bench 2.0 trajectories, harnesses with parallel tool calls
CACHE_RUN=results/replay/tmax8-desA bash scripts/replay/run_tbench_replay.sh
```

Steps 1–2 come first. Once Table 1 and the live hit counts reproduce, the later numbers can be trusted.

## What the simulator models

Everything below mirrors `vendor/tvclient` and `parallel_tvcache/cache/tool_gateway.py`.

| Piece | Model |
| --- | --- |
| Cache key | tvclient `lookup_or_execute`: path = (state-changing calls before this one) + (this call). Read-only tools (`read grep find ls search`) are looked up but never extend the path. `stateless` preset: path = this call only. |
| Parallel turn | `arrival`: calls extend the path in the order they reach the cache, so siblings become each other's history (Exp B/C). Pi dispatches a turn's calls concurrently, so that order is a race: in TMax-8 it differs from the emitted order in 20 of 40 multi-call turns. Exp B/C presets therefore use `arrival="random"` (shuffled per turn, seeded, averaged over `--seeds`). `turn_set`: every call in a turn is keyed on the path *before* the turn; the turn's state-changing calls are then appended in sorted order, so the race no longer matters. |
| Outcomes | **hit** (entry ready) · **inflight** (another rollout is producing it; wait = Design A WAIT) · **miss** (execute). Whole-turn storage adds `turn_hit` / `turn_inflight`. |
| Replay debt | A hit on a state-changing call does not change the rollout's sandbox. The next miss replays the skipped calls first (tvclient `suffix_calls`), or restores a deeper snapshot if one exists. |
| Snapshots | tvclient adaptive policy: snapshot when executed time since the last snapshot (including docker-exec overhead) exceeds 2 × the rollout's fork-cost estimate. Each rollout fetches that estimate at its first miss: the 1 s seed until the task's first fork has been measured, so early rollouts snapshot after ~2 s of runtime. `--fork-cost` / `--restore-cost` (default 1 s; 20 s in the `tmax8-mac` profile). |
| Gateway locks | `global` = Exp B `_tv_lock`, held for every RPC including execution. `design_a` = Exp C: per-rollout lock for every call plus a per-task lock for state-changing calls, both held while the tool runs. `none` = proposed concurrent executor. |
| Errors | Calls whose result starts with `Failed to execute` (or `isError`) are never cached, as in tvclient. |
| Timeline | **Closed loop** (default). A trial's next turn starts when its previous turn finishes in the simulation, plus the recorded model-generation gap. With the cache off this reproduces the log exactly. The tools of one turn run concurrently (checked: 6 of 7 multi-call turns in the A0–A2 traces overlap), so turn wait = slowest call. |

### Presets

| Preset | Meaning |
| --- | --- |
| `none` | No cache (reference). |
| `tvcache_seq` | Exp B: stock tvclient path, arrival order, global gateway lock. |
| `design_a` | Exp C Design A: same keys, WAIT on in-flight read-only keys, per-rollout and per-task locks. |
| `parallel` | Proposed: turn-set keys, hybrid storage, normalized arguments, coalesce every in-flight duplicate, no gateway serialization. |
| `parallel_bashro` | `parallel` plus a conservative read-only bash classifier (`cat`, `ls`, `grep`, `git status` … don't extend the path). |
| `stateless` | Key = call only. Unsafe upper bound, used only to show how many hits statefulness costs and for the K1 correctness comparison. |

`--ablations` adds `A1:*` (storage), `A2:*` (argument canonicalization, arrival vs turn-set order) and `A3:*` (side-effect classifier, coalescing, snapshots), each varying one setting of `parallel`.

### Two baselines

Every cache configuration is reported against two references:

- **vs no cache.** Tools run inside the container, as in the cache-OFF run. This is the true end-to-end question: does adding the cache help?
- **vs same cache path, no reuse.** Same gateway, overhead, snapshots and locks, but every lookup misses (`no_reuse=True`). This isolates what reuse itself buys, and is the analogue of the live Table 2 metric (hits replaced by typical misses).

### Calibration (`--profile tmax8-mac`)

Fitted by simulating the cache-OFF TMax-8 trajectories through `tvcache_seq` / `design_a` and matching the live gateway timing distribution (median, mean, p90, share of calls > 5 s, total):

| | Live Exp B | Sim | Live Exp C | Sim |
| --- | ---: | ---: | ---: | ---: |
| median gateway time per call (s) | 0.28 | 0.35 | 0.38 | 0.47 |
| mean (s) | 5.6 | 3.5 | 5.4 | 4.7 |
| p90 (s) | 13.6 | 16.5 | 22.1 | 20.4 |
| calls > 5 s | 14% | 16% | 16% | 21% |
| total (s) | 1,444 | 964 | 1,365 | 1,305 |

Fit: per-call overhead o ≈ 0.25–0.35 s (docker exec from the Mac host + RPC; profile uses 0.3 s) and snapshot / restore ≈ 20 s each (`docker commit` / `docker cp` on Docker Desktop). The long calls in the live logs are these snapshots and the calls queued behind them on the gateway locks. Recalibrate for other machines.

### Validation (`check_vs_live.py`)

Which concurrent call reaches the gateway first is a sub-millisecond race that no log records, so per-call identity can't be matched exactly (per-call agreement 94–96%). The check that matters is the hit count under random arrival order:

| Live run | Live reuse | Simulated (mean, 90% range) | |
| --- | ---: | ---: | --- |
| TMax-8 Exp B (`tvcache_seq`) | 23 | 22.1 (19–24) | PASS |
| TMax-8 Exp C (`design_a`) | 24 | 22.9 (18–28) | PASS |
| TMax k=10 sequential (`tvcache_seq`) | 42 | 39.0 (36–42) | PASS |

Assuming emitted order instead overestimates by 30–40% (30 and 34 hits), which is why Exp B/C presets use random arrival.

### Assumptions to state in the report

1. **Cached results are correct**, so the agent would have made the same calls. K1 audits this.
2. **Timing does not change behavior.** Closed-loop replay shifts later requests, but cannot change *which* calls a faster rollout would make.
3. **Costs are calibrated, not measured per call.** The `tmax8-mac` profile is fitted on TMax-8 (table above). Fork and restore times can be checked directly in tvclient's `rollouts/*.log` (`[ENV]: Storing fork … fork took X seconds`); the per-call overhead `o` also comes from `latency_regime.py --cache-run`.
5. **Arrival order is modeled as random** for the Exp B/C presets (validated above).
4. **Public traces** have no timings. Their latencies are borrowed by command class from your runs, so their time saved is an estimate. Their hit rates are exact.

## Larger-model replay (TA request): Terminal-Bench 2.0 trajectories

`yoonholee/terminalbench-trajectories` holds 52,104 Terminal-Bench 2.0 trials scraped from the public leaderboard: 89 tasks, 26 harnesses, 49 models, typically 5 trials per (task, harness). Unlike OpenHands, several of its harnesses issue native parallel tool calls (Codex, Claude Code, Gemini CLI, Factory Droid), each with several models, so it gives both cross-trial reuse and a capability curve within one harness. Terminus-2 is skipped for replay: its "batches" are keystrokes typed one after another into a single terminal, not independent concurrent calls.

```bash
# NERSC login node (first run downloads the parquet files to $PSCRATCH/hf/terminalbench-trajectories)
module load python
pip install --user huggingface_hub pyarrow
unzip -o artifacts/tmax8-matched-traces-none-seq-desA.zip -d . && unzip -o artifacts/expA-traces-A0-A2.zip -d .
CACHE_RUN=results/replay/tmax8-desA bash scripts/replay/run_tbench_replay.sh
```

| Step | What happens | Output |
| --- | --- | --- |
| 0 | Extract our own runs under `jobs/` (TMax-8, DeepSWE A0–A2) and build the latency table | `results/replay/latency_table.json` |
| 1 | **Inspect** every harness: share of steps with >1 tool call (with and without planning/todo tools), tool names and how they map, trials per task, pass rate per model | `results/replay/tbench/inspect.md` |
| 2 | Import `AGENTS` (default `codex,claude-code,gemini-cli,Factory Droid`): one workload per (harness, model), tasks with ≥2 trials | `results/replay/tbench/<harness>__<model>/` |
| 3 | Capability curve: for every model, multi-call share and, per cache design, per-call hit rate, hit rate on multi-call turns and tool-wait saved | `results/replay/tbench/curve/curve.md`, `fig_capability_*.png` |
| 4 | Full replay + ablations for the strongest model of each harness; regime map next to our workloads | `…/<harness>__<model>/sim/report.md`, `results/replay/tbench/regime/` |

**Check `inspect.md` first.**
- **Multi-call share per harness.** If a harness shows ~0%, the scrape flattened its parallel calls; drop it from `AGENTS`.
- **The tool mapping.** Each harness names its tools differently. Names the importer doesn't recognize are treated as state-changing shell calls (safe but pessimistic). Fix them with a JSON file and re-run: `TOOL_MAP=my_map.json bash scripts/replay/run_tbench_replay.sh`, where the file maps `{"tool name": "shell|read|search|edit|write|skip"}`. `skip` is for planning/todo/subagent tools that never touch the sandbox.
- **Trials per task** per (harness, model): cross-trial reuse needs ≥2.

**How to report it** (separate table, labeled *simulated*):
- **Hit rates and parallelism are exact.** They depend only on the recorded calls.
- **Time saved is an estimate.** Per-call latencies are borrowed by command class from our runs; model time per turn is recovered from each trial's `duration_seconds`, so trial lengths match the real runs.
- **One output per step.** The dataset stores one `obs` per step, not per call, so correctness can't be checked here (K1 covers it on our live runs).
- **No setup phase.** Terminal-Bench environments come pre-built.

Variables: `AGENTS`, `MODELS` (model-name substrings), `TOOL_MAP`, `PROFILE`, `SEEDS`, `CACHE_DIR`, `FORCE=1`, `PY`.

### Earlier attempt: SWE-rebench / Qwen3-Coder-480B (superseded)

The 480B OpenHands trajectories contained **no** parallel turns (0 of 64,901 turns): OpenHands issues one tool call per step, so they only measure cross-attempt reuse. `scripts/replay/run_larger_model_replay.sh` is kept for reference (it also builds the re-batched counterfactual with `parallel_headroom.py`). To delete its downloaded and generated data: `bash scripts/replay/remove_swe_rebench_data.sh` (dry run), then `--yes`.

## Latency-regime diagnostic (N6)

`latency_regime.py` writes `regime.md`, `regime.json` and three figures. Its sections follow the plan:

1. **Latency of reused vs all calls**, by command class (`fig_latency_cdf.png`).
2. **h vs H.** Count hit rate vs time-weighted hit rate (no-cache latency of reused calls ÷ all calls). H is the most a free cache could save.
3. **Cache-path overhead o.** Median latency of cache-ON misses minus cache-OFF latency for the same command class, plus hit cost c from live hits.
4. **Tool time as a share of wall-clock time.** End-to-end saving ≤ tool share × tool-wait saving.
5. **Break-even.** Predicted saved = H − (o + h·c)/L; positive only when mean latency L > L\* = (o + h·c)/H. A call-level ledger lists where the time goes (avoided by reuse, in-flight waits, lock queueing, replay, snapshots, restores, path cost). The ledger is what explains any gap between the formula and the simulation.
6. **Slow live "hits"** from `tvcache-metrics.jsonl`, and whether another rollout's call was running at the same time. That pattern is consistent with waiting on the gateway lock (the Exp B 76 s outlier).
7. **Latency scaling.** Same trajectories, every tool latency × k, all costs fixed. Reports the k\* at which savings reach a target (`fig_scale_sweep.png`).
8. **Regime map.** Workloads placed by mean latency vs tool-wait saved under the proposed design, with the break-even curve (`fig_regime_map.png`).

## Results: TMax-8 and the k=10 wave (27B, `--profile tmax8-mac`)

Paired: the same cache-OFF trajectories through every design. Exp B/C rows are means over 20 arrival orders.

| | Per-call hit | Hit on multi-call turns | Tool-wait saved vs same path | Tool-wait saved vs no cache | End-to-end vs no cache |
| --- | ---: | ---: | ---: | ---: | ---: |
| **TMax-8** (40 trials) | | | | | |
| Exp B `tvcache_seq` | 10.6% | 23.2% | 12.8% | −2,631% | −12.8% |
| Exp C `design_a` | 10.6% | 23.2% | 12.6% | −2,587% | −12.6% |
| proposed `parallel` | 14.4% | 35.2% | 3.3% | −1,368% | −6.6% |
| `parallel_bashro` | 22.3% | 47.3% | 13.9% | −701% | −3.4% |
| `stateless` (unsafe bound) | 28.8% | — | 21.1% | −126% | — |
| **TMax k=10** (4 tasks × 10) | | | | | |
| Exp B `tvcache_seq` | 18.5% | 33.7% | −1.8% | −9,830% | −8.7% |
| proposed `parallel` | 22.9% | 46.7% | 1.0% | −4,749% | −4.2% |
| `parallel_bashro` | 29.9% | 58.7% | 13.7% | −1,738% | −1.5% |

What this says:

- **The parallel-aware design does what it should.** Keying a turn on the state before it removes the arrival race: on multi-call turns the hit rate goes from 23% to 35% (TMax-8) and from 34% to 47% (k=10). A read-only bash classifier adds another 12 points.
- **Against the same cache path, reuse saves 3–14%.** That's consistent with the live +0.5% / −5.2%, given that the live metric is noisy across runs.
- **Against running tools in the container, every cache configuration loses badly on TMax.** The no-cache TMax-8 run spends 39 s on tools in total (median call 0.041 s). The cache path adds ~0.3–0.6 s per call, 20 s per snapshot, and lock queueing behind those snapshots. The ledger in `regime.md` puts it at about 1.4 s avoided by reuse against ~2,100 s of overhead.
- **And tools are 0.5% of wall-clock time on TMax-8** (model generation with thinking is 99.5%), so even a perfect free cache could save at most 0.5% end to end. This, not the hit rate, is why TMax shows no gain: it sits deep in the overhead-dominated regime (break-even mean latency L\* ≈ 17 s vs actual 0.14 s).
- **The 76 s Exp B "hit"** was queued on the global gateway lock behind a snapshot. Five other rollouts' calls finished within a second of it.

## Earlier check on the Exp A traces (A0–A2, 9B)

End-to-end check from the artifact pack, run before calibration (fork and restore 1 s, overhead 0).

- **Extraction reproduces the A0 numbers:** 50 sessions, 199 turns, 149 calls, 0/199 parallel turns.
- **Hits are rare on 9B:** 4% per call under any stateful design vs 9.4% for the unsafe stateless key. The model rarely repeats a setup command exactly, so statefulness costs about half the hits.
- **The current gateway locks dominate on DeepSWE.** With five concurrent rollouts, holding the lock while a 30–120 s clone or install runs makes `tvcache_seq` / `design_a` lose 170–320% tool-wait in simulation (A2b, A0, A1). The same trajectories without gateway serialization (`parallel`) land between −7% and +1%. This is a model prediction; confirm it on a live cache-ON run before reporting it.
- **Coalescing matters when trials start together:** turning it off (`A3:no_coalesce`) drops A0 reuse from 4.0% to 1.3%.
- **Concurrent vs sequential trials:** when trials of a task run one after another (`--schedule sequential`), every stateful design saves about 1.5% on A0, because the setup work has already finished by the time the next trial asks for it.
