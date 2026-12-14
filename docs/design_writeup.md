# Parallel Tool-Value Cache — Design Writeup & Raw Log Schema

This document addresses the architecture, storage, lookup, correctness, and raw-log deliverables for the CS 5470 Parallel Tool-Value Caching project.

---

## 1. Problem Statement

During agentic RL post-training (e.g., GRPO) and pass@k evaluation, multiple concurrent rollouts solve the same task from an identical initial environment. Stock TVCache (`tvcache-rust` + `tvclient`) assumes **one tool call per turn**, serializes lookups through a single-call trajectory prefix, and cannot share in-flight executions across concurrent rollouts.

When an agent emits a parallel batch of tool calls `[c_1, c_2, ..., c_m]` in one assistant turn:
1. A sequential cache either misses sibling calls due to non-deterministic arrival order or serializes them behind a global lock.
2. Partial hits still stall at the **turn barrier** waiting for the slowest uncached miss — so per-call hit rate overstates actual latency saved.
3. Concurrent rollouts starting from the same container often emit identical expensive calls at the same time; without in-flight coalescing, every rollout executes the miss redundantly.

---

## 2. Storage Design Comparison

We evaluated three storage granularities for parallel tool turns:

| Dimension | Option 1: Per-Call Independent Storage | Option 2: Whole-Turn Entry | Option 3: Hybrid (Per-Call + Turn-Set Keys) |
| --- | --- | --- | --- |
| **Cache key** | `(task_id, hash(prior mutating calls), call_name, canonical_args)` | `(task_id, hash(prior mutating calls), canonical_sorted_turn_calls)` | Turn-level index for full-turn fast path + per-call entries keyed on pre-turn state |
| **Partial hits** | Supported natively: only misses execute | Not supported: any 1-call diff misses the whole turn | Supported: full-turn hit skips per-call lookup; partial miss falls back to per-call |
| **Within-turn duplicates** | Deduplicated automatically via shared key / in-flight map | Stored verbatim inside turn entry | Deduplicated via shared per-call key / in-flight map |
| **Call-ID & order handling** | Call ID stripped from key; rebound to caller's `call_id` in original batch order at turn barrier | Call IDs stripped from canonical set; rebound positionally to caller's requested order | Same: strip `call_id` from key, rebind and reorder at turn barrier |
| **Side effects & mutation** | Read-only calls omit prior reads from prefix and run in parallel; mutating calls extend prefix and serialize | Any mutating call in a turn imposes ordering constraints across siblings | Pre-turn state keys all read-only calls; mutating calls append canonically (or serialize) |
| **Implementation complexity** | Low — works directly on stock `tvcache-rust` `find`/`insert` | Medium — requires batch-set schema in cache server | High — requires server-side batch RPC + dual-index eviction |
| **Where evaluated** | **Shipped live** as **Design A** (`tool_gateway.py`, `tvcache_session.py`, `prototype.py`) | Simulated in `parallel_tvcache/replay_sim/` (`A1:whole_turn`) | Simulated in `parallel_tvcache/replay_sim/` (`parallel`, `parallel_bashro`) |

### Justification of Chosen Design (Design A + Replay Ablations)

We shipped **Option 1 with in-flight coalescing (Design A)** on the live path (`parallel_tvcache/cache/tool_gateway.py`, `parallel_tvcache/cache/inflight.py`, `parallel_tvcache/cua/tvcache_session.py`) and evaluated **Options 2 and 3** offline in our calibrated trace-replay simulator (`parallel_tvcache/replay_sim/`):

1. **Partial reuse dominates over exact whole-turn matches.** Across coding and desktop rollouts, agents rarely emit the exact same multi-call set in the exact same order, whereas individual read/explore calls repeat frequently across concurrent rollouts. Whole-turn storage sacrifices all partial-turn reuse.
2. **Stock `tvcache-rust` compatibility.** Design A keeps durable storage inside unmodified `tvcache-rust` (`find`/`insert` on trajectory prefixes) and adds an asynchronous `InflightCoordinator` (`HIT` / `WAIT` / `EXECUTE`) in the host gateway.
3. **Safety requires stateful history in the key.** Trace replay on DeepSWE (`docs/replay_analysis.md`) proves that dropping prior mutating history from the key increases raw hits from 13 to 404, but **51 of 404 (13%) return wrong content** (another rollout's modified files, build errors, or test outputs). Including prior mutating calls keeps wrong-content hits at **0%**.
4. **Why turn-set keying matters in simulation.** In `docs/replay_simulator.md`, keying every call in a parallel turn on the *pre-turn* mutating prefix (rather than arrival order) eliminates intra-turn arrival races and lifts multi-call hit rate on TMax-8 from 23.2% to 35.2% (and 47.3% with a conservative read-only `bash` classifier).

---

## 3. Lookup, Partial Hits, and Concurrency Protocol

For each incoming tool call (or parallel batch) in a rollout:

1. **Key construction (`_cache_path` / `ParallelCache._key`):**
   - Strip volatile `call_id` and non-semantic metadata.
   - Read-only calls (`read`, `grep`, `find`, `ls`, `search`) key on `(task_id, prior_mutating_calls, current_call)` and do **not** extend the mutating prefix.
   - State-mutating calls (`write`, `edit`, `bash`) acquire a per-task mutation lock (`_mutate_lock(task_id)`), execute/lookup against `tvcache-rust`, and append to the rollout's mutating prefix (updating sandbox snapshot / replay-debt state in `tvclient`).
   - In the standalone parallel batch prototype (`parallel_tvcache/cache/prototype.py`), any batch containing a mutating call or lacking an explicit `state_id` safely bypasses caching entirely.
2. **Three-way lookup classification (`HIT` / `WAIT` / `EXECUTE`):**
   - **Durable `HIT`**: Key already exists in `tvcache-rust` (or shared CUA store). Return immediately (~1 ms) without touching the sandbox.
   - **In-flight `WAIT` (coalescing)**: Another rollout (or duplicate call in the same batch) is already executing the identical key. `InflightCoordinator.claim(key)` returns `(leader=False, future)`; the caller awaits the shared `Future` and records `source="inflight"`. Only **one** owner executes the backend tool.
   - **`EXECUTE` (`miss`)**: Caller becomes the leader (`leader=True`), executes the tool in its container/desktop, stores the result durably on success, and resolves the shared `Future` for all waiting joiners. Exceptions/errors are **never** cached and propagate cleanly to waiters via `InflightCoordinator.fail()`.
3. **Turn barrier, call-ID remapping, and ordering:**
   - Within a parallel batch, misses execute concurrently (`asyncio.gather`), while hits return immediately.
   - The batch waits at the turn barrier until the slowest miss or `WAIT` completes.
   - Each `ToolResult` is explicitly rebound to the caller's original `call_id` and returned in the exact emission order `[c_1, ..., c_m]` expected by the model API.
   - Verified by unit tests in `tests/test_prototype.py` (partial hits, call-ID remapping, ordering, within- and cross-batch in-flight deduplication, mutation invalidation, failure non-caching) and `tests/test_tvcache_design_a.py` (gateway `HIT`/`WAIT`/`EXECUTE`, owner failure propagation, path prefix omission of prior reads).

---

## 4. Metrics: Why Per-Call Hit Rate Alone Overstates Savings

We report four complementary metrics:
- **Per-call hit rate (call reuse):** `(durable_hits + inflight_joins) / total_calls`.
- **Per-turn hit rate (turn reuse):** fraction of tool-calling turns with `>= 1` reused call; simulated replay additionally tracks **full-turn hit rate** (turns where *every* call in the batch hits).
- **Tool-wait time saved:** estimated backend execution time avoided vs. a no-cache counterfactual. Because a partial hit still waits on its slowest uncached miss (the turn barrier), a turn with 2 hits and 1 slow miss has 66.7% per-call hit rate but can save ~0% turn wait.
- **Task accuracy (`pass@1`, `pass@5`):** verifier pass rates confirming cache reuse preserves correctness.

---

## 5. Documented Raw Log Schema

Our archived and live logs capture every requested tool-call, turn, timing, and cache-outcome field:

### 5.1 Gateway Event Log (`tvcache-metrics.jsonl`)

Written append-only by `parallel_tvcache/cache/metrics.py` (archived in `artifacts/tmax8-matched-traces-none-seq-desA.zip` under `results/characterization/<prefix>/tvcache-metrics.jsonl`):

| Field | Type | Description |
| --- | --- | --- |
| `ts` | `float` | Unix epoch timestamp (seconds) |
| `event` | `str` | `"tool"`, `"tool_error"`, or `"warmup"` (warmups excluded from hit/wait counts) |
| `task_id` | `str` | Benchmark task identifier (e.g., `task_004783_a0ba89ed`) |
| `rollout_id` | `str` | Unique rollout/attempt identifier |
| `tool` | `str` | Tool name (`read`, `bash`, `edit`, `write`) |
| `source` | `str` | Cache outcome: `"hit"`, `"inflight"` (Design A WAIT), `"miss"`, or `"bypass"` |
| `elapsed_s` | `float` | Wall-clock tool-wait duration in seconds |
| `mutates` | `bool` | Whether the call is classified as state-mutating |
| `design` | `str` | Active cache mode (`"sequential"` or `"A"`) |

### 5.2 Per-Attempt Agent Session Trace (`jobs/.../agent/pi/sessions/*.jsonl`)

Archived in `artifacts/expA-traces-A0-A2.zip` and `artifacts/tmax8-matched-traces-none-seq-desA.zip`. Each JSONL line is a Pi session event containing full arguments, call IDs, turn boundaries, and per-call TVCache annotations:

| Assignment Field | Location in Pi Session JSONL / Replay Export (`sim-trace.jsonl`) |
| --- | --- |
| **tool name** | `message.content[].name` (assistant `toolCall` block) / `tool` in `tvcache-metrics.jsonl` |
| **arguments** | `message.content[].arguments` (JSON object) / `args` in `sim-trace.jsonl` |
| **call ID** | `message.content[].id` (assistant `toolCall`) and `message.toolCallId` (`toolResult`) |
| **turn ID** | Assistant message turn index (`turn` in `sim-trace.jsonl`, parsed by `parallel_tvcache/measurement/trace.py`) |
| **hit/miss status** | `message.details.tvcache.source` (`hit` / `inflight` / `miss` / `bypass`) + `source` in `tvcache-metrics.jsonl` |
| **timing** | `message.timestamp` delta, `message.details.tvcache.elapsed_s`, and `elapsed_s` in `tvcache-metrics.jsonl` |
| **attempt** | Trial directory suffix / `rollout_id` / `trial_name` |
| **task** | Job directory task suffix / `task_id` |

### 5.3 OSWorld CUA Step Log (`tvcache-steps.jsonl`)

Written by `parallel_tvcache/cua/tvcache_session.py` (`StepTimingStats.write_jsonl`) with fields: `task_id`, `rollout_id`, `step_index`, `commands`, `mode`, `outcome` (`hit` / `inflight` / `miss` / `bypass`), `rpc_seconds`, `backend_rpc_seconds`, and canonical `key`.

### 5.4 Terminal-Bench Multi-Epoch MLX-GRPO Logs (`mlx-grpo-13x8x10-fix-logs.zip`)

Written by `terminal_bench_grpo/mlx/` (`grpo_steps.json`, `trajectories.jsonl`, `train.log`), recording per-epoch per-task `rewards`, `advantages`, `commands`, `tcg` digest, and cumulative `cache` counters (`n_miss`, `n_hit`, `n_inflight`, `saved_tool_s`, `inflight_wait_s`, `matched_producer_command_s`, `total_tool_s`).
