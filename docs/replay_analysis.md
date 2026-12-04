# Where does Design A's reuse come from? (trace-replay analysis)

Troy Wu · 2026-12-04 · code: `parallel_tvcache/replay/` · figures: `scripts/plot_replay_analysis.py`

## Method

We replay recorded **no-cache** Pi sessions through a simulated Design A cache.
Each task's rollouts are replayed in their recorded start-time order against one
shared cache, so a call is a **hit** if an earlier rollout already finished the
same call with the same state-changing history, a **WAIT** if another rollout is
running it right now, and a **miss** otherwise. "Reused" = hit or WAIT.
No GPU time is needed, and any dataset's traces can be screened the same way.

Data so far: DeepSWE setup-variant traces from Exp A, 10 tasks × 5 rollouts each.
**Short runs** = A0 (8-turn cap, 149 calls); **long runs** = A1 (100-turn cap, 4,947 calls).

## Findings

**1. Reuse happens almost only in the first tool turn.**
Design A reuses 12% (short) and 20% (long) of first-turn calls, 4% and 2% in turns
2-3 of the long runs, and **0% from turn 4 on**. Every rollout starts from the same
container, so first calls repeat; after that the rollouts diverge and nothing matches.
→ `fig_reuse_by_turn.png`

**2. First-turn reuse grows steadily with the number of concurrent rollouts.**
Subsampling k of the 5 recorded rollouts per task: first-turn reuse rises from
5-6% at k=2 to 12-20% at k=5, with no sign of levelling off. RL training commonly
runs larger groups per prompt (e.g. 8-16), so the shared first turn is reused more
the bigger the group. (We only measure k ≤ 5; larger k is not extrapolated.)
→ `fig_reuse_vs_rollouts.png`

**3. Keeping history in the key is what keeps reuse correct.**
An unsafe cache that ignores history would reuse 404 calls instead of 13 on the long
runs, but **51 of them (13%) would show the agent wrong content**: another rollout's
version of a file, its build errors or its test output. Design A's reused outputs
were all correct; 3 differed only in install/clone progress logs.
→ `fig_reuse_safety.png`

## What it means

Design A pays off where many rollouts share the **same start state and a large
first-turn fan-out**: lots of independent reads/searches up front, many concurrent
rollouts, short or similar trajectories. Long, divergent DeepSWE trajectories give
it little to reuse after turn 1. Better models and tasks with heavier upfront
exploration should benefit more, which is what the Terminal-Bench and larger-model
runs can test.

## Caveats

- Replay uses recorded timing; a faster cached rollout would shift the interleaving.
- These DeepSWE traces have almost no parallel turns (≤0.3%), so they show *where*
  reuse comes from, not the benefit of A's parallel handling specifically.
- "Wrong content" is detected by comparing the cached output with the output the
  rollout really got, ignoring numbers/hashes and setup/install logs.

## Reproduce

    unzip -oq artifacts/expA-traces-A0-A2.zip
    python -m parallel_tvcache.replay.analysis jobs \
        --prefix char-setup-10t-k5 --prefix char-setup-10t-ctx256k-t100 --json analysis.json
    python scripts/plot_replay_analysis.py analysis.json --out figures \
        --label char-setup-10t-k5="DeepSWE, short runs (8 turns)" \
        --label char-setup-10t-ctx256k-t100="DeepSWE, long runs (100 turns)" \
        --safety-dataset char-setup-10t-ctx256k-t100
    # screen a new dataset (one row per job prefix):
    python -m parallel_tvcache.replay.screen jobs --prefixes <prefix1>,<prefix2>

## Poster text (short)

> **Where does the reuse come from?** Replaying our DeepSWE traces shows that Design A's
> reuse is concentrated in each rollout's **first tool turn** (12-20% of calls reused),
> and drops to zero after turn 3 as rollouts diverge. First-turn reuse **grows with the
> number of concurrent rollouts** (6% → 20% from 2 to 5 rollouts). Keeping history in the
> cache key is essential: ignoring it would reuse 30× more calls, but 13% of them would
> return another rollout's file or build output. **Takeaway:** Design A helps most on
> workloads with a shared start state, a large first-turn fan-out, and many rollouts per
> task.
