# Fig. 4 / Fig. 5 update (TA fairness comment)

The TA flagged Fig. 4 (simulated replay, TVCache vs ours) as possibly unfair. Checking the simulator showed:

- **Both systems run on the same schedule.** Each task's runs start together for both. The 8.0× tool wait for TVCache in Fig. 5 comes from the **global gateway lock** in the `tvcache_seq` preset (Exp B), not from running rollouts one after another.
- **`tvcache_seq` and `parallel` differ in five ways at once:** lock (global vs none), keys (arrival order vs turn-set), storage (per call vs hybrid), argument normalization, and in-flight joins (none vs all). The old figures credited all of that to "parallel caching".
- **Our hit count includes in-flight joins, and TVCache can't get those.** The old Fig. 4 didn't separate them out.
- **On the local TMax-8 traces, TVCache without the lock waits exactly as long as ours** (14.65× vs 14.68× of no cache). Ours reuses more calls than that no-lock TVCache (14.4% vs 9.5%) but saves no time, because hits are a tiny share of tool time. If WildClaw looks the same, Fig. 5's "2.0× less waiting" comes from removing the lock, not from the parallel design.

## What changed in the code

`scripts/replay/poster_experiments.py`
- Two new systems, each changing one thing: `tvcache_nolock` (TVCache keys, no gateway lock) and `parallel_nocoalesce` (ours without in-flight joins). They get main, free-path and reuse-off runs, but no latency sweep. Turn them off with `--no-fair`.
- Every run saves `stored_hit_rate` and `inflight_hit_rate`. Every main run also saves per-task counts (`per_task`), which the CIs need.

`scripts/replay/poster_final.py`
- **Fig. 4 (`fig_reuse`)**: ours is split into stored hits (solid) and in-flight joins (hatched). Whiskers are 95% task-bootstrap CIs. New panel (c) shows the paired difference, ours − TVCache, in percentage points. Each slice label shows `tasks · runs · calls`. Each panel states its own x-axis range, so the zoomed right panel is labeled. The pooled row is labeled "(pooled)", and a footnote says it weighs slices by calls.
- **Fig. 5 (`fig_latency`)**: a ladder, No cache → TVCache → TVCache, no lock → Ours, no joins → Ours, with CIs. The "2.0× less waiting" arrow is gone. A footnote is generated from the data: whether every cache is slower than no cache, and how much of the gap is the lock.
- `fig4_fig5_numbers.md`: every number on both figures with CIs, for the poster text.
- `--baseline tvcache_nolock` compares ours to TVCache with the same executor instead of TVCache as deployed.
- An old `data.json` still works. You get point estimates only, and the figures say so. (Local output directories under `results/` are gitignored and not committed to the repository.)

## Re-run (where the WildClaw slice dirs live, e.g. NERSC)

```bash
python scripts/replay/poster_experiments.py results/replay/wildclaw-*/ --out results/replay/poster_v5 --jobs 16
python scripts/replay/poster_final.py results/replay/poster_v5/data.json
# → results/replay/poster_v5/fig_reuse.{pdf,png}, fig_latency.{pdf,png}, fig4_fig5_numbers.md
```

Or copy the `results/replay/wildclaw-*/` dirs (`calls.jsonl` and `sessions.jsonl`) to the Mac and run the same commands there. The TMax-8 smoke test takes about 3 s, and the WildClaw run takes a few minutes with 16 workers.

## Poster text to replace (fill `[...]` from `fig4_fig5_numbers.md`)

**Fig. 4 caption**
> Fig. 4. Reuse opportunity in public WildClawBench trajectories (simulated replay, not a live run). Both caches replay the same trajectories, and each task's runs start together. Hatched: in-flight joins. Whiskers: 95% task-bootstrap CI. (c): paired difference. Panels use different x-axis ranges.

**Fig. 5 caption**
> Fig. 5. Tool waiting time vs. no cache in replay. Each bar changes one thing from the bar to its left.

**Key findings: replace the two replay bullets**
> - **On replayed public traces, our cache reuses slightly more tool calls than TVCache:** [3.7]% vs [3.1]% (+[0.6] pp, 95% CI [..]). [..] pp of that comes from in-flight joins. Full-turn reuse is a tie within the CI on [N] of 8 slices.
> - **In replay, every cache waits longer than no cache** (TVCache [8.0]×, ours [3.9]×). Most of the gap between them comes from removing TVCache's gateway lock ([8.0]× → [..]×), not from reuse. That matches Table 1: on live TMax, Sequential had the higher hit rate.

**Limitations: add**
> - Replay uses fixed traces, so it can't show rollouts changing course because of the cache. Treat Fig. 4 as an estimate of reuse opportunity, not of live performance.
