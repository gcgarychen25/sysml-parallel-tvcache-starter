# Docs Index

Root [`README.md`](../README.md) is the grader entrypoint. The final poster is exported separately from the team Google Drive.

| Document | Role |
| --- | --- |
| [`design_writeup.md`](design_writeup.md) | Storage/lookup design comparison, Design A justification, and documented raw log schema |
| [`workload_characterization_report.md`](workload_characterization_report.md) | Full Exp A/B/C + OSWorld cell log |
| [`replay_simulator.md`](replay_simulator.md) | Calibrated trace-driven TVCache & WildClawBench replay simulator (`parallel_tvcache/replay_sim/`) |
| [`poster_fig4_fig5_update.md`](poster_fig4_fig5_update.md) | Fair-comparison ablation ladder, stored vs. in-flight split, and bootstrap CIs for poster Figs. 4–5 |
| [`replay_analysis.md`](replay_analysis.md) | First-turn reuse, rollout-count scaling, and history-key safety analysis (`parallel_tvcache/replay/`) |
| [`parallel_prompt_stress_report.md`](parallel_prompt_stress_report.md) | Forced Multitool emission stress tests (separate from natural Exp A) |
| [`project_assignment.pdf`](project_assignment.pdf) | Course project assignment handout |
| [`figures/`](figures/) | README summary charts + replay analysis figures |

### Figures in `figures/`

| File | Shows |
| --- | --- |
| `fig_parallel_turn_fraction.png` | Exp A natural parallel-turn fraction (DeepSWE A3 vs. TMax T2) |
| `fig_tmax_hit_rates.png` | TMax-8 call hit, turn hit, and wait saved (No cache / Sequential / Parallel) |
| `fig_osworld_hit_saved.png` | OSWorld-8 call hit % and tool-wait saved % (`session.step` RPC) |
| `fig_reuse_by_turn.png` | Replay: reuse concentrated in first tool turn |
| `fig_reuse_vs_rollouts.png` | Replay: first-turn reuse scaling with concurrent rollouts *k* |
| `fig_reuse_safety.png` | Replay: stateful history-keyed vs. unsafe history-free cache |

Runner docs: [`scripts/osworld_tvcache/README.md`](../scripts/osworld_tvcache/README.md) · [`scripts/terminal_bench/README.md`](../scripts/terminal_bench/README.md) · [`variants/tmax-easy/README.md`](../variants/tmax-easy/README.md)
