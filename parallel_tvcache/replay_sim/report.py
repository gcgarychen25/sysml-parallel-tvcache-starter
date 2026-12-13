"""Markdown tables for replay results (paired Table 2, splits, sources, straggler gap)."""

from __future__ import annotations

from typing import Any


def pct(x: float | None, digits: int = 1) -> str:
    return "—" if x is None else f"{100 * x:.{digits}f}%"


def num(x: float | None, digits: int = 1) -> str:
    return "—" if x is None else f"{x:,.{digits}f}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" if i == 0 else "---:" for i in range(len(header))) + " |"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def characterization_md(ch: dict[str, Any]) -> str:
    cdf = " · ".join(f"≤{r['calls_per_turn']}: {r['cdf']:.2f}" for r in ch["cdf"])
    rows = [["All tools", f"{pct(ch['parallel_turn_fraction'])} ({ch['turns_gt1']}/{ch['turns']})", cdf]]
    for tool, d in ch["by_tool"].items():
        rows.append([f"`{tool}`", f"{pct(d['fraction'])} ({d['turns_with_gt1']}/{ch['turns']})", ""])
    return _table(["Tool", "Turns with >1 call", "Calls-per-turn CDF"], rows)


def table2_md(summaries: dict[str, dict[str, Any]]) -> str:
    rows = []
    for name, s in summaries.items():
        mc = s.get("multi_call") or {}
        rows.append([
            f"`{name}`" + (f" (mean of {s['seeds']} arrival orders)" if s.get("seeds") else ""),
            pct(s["per_call_hit_rate"]),
            pct(s["per_turn_hit_rate"]),
            pct(s["per_turn_full_hit_rate"]),
            pct(mc.get("per_call_hit_rate")),
            pct(s["time_weighted_hit_rate"]),
            pct(s["tool_wait_saved_rate"]),
            pct(s.get("tool_wait_saved_vs_path_rate")),
            pct(s.get("e2e_saved_rate")),
            num(s["replay_debt_s"]),
            num(s["lock_wait_s"]),
            str(s["snapshots"]),
        ])
    return _table(
        ["Config", "Per-call hit", "Per-turn hit (≥1)", "Per-turn full hit", "Hit on multi-call turns",
         "Time-weighted hit H", "Tool-wait saved vs no cache", "Saved vs same cache path, no reuse", "End-to-end saved vs no cache",
         "Replay debt (s)", "Lock wait (s)", "Snapshots"],
        rows,
    )


def passfail_md(summaries: dict[str, dict[str, Any]]) -> str:
    rows = []
    for name, s in summaries.items():
        for label, sub in (s.get("by_outcome_passed") or {}).items():
            rows.append([f"`{name}`", label, str(sub["calls"]), pct(sub["per_call_hit_rate"]),
                         pct(sub["time_weighted_hit_rate"]), pct(sub["tool_wait_saved_rate"])])
    return _table(["Config", "Attempts", "Calls", "Per-call hit", "Time-weighted hit", "Tool-wait saved"], rows) if rows else "_No reward labels._"


def sources_md(summaries: dict[str, dict[str, Any]]) -> str:
    keys = ["cross_trial_setup", "cross_trial_work", "within_trial", "within_turn", "unknown"]
    rows = []
    for name, s in summaries.items():
        hs = s.get("hit_sources") or {}
        tot = sum(hs.values())
        if not tot:
            continue
        rows.append([f"`{name}`", str(tot)] + [f"{hs.get(k, 0)} ({pct(hs.get(k, 0) / tot, 0)})" for k in keys])
    return _table(["Config", "Reused calls", "Cross-trial, setup", "Cross-trial, work", "Within trial", "Within turn", "Unknown"], rows) if rows else "_No reuse._"


def straggler_md(summaries: dict[str, dict[str, Any]]) -> str:
    rows = []
    for name, s in summaries.items():
        g = s["straggler"]
        rows.append([f"`{name}`", pct(s["per_call_hit_rate"]), pct(s["per_turn_full_hit_rate"]), pct(s["tool_wait_saved_rate"]),
                     str(g["full_turns"]), num(g["full_saved_s"]), str(g["partial_turns"]), pct(g["partial_saved_rate"]),
                     "—" if g["slowest_miss_over_turn_wait_median"] is None else f"{g['slowest_miss_over_turn_wait_median']:.2f}"])
    return _table(["Config", "Per-call hit", "Per-turn full hit", "Tool-wait saved", "Full-hit turns", "Saved on full-hit turns (s)",
                   "Partial-hit turns", "Saved on partial turns", "Median slowest miss / turn wait"], rows)


def render(meta: dict[str, Any], summaries: dict[str, dict[str, Any]], characterization: dict[str, Any] | None,
           loops: dict[str, Any] | None) -> str:
    parts = [f"# Replay report — {meta.get('label', '')}", ""]
    parts.append(
        f"Input: `{meta.get('calls')}` · {meta.get('n_calls')} calls · {meta.get('n_trials')} trials · "
        f"{meta.get('n_tasks')} tasks · schedule `{meta.get('schedule')}` · latency scale {meta.get('latency_scale')} · "
        f"cost profile `{meta.get('profile', 'default')}`"
    )
    parts.append("")
    if meta.get("synthetic_timing"):
        parts.append("> **Simulated workload.** These trajectories come from a public dataset with no tool timings. "
                     "Each call's latency is borrowed from our own runs by command class, so hit rates are exact "
                     "but every time-saved number is an estimate.")
        parts.append("")
    parts.append("Replay is closed-loop: each trial's next turn starts after its previous turn finishes in the "
                 "simulation plus the recorded model-generation gap. Tool-wait saved is paired: the same turns "
                 "with and without the cache.")
    if characterization:
        parts += ["", "## Workload characterization (check against Table 1)", "", characterization_md(characterization)]
    parts += ["", "## Cache comparison (paired Table 2)", "",
              "Two baselines. *vs no cache*: tools run inside the container, as in the cache-OFF run. "
              "*vs same cache path, no reuse*: the same gateway, overhead, snapshots and locks but every lookup "
              "misses — the analogue of the live Table 2 metric, isolating what reuse itself buys.", "",
              table2_md(summaries)]
    parts += ["", "## Straggler gap (N1)", "", straggler_md(summaries)]
    parts += ["", "## Where hits come from (N2)", "", sources_md(summaries)]
    parts += ["", "## Passing vs failing attempts (N3)", "", passfail_md(summaries)]
    if loops:
        parts += ["", f"Retry loops (same call ≥3× in one trial): {loops['trials_with_loop']}/{loops['trials']} trials, "
                      f"{pct(loops['fraction_calls_in_loops'])} of calls."]
    cfgs = meta.get("configs") or {}
    if cfgs:
        parts += ["", "## Configurations", ""]
        for name, c in cfgs.items():
            parts.append(f"- `{name}`: " + ", ".join(f"{k}={v}" for k, v in c.items() if k != "name"))
    return "\n".join(parts) + "\n"
