"""Table-2 style metrics from a :class:`SimResult`, paired against the no-cache timeline.

Definitions (match ``parallel_tvcache.cache.metrics`` where they overlap):

* per-call hit rate      = reused calls / calls; reuse = hit + inflight (Design A WAIT counts)
* per-turn hit rate      = tool turns with >=1 reused call / tool turns (README Table 2 definition)
* per-turn full-hit rate = tool turns where *every* call was reused
* tool-wait saved        = 1 - sum(turn wait with cache) / sum(turn wait without cache),
                           turn wait = slowest call in the turn (Pi runs a turn's calls concurrently)
* time-weighted hit rate = no-cache latency of reused calls / no-cache latency of all calls
                           (the most tool time a cache with free hits could save, per call)
"""

from __future__ import annotations

import collections
import statistics
from typing import Any, Iterable

from parallel_tvcache.replay_sim.simulate import OUTCOME_REUSE, SimResult


def _rate(a: float, b: float) -> float | None:
    return a / b if b else None


def _core(calls: list[dict[str, Any]], turns: list[dict[str, Any]]) -> dict[str, Any]:
    n_calls = len(calls)
    reused = [c for c in calls if c["outcome"] in OUTCOME_REUSE]
    outcomes = collections.Counter(c["outcome"] for c in calls)
    tool_turns = [t for t in turns if t["n_calls"] > 0]
    wait_none = sum(t["wait_none"] for t in tool_turns)
    wait = sum(t["wait"] for t in tool_turns)
    lat_all = sum(c["lat_none"] for c in calls)
    lat_reused = sum(c["lat_none"] for c in reused)
    return {
        "calls": n_calls,
        "reused_calls": len(reused),
        "outcomes": dict(outcomes),
        "per_call_hit_rate": _rate(len(reused), n_calls),
        "tool_turns": len(tool_turns),
        "per_turn_hit_rate": _rate(sum(1 for t in tool_turns if t["n_reuse"] > 0), len(tool_turns)),
        "per_turn_full_hit_rate": _rate(sum(1 for t in tool_turns if t["full_reuse"]), len(tool_turns)),
        "partial_turn_rate": _rate(sum(1 for t in tool_turns if t["partial_reuse"]), len(tool_turns)),
        "time_weighted_hit_rate": _rate(lat_reused, lat_all),
        "tool_wait_none_s": wait_none,
        "tool_wait_s": wait,
        "tool_wait_saved_s": wait_none - wait,
        "tool_wait_saved_rate": _rate(wait_none - wait, wait_none),
        "mean_call_latency_none_s": _rate(lat_all, n_calls),
        "replay_debt_s": sum(c.get("replay_s", 0.0) for c in calls),
        "lock_wait_s": sum(c.get("lock_wait", 0.0) for c in calls),
        "restores": sum(c.get("restored", 0) for c in calls),
        "snapshots": sum(c.get("forked", 0) for c in calls),
    }


def summarize(result: SimResult, sessions: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    calls, turns = result.calls, result.turns
    out: dict[str, Any] = {"config": result.config.name}
    out.update(_core(calls, turns))

    # Multi-call turns only: the only place parallel-aware designs can differ.
    multi_turn_ids = {(t["task"], t["trial"], t["turn"]) for t in turns if t["n_calls"] > 1}
    mc = [c for c in calls if (c["task"], c["trial"], c["turn"]) in multi_turn_ids]
    mt = [t for t in turns if (t["task"], t["trial"], t["turn"]) in multi_turn_ids]
    out["multi_call"] = _core(mc, mt) if mt else None

    # End-to-end share: add model generation time of the same trials.
    if sessions:
        trials = {(t["task"], t["trial"]) for t in turns}
        llm = sum(s.get("llm_s") or 0.0 for s in sessions if (s["task"], s["trial"]) in trials)
        denom = out["tool_wait_none_s"] + llm
        out["llm_s"] = llm
        out["tool_share_of_wall"] = _rate(out["tool_wait_none_s"], denom)
        out["e2e_saved_rate"] = _rate(out["tool_wait_saved_s"], denom)

    out["straggler"] = straggler(turns)
    out["hit_sources"] = hit_sources(calls)
    out["by_outcome_passed"] = {
        label: _core([c for c in calls if c.get("passed") is val], [t for t in turns if t.get("passed") is val])
        for label, val in (("passed", True), ("failed", False))
        if any(t.get("passed") is val for t in turns)
    }
    return out


def straggler(turns: list[dict[str, Any]]) -> dict[str, Any]:
    """How much partial-hit turns save: they still wait on their slowest miss."""
    partial = [t for t in turns if t["partial_reuse"]]
    full = [t for t in turns if t["full_reuse"]]
    ratios = [t["slowest_miss_lat"] / t["wait_none"] for t in partial if t["wait_none"] > 0]
    return {
        "partial_turns": len(partial),
        "full_turns": len(full),
        "partial_saved_s": sum(t["wait_none"] - t["wait"] for t in partial),
        "full_saved_s": sum(t["wait_none"] - t["wait"] for t in full),
        "partial_saved_rate": _rate(
            sum(t["wait_none"] - t["wait"] for t in partial), sum(t["wait_none"] for t in partial)
        ),
        "slowest_miss_over_turn_wait_median": statistics.median(ratios) if ratios else None,
        "slowest_miss_over_turn_wait": ratios,
    }


def hit_sources(calls: list[dict[str, Any]]) -> dict[str, int]:
    """cross_trial_{setup,work} · within_trial · within_turn (duplicate in the same turn)."""
    c = collections.Counter()
    for r in calls:
        if r["outcome"] not in OUTCOME_REUSE:
            continue
        if r.get("source_trial") is None:
            c["unknown"] += 1
        elif r["source_trial"] != r["trial"]:
            c[f"cross_trial_{r.get('phase') or 'work'}"] += 1
        elif r.get("source_turn") == r["turn"]:
            c["within_turn"] += 1
        else:
            c["within_trial"] += 1
    return dict(c)


def hit_rate_by_turn(calls: list[dict[str, Any]], buckets: Iterable[int] = (1, 2, 3, 5, 10, 20, 50, 100, 10**9)):
    """Reuse rate by turn index bucket (turn index is 0-based within a trial)."""
    edges = list(buckets)
    agg: dict[str, list[int]] = collections.OrderedDict()
    lo = 0
    for hi in edges:
        agg[f"{lo}-{hi - 1}" if hi < 10**9 else f"{lo}+"] = [0, 0]
        lo = hi
    for r in calls:
        lo = 0
        for hi in edges:
            if r["turn"] < hi:
                label = f"{lo}-{hi - 1}" if hi < 10**9 else f"{lo}+"
                agg[label][1] += 1
                agg[label][0] += r["outcome"] in OUTCOME_REUSE
                break
            lo = hi
    return [{"turns": k, "calls": v[1], "hit_rate": _rate(v[0], v[1])} for k, v in agg.items() if v[1]]


def loop_stats(calls: list[dict[str, Any]], min_repeats: int = 3) -> dict[str, Any]:
    """Retry loops: the same call (same key) issued >= min_repeats times in one trial."""
    per_trial: dict[tuple, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in calls:
        per_trial[(r["task"], r["trial"])][r["key"]] += 1
    looped_calls = 0
    trials_with_loop = 0
    for cnt in per_trial.values():
        extra = sum(v for v in cnt.values() if v >= min_repeats)
        looped_calls += extra
        trials_with_loop += extra > 0
    return {
        "trials": len(per_trial),
        "trials_with_loop": trials_with_loop,
        "calls_in_loops": looped_calls,
        "fraction_calls_in_loops": _rate(looped_calls, len(calls)),
    }
