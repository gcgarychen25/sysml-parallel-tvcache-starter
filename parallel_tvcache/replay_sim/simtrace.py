"""Import the exporter's ``sim-trace.jsonl`` (one rollout header + one row per tool call).

Format (sysml-tmax-qwen38-27b-replay-*.zip): ``event="rollout"`` rows carry
task_id, trial_name, reward, n_turns; ``event="tool"`` rows carry turn,
call_index, tool, arguments, tool_start_ms / tool_end_ms / tool_duration_ms,
model_duration_ms, is_error. A cache-ON arm comes with the gateway's
``tvcache-metrics.jsonl``; :func:`attach_live_sources` matches each call to its
gateway event (same task and tool, nearest end time) so ``check_vs_live.py``
and the hit-latency fill work exactly as for Pi-session extracts.
"""

from __future__ import annotations

import collections
from pathlib import Path
from typing import Any

from parallel_tvcache.replay_sim.calls import _mark_phase, read_jsonl
from parallel_tvcache.replay_sim.commands import (
    READONLY_TOOLS,
    bash_command,
    call_key,
    command_class,
    is_readonly_bash,
)


def _bare(task: str) -> str:
    return task.split("/", 1)[-1]


def import_simtrace(path: Path, dataset: str = "", tasks: set[str] | None = None) -> tuple[list[dict], list[dict]]:
    rows = read_jsonl(path)
    heads = {(r["task_id"], r["trial_name"]): r for r in rows if r.get("event") == "rollout"}
    calls: list[dict[str, Any]] = []
    for r in rows:
        if r.get("event") != "tool":
            continue
        task, trial = r["task_id"], r["trial_name"]
        if tasks and not any(t in task for t in tasks):
            continue
        head = heads.get((task, trial), {})
        reward = head.get("reward")
        reward = None if reward is None else float(reward)
        tool, args = str(r["tool"]), dict(r.get("arguments") or {})
        start = r.get("tool_start_ms")
        end = r.get("tool_end_ms")
        dur = r.get("tool_duration_ms")
        start_s = None if start is None else start / 1000.0
        end_s = None if end is None else end / 1000.0
        lat = (dur / 1000.0) if dur is not None else (None if start_s is None or end_s is None else end_s - start_s)
        calls.append({
            "dataset": dataset, "task": task, "trial": trial, "turn": int(r["turn"]), "pos": int(r.get("call_index", 0)),
            "call_id": str(r.get("call_id", "")), "tool": tool, "args": args, "key": call_key(tool, args, "sorted"),
            "start": start_s, "end": end_s, "latency": lat, "latency_observed": lat,
            "latency_source": "observed" if lat is not None else "missing", "timing": "exporter",
            "is_error": bool(r.get("is_error")), "has_result": True, "cmd_class": command_class(tool, args),
            "readonly_tool": tool in READONLY_TOOLS, "readonly_bash": tool == "bash" and is_readonly_bash(bash_command(args)),
            "live_source": None, "live_elapsed": None, "reward": reward,
            "passed": None if reward is None else reward >= 0.999, "model": "",
            "turn_llm_s": (r.get("model_duration_ms") or 0) / 1000.0, "turn_n_calls": int(r.get("parallel_in_turn") or 1),
        })
    by_trial: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for c in calls:
        by_trial[(c["task"], c["trial"])].append(c)
    sessions = []
    for (task, trial), head in heads.items():
        if tasks and not any(t in task for t in tasks):
            continue
        cs = by_trial.get((task, trial), [])
        _mark_phase(cs)
        turns: dict[int, list[dict]] = collections.defaultdict(list)
        for c in cs:
            turns[c["turn"]].append(c)
        waits = [max(c["end"] for c in v) - min(c["start"] for c in v) for v in turns.values()
                 if all(c["start"] is not None and c["end"] is not None for c in v)]
        reward = head.get("reward")
        sessions.append({
            "dataset": dataset, "task": task, "trial": trial, "model": "",
            "reward": None if reward is None else float(reward),
            "passed": None if reward is None else float(reward) >= 0.999,
            "n_turns": int(head.get("n_turns") or len(turns)), "n_tool_turns": len(turns),
            "n_multi_call_turns": sum(1 for v in turns.values() if len(v) > 1), "n_calls": len(cs),
            "llm_s": sum(v[0]["turn_llm_s"] for v in turns.values()), "tool_wait_s": float(sum(waits)),
            "wall_s": None, "session_files": [head.get("session", "")],
        })
    return calls, sessions


def attach_live_sources(calls: list[dict[str, Any]], metrics_rows: list[dict[str, Any]], tol_s: float = 2.0) -> dict[str, int]:
    """Label each call with the gateway's hit/miss/inflight source.

    Gateway rows have task_id (no suite prefix), tool, source, elapsed_s and ts
    (time the gateway answered). Match one-to-one to calls of the same task and
    tool with the nearest end time, within ``tol_s``.
    """
    pool: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for m in metrics_rows:
        if m.get("event") == "tool" and m.get("ts") is not None:
            pool[(str(m.get("task_id")), str(m.get("tool")))].append(m)
    used: set[int] = set()
    stats = collections.Counter()
    for c in sorted(calls, key=lambda c: c.get("end") or 0.0):
        cands = pool.get((_bare(c["task"]), c["tool"]), [])
        best, best_d = None, tol_s
        for m in cands:
            if id(m) in used or c.get("end") is None:
                continue
            d = abs(m["ts"] - c["end"])
            if d <= best_d:
                best, best_d = m, d
        if best is None:
            stats["unmatched"] += 1
            continue
        used.add(id(best))
        c["live_source"] = best.get("source")
        c["live_elapsed"] = best.get("elapsed_s")
        stats[str(best.get("source"))] += 1
    stats["metrics_tool_rows"] = sum(len(v) for v in pool.values())
    stats["metrics_unused"] = stats["metrics_tool_rows"] - len(used)
    return dict(stats)
