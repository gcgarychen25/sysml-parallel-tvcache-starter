"""Import public agent trajectories (no timings) into the calls.jsonl schema.

Supported: OpenAI chat format with ``tool_calls`` — e.g. the Nebius
SWE-rebench OpenHands trajectories (Qwen3-Coder-480B). Each record needs a task
id and a message list; several records per task are treated as concurrent
trials sharing one cache (like Harbor pass@k).

Public traces have no tool latencies. Each call borrows a latency for its
command class from your own runs (:func:`latency_table`), so **hit rates are
exact but time saved is an estimate**. Label these results as simulated.
Terminus-2 (keystroke batches into one tmux session) is not an independent
parallel-call format and needs its own adapter.
"""

from __future__ import annotations

import collections
import json
import random
import statistics
from typing import Any, Iterable

from parallel_tvcache.replay_sim.calls import _mark_phase
from parallel_tvcache.replay_sim.commands import READONLY_TOOLS, bash_command, call_key, command_class, is_readonly_bash


def latency_table(calls: Iterable[dict[str, Any]], sessions: Iterable[dict[str, Any]] = ()) -> dict[str, Any]:
    by: dict[str, list[float]] = collections.defaultdict(list)
    for c in calls:
        lat = c.get("latency_observed", c.get("latency"))
        if lat is not None and not c.get("live_source") in ("hit", "inflight"):
            by[c["cmd_class"]].append(float(lat))
    gen = []
    for s in sessions:
        if s.get("n_turns"):
            gen.append((s.get("llm_s") or 0.0) / s["n_turns"])
    table = {}
    for cls, v in sorted(by.items()):
        v.sort()
        table[cls] = {
            "n": len(v),
            "median_s": statistics.median(v),
            "p25_s": v[int(0.25 * (len(v) - 1))],
            "p75_s": v[int(0.75 * (len(v) - 1))],
            "mean_s": sum(v) / len(v),
            "values": v,
        }
    allv = sorted(x for v in by.values() for x in v)
    return {
        "classes": table,
        "fallback_median_s": statistics.median(allv) if allv else 0.5,
        "median_generation_s_per_turn": statistics.median(gen) if gen else None,
    }


_BASH_NAMES = {"execute_bash", "bash", "run_command", "terminal", "execute_command", "shell", "run_shell_command"}
_EDITOR_NAMES = {"str_replace_editor", "file_editor", "edit_file", "str_replace_based_edit_tool"}
_SKIP_NAMES = {"think", "finish", "submit", "task_tracker", "task_complete"}


def map_tool(name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Map a foreign tool call onto Pi's bash/read/edit/write vocabulary (None = not an env call)."""
    if name in _SKIP_NAMES:
        return None
    if name in _BASH_NAMES:
        return "bash", {"command": str(args.get("command") or args.get("cmd") or "")}
    if name in _EDITOR_NAMES:
        cmd = str(args.get("command") or "")
        path = args.get("path") or args.get("file_path")
        if cmd == "view":
            out = {"path": path}
            if args.get("view_range") is not None:
                out["view_range"] = args["view_range"]
            return "read", out
        if cmd == "create":
            return "write", {"path": path, "content": args.get("file_text", "")}
        return "edit", {"path": path, **{k: v for k, v in args.items() if k not in ("command", "path")}}
    return name, dict(args)


def plain(obj: Any) -> Any:
    """Recursively turn numpy arrays / scalars (from parquet via pandas) into lists and Python types."""
    if hasattr(obj, "tolist") and not isinstance(obj, (str, bytes)):
        obj = obj.tolist()
    if isinstance(obj, dict):
        return {k: plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    return obj


def _parse_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            v = json.loads(raw)
            return v if isinstance(v, dict) else {"_raw": raw}
        except json.JSONDecodeError:
            return {"_raw": raw}
    return {}


def import_openai(
    records: Iterable[dict[str, Any]],
    table: dict[str, Any],
    gen_s: float | None = None,
    sample: bool = False,
    seed: int = 0,
    dataset: str = "public",
    task_field: str | None = None,
    messages_field: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    gen = gen_s if gen_s is not None else (table.get("median_generation_s_per_turn") or 10.0)
    classes = table["classes"]

    def lat_for(cls: str) -> tuple[float, str]:
        d = classes.get(cls)
        if not d:
            return table["fallback_median_s"], "borrowed_fallback"
        if sample:
            return rng.choice(d["values"]), "borrowed_sample"
        return d["median_s"], "borrowed_class_median"

    per_task = collections.Counter()
    calls, sessions = [], []
    for rec in records:
        rec = plain(rec)
        task = str(rec.get(task_field) if task_field else rec.get("instance_id") or rec.get("task_id") or rec.get("task") or "unknown")
        msgs = rec.get(messages_field) if messages_field else (rec.get("trajectory") or rec.get("messages") or [])
        if isinstance(msgs, str):
            msgs = json.loads(msgs)
        trial = str(rec.get("trajectory_id") or f"{task}__t{per_task[task]}")
        per_task[task] += 1
        reward = rec.get("reward", rec.get("resolved"))
        reward = None if reward is None else float(bool(reward)) if isinstance(reward, bool) else float(reward)
        passed = None if reward is None else reward >= 0.999
        t = 0.0
        turn = -1
        rows: list[dict[str, Any]] = []
        n_turns = 0
        tool_wait = 0.0
        for m in msgs:
            if not isinstance(m, dict) or m.get("role") != "assistant":
                continue
            turn += 1
            n_turns += 1
            t += gen
            tcs = m.get("tool_calls") or []
            ends = []
            pos = 0
            for tc in tcs:
                fn = tc.get("function") or tc
                mapped = map_tool(str(fn.get("name", "")), _parse_args(fn.get("arguments")))
                if mapped is None:
                    continue
                tool, args = mapped
                cls = command_class(tool, args)
                lat, src = lat_for(cls)
                rows.append({
                    "dataset": dataset, "task": task, "trial": trial, "turn": turn, "pos": pos,
                    "call_id": str(tc.get("id", "")), "tool": tool, "args": args, "key": call_key(tool, args, "sorted"),
                    "start": t, "end": t + lat, "latency": lat, "latency_observed": None, "latency_source": src,
                    "timing": "synthetic", "is_error": False, "has_result": True, "cmd_class": cls,
                    "readonly_tool": tool in READONLY_TOOLS,
                    "readonly_bash": tool == "bash" and is_readonly_bash(bash_command(args)),
                    "live_source": None, "live_elapsed": None, "reward": reward, "passed": passed,
                    "model": str(rec.get("model") or ""), "turn_llm_s": gen, "turn_n_calls": None,
                })
                ends.append(t + lat)
                pos += 1
            if ends:
                tool_wait += max(ends) - t
                t = max(ends)
        for r in rows:
            r["turn_n_calls"] = sum(1 for x in rows if x["turn"] == r["turn"])
        _mark_phase(rows)
        calls.extend(rows)
        sessions.append({
            "dataset": dataset, "task": task, "trial": trial, "model": str(rec.get("model") or ""),
            "reward": reward, "passed": passed, "n_turns": n_turns,
            "n_tool_turns": len({r["turn"] for r in rows}),
            "n_multi_call_turns": len({r["turn"] for r in rows if r["turn_n_calls"] > 1}),
            "n_calls": len(rows), "llm_s": n_turns * gen, "tool_wait_s": tool_wait, "wall_s": t,
            "session_files": [],
        })
    return calls, sessions
