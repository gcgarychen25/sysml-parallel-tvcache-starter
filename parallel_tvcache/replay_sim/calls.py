"""Extract one row per tool call (and one row per session) from Harbor + Pi runs.

Timing comes from Pi ``toolResult`` messages: ``timestamp`` (epoch ms, end of
execution) and ``durationMs`` → start = end - duration. Pi executes the calls of
one assistant turn concurrently, so a turn's tool wait is ``max(end) - min(start)``.

Cache-ON runs (Exp B/C) carry ``details.tvcache.source`` on each toolResult; a
hit has no execution latency of its own, so :func:`fill_exec_latency` borrows the
latency of the miss that created the entry.
"""

from __future__ import annotations

import collections
import json
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Iterator

from parallel_tvcache.replay_sim.commands import (
    READONLY_TOOLS,
    bash_command,
    call_key,
    command_class,
    is_readonly_bash,
)

SETUP_CLASSES = frozenset({"git_clone_fetch", "install", "build"})
REUSE_SOURCES = ("hit", "inflight")
MISS_SOURCES = ("miss", "bypass")


# ------------------------------------------------------------------------ io


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def resolve_calls_path(path: Path, hint: str = "") -> Path:
    """Accept an extract dir or a calls.jsonl file; exit with a readable message if missing."""
    p = Path(path)
    cp = p / "calls.jsonl" if p.is_dir() else p
    if not cp.exists():
        msg = f"error: {cp} not found."
        if not p.exists():
            msg += f" The directory {p} does not exist yet."
        msg += " " + (hint or "Create it first with scripts/replay/extract_calls.py (own runs) "
                      "or scripts/replay/import_public.py (public traces).")
        raise SystemExit(msg)
    return cp


def load_calls(path: Path) -> list[dict[str, Any]]:
    return read_jsonl(path)


def load_sessions(path: Path) -> list[dict[str, Any]]:
    p = Path(path)
    return read_jsonl(p) if p.exists() else []


# ------------------------------------------------------------------ discovery


def find_trial_dirs(roots: Iterable[Path], prefix: str | None = None) -> list[Path]:
    """Trial dirs = dirs holding ``agent/pi/sessions/*.jsonl``.

    ``roots`` may be a jobs root (filtered by ``prefix`` → ``<root>/<prefix>-*``),
    a single job dir, or a single trial dir.
    """
    trials: set[Path] = set()
    for root in roots:
        root = Path(root)
        bases = [root]
        if prefix:
            bases = sorted(p for p in root.glob(f"{prefix}-*") if p.is_dir())
            if root.name.startswith(prefix):
                bases.append(root)
        for base in bases:
            for sess in base.rglob("*.jsonl"):
                parts = sess.parts
                if len(parts) >= 4 and parts[-2] == "sessions" and parts[-3] == "pi" and parts[-4] == "agent":
                    trials.add(sess.parents[3])
    return sorted(trials)


def _read_reward(trial: Path) -> float | None:
    rj = trial / "verifier" / "reward.json"
    if rj.exists():
        try:
            val = json.loads(rj.read_text()).get("reward")
            return None if val is None else float(val)
        except (ValueError, json.JSONDecodeError):
            pass
    res = trial / "result.json"
    if res.exists():
        try:
            d = json.loads(res.read_text())
            val = ((d.get("verifier_result") or {}).get("rewards") or {}).get("reward")
            return None if val is None else float(val)
        except (ValueError, json.JSONDecodeError):
            pass
    return None


def _task_name(trial: Path) -> str:
    res = trial / "result.json"
    if res.exists():
        try:
            name = json.loads(res.read_text()).get("task_name")
            if name:
                return str(name)
        except json.JSONDecodeError:
            pass
    return trial.name.split("__")[0]


def _iso_to_s(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value) / (1000.0 if value > 1e11 else 1.0)
    if isinstance(value, str) and value:
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


# ----------------------------------------------------------------- extraction


def _session_entries(paths: list[Path]) -> Iterator[dict[str, Any]]:
    for p in sorted(paths):
        with p.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    yield obj


def extract_trial(trial: Path, dataset: str = "") -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return (call rows, session row) for one Harbor trial dir."""
    sess_files = list((trial / "agent" / "pi" / "sessions").glob("*.jsonl"))
    task = _task_name(trial)
    reward = _read_reward(trial)
    passed = None if reward is None else reward >= 0.999

    # Collect messages with their entry timestamps.
    msgs: list[tuple[dict[str, Any], float | None]] = []
    first_ts = last_ts = None
    for e in _session_entries(sess_files):
        ts = _iso_to_s(e.get("timestamp"))
        if ts is not None:
            first_ts = ts if first_ts is None else min(first_ts, ts)
            last_ts = ts if last_ts is None else max(last_ts, ts)
        if e.get("type") == "message" and isinstance(e.get("message"), dict):
            msgs.append((e["message"], ts))

    rows: list[dict[str, Any]] = []
    model = ""
    llm_s = 0.0
    n_turns = n_tool_turns = n_multi = 0
    turn_waits: list[float] = []
    turn = -1
    i = 0
    while i < len(msgs):
        m, ts = msgs[i]
        if m.get("role") != "assistant":
            i += 1
            continue
        turn += 1
        n_turns += 1
        model = model or str(m.get("model") or "")
        gen_s = float(m.get("durationMs") or 0) / 1000.0
        llm_s += gen_s
        calls = [c for c in (m.get("content") or []) if isinstance(c, dict) and c.get("type") in ("toolCall", "tool_call")]
        j = i + 1
        results: dict[str, tuple[dict[str, Any], float | None]] = {}
        while j < len(msgs) and msgs[j][0].get("role") == "toolResult":
            r, rts = msgs[j]
            results[str(r.get("toolCallId", ""))] = (r, rts)
            j += 1
        if calls:
            n_tool_turns += 1
            n_multi += len(calls) > 1
        starts, ends = [], []
        for pos, c in enumerate(calls):
            cid = str(c.get("id", ""))
            tool = str(c.get("name", ""))
            args = c.get("arguments") if isinstance(c.get("arguments"), dict) else {}
            r, rts = results.get(cid, ({}, None))
            dur = r.get("durationMs")
            end = _iso_to_s(r.get("timestamp")) if r.get("timestamp") is not None else rts
            if dur is not None and end is not None:
                start = end - float(dur) / 1000.0
                timing = "pi_duration"
            elif end is not None and ts is not None:
                start, timing = ts, "entry_ts"
            else:
                start = end = None
                timing = "missing"
            details = (r.get("details") or {}).get("tvcache") or {}
            live_source = details.get("source")
            lat = None if start is None or end is None else max(0.0, end - start)
            if start is not None:
                starts.append(start)
                ends.append(end)
            rows.append(
                {
                    "dataset": dataset,
                    "task": task,
                    "trial": trial.name,
                    "turn": turn,
                    "pos": pos,
                    "call_id": cid,
                    "tool": tool,
                    "args": args,
                    "key": call_key(tool, args, "sorted"),
                    "start": start,
                    "end": end,
                    "latency": lat,
                    "latency_observed": lat,
                    "latency_source": "observed" if lat is not None else "missing",
                    "timing": timing,
                    "is_error": bool(r.get("isError")) or str(_result_text(r)).startswith("Failed to execute"),
                    "has_result": bool(r),
                    "cmd_class": command_class(tool, args),
                    "readonly_tool": tool in READONLY_TOOLS,
                    "readonly_bash": tool == "bash" and is_readonly_bash(bash_command(args)),
                    "live_source": live_source,
                    "live_elapsed": details.get("elapsed_s"),
                    "reward": reward,
                    "passed": passed,
                    "model": str(m.get("model") or ""),
                    "turn_llm_s": gen_s,
                    "turn_n_calls": len(calls),
                }
            )
        if starts:
            turn_waits.append(max(ends) - min(starts))
        i = j if j > i + 1 else i + 1

    _mark_phase(rows)
    session = {
        "dataset": dataset,
        "task": task,
        "trial": trial.name,
        "model": model,
        "reward": reward,
        "passed": passed,
        "n_turns": n_turns,
        "n_tool_turns": n_tool_turns,
        "n_multi_call_turns": n_multi,
        "n_calls": len(rows),
        "llm_s": llm_s,
        "tool_wait_s": float(sum(turn_waits)),
        "wall_s": (last_ts - first_ts) if first_ts is not None and last_ts is not None else None,
        "session_files": [str(p) for p in sorted(sess_files)],
    }
    return rows, session


def _result_text(r: dict[str, Any]) -> str:
    content = r.get("content")
    if isinstance(content, list) and content:
        first = content[0]
        if isinstance(first, dict):
            return str(first.get("text", ""))
    return str(content or "")


def _mark_phase(rows: list[dict[str, Any]]) -> None:
    """Leading block of clone/install/build calls in a trial = 'setup'; rest = 'work'."""
    in_setup = True
    for row in sorted(rows, key=lambda r: (r["turn"], r["pos"])):
        if in_setup and row["cmd_class"] not in SETUP_CLASSES:
            in_setup = False
        row["phase"] = "setup" if in_setup else "work"


def extract(roots: Iterable[Path], prefix: str | None = None, dataset: str = "") -> tuple[list[dict], list[dict]]:
    calls, sessions = [], []
    for trial in find_trial_dirs(roots, prefix):
        rows, sess = extract_trial(trial, dataset=dataset or (prefix or ""))
        calls.extend(rows)
        sessions.append(sess)
    return calls, sessions


# -------------------------------------------------------- cache-ON latency fill


def fill_exec_latency(calls: list[dict[str, Any]]) -> dict[str, int]:
    """For cache-ON logs: give each live hit the latency of the miss that created it.

    A hit never executed, so its observed duration is lookup time, not tool time.
    Match on (task, key) to the earliest earlier miss; else use the median miss
    latency of the same command class; else keep the observed value.
    """
    misses_by_key: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    class_lat: dict[str, list[float]] = collections.defaultdict(list)
    for r in calls:
        if r.get("live_source") in MISS_SOURCES and r.get("latency_observed") is not None:
            misses_by_key[(r["task"], r["key"])].append(r)
            class_lat[r["cmd_class"]].append(r["latency_observed"])
    for v in misses_by_key.values():
        v.sort(key=lambda r: r["start"] or 0.0)
    class_med = {k: statistics.median(v) for k, v in class_lat.items() if v}
    counts = collections.Counter()
    for r in calls:
        if r.get("live_source") not in REUSE_SOURCES:
            continue
        cands = [m for m in misses_by_key.get((r["task"], r["key"]), []) if (m["start"] or 0) <= (r["start"] or 0)]
        if cands:
            r["latency"] = cands[0]["latency_observed"]
            r["latency_source"] = "borrowed_miss"
        elif r["cmd_class"] in class_med:
            r["latency"] = class_med[r["cmd_class"]]
            r["latency_source"] = "class_median"
        counts[r["latency_source"]] += 1
    return dict(counts)


# ------------------------------------------------------------ characterization


def characterize(calls: list[dict[str, Any]], sessions: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Table-1 style numbers: fraction of turns with >1 call, CDF of calls per turn.

    Denominator = all assistant turns (zero-call turns included) when session rows
    are given, matching ``scripts/analyze_characterization_wave.py``.
    """
    per_turn: dict[tuple, list[dict]] = collections.defaultdict(list)
    for r in calls:
        per_turn[(r["task"], r["trial"], r["turn"])].append(r)
    hist = collections.Counter(len(v) for v in per_turn.values())
    if sessions:
        zero = sum(s["n_turns"] for s in sessions) - len(per_turn)
        if zero > 0:
            hist[0] += zero
    total = sum(hist.values())
    cdf, run = [], 0
    for k in sorted(hist):
        run += hist[k]
        cdf.append({"calls_per_turn": k, "turns": hist[k], "cdf": run / total if total else None})
    by_tool: dict[str, dict[str, Any]] = {}
    for tool in sorted({r["tool"] for r in calls}):
        multi = sum(1 for v in per_turn.values() if sum(1 for r in v if r["tool"] == tool) > 1)
        by_tool[tool] = {"turns_with_gt1": multi, "fraction": multi / total if total else None}
    multi = sum(v for k, v in hist.items() if k > 1)
    return {
        "turns": total,
        "turns_gt1": multi,
        "parallel_turn_fraction": multi / total if total else None,
        "calls": len(calls),
        "cdf": cdf,
        "by_tool": by_tool,
    }
