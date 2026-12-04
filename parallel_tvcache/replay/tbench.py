"""Terminal-Bench 2.0 trajectories (yoonholee/terminalbench-trajectories) → calls.jsonl.

One row per trial: task_name, agent (scaffold), model, reward, duration_seconds,
trial_id, started_at, ended_at, steps. ``steps`` is a JSON list of
{src, msg, tools, obs}; ``tools`` is a list of {fn, cmd} (several per step =
a parallel turn) or null. There is one ``obs`` per step and no per-call timing,
so hit rates are exact but latencies are borrowed from our own runs by command
class (like the 480B import). Each harness has its own tool names; :func:`map_tool`
maps them onto Pi's read-only / state-changing vocabulary, and :func:`inspect_rows`
reports the names it saw so the mapping can be checked before replaying.
"""

from __future__ import annotations

import collections
import json
import re
import statistics
from pathlib import Path
from typing import Any, Iterable, Iterator

from parallel_tvcache.replay.calls import _mark_phase
from parallel_tvcache.replay.commands import READONLY_TOOLS, bash_command, call_key, command_class, is_readonly_bash

REPO = "yoonholee/terminalbench-trajectories"
COLUMNS = ["task_name", "agent", "model", "reward", "duration_seconds", "trial_name", "trial_id",
           "started_at", "ended_at", "steps"]

# ----------------------------------------------------------------------------- tool mapping

_SHELL = {"bash", "shell", "exec_command", "run_shell_command", "execute_bash", "terminal", "run_command",
          "local_shell", "execute", "exec", "run_terminal_cmd", "execute_command", "bash_command", "shell_command",
          "run", "command", "cmd", "container_exec", "run_bash", "bashtool"}
_READ = {"read", "read_file", "view", "open", "open_file", "cat", "read_many_files", "readfile", "view_file",
         "file_read", "readmanyfiles"}
_SEARCH = {"grep", "glob", "ls", "list_directory", "list_dir", "search_file_content", "find", "search",
           "codebase_search", "rg", "list_files", "file_search", "find_files", "websearch", "webfetch",
           "web_search", "web_fetch", "fetch", "list", "tree", "ripgrep"}
_EDIT = {"edit", "multiedit", "replace", "apply_patch", "edit_file", "str_replace", "str_replace_editor",
         "notebookedit", "patch", "insert", "text_editor", "str_replace_based_edit_tool", "applypatch",
         "edit_notebook", "search_replace"}
_WRITE = {"write", "write_file", "create_file", "writefile", "create"}
_NO_ENV = {"todowrite", "todoread", "update_plan", "think", "exitplanmode", "task_complete", "finish", "submit",
           "plan", "todo", "memory", "save_memory", "task", "agent", "subagent", "ask_user", "notify"}


def base_name(fn: str) -> str:
    """Strip namespaces: 'functions.shell' / 'developer__shell' / 'mcp__x__read_file' → 'shell' / 'read_file'."""
    s = str(fn or "").strip()
    s = re.split(r"[.:/]", s)[-1]
    s = s.split("__")[-1]
    return s.lower()


def classify_fn(fn: str, overrides: dict[str, str] | None = None) -> str:
    """'shell' | 'read' | 'search' | 'edit' | 'write' | 'skip' | 'unknown'."""
    if overrides and fn in overrides:
        return overrides[fn]
    b = base_name(fn)
    if overrides and b in overrides:
        return overrides[b]
    for name, group in (("shell", _SHELL), ("read", _READ), ("search", _SEARCH), ("edit", _EDIT),
                        ("write", _WRITE), ("skip", _NO_ENV)):
        if b in group:
            return name
    return "unknown"


def _cmd_text(cmd: Any) -> str:
    if isinstance(cmd, str):
        return cmd
    return json.dumps(cmd, sort_keys=True, default=str)


def _shell_text(cmd: Any) -> str:
    """Unwrap harness-specific shell payloads to the command line.

    Codex-style {"command": ["bash", "-lc", "ls"]} → "ls"; {"command": "ls"} → "ls"; plain strings unchanged.
    """
    obj = cmd
    if isinstance(cmd, str):
        st = cmd.strip()
        if st.startswith("{") or st.startswith("["):
            try:
                obj = json.loads(st)
            except json.JSONDecodeError:
                return cmd
        else:
            return cmd
    if isinstance(obj, dict):
        obj = obj.get("command", obj.get("cmd", obj.get("keystrokes", obj)))
    if isinstance(obj, list) and obj and all(isinstance(x, str) for x in obj):
        if len(obj) >= 3 and obj[0] in ("bash", "sh", "zsh", "/bin/bash", "/bin/sh") and obj[1] in ("-lc", "-c", "-l"):
            return obj[-1]
        return " ".join(obj)
    return obj if isinstance(obj, str) else _cmd_text(cmd)


def map_tool(fn: str, cmd: Any, overrides: dict[str, str] | None = None) -> tuple[str, dict[str, Any]] | None:
    """→ (Pi tool, args) or None for calls that don't touch the sandbox (planning, todo, subagent)."""
    kind = classify_fn(fn, overrides)
    text = _cmd_text(cmd)
    if kind == "skip":
        return None
    if kind in ("shell", "unknown"):
        # Unknown tools are treated as state-changing shell calls (conservative), keyed by name + argument.
        return ("bash", {"command": _shell_text(cmd)}) if kind == "shell" else ("bash", {"command": f"{base_name(fn)} {text}"})
    if kind == "read":
        return "read", {"path": text}
    if kind == "search":
        return "grep", {"pattern": f"{base_name(fn)} {text}"}
    if kind == "edit":
        return "edit", {"input": text}
    return "write", {"input": text}


# ----------------------------------------------------------------------------- loading


def parse_steps(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return []
    return [s for s in raw if isinstance(s, dict)] if isinstance(raw, list) else []


def _agent_steps(steps: list[dict]) -> list[dict]:
    return [s for s in steps if str(s.get("src", "")).lower() in ("agent", "assistant")]


def iter_rows(cache_dir: Path | None, agents: Iterable[str] | None = None, columns: list[str] | None = None,
              download: bool = True) -> Iterator[dict[str, Any]]:
    """Yield trial rows from the parquet files (downloaded once to ``cache_dir``), optionally only some agents."""
    try:
        import pyarrow.compute as pc  # noqa: PLC0415
        import pyarrow.dataset as pads  # noqa: PLC0415
    except ImportError:
        raise SystemExit("needs: pip install --user huggingface_hub pyarrow")
    files: list[str] = []
    if cache_dir and Path(cache_dir).exists():
        files = sorted(str(p) for p in Path(cache_dir).rglob("*.parquet"))
    if not files and download:
        try:
            from huggingface_hub import snapshot_download  # noqa: PLC0415
        except ImportError:
            raise SystemExit("needs: pip install --user huggingface_hub pyarrow")
        local = snapshot_download(repo_id=REPO, repo_type="dataset", allow_patterns=["*.parquet"],
                                  local_dir=str(cache_dir) if cache_dir else None)
        files = sorted(str(p) for p in Path(local).rglob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet files found (cache dir {cache_dir}); check network access to huggingface.co")
    ds = pads.dataset(files, format="parquet")
    cols = [c for c in (columns or COLUMNS) if c in ds.schema.names]
    flt = None
    if agents:
        flt = pc.field("agent").isin(list(agents))
    for batch in ds.to_batches(columns=cols, filter=flt, batch_size=512):
        yield from batch.to_pylist()


# ----------------------------------------------------------------------------- inspect


def inspect_rows(rows: Iterable[dict[str, Any]], examples: int = 2,
                 overrides: dict[str, str] | None = None) -> dict[str, Any]:
    """Per harness: multi-call share, tool names and how they map; per (harness, model): trials, tasks, pass rate."""
    A: dict[str, dict[str, Any]] = {}
    C: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        agent, model = str(r.get("agent")), str(r.get("model"))
        a = A.setdefault(agent, {"trials": 0, "with_steps": 0, "agent_steps": 0, "tool_steps": 0, "multi_steps": 0,
                                 "env_multi_steps": 0, "max_tools": 0, "fn": collections.Counter(),
                                 "fn_in_multi": collections.Counter(), "examples": []})
        c = C.setdefault((agent, model), {"trials": 0, "tasks": collections.Counter(), "rewards": [], "tool_steps": 0,
                                          "multi_steps": 0, "env_multi_steps": 0})
        a["trials"] += 1
        c["trials"] += 1
        c["tasks"][str(r.get("task_name"))] += 1
        if r.get("reward") is not None:
            c["rewards"].append(float(r["reward"]))
        steps = parse_steps(r.get("steps"))
        if steps:
            a["with_steps"] += 1
        for s in _agent_steps(steps):
            a["agent_steps"] += 1
            tools = s.get("tools") or []
            if not tools:
                continue
            a["tool_steps"] += 1
            c["tool_steps"] += 1
            a["max_tools"] = max(a["max_tools"], len(tools))
            fns = [str(t.get("fn")) for t in tools if isinstance(t, dict)]
            a["fn"].update(fns)
            env = [f for f in fns if classify_fn(f, overrides) != "skip"]
            if len(tools) > 1:
                a["multi_steps"] += 1
                c["multi_steps"] += 1
                a["fn_in_multi"].update(fns)
                if len(a["examples"]) < examples:
                    a["examples"].append([{"fn": t.get("fn"), "cmd": _cmd_text(t.get("cmd"))[:100]} for t in tools[:6]])
            if len(env) > 1:
                a["env_multi_steps"] += 1
                c["env_multi_steps"] += 1
    agents = {}
    for agent, a in sorted(A.items(), key=lambda kv: -kv[1]["trials"]):
        agents[agent] = {
            "trials": a["trials"], "trials_with_steps": a["with_steps"], "agent_steps": a["agent_steps"],
            "tool_steps": a["tool_steps"], "multi_call_steps": a["multi_steps"],
            "multi_call_fraction": a["multi_steps"] / a["tool_steps"] if a["tool_steps"] else None,
            "env_multi_call_fraction": a["env_multi_steps"] / a["tool_steps"] if a["tool_steps"] else None,
            "max_tools_per_step": a["max_tools"],
            "tool_names": [{"fn": f, "count": n, "in_multi_call_steps": a["fn_in_multi"].get(f, 0),
                            "maps_to": classify_fn(f, overrides)} for f, n in a["fn"].most_common(25)],
            "examples": a["examples"],
        }
    combos = []
    for (agent, model), c in sorted(C.items()):
        per_task = list(c["tasks"].values())
        combos.append({
            "agent": agent, "model": model, "trials": c["trials"], "tasks": len(c["tasks"]),
            "median_trials_per_task": statistics.median(per_task) if per_task else 0,
            "tasks_with_2plus_trials": sum(1 for v in per_task if v >= 2),
            "pass_rate": (sum(c["rewards"]) / len(c["rewards"])) if c["rewards"] else None,
            "multi_call_fraction": c["multi_steps"] / c["tool_steps"] if c["tool_steps"] else None,
            "env_multi_call_fraction": c["env_multi_steps"] / c["tool_steps"] if c["tool_steps"] else None,
        })
    return {"agents": agents, "combos": combos}


def inspect_md(rep: dict[str, Any]) -> str:
    def p(x):
        return "—" if x is None else f"{100 * x:.1f}%"

    L = ["# Terminal-Bench trajectories: inspect", "",
         "Multi-call = agent steps with more than one tool call; *env* excludes planning/todo/subagent tools "
         "(they don't touch the sandbox).", "",
         "| Harness | Trials | With steps | Tool steps | Multi-call | Multi-call (env) | Max calls/step |",
         "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for agent, a in rep["agents"].items():
        L.append(f"| {agent} | {a['trials']} | {a['trials_with_steps']} | {a['tool_steps']} | {p(a['multi_call_fraction'])} | "
                 f"{p(a['env_multi_call_fraction'])} | {a['max_tools_per_step']} |")
    L += ["", "## Tool names by harness (check the `maps to` column; `unknown` = treated as a state-changing shell call)", ""]
    for agent, a in rep["agents"].items():
        L.append(f"**{agent}**: " + ", ".join(f"`{t['fn']}` {t['count']}→{t['maps_to']}" for t in a["tool_names"]))
        for ex in a["examples"]:
            L.append("  - multi-call example: " + " ‖ ".join(f"`{e['fn']}` {e['cmd'][:60]!r}" for e in ex))
        L.append("")
    L += ["## Harness × model", "",
          "| Harness | Model | Trials | Tasks | Median trials/task | Tasks with ≥2 trials | Pass rate | Multi-call (env) |",
          "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for c in sorted(rep["combos"], key=lambda c: (c["agent"], -(c["pass_rate"] or 0))):
        L.append(f"| {c['agent']} | {c['model']} | {c['trials']} | {c['tasks']} | {c['median_trials_per_task']:g} | "
                 f"{c['tasks_with_2plus_trials']} | {p(c['pass_rate'])} | {p(c['env_multi_call_fraction'])} |")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- conversion


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(s)).strip("-")


def to_calls(rows: Iterable[dict[str, Any]], table: dict[str, Any], gen_s: float | None = None,
             overrides: dict[str, str] | None = None, dataset: str = "") -> tuple[list[dict], list[dict], dict]:
    """Rows of ONE (harness, model) → (calls, sessions, stats). All trials of a task start at 0 (concurrent).

    Model time per turn is recovered per trial when duration_seconds is known:
    (duration - borrowed tool time) / agent steps; otherwise the median from our runs.
    """
    classes = table["classes"]
    fallback = table["fallback_median_s"]
    default_gen = gen_s if gen_s is not None else (table.get("median_generation_s_per_turn") or 10.0)
    calls: list[dict] = []
    sessions: list[dict] = []
    stats = collections.Counter()
    for r in rows:
        steps = _agent_steps(parse_steps(r.get("steps")))
        if not steps:
            stats["trials_without_steps"] += 1
            continue
        task = str(r.get("task_name"))
        trial = str(r.get("trial_id") or r.get("trial_name"))
        reward = r.get("reward")
        reward = None if reward is None else float(reward)
        passed = None if reward is None else reward >= 0.999
        turns: list[list[tuple[str, dict, str, float, str]]] = []
        for s in steps:
            cur = []
            for t in s.get("tools") or []:
                if not isinstance(t, dict):
                    continue
                m = map_tool(str(t.get("fn")), t.get("cmd"), overrides)
                if m is None:
                    stats["skipped_no_env_calls"] += 1
                    continue
                tool, args = m
                cls = command_class(tool, args)
                if cls in classes:
                    lat, src = classes[cls]["median_s"], "borrowed_class_median"
                else:
                    lat, src = fallback, "borrowed_fallback"
                    stats[f"no_latency_for_{cls}"] += 1
                if classify_fn(str(t.get("fn")), overrides) == "unknown":
                    stats[f"unknown_fn:{t.get('fn')}"] += 1
                cur.append((tool, args, cls, lat, src))
            turns.append(cur)
        tool_time = sum(max(c[3] for c in t) for t in turns if t)
        dur = r.get("duration_seconds")
        gen = default_gen
        if isinstance(dur, (int, float)) and dur > tool_time:
            gen = max(0.5, (float(dur) - tool_time) / len(turns))
        t_cursor = 0.0
        rows_out = []
        for ti, t in enumerate(turns):
            t_cursor += gen
            if not t:
                continue
            ends = []
            for pos, (tool, args, cls, lat, src) in enumerate(t):
                rows_out.append({
                    "dataset": dataset, "task": task, "trial": trial, "turn": ti, "pos": pos, "call_id": f"{ti}.{pos}",
                    "tool": tool, "args": args, "key": call_key(tool, args, "sorted"), "start": t_cursor,
                    "end": t_cursor + lat, "latency": lat, "latency_observed": None, "latency_source": src,
                    "timing": "synthetic", "is_error": False, "has_result": True, "cmd_class": cls,
                    "readonly_tool": tool in READONLY_TOOLS,
                    "readonly_bash": tool == "bash" and is_readonly_bash(bash_command(args)),
                    "live_source": None, "live_elapsed": None, "reward": reward, "passed": passed,
                    "model": str(r.get("model")), "turn_llm_s": gen, "turn_n_calls": len(t),
                })
                ends.append(t_cursor + lat)
            t_cursor = max(ends)
        _mark_phase(rows_out)
        calls.extend(rows_out)
        tool_turns = [t for t in turns if t]
        sessions.append({
            "dataset": dataset, "task": task, "trial": trial, "model": str(r.get("model")), "reward": reward,
            "passed": passed, "n_turns": len(turns), "n_tool_turns": len(tool_turns),
            "n_multi_call_turns": sum(1 for t in tool_turns if len(t) > 1), "n_calls": len(rows_out),
            "llm_s": gen * len(turns), "tool_wait_s": tool_time,
            "wall_s": float(dur) if isinstance(dur, (int, float)) else None, "session_files": [],
        })
        stats["trials"] += 1
    return calls, sessions, dict(stats)


def load_overrides(path: Path | None) -> dict[str, str] | None:
    """JSON {"tool name": "shell|read|search|edit|write|skip"} to fix the mapping after inspecting."""
    if not path:
        return None
    data = json.loads(Path(path).read_text())
    bad = {k: v for k, v in data.items() if v not in ("shell", "read", "search", "edit", "write", "skip", "unknown")}
    if bad:
        raise SystemExit(f"bad tool-map values: {bad}")
    return data
