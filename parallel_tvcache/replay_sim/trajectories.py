"""Import agent trajectories from public datasets in several formats (simulated replay).

Format is detected per record, so one loader covers:

* OpenAI chat        assistant ``tool_calls`` [{id, function: {name, arguments}}] + ``tool`` messages
* Anthropic blocks   assistant ``content`` [{type: tool_use, id, name, input}] + ``tool_result`` blocks
* Claude Code JSONL  one line per content block; parallel calls share ``message.id`` (sidechains skipped)
* Codex / Responses  items {type: function_call, call_id, name, arguments} + function_call_output
* Pi sessions        content [{type: toolCall, id, name, arguments}] + role toolResult
* Harbor ATIF        steps [{source: agent, tool_calls: [{tool_call_id, function_name, arguments}]}]

A **turn** = the tool calls one model response emitted before any result came back
(that is what can run in parallel). Tool names from Claude Code, OpenCode, Codex,
Gemini CLI, OpenHands, Pi, ... are mapped onto Pi's read/grep/find/ls/bash/edit/write so
the cache's read-only rules apply; planning/sub-agent tools are dropped; unknown tools
are kept under their own name and treated as state-changing (conservative).

Timing: these datasets don't time individual tool calls, so each call borrows a
latency for its command class from our runs (``latency_table``) and each turn is
preceded by a fixed model-generation gap. Hit rates are exact; time saved is an estimate.
"""

from __future__ import annotations

import collections
import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from parallel_tvcache.replay_sim.calls import _mark_phase
from parallel_tvcache.replay_sim.commands import READONLY_TOOLS, bash_command, call_key, command_class, is_readonly_bash
from parallel_tvcache.replay_sim.public import plain

# ----------------------------------------------------------------- tool mapping

_READ = {"read", "read_file", "readfile", "view", "view_file", "cat", "open_file", "file_read", "fs_read",
         "notebookread", "read_many_files", "readmanyfiles", "get_file", "read_text_file",
         "read_image", "view_image", "image", "skill"}  # image viewers read a file; Skill loads a skill's instructions
_GREP = {"grep", "search", "search_file_content", "rg", "ripgrep", "code_search", "codesearch", "find_in_files",
         "search_files", "grep_search"}
_FIND = {"glob", "find", "find_files", "file_search", "list_files_recursive"}
_LS = {"ls", "list", "list_directory", "list_dir", "listdir", "list_files"}
_WEB = {"webfetch", "web_fetch", "websearch", "web_search", "fetch", "google_web_search", "browse", "http_get",
        "memory_search"}
_BASH = {"bash", "shell", "execute_bash", "run_command", "terminal", "exec_command", "run_shell_command",
         "execute_command", "cmd", "local_shell", "container.exec", "shell_command", "run_terminal_cmd",
         "bash_command", "exec", "command", "run"}
_EDIT = {"edit", "multiedit", "multi_edit", "str_replace", "apply_patch", "patch", "replace", "edit_file",
         "notebookedit", "search_replace", "replace_in_file", "insert", "undo_edit"}
_WRITE = {"write", "write_file", "create_file", "create", "writefile", "write_to_file"}
_EDITOR = {"str_replace_editor", "file_editor", "str_replace_based_edit_tool", "text_editor"}
_SKIP = {"todowrite", "todoread", "todo_write", "todo_read", "update_plan", "think", "finish", "submit",
         "task_complete", "exit_plan_mode", "exitplanmode", "task", "agent", "subagent", "dispatch_agent",
         "ask_user", "askuserquestion", "notify", "plan", "attempt_completion", "save_memory", "memory",
         "taskcreate", "taskupdate", "tasklist", "taskget", "session_status"}  # Claude Code task list = planning
# Interactive-process tools: results depend on timing, never cacheable. Kept as state-changing, not "unknown".
_STATEFUL_KNOWN = {"process", "write_stdin", "job_output", "job_kill", "taskstop", "taskoutput", "bashoutput",
                   "killshell", "killbash", "kill_shell"}


def _norm_name(name: str) -> str:
    n = name.strip()
    n = n.split("__")[-1] if n.startswith("mcp__") else n  # mcp__server__tool
    return n.lower()


def _cmd(args: dict[str, Any]) -> str:
    c = args.get("command", args.get("cmd", args.get("script", args.get("keystrokes", args.get("input", "")))))
    if isinstance(c, list):  # Codex shell: ["bash", "-lc", "..."]
        c = c[-1] if len(c) >= 3 and c[0] in ("bash", "sh", "zsh") and c[1] in ("-lc", "-c") else " ".join(map(str, c))
    return str(c or "")


def map_tool(name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Map a harness's tool call onto Pi's vocabulary. None = not an environment call (dropped)."""
    n = _norm_name(name)
    args = args if isinstance(args, dict) else {"_raw": args}
    if n in _SKIP:
        return None
    if n in _BASH:
        return "bash", {"command": _cmd(args)}
    if n in _EDITOR:
        sub = str(args.get("command") or "")
        path = args.get("path") or args.get("file_path")
        if sub == "view":
            return "read", {k: v for k, v in args.items() if k != "command"}
        if sub == "create":
            return "write", {"path": path, "content": args.get("file_text", "")}
        return "edit", {k: v for k, v in args.items() if k != "command"}
    if n in _READ:
        return "read", args
    if n in _GREP:
        return "grep", args
    if n in _FIND:
        return "find", args
    if n in _LS:
        return "ls", args
    if n in _WEB:
        return "search", args
    if n in _EDIT:
        return "edit", args
    if n in _WRITE:
        return "write", args
    return name, args  # unknown (or _STATEFUL_KNOWN): kept, treated as state-changing


# ----------------------------------------------------------------- reading files


def iter_records(paths: list[Path]) -> Iterator[tuple[Any, str]]:
    """Yield (record, source) from .json/.jsonl/.parquet files, directories and .zip archives.

    A JSONL file whose lines are messages/events (not whole trajectories) is
    yielded as ONE record: {"messages": [lines...]} — e.g. Claude Code or Pi sessions.
    """
    for p in paths:
        p = Path(p)
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix in (".json", ".jsonl", ".parquet", ".zip") and not f.name.startswith("."):
                    yield from iter_records([f])
        elif p.suffix == ".zip":
            with zipfile.ZipFile(p) as z:
                for info in z.infolist():
                    name = info.filename
                    if info.is_dir() or not name.endswith((".json", ".jsonl", ".parquet")) or "/." in name or name.startswith("__MACOSX"):
                        continue
                    yield from _parse_bytes(z.read(info), name, f"{p}!{name}")
        elif p.exists():
            yield from _parse_bytes(p.read_bytes(), p.name, str(p))


def _parse_bytes(data: bytes, name: str, source: str) -> Iterator[tuple[Any, str]]:
    if name.endswith(".parquet"):
        try:
            import pandas as pd  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover
            raise SystemExit("reading parquet needs pandas + pyarrow") from exc
        for i, rec in enumerate(pd.read_parquet(io.BytesIO(data)).to_dict(orient="records")):
            yield plain(rec), f"{source}#{i}"
        return
    text = data.decode("utf-8", errors="replace")
    if name.endswith(".jsonl"):
        lines = []
        for ln in text.splitlines():
            ln = ln.strip()
            if ln:
                try:
                    lines.append(json.loads(ln))
                except json.JSONDecodeError:
                    continue
        if lines and all(isinstance(x, dict) for x in lines) and _looks_like_events(lines):
            yield {"messages": lines, "_jsonl_events": True}, source
        else:
            for i, rec in enumerate(lines):
                yield rec, f"{source}#{i}"
        return
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return
    if isinstance(obj, list) and obj and all(isinstance(x, dict) for x in obj) and not _looks_like_events(obj):
        for i, rec in enumerate(obj):
            yield rec, f"{source}#{i}"
    else:
        yield obj, source


def _looks_like_events(items: list[dict]) -> bool:
    """True if items are messages/events of ONE trajectory (not a list of trajectories)."""
    sample = items[: min(len(items), 20)]
    hits = sum(1 for x in sample if ("role" in x or (x.get("type") in ("assistant", "user", "message", "function_call",
                                                                         "function_call_output", "tool_result", "response_item"))
                                     or isinstance(x.get("message"), dict)) and not _find_message_list(x, shallow=True))
    return hits >= max(1, len(sample) // 2)


# ----------------------------------------------------------------- record → turns

_MSG_KEYS = ("messages", "trajectory", "conversation", "conversations", "history", "chat", "chat_history", "events",
             "steps", "transcript", "log", "items", "turns", "trace", "rollout", "response_items")
_TASK_KEYS = ("task_id", "task", "task_name", "instance_id", "problem_id", "question_id", "benchmark_task", "sample_id")
_RUN_KEYS = ("run_id", "trial", "trial_id", "trial_name", "trajectory_id", "rollout_id", "rollout", "attempt",
             "run", "run_index", "sample_idx", "seed", "episode", "session_id", "sessionId", "uuid")
_MODEL_KEYS = ("model", "model_name", "agent_model", "llm", "policy_model", "model_id")
_HARNESS_KEYS = ("harness", "agent", "agent_name", "scaffold", "framework", "agent_framework", "system")
_RUN_SUFFIX = re.compile(r"^(?P<task>.+?)[_\-.]{1,2}(?:run|trial|attempt|rollout|sample)[_\-]?(?P<run>\d+)$", re.I)
_REWARD_KEYS = ("reward", "score", "resolved", "success", "passed", "is_correct", "correct", "pass")


def _find_message_list(rec: Any, shallow: bool = False) -> list | None:
    if isinstance(rec, list):
        return rec
    if not isinstance(rec, dict):
        return None
    for k in _MSG_KEYS:
        v = rec.get(k)
        if isinstance(v, str) and v[:1] in "[{":
            try:
                v = json.loads(v)
            except json.JSONDecodeError:
                continue
        if isinstance(v, dict) and not shallow:
            inner = _find_message_list(v, shallow=True)
            if inner:
                return inner
        if isinstance(v, list) and v and isinstance(v[0], dict):
            return v
    return None


def _meta(rec: dict, keys: tuple[str, ...]) -> Any:
    for src in (rec, rec.get("metadata") or {}, rec.get("meta") or {}, rec.get("info") or {}, rec.get("agent") if isinstance(rec.get("agent"), dict) else {}):
        if isinstance(src, dict):
            for k in keys:
                v = src.get(k)
                if v is not None and not isinstance(v, (list, dict)):
                    return v
    return None


@dataclass
class Traj:
    task: str
    run: str
    model: str
    harness: str
    reward: float | None
    turns: list[list[tuple[str, str, dict]]]  # per model response: [(call_id, raw_name, args)]
    n_responses: int
    source: str
    fmt: str
    skipped_tools: collections.Counter = field(default_factory=collections.Counter)
    named_by: str = "metadata"  # how task/run were found: metadata | suffix | path_regex | fields | reconciled


def _parse_args(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            v = json.loads(raw)
            return v if isinstance(v, dict) else {"_raw": v}
        except json.JSONDecodeError:
            return {"_raw": raw}
    return {} if raw is None else {"_raw": raw}


def extract_turns(msgs: list[dict], include_sidechains: bool = False) -> tuple[list[list[tuple[str, str, dict]]], int, str, str]:
    """Group tool calls into turns. Returns (turns, n_model_responses, detected_format, model)."""
    events: list[tuple[str, Any, Any]] = []  # ("call", resp_id, (id, name, args)) | ("result", id) | ("boundary",)
    fmt = "unknown"
    model = ""
    n_resp = 0
    last_resp = object()
    seen_resp: set = set()
    for i, m in enumerate(msgs):
        if not isinstance(m, dict):
            continue
        if m.get("isSidechain") and not include_sidechains:
            continue
        inner = m.get("message") if isinstance(m.get("message"), dict) else None
        msg = inner or m
        role = msg.get("role") or m.get("role") or m.get("type") or m.get("source")
        model = model or str(msg.get("model") or m.get("model_name") or "")
        # --- ATIF step
        if "step_id" in m and isinstance(m.get("tool_calls"), list) and m.get("source") == "agent":
            fmt = "atif"
            n_resp += 1
            for tc in m["tool_calls"]:
                events.append(("call", f"step{m['step_id']}", (str(tc.get("tool_call_id", "")), str(tc.get("function_name") or tc.get("tool_name") or ""),
                                                             _parse_args(tc.get("arguments", tc.get("tool_input"))))))
            events.append(("boundary",))
            continue
        # --- Responses / Codex items
        t = m.get("type") if not inner else None
        payload = m.get("payload") if isinstance(m.get("payload"), dict) else m
        pt = payload.get("type")
        if m.get("type") in ("turn_context", "session_meta") and isinstance(m.get("payload"), dict):
            model = model or str(m["payload"].get("model") or "")
            continue
        if pt in ("function_call", "custom_tool_call", "local_shell_call"):
            fmt = "responses"
            args = payload.get("arguments", payload.get("input", payload.get("action")))
            name = payload.get("name") or ("shell" if pt == "local_shell_call" else "")
            events.append(("call", "resp", (str(payload.get("call_id") or payload.get("id") or i), str(name), _parse_args(args))))
            continue
        if pt in ("function_call_output", "custom_tool_call_output", "local_shell_call_output"):
            events.append(("result", payload.get("call_id")))
            continue
        pcontent = payload.get("content")
        if (pt == "message" and payload.get("role") == "assistant" and t and isinstance(pcontent, list)
                and any(isinstance(b, dict) and str(b.get("type", "")).startswith(("output_", "input_")) for b in pcontent)):
            n_resp += 1  # Responses-API assistant text item (tool calls are separate function_call items)
            events.append(("boundary",))
            continue
        # --- chat-style messages
        if role in ("assistant", "ai", "model", "gpt", "agent"):
            calls = []
            if isinstance(msg.get("tool_calls"), list) and msg["tool_calls"]:
                fmt = "openai"
                for tc in msg["tool_calls"]:
                    fn = tc.get("function") or tc
                    calls.append((str(tc.get("id", "")), str(fn.get("name", "")), _parse_args(fn.get("arguments"))))
            content = msg.get("content")
            if isinstance(content, list):
                for b in content:
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "tool_use":
                        fmt = "claude_code" if inner else "anthropic"
                        calls.append((str(b.get("id", "")), str(b.get("name", "")), _parse_args(b.get("input"))))
                    elif b.get("type") in ("toolCall", "tool_call"):
                        fmt = "pi"
                        calls.append((str(b.get("id", "")), str(b.get("name", "")), _parse_args(b.get("arguments"))))
            resp_id = msg.get("id") if inner else None  # Claude Code: one line per content block, shared message.id
            if resp_id is not None:
                resp_id = f"cc:{resp_id}"
            if resp_id is None or (resp_id != last_resp and resp_id not in seen_resp):
                n_resp += 1
            if resp_id is not None:
                seen_resp.add(resp_id)
            if calls:
                for c in calls:
                    events.append(("call", resp_id if resp_id is not None else f"m{i}", c))
                if resp_id is None:
                    events.append(("boundary",))
            elif resp_id is None:
                events.append(("boundary",))
            last_resp = resp_id if resp_id is not None else object()
            continue
        if role in ("tool", "function", "toolResult", "tool_result", "ipython", "observation"):
            events.append(("result", msg.get("tool_call_id") or msg.get("toolCallId")))
            continue
        if role in ("user", "human", "system"):
            content = msg.get("content")
            if isinstance(content, list) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
                events.append(("result", None))
            else:
                events.append(("boundary",))
            last_resp = object()
    turns: list[list[tuple[str, str, dict]]] = []
    cur: list = []
    cur_resp = None
    last_resp = None
    for ev in events:
        if ev[0] == "call":
            # Claude Code may log a tool result between two tool_use blocks of the SAME response:
            # those calls were still issued together, so they rejoin the response's turn.
            if not cur and turns and isinstance(ev[1], str) and ev[1].startswith("cc:") and ev[1] == last_resp:
                turns[-1].append(ev[2])
                continue
            if cur and cur_resp is not None and ev[1] != cur_resp:
                turns.append(cur)
                last_resp = cur_resp
                cur = []
            cur.append(ev[2])
            cur_resp = ev[1]
        else:
            if cur:
                turns.append(cur)
                last_resp = cur_resp
                cur = []
            cur_resp = None
    if cur:
        turns.append(cur)
    return turns, max(n_resp, len(turns)), fmt, model


def normalize(rec: Any, source: str, fields: dict[str, str] | None = None, path_regex: str | None = None,
              include_sidechains: bool = False) -> Traj | None:
    fields = fields or {}
    msgs = None
    if isinstance(rec, dict) and fields.get("messages"):
        msgs = rec.get(fields["messages"])
        if isinstance(msgs, str):
            msgs = json.loads(msgs)
    if msgs is None:
        msgs = _find_message_list(rec)
    if not msgs:
        return None
    rec_d = rec if isinstance(rec, dict) else {}
    head = msgs[0] if isinstance(msgs[0], dict) else {}

    def pick(name: str, keys: tuple[str, ...]) -> Any:
        if fields.get(name):
            return rec_d.get(fields[name])
        v = _meta(rec_d, keys)
        if v is None and rec_d.get("_jsonl_events"):
            v = _meta(head, keys)
        return v

    pm = re.search(path_regex, source) if path_regex else None
    g = pm.groupdict() if pm else {}
    turns, n_resp, fmt, model_in_msgs = extract_turns(msgs, include_sidechains)
    task = g.get("task") or pick("task", _TASK_KEYS) or Path(source.split("#")[0].split("!")[-1]).stem
    run = g.get("run") or pick("run", _RUN_KEYS) or source
    agent = rec_d.get("agent") if isinstance(rec_d.get("agent"), dict) else {}  # ATIF: {"name", "model_name"}
    model = g.get("model") or pick("model", _MODEL_KEYS) or agent.get("model_name") or model_in_msgs or ""
    harness = g.get("harness") or pick("harness", _HARNESS_KEYS) or agent.get("name") or ""
    reward = pick("reward", _REWARD_KEYS)
    if not harness:
        harness = {"claude_code": "claude-code", "responses": "codex"}.get(fmt, "")
    # "…task_6_calendar__run_01": the attempt number is part of the task name
    named_by = "path_regex" if g.get("task") else ("fields" if fields.get("task") else "metadata")
    if not g.get("task") and not fields.get("task"):
        mm = _RUN_SUFFIX.match(str(task))
        if mm:
            task = mm.group("task")
            named_by = "suffix"
            if not g.get("run") and not fields.get("run"):
                run = mm.group("run")
    run = _norm_run(run)
    if not g.get("task") and not fields.get("task"):
        task = _INDEX_PREFIX.sub("", str(task))  # "00000005_01_Productivity…" → "01_Productivity…" (file counter)
    try:
        reward = None if reward is None else float(reward)
    except (TypeError, ValueError):
        reward = None
    return Traj(task=str(task), run=str(run), model=str(model), harness=str(harness), reward=reward,
                turns=turns, n_responses=n_resp, source=source, fmt=fmt, named_by=named_by)


def _norm_run(run: Any) -> str:
    r = str(run)
    return str(int(r)) if r.isdigit() else r


# ----------------------------------------------------------------- traj → calls


def to_calls(trajs: list[Traj], table: dict[str, Any], gen_s: float | None = None, label: str = "") -> tuple[list[dict], list[dict], dict]:
    gen = gen_s if gen_s is not None else (table.get("median_generation_s_per_turn") or 10.0)
    classes = table["classes"]
    calls, sessions = [], []
    unknown, skipped, srcs = collections.Counter(), collections.Counter(), collections.Counter()
    runs_seen: collections.Counter = collections.Counter()
    for tr in trajs:
        runs_seen[(tr.task, tr.run)] += 1
        trial = tr.run if runs_seen[(tr.task, tr.run)] == 1 else f"{tr.run}#{runs_seen[(tr.task, tr.run)]}"
        passed = None if tr.reward is None else tr.reward >= 0.999
        t = 0.0
        rows: list[dict] = []
        tool_wait = 0.0
        for ti, turn in enumerate(tr.turns):
            t += gen
            ends, pos = [], 0
            for cid, raw, args in turn:
                mapped = map_tool(raw, args)
                if mapped is None:
                    skipped[_norm_name(raw)] += 1
                    continue
                tool, a = mapped
                if tool == raw and _norm_name(raw) not in ("bash", "read", "edit", "write", "grep", "find", "ls"):
                    unknown[raw] += 1
                cls = command_class(tool, a)
                d = classes.get(cls)
                lat, src = (d["median_s"], "borrowed_class_median") if d else (table["fallback_median_s"], "borrowed_fallback")
                srcs[src] += 1
                rows.append({
                    "dataset": label, "task": tr.task, "trial": trial, "turn": ti, "pos": pos, "call_id": cid,
                    "tool": tool, "args": a, "key": call_key(tool, a, "sorted"), "start": t, "end": t + lat,
                    "latency": lat, "latency_observed": None, "latency_source": src, "timing": "synthetic",
                    "is_error": False, "has_result": True, "cmd_class": cls, "readonly_tool": tool in READONLY_TOOLS,
                    "readonly_bash": tool == "bash" and is_readonly_bash(bash_command(a)), "live_source": None,
                    "live_elapsed": None, "reward": tr.reward, "passed": passed, "model": tr.model,
                    "turn_llm_s": gen, "turn_n_calls": None, "harness": tr.harness,
                })
                ends.append(t + lat)
                pos += 1
            if ends:
                tool_wait += max(ends) - t
                t = max(ends)
        n_by_turn = collections.Counter(r["turn"] for r in rows)
        for r in rows:
            r["turn_n_calls"] = n_by_turn[r["turn"]]
        _mark_phase(rows)
        calls.extend(rows)
        sessions.append({
            "dataset": label, "task": tr.task, "trial": trial, "model": tr.model, "harness": tr.harness,
            "reward": tr.reward, "passed": passed, "n_turns": tr.n_responses, "n_tool_turns": len(n_by_turn),
            "n_multi_call_turns": sum(1 for v in n_by_turn.values() if v > 1), "n_calls": len(rows),
            "llm_s": tr.n_responses * gen, "tool_wait_s": tool_wait, "wall_s": t, "session_files": [tr.source],
        })
    info = {"latency_sources": dict(srcs), "unknown_tools_kept_as_state_changing": dict(unknown.most_common(20)),
            "dropped_non_environment_tools": dict(skipped.most_common(20))}
    return calls, sessions, info


def canon(s: str) -> str:
    """Case/separator-insensitive name: 'Kimi K3.1 Pro' == 'kimi-k3.1-pro' == 'kimi_k3.1_pro'."""
    return re.sub(r"[\s_\-]+", " ", (s or "").lower()).strip()


_INDEX_PREFIX = re.compile(r"^\d{5,}[_\-]")
_RUN_IN_TEXT = re.compile(r"(?:run|trial|attempt|rollout|sample) ?0*(\d+)")


def reconcile_tasks(trajs: list[Traj]) -> dict[str, Any]:
    """Give every copy of an attempt the same task name and run number.

    Datasets that store an attempt twice often name the copies differently (one
    carries "<task>__run_01", the other a file path or session id). Known task names
    are those parsed with a run number; a trajectory whose task is not known gets the
    longest known name found in its task id or source path, and the run number that
    follows it there. Unmatched trajectories are left as they are.
    """
    known = sorted({t.task for t in trajs if t.named_by in ("suffix", "path_regex", "fields")}, key=len, reverse=True)
    if not known:
        return {"reconciled": 0, "unmatched": 0}
    kc = [(k, canon(k)) for k in known]
    fixed = unmatched = 0
    for t in trajs:
        if t.task in known:
            continue
        hay = canon(f"{t.task} {t.source}")
        hit = next(((k, c) for k, c in kc if c and c in hay), None)
        if hit is None:
            unmatched += 1
            continue
        k, c = hit
        m = _RUN_IN_TEXT.search(hay[hay.index(c) + len(c):])
        t.task = k
        if m:
            t.run = m.group(1)
        t.named_by = "reconciled"
        fixed += 1
    return {"reconciled": fixed, "unmatched": unmatched}


def dedup(trajs: list[Traj]) -> tuple[list[Traj], dict[str, Any]]:
    """One trajectory per (harness, model, task, run).

    Some datasets store the same attempt twice (e.g. a chat-message export and the raw
    session). Duplicates would be perfect cache hits, so keep only the copy with the most
    tool calls. Also flags near-identical attempts within a task (same call multiset).
    """
    best: dict[tuple, Traj] = {}
    dropped = collections.Counter()
    pairs = same_calls = same_multi = 0
    rel_diff: list[float] = []

    def n_calls(x: Traj) -> int:
        return sum(len(turn) for turn in x.turns)

    def n_multi(x: Traj) -> int:
        return sum(1 for turn in x.turns if len(turn) > 1)

    for t in trajs:
        k = (canon(t.harness), canon(t.model), t.task, t.run)
        if k in best:
            o = best[k]
            if o.fmt != t.fmt:  # two representations of one attempt: do they agree?
                pairs += 1
                same_calls += n_calls(o) == n_calls(t)
                same_multi += n_multi(o) == n_multi(t)
                rel_diff.append(abs(n_calls(o) - n_calls(t)) / max(1, max(n_calls(o), n_calls(t))))
            keep, drop = (t, o) if n_calls(t) > n_calls(o) else (o, t)
            best[k] = keep
            dropped[drop.fmt] += 1
        else:
            best[k] = t
    out = list(best.values())
    sig: dict[tuple, collections.Counter] = collections.defaultdict(collections.Counter)
    for t in out:
        calls = tuple(sorted(call_key(*map_tool(n, a) or (n, a)) for turn in t.turns for _, n, a in turn))
        sig[(canon(t.harness), canon(t.model), t.task)][hash(calls)] += 1
    identical = sum(c - 1 for v in sig.values() for c in v.values() if c > 1)
    agree = {"pairs": pairs,
             "same_call_count": same_calls / pairs if pairs else None,
             "same_multi_call_turns": same_multi / pairs if pairs else None,
             "median_call_count_diff": sorted(rel_diff)[len(rel_diff) // 2] if rel_diff else None}
    return out, {"duplicates_dropped": dict(dropped), "identical_attempts_remaining": identical, "copies_agree": agree}


# ----------------------------------------------------------------- slice summary


def slice_summary(trajs: list[Traj]) -> list[dict[str, Any]]:
    """Per (harness, model): tasks, runs per task, multi-call turn rate (raw tool calls, before mapping)."""
    by: dict[tuple[str, str], list[Traj]] = collections.defaultdict(list)
    for t in trajs:
        by[(t.harness, t.model)].append(t)
    rows = []
    for (h, m), ts in sorted(by.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        per_task = collections.Counter(t.task for t in ts)
        tool_turns = sum(len(t.turns) for t in ts)
        multi = sum(1 for t in ts for turn in t.turns if len(turn) > 1)
        resp = sum(t.n_responses for t in ts)
        rows.append({
            "harness": h, "model": m, "trajectories": len(ts), "tasks": len(per_task),
            "tasks_with_2plus_runs": sum(1 for v in per_task.values() if v >= 2),
            "runs_per_task_max": max(per_task.values()), "responses": resp, "tool_turns": tool_turns,
            "multi_call_turns": multi, "multi_call_rate_of_tool_turns": multi / tool_turns if tool_turns else None,
            "multi_call_rate_of_responses": multi / resp if resp else None,
            "max_calls_per_turn": max((len(turn) for t in ts for turn in t.turns), default=0),
            "formats": dict(collections.Counter(t.fmt for t in ts)),
        })
    return rows
