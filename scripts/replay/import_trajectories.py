#!/usr/bin/env python3
"""Public agent trajectories (WildClawBench, Right Fit, CodeScout, DeLM, LHTB, ATIF, ...) → calls.jsonl.

Step 1 — inspect: which slices exist and how they parsed (run this on every new download first)
  python scripts/replay/import_trajectories.py data/roller --inspect

  Prints one row per (harness, model): trajectories, tasks, tasks with ≥2 runs, multi-call
  turn rate, max calls per turn, detected formats, plus tool names it did not recognise.
  Compare the multi-call rates with what you expect before going on.

Step 2 — import one slice (≥2 runs per task are needed for cross-run reuse)
  python scripts/replay/import_trajectories.py data/roller \\
      --harness "deepseek" --model "kimi k3.1 pro" \\
      --latency-table results/replay/latency_table.json \\
      --label wildclaw-kimi31-dsh --out results/replay/wildclaw-kimi31-dsh

Step 3 — replay as usual
  python scripts/replay/simulate.py results/replay/wildclaw-kimi31-dsh --ablations --profile tmax8-mac

If the metadata (task, run, model, harness) is not found automatically, name the record
fields with --field task=instance_id --field run=rollout_idx ..., or take them from the file
path with --path-regex, e.g. '(?P<harness>[^/]+)/(?P<model>[^/]+)/(?P<task>[^/]+)/run(?P<run>\\d+)'.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from parallel_tvcache.replay_sim.calls import characterize, write_jsonl  # noqa: E402
from parallel_tvcache.replay_sim.report import characterization_md, pct  # noqa: E402
from parallel_tvcache.replay_sim.trajectories import (  # noqa: E402
    _STATEFUL_KNOWN,
    _norm_name,
    canon,
    dedup,
    iter_records,
    reconcile_tasks,
    map_tool,
    normalize,
    slice_summary,
    to_calls,
)


def _fields(specs: list[str]) -> dict[str, str]:
    out = {}
    for s in specs or []:
        k, _, v = s.partition("=")
        if k not in ("task", "run", "model", "harness", "reward", "messages") or not v:
            raise SystemExit(f"--field expects task|run|model|harness|reward|messages=<record field>, got {s!r}")
        out[k] = v
    return out


def _match(value: str, want: str | None) -> bool:
    """Case- and separator-insensitive substring: 'kimi k3.1 pro' matches 'vllm/roller-kimi-k3.1-pro-dflash5'.

    A leading '=' asks for an exact name: '=kimi-k3' matches 'kimi-k3' but not 'kimi-k3.1-pro'.
    """
    if want is None:
        return True
    if want.startswith("="):
        return canon(want[1:]) == canon(value)
    return canon(want) in canon(value)


def _group(src: str, inputs: list[Path]) -> str:
    """Where a record came from, for --files: first two path parts below the input + extension."""
    path = src.split("#")[0]
    inner = path.split("!", 1)
    base = inner[0]
    for root in inputs:
        r = str(root)
        if base.startswith(r):
            base = base[len(r):].lstrip("/")
            break
    parts = [x for x in base.split("/") if x]
    head = "/".join(parts[:2]) if len(parts) > 2 else "/".join(parts[:-1]) or "."
    ext = Path(parts[-1]).suffix if parts else ""
    if len(inner) > 1:
        head += f" (zip: {Path(inner[1]).suffix})"
    return f"{head}/*{ext}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", type=Path, help="files or directories (.json, .jsonl, .parquet, .zip)")
    p.add_argument("--inspect", action="store_true", help="list slices and parsing diagnostics; write nothing else")
    p.add_argument("--files", action="store_true", help="with --inspect: per folder/extension, how records parsed")
    p.add_argument("--keep-duplicates", action="store_true", help="do not drop repeated (harness, model, task, run)")
    p.add_argument("--harness", help="keep trajectories whose harness contains this text (case-insensitive)")
    p.add_argument("--model", help="keep trajectories whose model contains this text (case-insensitive); '=name' for exact")
    p.add_argument("--field", action="append", default=[], help="task|run|model|harness|reward|messages=<field>")
    p.add_argument("--path-regex", help="named groups task/run/model/harness taken from the file path")
    p.add_argument("--include-sidechains", action="store_true", help="keep Claude Code sub-agent (sidechain) calls")
    p.add_argument("--min-runs", type=int, default=2, help="keep tasks with at least this many runs (1 = characterization only)")
    p.add_argument("--max-tasks", type=int, help="cap the number of tasks (sorted by name)")
    p.add_argument("--latency-table", type=Path, help="from latency_table.py (required unless --inspect)")
    p.add_argument("--gen-s", type=float, help="model generation seconds per response (default: median of our runs)")
    p.add_argument("--label", default="")
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    fields = _fields(args.field)
    trajs, empty, unparsed = [], 0, 0
    raw_names = collections.Counter()
    files: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    file_keys: dict[str, str] = {}
    for rec, src in iter_records(args.inputs):
        tr = normalize(rec, src, fields, args.path_regex, args.include_sidechains)
        grp = _group(src, args.inputs) if args.files else ""
        if tr is None:
            unparsed += 1
            if args.files:
                files[grp]["no message list"] += 1
                if grp not in file_keys:
                    keys = list(rec.keys())[:12] if isinstance(rec, dict) else type(rec).__name__
                    file_keys[grp] = f"{src.split('#')[0][-90:]} keys={keys}"
            continue
        if args.files:
            files[grp][f"parsed:{tr.fmt}"] += 1
            file_keys.setdefault(grp, f"{src.split('#')[0][-90:]}")
        if not tr.turns:
            empty += 1
            continue
        if not (_match(tr.harness, args.harness) and _match(tr.model, args.model)):
            continue
        trajs.append(tr)
        for turn in tr.turns:
            for _, name, _a in turn:
                raw_names[name] += 1
    if not trajs:
        print(f"no trajectories with tool calls found (records without a message list: {unparsed}, "
              f"without tool calls: {empty}). Try --inspect, --field messages=<field> or --path-regex.", file=sys.stderr)
        return 1

    rec_info = reconcile_tasks(trajs)
    naming = collections.defaultdict(list)  # (format, named_by) -> examples, for --inspect
    for t in trajs:
        if len(naming[(t.fmt, t.named_by)]) < 2:
            naming[(t.fmt, t.named_by)].append(t)
    dup_info = {}
    if not args.keep_duplicates:
        trajs, dup_info = dedup(trajs)
    summary = slice_summary(trajs)
    unknown = {n: c for n, c in raw_names.most_common() if (m := map_tool(n, {})) is not None and m[0] == n
               and _norm_name(n) not in ("bash", "read", "edit", "write", "grep", "find", "ls", *_STATEFUL_KNOWN)}
    stateful = {n: c for n, c in raw_names.most_common() if _norm_name(n) in _STATEFUL_KNOWN}
    dropped = {n: c for n, c in raw_names.most_common() if map_tool(n, {}) is None}
    if args.inspect:
        print(f"{len(trajs)} trajectories with tool calls · {empty} without tool calls (e.g. timed out / errored) · "
              f"{unparsed} records without a message list")
        print(f"task names reconciled across copies: {rec_info['reconciled']} · still unmatched: {rec_info['unmatched']}")
        if dup_info:
            print(f"duplicates dropped (same harness/model/task/run, kept the copy with most calls): "
                  f"{dup_info['duplicates_dropped'] or 'none'} · identical attempts still within a task: "
                  f"{dup_info['identical_attempts_remaining']}")
            ag = dup_info.get("copies_agree") or {}
            if ag.get("pairs"):
                print(f"attempts stored in two formats: {ag['pairs']} · same number of tool calls in both copies: "
                      f"{pct(ag['same_call_count'])} · same number of multi-call turns: {pct(ag['same_multi_call_turns'])} · "
                      f"median difference in call count: {pct(ag['median_call_count_diff'])}")
        print()
        if args.files:
            print("| Records from | Count by outcome | Example file / keys |\n| --- | --- | --- |")
            for grp, cnt in sorted(files.items(), key=lambda kv: -sum(kv[1].values())):
                print(f"| `{grp}` | {dict(cnt)} | {file_keys.get(grp, '')} |")
            print()
        print("| Harness | Model | Trajectories | Tasks | Tasks with ≥2 runs | Max runs/task | Tool turns | "
              "Multi-call turns | Rate (of tool turns) | Rate (of responses) | Max calls/turn | Formats |")
        print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for r in summary:
            print(f"| {r['harness'] or '?'} | {r['model'] or '?'} | {r['trajectories']} | {r['tasks']} | "
                  f"{r['tasks_with_2plus_runs']} | {r['runs_per_task_max']} | {r['tool_turns']} | {r['multi_call_turns']} | "
                  f"{pct(r['multi_call_rate_of_tool_turns'])} | {pct(r['multi_call_rate_of_responses'])} | "
                  f"{r['max_calls_per_turn']} | {r['formats']} |")
        print("\nNaming check (each copy of an attempt should end up with the same task and run):")
        print("| Format | Named by | Example task | Run | Source |\n| --- | --- | --- | --- | --- |")
        for (fmt, how), exs in sorted(naming.items()):
            for t in exs:
                print(f"| {fmt} | {how} | {t.task[:70]} | {t.run[:24]} | …{t.source[-70:]} |")
        print("\nTool names (raw, top 25):", dict(raw_names.most_common(25)))
        print("Unrecognised → kept as state-changing:", unknown or "none")
        print("Interactive-process tools (kept as state-changing, never cacheable):", stateful or "none")
        print("Dropped as non-environment (planning / sub-agent):", dropped or "none")
        ex = next((t for t in trajs for turn in t.turns if len(turn) > 1), trajs[0])
        turn = next((x for x in ex.turns if len(x) > 1), ex.turns[0])
        print(f"\nExample turn ({ex.fmt}, {ex.harness or '?'} / {ex.model or '?'}, task {ex.task}, run {ex.run}):")
        for cid, name, a in turn[:6]:
            print(f"  {name}: {json.dumps(a)[:150]}")
        print("\nIf task/run/model/harness show '?' or one task per file, set --field or --path-regex.")
        return 0

    if not args.latency_table or not args.out:
        raise SystemExit("import needs --latency-table and --out (or use --inspect)")
    per_task = collections.Counter(t.task for t in trajs)
    keep = sorted(t for t, n in per_task.items() if n >= args.min_runs)
    if args.max_tasks:
        keep = keep[: args.max_tasks]
    keep_set = set(keep)
    trajs = [t for t in trajs if t.task in keep_set]
    if not trajs:
        raise SystemExit(f"no task has ≥{args.min_runs} runs in this slice (use --min-runs 1 for characterization only)")
    table = json.loads(args.latency_table.read_text())
    calls, sessions, info = to_calls(trajs, table, gen_s=args.gen_s, label=args.label or args.out.name)
    ch = characterize(calls, sessions)
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "calls.jsonl", calls)
    write_jsonl(args.out / "sessions.jsonl", sessions)
    meta = {
        "label": args.label or args.out.name, "sources": [str(x) for x in args.inputs], "dedup": dup_info,
        "task_names": rec_info,
        "filter": {"harness": args.harness, "model": args.model, "min_runs": args.min_runs},
        "trajectories": len(trajs), "tasks": len(keep_set), "calls": len(calls),
        "timing": "synthetic (borrowed latencies)", "latency_table": str(args.latency_table),
        "slices": slice_summary(trajs), **info,
    }
    (args.out / "characterization.json").write_text(json.dumps({"meta": meta, **ch}, indent=2) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "slices"}, indent=2))
    print(characterization_md(ch))
    if info["unknown_tools_kept_as_state_changing"]:
        print("note: unrecognised tools kept as state-changing:", info["unknown_tools_kept_as_state_changing"], file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
