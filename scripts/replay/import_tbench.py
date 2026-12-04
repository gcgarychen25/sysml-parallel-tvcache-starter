#!/usr/bin/env python3
"""Terminal-Bench 2.0 trajectories (yoonholee/terminalbench-trajectories) for the larger-model replay.

Run on a NERSC login node (needs internet once; the parquet files are cached):

  # 1. inspect: which harnesses really emit parallel turns, their tool names, trials per task
  python scripts/replay/import_tbench.py inspect --out-dir results/replay/tbench
  #    → results/replay/tbench/inspect.md  (paste it back if the tool mapping needs fixing)

  # 2. import selected harnesses, one extract dir per (harness, model)
  python scripts/replay/import_tbench.py import --agents "codex,claude-code,gemini-cli,Factory Droid" \\
      --latency-table results/replay/latency_table.json --out-root results/replay/tbench

  # 3. capability curve across models, per harness
  python scripts/replay/capability_curve.py results/replay/tbench --profile tmax8-mac

Hit rates are exact (they depend only on the recorded calls); time saved is an estimate
(latencies borrowed by command class from our runs). Label results as simulated.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from parallel_tvcache.replay.calls import characterize, write_jsonl  # noqa: E402
from parallel_tvcache.replay.tbench import (  # noqa: E402
    inspect_md,
    inspect_rows,
    iter_rows,
    load_overrides,
    slug,
    to_calls,
)


def _default_cache() -> Path:
    import os  # noqa: PLC0415

    base = os.environ.get("PSCRATCH") or os.environ.get("HOME", ".")
    return Path(base) / "hf" / "terminalbench-trajectories"


def _split(s: str | None) -> list[str] | None:
    if not s:
        return None
    return [x.strip() for x in s.split(",") if x.strip()]


def cmd_inspect(args) -> int:
    rows = iter_rows(args.cache_dir, _split(args.agents),
                     columns=["task_name", "agent", "model", "reward", "steps"])
    rep = inspect_rows(rows, overrides=load_overrides(args.tool_map))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "inspect.json").write_text(json.dumps(rep, indent=2, default=str) + "\n")
    md = inspect_md(rep)
    (args.out_dir / "inspect.md").write_text(md)
    print(md)
    print(f"wrote {args.out_dir}/inspect.md and inspect.json", file=sys.stderr)
    return 0


def cmd_import(args) -> int:
    agents = _split(args.agents)
    if not agents:
        raise SystemExit("--agents is required (comma-separated harness names as in inspect.md)")
    if not args.latency_table.exists():
        raise SystemExit(f"{args.latency_table} not found — build it with scripts/replay/latency_table.py")
    table = json.loads(args.latency_table.read_text())
    overrides = load_overrides(args.tool_map)
    models = _split(args.models)
    by_combo: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for r in iter_rows(args.cache_dir, agents):
        if models and not any(m.lower() in str(r.get("model", "")).lower() for m in models):
            continue
        by_combo[(str(r["agent"]), str(r["model"]))].append(r)
    if not by_combo:
        raise SystemExit(f"no rows for agents {agents} — check the names in inspect.md")
    index = []
    for (agent, model), rows in sorted(by_combo.items()):
        per_task = collections.Counter(str(r.get("task_name")) for r in rows)
        keep_tasks = {t for t, n in per_task.items() if n >= args.min_trials}
        rows = [r for r in rows if str(r.get("task_name")) in keep_tasks]
        label = f"{agent} / {model}"
        calls, sessions, stats = to_calls(rows, table, gen_s=args.gen_s, overrides=overrides, dataset=label)
        if not calls:
            print(f"skip {label}: no tool calls", file=sys.stderr)
            continue
        out = args.out_root / f"{slug(agent)}__{slug(model)}"
        out.mkdir(parents=True, exist_ok=True)
        write_jsonl(out / "calls.jsonl", calls)
        write_jsonl(out / "sessions.jsonl", sessions)
        ch = characterize(calls, sessions)
        rewards = [s["reward"] for s in sessions if s["reward"] is not None]
        meta = {"label": label, "agent": agent, "model": model, "trials": len(sessions), "tasks": len(keep_tasks),
                "calls": len(calls), "pass_rate": (sum(rewards) / len(rewards)) if rewards else None,
                "timing": "synthetic (borrowed latencies; model time per turn from trial duration)",
                "latency_table": str(args.latency_table), "stats": stats, "source": "yoonholee/terminalbench-trajectories"}
        (out / "characterization.json").write_text(json.dumps({"meta": meta, **ch}, indent=2) + "\n")
        index.append({"dir": str(out), **{k: meta[k] for k in ("label", "agent", "model", "trials", "tasks", "calls", "pass_rate")},
                      "multi_call_fraction": ch["parallel_turn_fraction"]})
        unknown = {k.split(":", 1)[1]: v for k, v in stats.items() if k.startswith("unknown_fn:")}
        nolat = {k[len("no_latency_for_"):]: v for k, v in stats.items() if k.startswith("no_latency_for_")}
        print(f"{label:55s} trials {len(sessions):4d}  tasks {len(keep_tasks):3d}  calls {len(calls):6d}  "
              f"pass {meta['pass_rate'] or 0:5.1%}  multi-call turns {ch['parallel_turn_fraction'] or 0:5.1%}"
              + (f"  unknown tools {unknown}" if unknown else "") + (f"  no own latency {nolat}" if nolat else ""))
    args.out_root.mkdir(parents=True, exist_ok=True)
    (args.out_root / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    print(f"wrote {len(index)} workloads under {args.out_root} (index.json)", file=sys.stderr)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("inspect", "import"):
        s = sub.add_parser(name)
        s.add_argument("--cache-dir", type=Path, default=_default_cache(), help="parquet cache (default $PSCRATCH/hf/terminalbench-trajectories)")
        s.add_argument("--agents", help="comma-separated harness names (inspect: optional filter)")
        s.add_argument("--tool-map", type=Path, help='JSON {"tool name": "shell|read|search|edit|write|skip"} to fix the mapping')
    si = sub.choices["inspect"]
    si.add_argument("--out-dir", type=Path, default=Path("results/replay/tbench"))
    sm = sub.choices["import"]
    sm.add_argument("--models", help="comma-separated substrings to keep only some models")
    sm.add_argument("--min-trials", type=int, default=2, help="keep tasks with at least this many trials per (harness, model)")
    sm.add_argument("--latency-table", type=Path, default=Path("results/replay/latency_table.json"))
    sm.add_argument("--gen-s", type=float, help="fixed model seconds per turn (default: from each trial's duration)")
    sm.add_argument("--out-root", type=Path, default=Path("results/replay/tbench"))
    args = p.parse_args()
    return cmd_inspect(args) if args.cmd == "inspect" else cmd_import(args)


if __name__ == "__main__":
    raise SystemExit(main())
