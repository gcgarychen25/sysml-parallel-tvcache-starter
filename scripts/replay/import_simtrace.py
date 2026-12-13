#!/usr/bin/env python3
"""Exporter sim-trace.jsonl (+ gateway tvcache-metrics.jsonl) → calls.jsonl, like extract_calls.py.

For the k=10 TMax wave (artifacts/sysml-tmax-qwen38-27b-replay-2026-12-03.zip):
  unzip -o artifacts/sysml-tmax-qwen38-27b-replay-2026-12-03.zip -d results/replay/raw/tmax-k10
  # the 4 tasks present in both arms (the sequential arm skipped task_004822)
  printf '%s\\n' task_002284_acbf44a1 task_004019_52b6d9d0 task_004205_b4f9a6a8 task_004783_a0ba89ed > /tmp/k10-tasks.txt
  python scripts/replay/import_simtrace.py results/replay/raw/tmax-k10/baseline/sim-trace.jsonl \\
      --tasks /tmp/k10-tasks.txt --label TMax-k10 --out results/replay/tmax-k10-none
  python scripts/replay/import_simtrace.py results/replay/raw/tmax-k10/sequential/sim-trace.jsonl \\
      --metrics results/replay/raw/tmax-k10/sequential/tvcache-metrics.jsonl \\
      --tasks /tmp/k10-tasks.txt --label TMax-k10-seq --out results/replay/tmax-k10-seq
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from parallel_tvcache.replay_sim.calls import characterize, fill_exec_latency, read_jsonl, write_jsonl  # noqa: E402
from parallel_tvcache.replay_sim.report import characterization_md  # noqa: E402
from parallel_tvcache.replay_sim.simtrace import attach_live_sources, import_simtrace  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("trace", type=Path, help="sim-trace.jsonl")
    p.add_argument("--metrics", type=Path, help="tvcache-metrics.jsonl of the same (cache-ON) arm: adds live hit/miss labels")
    p.add_argument("--tasks", type=Path, help="keep only these task ids (one per line; substring match)")
    p.add_argument("--label", default="")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not args.trace.exists():
        raise SystemExit(f"error: {args.trace} not found (unzip the replay pack first)")
    tasks = None
    if args.tasks:
        tasks = {ln.strip() for ln in args.tasks.read_text().splitlines() if ln.strip() and not ln.startswith("#")} or None
    calls, sessions = import_simtrace(args.trace, dataset=args.label or args.out.name, tasks=tasks)
    live = {}
    filled = {}
    if args.metrics:
        live = attach_live_sources(calls, read_jsonl(args.metrics))
        filled = fill_exec_latency(calls)
    ch = characterize(calls, sessions)
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "calls.jsonl", calls)
    write_jsonl(args.out / "sessions.jsonl", sessions)
    meta = {"label": args.label, "source": str(args.trace), "trials": len(sessions),
            "tasks": len({s["task"] for s in sessions}), "calls": len(calls), "cache_on_log": bool(args.metrics),
            "live_label_match": live, "hit_latency_fill": filled}
    (args.out / "characterization.json").write_text(json.dumps({"meta": meta, **ch}, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    print(characterization_md(ch))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
