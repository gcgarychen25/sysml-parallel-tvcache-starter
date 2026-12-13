#!/usr/bin/env python3
"""Pi sessions (Harbor jobs/) → calls.jsonl + sessions.jsonl + characterization.json.

Examples:
  # cache-OFF TMax-8 baseline (T2)
  python scripts/replay/extract_calls.py --prefix tmax-qwen38-27b-easy10-t100-xh \\
      --tasks configs/experiment-tasks-tmax-easy8.txt --out results/replay/tmax8-none

  # cache-ON Exp C run (hits borrow the latency of the miss that created them)
  python scripts/replay/extract_calls.py --prefix tmax-qwen38-27b-easy8-tvcache-desA-t100-xh \\
      --out results/replay/tmax8-desA

  # unzipped artifacts pack
  python scripts/replay/extract_calls.py --jobs-root jobs --prefix char-setup-10t-k5 --out results/replay/A0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from parallel_tvcache.replay_sim.calls import (  # noqa: E402
    characterize,
    extract,
    fill_exec_latency,
    write_jsonl,
)
from parallel_tvcache.replay_sim.report import characterization_md  # noqa: E402


def _task_filter(path: Path | None) -> set[str] | None:
    if not path:
        return None
    ids = {ln.strip() for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")}
    return ids or None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="*", type=Path, help="job or trial dirs (alternative to --jobs-root/--prefix)")
    p.add_argument("--jobs-root", type=Path, default=_ROOT / "jobs")
    p.add_argument("--prefix", help="job prefix: matches <jobs-root>/<prefix>-*")
    p.add_argument("--tasks", type=Path, help="keep only these task ids (one per line; substring match on task name)")
    p.add_argument("--label", help="dataset label (default: prefix or out dir name)")
    p.add_argument("--out", type=Path, required=True, help="output dir")
    args = p.parse_args()

    roots = args.paths or [args.jobs_root]
    label = args.label or args.prefix or args.out.name
    calls, sessions = extract(roots, prefix=None if args.paths else args.prefix, dataset=label)
    keep = _task_filter(args.tasks)
    if keep:
        def ok(task: str) -> bool:
            return any(t in task for t in keep)
        calls = [c for c in calls if ok(c["task"])]
        sessions = [s for s in sessions if ok(s["task"])]
    if not sessions:
        print("no Pi sessions found — check --jobs-root/--prefix", file=sys.stderr)
        return 1
    filled = fill_exec_latency(calls) if any(c.get("live_source") for c in calls) else {}
    ch = characterize(calls, sessions)
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "calls.jsonl", calls)
    write_jsonl(args.out / "sessions.jsonl", sessions)
    meta = {
        "label": label,
        "sources": [str(r) for r in roots],
        "prefix": args.prefix,
        "trials": len(sessions),
        "tasks": len({s["task"] for s in sessions}),
        "calls": len(calls),
        "cache_on_log": bool(filled) or any(c.get("live_source") for c in calls),
        "hit_latency_fill": filled,
        "timing": {k: sum(1 for c in calls if c["timing"] == k) for k in ("pi_duration", "entry_ts", "missing")},
    }
    (args.out / "characterization.json").write_text(json.dumps({"meta": meta, **ch}, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    print()
    print(characterization_md(ch))
    print(f"\nwrote {args.out}/calls.jsonl, sessions.jsonl, characterization.json", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
