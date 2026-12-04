#!/usr/bin/env python3
"""Fetch Qwen3-Coder-480B trajectories (nebius/SWE-rebench-openhands-trajectories) as JSONL.

The dataset has ~67k OpenHands trajectories (~2 GB parquet), several per task.
Cache reuse needs repeated attempts at the same task, so this picks tasks with
at least --min-trials trajectories, samples --max-tasks of them (seeded), and
keeps --trials-per-task trajectories each (5 = Harbor pass@5).

Modes
  full    (default) download the parquet files once (huggingface_hub), select with pyarrow.
          Run on a NERSC login node (needs internet); files go to --cache-dir on pscratch.
  stream  stream the first --max-rows rows with `datasets` (no full download; fewer repeated tasks).

Needs: pip install --user huggingface_hub pyarrow   (full)  or   datasets   (stream)

  python scripts/replay/download_swe_rebench.py --max-tasks 200 --trials-per-task 5 \\
      --cache-dir $PSCRATCH/hf/swe-rebench --out results/replay/raw/swe_rebench_480b.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

REPO = "nebius/SWE-rebench-openhands-trajectories"
KEEP = ["instance_id", "trajectory_id", "repo", "resolved", "exit_status", "trajectory"]


def _select(ids: list[tuple[str, str]], min_trials: int, max_tasks: int, trials_per_task: int, seed: int):
    by_task: dict[str, list[str]] = collections.defaultdict(list)
    for task, traj in ids:
        by_task[task].append(traj)
    eligible = sorted(t for t, v in by_task.items() if len(v) >= min_trials)
    rng = random.Random(seed)
    chosen = sorted(rng.sample(eligible, min(max_tasks, len(eligible))))
    keep = {}
    for t in chosen:
        for traj in sorted(by_task[t])[:trials_per_task]:
            keep[traj] = t
    hist = collections.Counter(len(by_task[t]) for t in by_task)
    return keep, {"tasks_total": len(by_task), "tasks_eligible": len(eligible), "tasks_chosen": len(chosen),
                  "trajectories_chosen": len(keep), "trajectories_per_task_in_dataset": dict(sorted(hist.items())[:20])}


def _full(args) -> tuple[list[dict], dict]:
    try:
        from huggingface_hub import snapshot_download  # noqa: PLC0415
        import pyarrow.compute as pc  # noqa: PLC0415
        import pyarrow.dataset as pads  # noqa: PLC0415
    except ImportError:
        raise SystemExit("full mode needs: pip install --user huggingface_hub pyarrow")
    local = snapshot_download(repo_id=REPO, repo_type="dataset", allow_patterns=["*.parquet"],
                              local_dir=str(args.cache_dir) if args.cache_dir else None)
    files = sorted(str(p) for p in Path(local).rglob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet files under {local}")
    ds = pads.dataset(files, format="parquet")
    idt = ds.to_table(columns=["instance_id", "trajectory_id"]).to_pydict()
    keep, stats = _select(list(zip(map(str, idt["instance_id"]), map(str, idt["trajectory_id"]))),
                          args.min_trials, args.max_tasks, args.trials_per_task, args.seed)
    cols = [c for c in KEEP if c in ds.schema.names]
    tbl = ds.to_table(columns=cols, filter=pc.field("trajectory_id").isin(list(keep)))
    return tbl.to_pylist(), {**stats, "parquet_files": len(files), "cache_dir": local}


def _stream(args) -> tuple[list[dict], dict]:
    try:
        from datasets import load_dataset  # noqa: PLC0415
    except ImportError:
        raise SystemExit("stream mode needs: pip install --user datasets")
    rows = []
    for i, row in enumerate(load_dataset(REPO, split="train", streaming=True)):
        if i >= args.max_rows:
            break
        rows.append({k: row.get(k) for k in KEEP})
    keep, stats = _select([(str(r["instance_id"]), str(r["trajectory_id"])) for r in rows],
                          args.min_trials, args.max_tasks, args.trials_per_task, args.seed)
    return [r for r in rows if str(r["trajectory_id"]) in keep], {**stats, "streamed_rows": len(rows)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=("full", "stream"), default="full")
    p.add_argument("--cache-dir", type=Path, help="where to keep the parquet files (full mode), e.g. $PSCRATCH/hf/swe-rebench")
    p.add_argument("--max-rows", type=int, default=8000, help="stream mode: rows to read")
    p.add_argument("--min-trials", type=int, default=2, help="tasks need at least this many trajectories")
    p.add_argument("--max-tasks", type=int, default=200)
    p.add_argument("--trials-per-task", type=int, default=5, help="trajectories kept per task (5 = pass@5)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    rows, stats = _full(args) if args.mode == "full" else _stream(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    print(json.dumps({**stats, "written": len(rows), "out": str(args.out)}, indent=2, default=str))
    if not rows:
        print("nothing selected — lower --min-trials (or use --mode full)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
