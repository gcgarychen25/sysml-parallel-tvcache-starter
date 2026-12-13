#!/usr/bin/env python3
"""Public trajectories (OpenAI tool_calls format) → calls.jsonl with borrowed latencies.

  # 1. latency table from your own logs
  python scripts/replay/latency_table.py results/replay/tmax8-none results/replay/A0 --out results/replay/latency_table.json
  # 2. download a slice of nebius/SWE-rebench-openhands-trajectories (needs: uv pip install datasets)
  python scripts/replay/download_swe_rebench.py --max-rows 4000 --out results/replay/raw/swe_rebench_slice.jsonl
  python scripts/replay/import_public.py results/replay/raw/swe_rebench_slice.jsonl \\
      --latency-table results/replay/latency_table.json --min-trials 2 --max-tasks 200 \\
      --label swe-rebench-480b --out results/replay/swe-rebench-480b
  # 3. replay as usual
  python scripts/replay/simulate.py results/replay/swe-rebench-480b

Hit rates are exact; time saved is an estimate (latencies borrowed by command class). Label as simulated.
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
from parallel_tvcache.replay_sim.public import import_openai, plain  # noqa: E402
from parallel_tvcache.replay_sim.report import characterization_md  # noqa: E402


def _records(path: Path):
    if path.suffix == ".parquet":
        try:
            import pandas as pd  # noqa: PLC0415
        except ImportError:  # pragma: no cover
            raise SystemExit("reading parquet needs pandas + pyarrow (uv pip install pandas pyarrow)")
        for rec in pd.read_parquet(path).to_dict(orient="records"):
            yield plain(rec)
    elif path.suffix == ".json":
        data = json.loads(path.read_text())
        yield from (data if isinstance(data, list) else [data])
    else:
        with path.open() as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", type=Path, help=".jsonl / .json / .parquet")
    p.add_argument("--latency-table", type=Path, required=True)
    p.add_argument("--gen-s", type=float, help="model generation seconds per turn (default: median from your runs)")
    p.add_argument("--sample", action="store_true", help="sample latencies from your empirical distribution (default: class median)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--task-field", help="record field holding the task id (default: instance_id/task_id/task)")
    p.add_argument("--messages-field", help="record field holding the message list (default: trajectory/messages)")
    p.add_argument("--min-trials", type=int, default=2, help="keep tasks with at least this many trajectories")
    p.add_argument("--max-tasks", type=int, help="cap the number of tasks (after --min-trials)")
    p.add_argument("--label", default="public")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    table = json.loads(args.latency_table.read_text())
    recs = [r for path in args.inputs for r in _records(path)]
    calls, sessions = import_openai(recs, table, gen_s=args.gen_s, sample=args.sample, seed=args.seed, dataset=args.label,
                                    task_field=args.task_field, messages_field=args.messages_field)
    per_task = collections.Counter(s["task"] for s in sessions)
    keep = [t for t, n in per_task.items() if n >= args.min_trials]
    if args.max_tasks:
        keep = sorted(keep)[: args.max_tasks]
    keep = set(keep)
    calls = [c for c in calls if c["task"] in keep]
    sessions = [s for s in sessions if s["task"] in keep]
    ch = characterize(calls, sessions)
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "calls.jsonl", calls)
    write_jsonl(args.out / "sessions.jsonl", sessions)
    lat_src = collections.Counter(c["latency_source"] for c in calls)
    fallback_classes = collections.Counter(c["cmd_class"] for c in calls if c["latency_source"] == "borrowed_fallback")
    meta = {"label": args.label, "sources": [str(x) for x in args.inputs], "trials": len(sessions), "tasks": len(keep),
            "calls": len(calls), "timing": "synthetic (borrowed latencies)", "latency_table": str(args.latency_table),
            "latency_sources": dict(lat_src), "classes_without_own_latency": dict(fallback_classes)}
    if fallback_classes:
        print(f"note: no latency measured in your runs for {dict(fallback_classes)}; those calls use the overall median "
              f"{table['fallback_median_s']:.3f}s. Add a DeepSWE extract (install/test/build calls) to latency_table.py.",
              file=sys.stderr)
    (args.out / "characterization.json").write_text(json.dumps({"meta": meta, **ch}, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    print(characterization_md(ch))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
