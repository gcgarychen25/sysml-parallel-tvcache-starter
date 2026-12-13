#!/usr/bin/env python3
"""Parallelism headroom (C3) + re-batched counterfactual workload.

  python scripts/replay/parallel_headroom.py results/replay/swe-rebench-480b \\
      --out results/replay/swe-rebench-480b-rebatched
  python scripts/replay/simulate.py results/replay/swe-rebench-480b-rebatched --ablations

Counts runs of consecutive read-only calls a model could have issued as one parallel
turn, then writes a copy of the workload where it did. Upper bound on batching.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from parallel_tvcache.replay_sim.calls import characterize, load_calls, load_sessions, resolve_calls_path, write_jsonl  # noqa: E402
from parallel_tvcache.replay_sim.headroom import headroom, rebatch_readonly  # noqa: E402
from parallel_tvcache.replay_sim.report import characterization_md, pct  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", type=Path, help="extract dir (calls.jsonl + sessions.jsonl)")
    p.add_argument("--out", type=Path, help="write the re-batched workload here")
    args = p.parse_args()
    cp = resolve_calls_path(args.input)
    calls, sessions = load_calls(cp), load_sessions(cp.with_name("sessions.jsonl"))
    h = headroom(calls)
    print(f"tool turns {h['tool_turns']} → {h['tool_turns_if_batched']} if read-only runs were batched "
          f"({pct(h['turn_reduction'])} fewer); {pct(h['fraction_calls_batchable'])} of calls are in batchable runs; "
          f"multi-call turns {h['multi_call_turns_before']} → {h['multi_call_turns_after']} "
          f"({pct(h['multi_call_fraction_after'])} of turns)")
    (cp.parent / "parallel_headroom.json").write_text(json.dumps(h, indent=2) + "\n")
    if args.out:
        nc, ns = rebatch_readonly(calls, sessions)
        args.out.mkdir(parents=True, exist_ok=True)
        write_jsonl(args.out / "calls.jsonl", nc)
        write_jsonl(args.out / "sessions.jsonl", ns or [])
        ch = characterize(nc, ns)
        meta = {"label": f"{cp.parent.name} (re-batched read-only runs; counterfactual)", "source": str(cp), "headroom": h}
        (args.out / "characterization.json").write_text(json.dumps({"meta": meta, **ch}, indent=2) + "\n")
        print(characterization_md(ch))
        print(f"wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
