#!/usr/bin/env python3
"""Latency by command class from your own runs → latency_table.json (+ printed table).

Used to give public traces (which have no timings) a borrowed latency per call.

  python scripts/replay/latency_table.py results/replay/tmax8-none results/replay/A0 \\
      --out results/replay/latency_table.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from parallel_tvcache.replay_sim.calls import load_calls, load_sessions, resolve_calls_path  # noqa: E402
from parallel_tvcache.replay_sim.public import latency_table  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", type=Path, help="extract dirs (calls.jsonl + sessions.jsonl)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    calls, sessions = [], []
    for d in args.inputs:
        cp = resolve_calls_path(d)
        calls += load_calls(cp)
        sessions += load_sessions(cp.with_name("sessions.jsonl"))
    table = latency_table(calls, sessions)
    table["sources"] = [str(d) for d in args.inputs]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(table, indent=2) + "\n")
    print("| Command class | n | Median (s) | P25 (s) | P75 (s) |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for cls, d in sorted(table["classes"].items(), key=lambda kv: -kv[1]["n"]):
        print(f"| {cls} | {d['n']} | {d['median_s']:.3f} | {d['p25_s']:.3f} | {d['p75_s']:.3f} |")
    g = table["median_generation_s_per_turn"]
    print(f"\nmedian model generation per turn: {'—' if g is None else f'{g:.1f} s'}")
    print(f"wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
