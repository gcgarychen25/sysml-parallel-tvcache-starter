#!/usr/bin/env python3
"""One table across replayed slices: hit rates (exact) and ideal-path time saved (estimate).

  python scripts/replay/compare_slices.py results/replay/wildclaw-* > results/replay/wildclaw_comparison.md

For each slice dir it reads <dir>/characterization.json (multi-call rate), <dir>/sim/summary.json
(hit rates) and, if present, <dir>/sim_ideal/summary.json (time saved with a free cache path).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

CONFIGS = ("design_a", "parallel", "parallel_bashro", "stateless")


def pct(x):
    return "—" if x is None else f"{100 * x:.1f}%"


def main() -> int:
    dirs = [Path(a) for a in sys.argv[1:] if (Path(a) / "sim" / "summary.json").exists()]
    if not dirs:
        raise SystemExit("usage: compare_slices.py <slice dir>...  (each needs sim/summary.json)")
    print("| Slice | Attempts | Multi-call turns | Hit: Exp C (arrival) | Hit: parallel | Hit: +read-only bash | "
          "Hit: stateless bound | Multi-call-turn hit: Exp C → parallel → +bash | H (parallel) | "
          "Ideal-path tool-wait saved (parallel_bashro) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |")
    for d in sorted(dirs):
        s = json.loads((d / "sim" / "summary.json").read_text())["summaries"]
        ch = json.loads((d / "characterization.json").read_text()) if (d / "characterization.json").exists() else {}
        ideal_p = d / "sim_ideal" / "summary.json"
        ideal = json.loads(ideal_p.read_text())["summaries"] if ideal_p.exists() else {}
        trials = len({(c["task"], c["trial"]) for c in map(json.loads, (d / "calls.jsonl").open())})
        mc = lambda n: (s.get(n, {}).get("multi_call") or {}).get("per_call_hit_rate")  # noqa: E731
        print(f"| {d.name} | {trials} | {pct(ch.get('parallel_turn_fraction'))} | "
              + " | ".join(pct(s.get(n, {}).get("per_call_hit_rate")) for n in CONFIGS)
              + f" | {pct(mc('design_a'))} → {pct(mc('parallel'))} → {pct(mc('parallel_bashro'))}"
              + f" | {pct(s.get('parallel', {}).get('time_weighted_hit_rate'))}"
              + f" | {pct((ideal.get('parallel_bashro') or {}).get('tool_wait_saved_rate'))} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
