"""Screen workloads for Design A: is a full live run worth the GPU time?

Replays each dataset's no-cache traces under Sequential and Design A and
prints one row per dataset, with the columns that say *where* reuse comes
from:

  parallel turns %     share of tool turns with 2+ calls (the shape A targets)
  par-turn hit %       parallel turns where at least one call was reused
  par-call hit %       calls inside parallel turns that were reused
  first-turn hit %     reuse in each rollout's first tool turn (identical start state)
  later hit %          reuse in all later turns
  A saved / A - Seq    per-turn tool-wait saved by A, and what A adds over Sequential

"Reused" = HIT or WAIT (joined another rollout's in-flight call).

  python -m parallel_tvcache.replay.screen jobs \\
      --prefixes char-setup-10t-k5,char-setup-10t-ctx256k-t100
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from parallel_tvcache.replay.simulate import POLICIES, Result, simulate
from parallel_tvcache.replay.traces import load_rollouts

REUSE = ("hit", "wait")


def _pct(num: int, den: int) -> float | None:
    return round(100 * num / den, 1) if den else None


def breakdown(res: Result) -> dict[str, Any]:
    """Where reuse happened, from the simulator's per-turn records."""
    turns = res.turn_records
    par = [k for _, k in turns if len(k) >= 2]
    first = [k for f, k in turns if f]
    later = [k for f, k in turns if not f]

    def calls(ts):
        return [x for t in ts for x in t]

    def reused(ts):
        return sum(x in REUSE for x in calls(ts))

    return {
        "tool_turns": len(turns),
        "parallel_turns_%": _pct(len(par), len(turns)),
        "par_turn_hit_%": _pct(sum(any(x in REUSE for x in t) for t in par), len(par)),
        "par_call_hit_%": _pct(reused(par), len(calls(par))),
        "first_turn_hit_%": _pct(reused(first), len(calls(first))),
        "later_hit_%": _pct(reused(later), len(calls(later))),
    }


def screen(jobs: str, prefix: str) -> dict[str, Any]:
    rollouts = load_rollouts(jobs, prefix)
    if not rollouts:
        return {"dataset": prefix, "error": "no Pi sessions found"}
    seq = simulate(rollouts, POLICIES["sequential"]).row()
    a_res = simulate(rollouts, POLICIES["design_a"])
    a = a_res.row()
    return {
        "dataset": prefix,
        "rollouts": len(rollouts),
        "tasks": len({r.task for r in rollouts}),
        "calls": a["calls"],
        **breakdown(a_res),
        "A_call_hit_%": a["call_hit_%"],
        "A_saved_%": a["tool_wait_saved_%"],
        "A_minus_seq_%": round(a["tool_wait_saved_%"] - seq["tool_wait_saved_%"], 1),
        "A_saved_team_%": a["saved_team_%"],
        "stale_hits": a["stale_hits"],
    }


COLUMNS = ["dataset", "rollouts", "tasks", "calls", "parallel_turns_%", "par_turn_hit_%",
           "par_call_hit_%", "first_turn_hit_%", "later_hit_%", "A_call_hit_%", "A_saved_%",
           "A_minus_seq_%", "A_saved_team_%", "stale_hits"]


def to_markdown(rows: list[dict[str, Any]]) -> str:
    def fmt(v):
        return "-" if v is None else str(v)
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['dataset']} | {r['error']} |" + " |" * (len(COLUMNS) - 2))
        else:
            lines.append("| " + " | ".join(fmt(r.get(c)) for c in COLUMNS) + " |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Screen datasets for Design A from no-cache traces")
    p.add_argument("jobs", help="jobs/ directory with Harbor trials")
    p.add_argument("--prefixes", required=True, help="comma-separated job prefixes, one per dataset")
    p.add_argument("--json", help="write rows here")
    a = p.parse_args()
    rows = [screen(a.jobs, pre.strip()) for pre in a.prefixes.split(",") if pre.strip()]
    print(to_markdown(rows))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
