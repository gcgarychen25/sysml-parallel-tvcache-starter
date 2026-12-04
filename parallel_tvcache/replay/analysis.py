"""Analysis for the poster: where does Design A's reuse come from?

Three questions, all answered by replaying no-cache traces:

1. reuse_by_turn  - how reuse changes with turn position in a rollout
2. reuse_vs_k     - how reuse grows with the number of concurrent rollouts k
                    (subsample k of the recorded rollouts per task, all
                    combinations, keep their recorded timing)
3. safety         - Design A vs. an unsafe history-free ceiling: of the reused
                    calls, how many would have shown the agent wrong content

  python -m parallel_tvcache.replay.analysis jobs --prefix char-setup-10t-ctx256k-t100
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

from parallel_tvcache.replay.simulate import POLICIES, keyed_events, simulate
from parallel_tvcache.replay.traces import Rollout, load_rollouts

REUSE = ("hit", "wait")


def reuse_by_turn(rollouts: list[Rollout], policy: str = "design_a",
                  max_pos: int = 10) -> list[dict[str, Any]]:
    """Reused share of calls at each turn position (last bucket = max_pos and later)."""
    res = simulate(rollouts, POLICIES[policy])
    calls: dict[int, int] = defaultdict(int)
    reused: dict[int, int] = defaultdict(int)
    for pos, (_, kinds) in zip(res.turn_positions, res.turn_records):
        b = min(pos, max_pos)
        calls[b] += len(kinds)
        reused[b] += sum(k in REUSE for k in kinds)
    return [{"turn": b + 1, "label": f"{b + 1}+" if b == max_pos else str(b + 1),
             "calls": calls[b], "reuse_%": round(100 * reused[b] / calls[b], 1)}
            for b in sorted(calls)]


def reuse_vs_k(rollouts: list[Rollout], policy: str = "design_a") -> list[dict[str, Any]]:
    """Average reuse when only k rollouts of each task run together."""
    by_task: dict[str, list[Rollout]] = defaultdict(list)
    for r in rollouts:
        by_task[r.task].append(r)
    n_max = max(len(g) for g in by_task.values())
    out = []
    for k in range(1, n_max + 1):
        calls = reused = first_calls = first_reused = 0
        saved_num = saved_den = 0.0
        for group in by_task.values():
            if len(group) < k:
                continue
            for subset in combinations(group, k):
                res = simulate(list(subset), POLICIES[policy])
                for first, kinds in res.turn_records:
                    n, u = len(kinds), sum(x in REUSE for x in kinds)
                    calls, reused = calls + n, reused + u
                    if first:
                        first_calls, first_reused = first_calls + n, first_reused + u
                saved_num += res.baseline_wait_s - res.cached_wait_s
                saved_den += res.baseline_wait_s
        out.append({"k": k,
                    "reuse_%": round(100 * reused / calls, 1) if calls else None,
                    "first_turn_reuse_%": round(100 * first_reused / first_calls, 1) if first_calls else None,
                    "wait_saved_%": round(100 * saved_num / saved_den, 1) if saved_den else None})
    return out


# Commands whose output legitimately varies run to run (progress bars, mirrors).
SETUP = re.compile(r"\b(pip|uv|npm|yarn|pnpm|go mod|cargo fetch|apt|apt-get|git clone|git fetch|"
                   r"git reset|git checkout)\b")


def _normalize(text: str) -> str:
    """Blank out numbers and hashes so timestamps / sizes / ids don't count."""
    return re.sub(r"[0-9a-f]{7,}|\d+(\.\d+)?", "#", text)


def _result_texts(path: str) -> dict[str, str]:
    out = {}
    for line in Path(path).read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        msg = rec.get("message") or {}
        if msg.get("role") == "toolResult":
            c = msg.get("content")
            out[msg.get("toolCallId")] = ("".join(x.get("text", "") for x in c if isinstance(x, dict))
                                          if isinstance(c, list) else str(c or ""))
    return out


def safety(rollouts: list[Rollout], policies=("design_a", "ceiling_history_free")) -> list[dict[str, Any]]:
    """For each reused call, compare the cached output with the one the rollout really got.

    Differences are sorted into: volatile text only (numbers/hashes), setup or
    install logs (output varies run to run), and wrong content - the agent would
    have seen another rollout's file, build error or test result.
    """
    by_task: dict[str, list[Rollout]] = defaultdict(list)
    for r in rollouts:
        by_task[r.task].append(r)
    rows = []
    for name in policies:
        policy = POLICIES[name]
        reused = 0
        cats = {"volatile_only": 0, "setup_log": 0, "wrong_content": 0}
        for group in by_task.values():
            texts = {i: _result_texts(r.path) for i, r in enumerate(group)}
            done: dict[str, tuple[float, str, int, str]] = {}
            running: dict[str, float] = {}
            for e in sorted(keyed_events(group, policy), key=lambda e: e.call.start):
                c = e.call
                if e.key in done and done[e.key][0] <= c.start:
                    reused += 1
                    fin, h, ri, cid = done[e.key]
                    if h != c.output_hash:
                        a, b = texts[ri].get(cid, ""), texts[e.rollout].get(c.call_id, "")
                        if _normalize(a) == _normalize(b):
                            cats["volatile_only"] += 1
                        elif c.tool == "bash" and SETUP.search(str(c.args.get("command", ""))):
                            cats["setup_log"] += 1
                        else:
                            cats["wrong_content"] += 1
                    continue
                if policy.share_in_flight and e.key in running and running[e.key] > c.start:
                    reused += 1
                    continue
                if not c.is_error and e.key not in done:
                    done[e.key] = (c.start + c.duration, c.output_hash, e.rollout, c.call_id)
                    running[e.key] = c.start + c.duration
        rows.append({"design": name, "reused_calls": reused, **cats,
                     "wrong_content_%": round(100 * cats["wrong_content"] / reused, 1) if reused else 0.0})
    return rows


def analyze(jobs: str, prefix: str) -> dict[str, Any]:
    rollouts = load_rollouts(jobs, prefix)
    if not rollouts:
        raise SystemExit(f"No Pi sessions found for prefix {prefix!r}")
    return {"dataset": prefix, "rollouts": len(rollouts),
            "tasks": len({r.task for r in rollouts}),
            "by_turn": reuse_by_turn(rollouts), "vs_k": reuse_vs_k(rollouts),
            "safety": safety(rollouts)}


def main() -> None:
    p = argparse.ArgumentParser(description="Poster analysis from no-cache traces")
    p.add_argument("jobs")
    p.add_argument("--prefix", required=True, action="append", help="repeat for several datasets")
    p.add_argument("--json", help="write results here")
    a = p.parse_args()
    out = [analyze(a.jobs, pre) for pre in a.prefix]
    print(json.dumps(out, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
