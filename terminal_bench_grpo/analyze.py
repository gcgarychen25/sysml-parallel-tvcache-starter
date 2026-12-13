"""Trajectory analysis: parallel-turn fraction, CDF of calls/turn, pass@k, hits."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median
from typing import Any, Dict, List


def load_trajs(path: Path) -> List[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def calls_per_turn(trajs: List[dict]) -> List[int]:
    return [t["n_calls"] for r in trajs for t in r.get("turns", [])]


def parallel_fraction(counts: List[int]) -> float:
    if not counts:
        return 0.0
    return sum(1 for c in counts if c > 1) / len(counts)


def per_tool_stats(trajs: List[dict]) -> Dict[str, Dict[str, float]]:
    by_tool_turns: Dict[str, List[int]] = defaultdict(list)
    # Per turn, count calls of each tool; also track if turn is multi-call for that tool.
    for r in trajs:
        for t in r.get("turns", []):
            names = [c["name"] for c in t.get("calls", [])]
            ctr = Counter(names)
            for name, n in ctr.items():
                by_tool_turns[name].append(n)
    out = {}
    for name, ns in by_tool_turns.items():
        out[name] = {
            "n_turns_with_tool": len(ns),
            "mean_calls_when_present": float(fmean(ns)),
            "parallel_fraction_when_present": parallel_fraction(ns),
        }
    return out


def pass_at_k(trajs: List[dict]) -> Dict[str, float]:
    by_task: Dict[str, List[float]] = defaultdict(list)
    for r in trajs:
        by_task[r["task_id"]].append(float(r.get("reward", 0)))
    first = [rewards[0] for rewards in by_task.values() if rewards]
    best = [max(rewards) for rewards in by_task.values()]
    pass1 = fmean(first) if first else 0.0
    passk = fmean(best) if best else 0.0
    return {"pass@1": float(pass1), "pass@k": float(passk), "n_tasks": len(by_task)}


def _tool_ms(call: dict) -> float:
    """Tool wait in milliseconds. Prefers ``tool_ms``, which excludes ``/start``."""
    if "tool_ms" in call:
        return float(call["tool_ms"])
    return float(call.get("latency_ms", 0.0))


def cache_stats(trajs: List[dict]) -> Dict[str, float]:
    hits = total = 0
    lat = []
    tool_s = []
    for r in trajs:
        for t in r.get("turns", []):
            for c in t.get("calls", []):
                total += 1
                hits += int(bool(c.get("cache_hit")))
                lat.append(float(c.get("latency_ms", 0)))
                tool_s.append(_tool_ms(c) / 1000.0)
    return {
        "n_calls": total,
        "hit_rate": hits / total if total else 0.0,
        "median_latency_ms": float(median(lat)) if lat else 0.0,
        "mean_latency_ms": float(fmean(lat)) if lat else 0.0,
        "median_tool_s": float(median(tool_s)) if tool_s else 0.0,
    }


def _iter_calls(trajs: List[dict]):
    """Yield every logged tool call, in rollout order."""
    for row in trajs:
        for turn in row.get("turns", []):
            for call in turn.get("calls", []):
                yield call


def inflight_stats(trajs: List[dict]) -> Dict[str, float]:
    """Tool time an in-flight join did not execute a second time.

    ``saved_tool_s`` sums the leader's execution for each joined call whose
    leader was a miss. ``inflight_wait_s`` is how long those joined calls waited.
    """
    n_inflight = n_miss = n_hit = 0
    saved_ms = 0.0
    wait_ms = 0.0
    for call in _iter_calls(trajs):
        source = "inflight" if call.get("coalesced") or call.get("source") == "inflight" else call.get("source")
        if source == "inflight":
            n_inflight += 1
            saved_ms += float(call.get("avoided_tool_ms", 0.0))
            wait_ms += _tool_ms(call)
        elif source == "hit":
            n_hit += 1
        elif source == "miss":
            n_miss += 1
    return {
        "n_inflight": float(n_inflight),
        "n_miss": float(n_miss),
        "n_hit": float(n_hit),
        "saved_tool_s": saved_ms / 1000.0,
        "inflight_wait_s": wait_ms / 1000.0,
    }


def epoch_stats(trajs: List[dict]) -> Dict[str, Dict[str, float]]:
    """Hit rate (Figure 5), mean reward (Figure 6), and median tool seconds (Table 2)."""
    grouped: Dict[int, List[dict]] = defaultdict(list)
    for row in trajs:
        grouped[int(row.get("epoch", 0))].append(row)
    out: Dict[str, Dict[str, float]] = {}
    for epoch, rows in sorted(grouped.items()):
        stats = cache_stats(rows)
        rewards = [float(row.get("reward", 0.0)) for row in rows]
        calls = list(_iter_calls(rows))
        complete = [
            call for call in calls
            if call.get("cache_hit", call.get("source") == "hit")
            and not call.get("coalesced")
            and call.get("source") != "inflight"
        ]
        known = [call for call in complete if call.get("producer_epoch") is not None]
        matched = [call for call in known if call.get("producer_command_ms") is not None]
        out[str(epoch)] = {
            "hit_rate": stats["hit_rate"],
            "n_calls": stats["n_calls"],
            "mean_reward": float(fmean(rewards)) if rewards else 0.0,
            "median_tool_s": stats["median_tool_s"],
            "matched_producer_command_s": sum(call["producer_command_ms"] for call in matched) / 1000.0,
            "total_tool_s": sum(_tool_ms(call) for call in calls) / 1000.0,
        }
    return out


def setup_vs_rest(trajs: List[dict], setup_steps: int = 3) -> Dict[str, float]:
    setup, rest = [], []
    for r in trajs:
        for t in r.get("turns", []):
            (setup if t["step"] < setup_steps else rest).append(t["n_calls"])
    return {
        "setup_parallel_fraction": parallel_fraction(setup),
        "rest_parallel_fraction": parallel_fraction(rest),
        "setup_mean_calls": float(fmean(setup)) if setup else 0.0,
        "rest_mean_calls": float(fmean(rest)) if rest else 0.0,
    }


def plot_cdf(counts: List[int], out: Path, title: str) -> None:
    """Write a calls-per-turn CDF. Matplotlib is imported only when a plot is drawn."""
    if not counts:
        return
    import matplotlib.pyplot as plt

    xs = sorted(float(count) for count in counts)
    ys = [(index + 1) / len(xs) for index in range(len(xs))]
    plt.figure(figsize=(5, 3.5))
    plt.step(xs, ys, where="post")
    plt.xlabel("tool calls per turn")
    plt.ylabel("CDF")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out)
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("traj", type=Path, help="trajectories.jsonl")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--setup-steps", type=int, default=3)
    args = ap.parse_args()
    out_dir = args.out_dir or args.traj.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    trajs = load_trajs(args.traj)
    counts = calls_per_turn(trajs)
    summary: Dict[str, Any] = {
        "n_rollouts": len(trajs),
        "n_turns": len(counts),
        "parallel_turn_fraction": parallel_fraction(counts),
        "mean_calls_per_turn": float(fmean(counts)) if counts else 0.0,
        "max_calls_per_turn": int(max(counts)) if counts else 0,
        "per_tool": per_tool_stats(trajs),
        "pass": pass_at_k(trajs),
        "cache": cache_stats(trajs),
        "epochs": epoch_stats(trajs),
        "setup_vs_rest": setup_vs_rest(trajs, args.setup_steps),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    # CSV of calls/turn
    with (out_dir / "calls_per_turn.csv").open("w") as f:
        f.write("calls_per_turn\n")
        for c in counts:
            f.write(f"{c}\n")
    plot_cdf(counts, out_dir / "cdf_calls_per_turn.png", "CDF of calls/turn")

    # Per-tool CDFs
    by_tool: Dict[str, List[int]] = defaultdict(list)
    for r in trajs:
        for t in r.get("turns", []):
            ctr = Counter(c["name"] for c in t.get("calls", []))
            for name, n in ctr.items():
                by_tool[name].append(n)
    for name, ns in by_tool.items():
        plot_cdf(ns, out_dir / f"cdf_calls_per_turn_{name}.png", f"CDF calls/turn ({name})")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
