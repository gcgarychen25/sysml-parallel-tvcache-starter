"""Count fixed-trace cross-rollout reuse candidates with an exact keystroke prefix."""

from collections import defaultdict
from itertools import combinations
from pathlib import Path
import json
import sys

run = Path(sys.argv[1])


def read_trial(path):
    history = []
    entries = []
    for sequence, line in enumerate(path.read_text().splitlines()):
        row = json.loads(line)
        # Ignore agent-suggested wait for the match key, but retain the actual
        # timestamp and observed dispatch/wait interval in the simulation.
        keys = json.dumps(row["arguments"]["keystrokes"], sort_keys=True)
        key = (*history, keys)
        entries.append((row["started_at_s"], path.parent.name, sequence, key,
                        row["terminal_wait_s"], row["dispatch_status"] == "returned"))
        history.append(keys)
    return entries


def simulate(selected):
    prior_finishes = defaultdict(dict)
    metrics = dict(calls=0, ready_matches=0, overlapping_matches=0, wait_s=0.0,
                   candidate_wait_s=0.0, ideal_wait_saved_s=0.0)
    for started, trial, _, key, wait_s, returned in sorted(e for t in selected for e in t):
        metrics["calls"] += 1
        metrics["wait_s"] += wait_s
        owners = prior_finishes[key]
        matches = [finished for other, finished in owners.items() if other != trial]
        if returned and matches:
            remaining = max(0, min(matches) - started)
            metrics["overlapping_matches" if remaining else "ready_matches"] += 1
            metrics["candidate_wait_s"] += wait_s
            metrics["ideal_wait_saved_s"] += max(0, wait_s - remaining)
        if returned:
            owners[trial] = started + wait_s
    return metrics


def average_subsets(trials, k):
    totals = defaultdict(float)
    count = 0
    for subset in combinations(trials, k):
        for name, value in simulate(subset).items():
            totals[name] += value
        count += 1
    means = {name: value / count for name, value in totals.items()}
    return {**means, "subsets": count}


paths_by_task = {
    task_dir.name: sorted(task_dir.glob("*/terminal-tool-calls.jsonl"))
    for task_dir in run.iterdir() if task_dir.is_dir()
}
report = {
    "method": "exact ordered terminal keystroke prefix within task; fixed observed timestamps; "
              "candidate matches assume equal starting state and zero cache lookup overhead",
    "scope": "tasks with ten traced rollouts enter every rollout-count comparison",
    "trace_coverage": {task: len(paths) for task, paths in paths_by_task.items()},
    "cohorts": {},
}
declared_tasks = (run / "task-list.txt").read_text().splitlines()
report["trace_coverage"] = {task: len(paths_by_task.get(task, [])) for task in declared_tasks}
eligible = {
    task: [read_trial(path) for path in paths] for task, paths in paths_by_task.items()
    if task in declared_tasks and len(paths) == 10
}
for k in (3, 5, 10):
    per_task = {task: average_subsets(trials, k) for task, trials in eligible.items()}
    calls = sum(row["calls"] for row in per_task.values())
    matches = sum(row["ready_matches"] + row["overlapping_matches"] for row in per_task.values())
    wait_s = sum(row["wait_s"] for row in per_task.values())
    saved = sum(row["ideal_wait_saved_s"] for row in per_task.values())
    report["cohorts"][k] = {
        "tasks": sorted(eligible), "match_fraction": matches / calls if calls else None,
        "ideal_wait_saved_fraction": saved / wait_s if wait_s else None, "per_task": per_task,
    }
(run / "rollout-reuse-replay.json").write_text(json.dumps(report, indent=2) + "\n")
