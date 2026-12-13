"""Compare ready cache hits with in-flight joins on fixed Terminal-Bench traces."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import json
from pathlib import Path
import re


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_task(task_dir, trials, include_requested_wait):
    events = []
    counts = Counter()
    seen = set()
    for path in sorted(task_dir.glob("*/terminal-tool-calls.jsonl")):
        trial = int(re.search(r"\.(\d+)-of-", path.parent.name).group(1))
        if trial > trials:
            continue
        if trial in seen:
            raise ValueError(f"Duplicate trial {trial} in {task_dir}")
        seen.add(trial)
        turns = read_jsonl(path.with_name("terminal-turns.jsonl"))
        starts = [row["started_at_s"] for row in turns]
        counts["turns"] += len(turns)
        counts["multi_command_turns"] += sum(row["commands_dispatched"] > 1 for row in turns)
        mapped = Counter()
        history = []
        for call in read_jsonl(path):
            start = call["started_at_s"]
            i = bisect_right(starts, start) - 1
            if (i < 0 or turns[i]["episode"] != call["episode"]
                    or start > starts[i] + turns[i]["turn_wait_s"] + 0.01):
                i = None
                counts["calls_without_logged_turn"] += 1
            else:
                mapped[i] += 1
            command = call["arguments"]["keystrokes"]
            if include_requested_wait:
                command = (command, call.get("requested_wait_s"))
            history.append(command)
            events.append((start, trial, i, tuple(history), call["terminal_wait_s"],
                           call["dispatch_status"] == "returned"))
        if any(mapped[i] != turn["commands_dispatched"] for i, turn in enumerate(turns)):
            raise ValueError(f"Call counts disagree with logged turns in {path}")
    if seen != set(range(1, trials + 1)):
        raise ValueError(f"Missing trials in {task_dir}: found {sorted(seen)}")
    return sorted(events, key=lambda event: event[0]), counts


def replay(events, join_in_flight):
    owners = defaultdict(list)
    hits_by_turn = set()
    counts = Counter(ready_hits=0, in_flight_joins=0, reuse_turns=0, wait_saved_s=0.0)
    for start, trial, turn, key, wait, returned in events:
        if not returned:
            continue
        counts["returned_calls"] += 1
        # A prior returned dispatch is a proxy for when a result becomes available.
        earlier = [end for owner, end in owners[key] if owner != trial]
        if earlier and (min(earlier) <= start or join_in_flight):
            remaining = max(0.0, min(earlier) - start)
            counts["ready_hits" if remaining == 0 else "in_flight_joins"] += 1
            counts["wait_saved_s"] += wait - remaining
            if turn is not None:
                hits_by_turn.add((trial, turn))
        else:
            owners[key].append((trial, start + wait))
    counts["reuse_turns"] = len(hits_by_turn)
    return counts


def summarize(run, trials, include_requested_wait):
    totals = Counter()
    sequential = Counter()
    design_a = Counter()
    tasks = (run / "task-list.txt").read_text().splitlines()
    for task in tasks:
        events, counts = load_task(run / task, trials, include_requested_wait)
        totals.update(counts)
        totals["calls"] += len(events)
        totals["baseline_wait_s"] += sum(event[4] for event in events)
        sequential.update(replay(events, join_in_flight=False))
        design_a.update(replay(events, join_in_flight=True))
    for result in (sequential, design_a):
        result["call_reuse_rate"] = (result["ready_hits"] + result["in_flight_joins"]) / totals["calls"]
        result["turn_reuse_rate"] = result["reuse_turns"] / totals["turns"]
        result["wait_saved_fraction"] = result["wait_saved_s"] / totals["baseline_wait_s"]
    return {
        "tasks": tasks,
        "first_trials_per_task": trials,
        "include_requested_wait_in_key": include_requested_wait,
        "totals": totals,
        "sequential": sequential,
        "design_a": design_a,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps({
        "exact_keystroke_prefix": summarize(args.run, args.trials, False),
        "exact_keystroke_and_wait_prefix": summarize(args.run, args.trials, True),
    }, indent=2))
