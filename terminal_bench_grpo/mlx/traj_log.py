"""Append terminal-bench rollout rows for the in-flight join measurement."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows has no fcntl
    fcntl = None


def trajectory_path(fallback: str = "") -> str:
    """Where rollout rows are appended. The env var wins over the agent config."""
    return os.environ.get("TB_TRAJ_PATH", "").strip() or str(fallback or "").strip()


def append_trajectory(path: str, payload: dict) -> None:
    """Append one JSON rollout. Concurrent rollouts in this process share the file."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    line = json.dumps(payload) + "\n"
    with open(path, "a", encoding="utf-8") as stream:
        if fcntl is not None:
            fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(line)
        stream.flush()
    if not getattr(append_trajectory, "announced", False):
        print(f"[tb-traj] {path}", flush=True)
        append_trajectory.announced = True


def warn_missing_trajectory() -> None:
    """Say once that this process has nowhere to record in-flight joins."""
    if getattr(warn_missing_trajectory, "announced", False):
        return
    print("[tb-traj] missing path; inflight joins will not be recorded", flush=True)
    warn_missing_trajectory.announced = True


def validate_training_trace(
    path: Path, task_ids: set[str], epochs: int, rollouts: int, *,
    batch_size: int, use_cache: bool, join: bool,
) -> None:
    """Reject runs that bypassed the agent loop or logged an incomplete sample."""
    if not path.is_file():
        raise RuntimeError(f"No Terminal-Bench trajectory file at {path}")
    # veRL drops the final incomplete prompt batch.
    tasks_per_epoch = len(task_ids) - len(task_ids) % batch_size
    expected = {epoch: tasks_per_epoch * rollouts for epoch in range(1, epochs + 1)}
    actual = Counter()
    per_task = Counter()
    seen = set()
    logged_calls = 0
    sources = {"hit", "miss"} if use_cache else {"direct"}
    if use_cache and join:
        sources.add("inflight")
    with path.open() as rows:
        for line in rows:
            row = json.loads(line)
            if row["split"] != "train":
                continue
            epoch, task, rollout_id = row["epoch"], row["task_id"], row["rollout_id"]
            if task not in task_ids or rollout_id in seen:
                raise RuntimeError(f"Unexpected task or duplicate rollout in {path}")
            seen.add(rollout_id)
            actual[epoch] += 1
            per_task[epoch, task] += 1
            for turn in row["turns"]:
                for call in turn["calls"]:
                    if call["source"] not in sources:
                        raise RuntimeError(f"Unexpected source {call['source']!r} in {path}")
                    logged_calls += 1
    if actual != expected or any(count != rollouts for count in per_task.values()) or not logged_calls:
        raise RuntimeError(
            f"Incomplete Terminal-Bench trace at {path}: "
            f"expected {expected} training rollouts by epoch, got {dict(actual)}, "
            f"with {logged_calls} tool calls"
        )
