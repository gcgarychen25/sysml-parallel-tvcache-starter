"""Load Terminal-Bench tasks from container-manager task directories.

The cache key is the task directory name. It is not a live container id.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


EASY_TASKS = Path("vendor/container-manager/tasks_easy_network_skip")
MEDIUM_TASKS = Path("vendor/container-manager/tasks_medium_network_skip")


@dataclass(frozen=True)
class TbTask:
    """One terminal-bench prompt."""

    task_id: str
    instruction: str
    task_dir: Path


def load_tasks(tasks_root: Path, limit: int = 0) -> list[TbTask]:
    """Return tasks that have a ``task.yaml`` instruction, in directory order.

    ``limit`` of 0 keeps the full split (95 medium, or the easy split).
    """
    root = Path(tasks_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Terminal-Bench tasks root does not exist: {root}")
    tasks: list[TbTask] = []
    for task_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        config_path = task_dir / "task.yaml"
        if not config_path.is_file():
            continue
        document = yaml.safe_load(config_path.read_text()) or {}
        instruction = str(document.get("instruction") or "").strip()
        if not instruction:
            continue
        tasks.append(TbTask(task_id=task_dir.name, instruction=instruction, task_dir=task_dir))
        if limit > 0 and len(tasks) >= limit:
            break
    if not tasks:
        raise FileNotFoundError(f"No task.yaml instructions under {root}")
    return tasks
