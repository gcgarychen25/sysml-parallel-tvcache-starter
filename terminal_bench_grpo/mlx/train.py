"""Run terminal-bench GRPO on Apple MLX.

``--grpo-update`` loads the 4-bit Qwen, keeps one LoRA adapter and one cache
across epochs, and steps AdamW. Without that flag the command only measures
cache hits with the same sampler loop. The GPU trainer is
``terminal_bench_grpo.gpu``.
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from terminal_bench_grpo.tb_tasks import EASY_TASKS, load_tasks


def _select_task(tasks_root: Path, task_id: str):
    """Return the named task from a terminal-bench task directory."""
    tasks = load_tasks(tasks_root, 0)
    for task in tasks:
        if task.task_id == task_id:
            return task
    raise FileNotFoundError(f"No task named {task_id} under {tasks_root}")


async def _run(args: argparse.Namespace) -> None:
    """Dispatch the measurement loop or the LoRA training loop."""
    from terminal_bench_grpo.mlx.grpo import run_close_training
    from terminal_bench_grpo.mlx.rollout import MlxBashSampler, run_mlx_measurement

    names = [part.strip() for part in args.task_id.split(",") if part.strip()]
    tasks_root = Path(args.tasks_root)
    tasks = []
    for name in names:
        try:
            tasks.append(_select_task(tasks_root, name))
        except FileNotFoundError:
            tasks_root = EASY_TASKS
            tasks.append(_select_task(tasks_root, name))
    if args.grpo_update:
        await run_close_training(
            tasks=tasks,
            epochs=args.epochs,
            group_size=args.group_size,
            max_turns=min(args.max_turns, 2),
            out_dir=args.out_dir,
            model_id=args.mlx_model,
            sandbox=args.sandbox,
        )
        return
    sampler = MlxBashSampler(args.mlx_model)
    rows = await run_mlx_measurement(
        task=tasks[0],
        sampler=sampler,
        epochs=args.epochs,
        group_size=args.group_size,
        max_turns=args.max_turns,
        use_cache=not args.no_cache,
        join=not args.no_inflight,
        out_path=args.out_dir / "trajectories.jsonl",
        sandbox=args.sandbox,
    )
    print(f"mlx task={tasks[0].task_id} rollouts={len(rows)} epochs={args.epochs}")


def main() -> None:
    """Parse the local MLX flags. Defaults are a short check, not the 10-epoch run."""
    parser = argparse.ArgumentParser(description="Terminal-bench GRPO on Apple MLX")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/tb-grpo-mlx"))
    parser.add_argument("--tasks-root", default=str(EASY_TASKS))
    parser.add_argument("--task-id", default="hello-world")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--group-size", type=int, default=2)
    parser.add_argument("--max-turns", type=int, default=2)
    parser.add_argument("--mlx-model", default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    parser.add_argument("--sandbox", choices=["local", "container"], default="local")
    parser.add_argument("--grpo-update", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--no-inflight", action="store_true")
    args = parser.parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
