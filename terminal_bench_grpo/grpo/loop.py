"""Paper terminal-bench step: warm, k rollouts, GRPO update, same TCG.

One epoch walks the task list in batches of B. Each task gets k rollouts that
share ``task_id``. Advantages are the group mean. The policy update reloads
the sampler. The TCG object (or the external tvcache process) is not rebuilt
between epochs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from terminal_bench_grpo.grpo.advantages import grpo_advantages
from terminal_bench_grpo.grpo.policy import Policy
from terminal_bench_grpo.grpo.runtime import ExecutorRuntime, MemoryRuntime
from terminal_bench_grpo.grpo.shelf import WarmShelf, warm_step_bank
from tvclient import ForkBank
from terminal_bench_grpo.grpo.tcg import InProcessTcg
from terminal_bench_grpo.tb_tasks import TbTask


def _batches(tasks: list[TbTask], batch_size: int) -> list[list[TbTask]]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    return [tasks[start : start + batch_size] for start in range(0, len(tasks), batch_size)]


async def run_training(
    *,
    tasks: list[TbTask],
    policy: Policy,
    tcg: InProcessTcg,
    sandbox_cls: type,
    epochs: int,
    batch_size: int,
    group_size: int,
    use_cache: bool,
    out_path: Optional[Path] = None,
    bank=None,
    cache_backend: str = "memory",
    tvcache_host: str = "127.0.0.1",
    tvcache_port: int = 7878,
) -> list[dict]:
    """Run E epochs. ``tcg`` is the same object on the way out as on the way in.

    ``cache_backend='tvcache'`` uses the already-running Rust server and a
    ForkBank. ``memory`` is the in-process TCG used by CPU tests. Neither
    backend starts or stops the server.
    """
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if group_size < 1:
        raise ValueError("group_size must be positive")
    task_ids = [task.task_id for task in tasks]
    if bank is None and use_cache and cache_backend == "tvcache":
        bank = ForkBank(
            sandbox_cls,
            tasks=task_ids,
            warm_roots_per_task=group_size,
            host=tvcache_host,
            port=tvcache_port,
        )
    if bank is None:
        bank = WarmShelf(sandbox_cls, copies=group_size)
    if use_cache and cache_backend == "tvcache":
        runtime = ExecutorRuntime(sandbox_cls, bank, host=tvcache_host, port=tvcache_port)
    else:
        runtime = MemoryRuntime(tcg, sandbox_cls, use_cache=use_cache, bank=bank)
    rows: list[dict] = []
    output = None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        output = out_path.open("w", encoding="utf-8")
    try:
        for epoch in range(epochs):
            for batch in _batches(tasks, batch_size):
                step_warmup_ms = await warm_step_bank(bank, [task.task_id for task in batch])
                batch_rows: list[dict] = []
                grouped: list[list[float]] = []
                for task in batch:
                    group_rows = []
                    for trial in range(group_size):
                        commands = await policy.sample(task, trial)
                        row = await runtime.run(
                            task,
                            commands,
                            trial=trial,
                            epoch=epoch,
                            policy_version=policy.version,
                        )
                        row["step_warmup_ms"] = step_warmup_ms
                        row["tcg_identity"] = tcg.identity
                        group_rows.append(row)
                    advantages = grpo_advantages([float(row["reward"]) for row in group_rows])
                    for row, advantage in zip(group_rows, advantages):
                        row["advantage"] = advantage
                    batch_rows.extend(group_rows)
                    grouped.append(advantages)
                await policy.update(batch_rows, grouped)
                for row in batch_rows:
                    row["policy_version_after"] = policy.version
                    rows.append(row)
                    if output is not None:
                        output.write(json.dumps(row) + "\n")
                        output.flush()
    finally:
        if output is not None:
            output.close()
        if bank is not None:
            await bank.stop()
    return rows
