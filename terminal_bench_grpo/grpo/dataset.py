"""Write the veRL parquet for a terminal-bench split.

Each row is one task. veRL repeats it ``rollout.n`` times (k) inside the step.
``agent_name`` selects ``TerminalBenchAgentLoop``.
"""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from terminal_bench_grpo.grpo.prompts import chat_messages
from terminal_bench_grpo.tb_tasks import TbTask


def write_tb_parquet(tasks: list[TbTask], path: Path) -> Path:
    """Write ``tasks`` to a parquet file veRL's RLHFDataset can read."""
    prompt_type = pa.list_(
        pa.struct(
            [
                pa.field("role", pa.string()),
                pa.field("content", pa.string()),
            ]
        )
    )
    extra_type = pa.struct(
        [
            pa.field("index", pa.int64()),
            pa.field("task_id", pa.string()),
            pa.field("split", pa.string()),
        ]
    )
    reward_type = pa.struct(
        [
            pa.field("style", pa.string()),
            pa.field("ground_truth", pa.string()),
        ]
    )
    table = pa.table(
        {
            "prompt": pa.array([chat_messages(task) for task in tasks], type=prompt_type),
            "data_source": pa.array(["terminal-bench"] * len(tasks)),
            "agent_name": pa.array(["terminal_bench"] * len(tasks)),
            "reward_model": pa.array(
                [{"style": "rule", "ground_truth": ""} for _ in tasks],
                type=reward_type,
            ),
            "extra_info": pa.array(
                [
                    {"index": index, "task_id": task.task_id, "split": "train"}
                    for index, task in enumerate(tasks)
                ],
                type=extra_type,
            ),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return path
