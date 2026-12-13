"""Local MLX measurement loop, with a fake sampler so the test does not download a model."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

pytest.importorskip("yaml")
pytest.importorskip("httpx")
pytest.importorskip("tvclient")

from terminal_bench_grpo.mlx.rollout import parse_bash_command, run_mlx_measurement
from terminal_bench_grpo.tb_tasks import TbTask


class _SameCommand:
    def __init__(self, command: str):
        self.command = command
        self.version = 0

    async def next_command(self, task: TbTask, transcript: str) -> str | None:
        del task
        if transcript.strip():
            return None
        return self.command


def test_parse_bash_command_stops_on_done():
    assert parse_bash_command("```bash\nprintf 'Hello, world!\\n' > hello.txt\n```") == "printf 'Hello, world!\\n' > hello.txt"
    assert parse_bash_command("<think>plan</think>\nDONE") is None
    wrapped = '{"command": "bash", "argument": "echo \'Hello, world!\' > hello.txt"}'
    assert parse_bash_command(wrapped) == "echo 'Hello, world!' > hello.txt"
    arguments = '{"id": "bash", "arguments": ["echo hi > hello.txt"]}'
    assert parse_bash_command(arguments) == "echo hi > hello.txt"
    nested = '{"arguments": {"command": "echo hi > hello.txt"}}'
    assert parse_bash_command(nested) == "echo hi > hello.txt"
    assert parse_bash_command("bash\necho hi > hello.txt") == "echo hi > hello.txt"
    assert parse_bash_command("bash") is None
    script = "```bash\n#!/bin/bash\necho one > /app/a.txt\necho two >> /app/a.txt\n```"
    assert parse_bash_command(script) == "#!/bin/bash\necho one > /app/a.txt\necho two >> /app/a.txt"


def test_concurrent_rollouts_join_then_hit(tmp_path: Path):
    task = TbTask(task_id="hello-world", instruction="Create hello.txt", task_dir=Path("."))
    rows = asyncio.run(
        run_mlx_measurement(
            task=task,
            sampler=_SameCommand("printf 'Hello, world!\\n' > hello.txt"),
            epochs=2,
            group_size=3,
            max_turns=3,
            use_cache=True,
            join=True,
            out_path=tmp_path / "trajectories.jsonl",
        )
    )
    first = [row for row in rows if row["epoch"] == 0]
    second = [row for row in rows if row["epoch"] == 1]
    assert sum(row["sandbox_executions"] for row in first) == 1
    assert sum(row["sandbox_executions"] for row in second) == 0
    assert all(row["reward"] == 1.0 for row in first)
    assert all(row["reward"] == 1.0 for row in second)
    sources = {
        call["source"]
        for row in first
        for turn in row["turns"]
        for call in turn["calls"]
    }
    assert sources == {"miss", "inflight"}
    assert any(row["reward"] == 1.0 for row in first)
