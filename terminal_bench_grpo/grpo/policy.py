"""Sampling interface shared by the CPU stand-in and the GPU actor."""

from __future__ import annotations

from typing import Optional, Protocol

from terminal_bench_grpo.tb_tasks import TbTask


class Policy(Protocol):
    """Sample bash commands, then take one GRPO step and refresh the sampler."""

    version: int

    async def sample(self, task: TbTask, trial: int) -> Optional[list[str]]:
        """Return bash commands, or None when the tool format is invalid."""

    async def update(self, rows: list[dict], grouped_advantages: list[list[float]]) -> None:
        """Apply the group advantages and reload the sampler."""
