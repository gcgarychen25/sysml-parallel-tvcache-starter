"""Bash workspace on this machine, one directory per rollout.

The official hello-world check reads ``/app/hello.txt`` inside the task
container. This sandbox grades the same file in the rollout directory so a
one-task MLX run does not need Docker.
"""

from __future__ import annotations

import asyncio
import shutil
import tempfile
from pathlib import Path

from terminal_bench_grpo.bash_tool import BashToolCall


class LocalWorkspace:
    """Run bash in a temporary directory and remember how many commands executed."""

    def __init__(self, task_id: str):
        self.task_id = task_id
        self.workspace: Path | None = None
        self.executions = 0

    async def start(self) -> None:
        self.workspace = Path(tempfile.mkdtemp(prefix=f"tb-{self.task_id}-"))

    async def execute(self, call: BashToolCall) -> str:
        """Run one command. The caller counts a cache miss around this."""
        if self.workspace is None:
            await self.start()
        self.executions += 1
        return await self._run(call)

    async def materialize(self, commands: list[str]) -> None:
        """Replay commands into a fresh directory before grading.

        Cache hits skip ``execute``, so this directory would otherwise miss
        their files. The replay does not increment ``executions``.
        """
        await self.stop()
        await self.start()
        for command in commands:
            await self._run(BashToolCall(command))

    async def _run(self, call: BashToolCall) -> str:
        assert self.workspace is not None
        process = await asyncio.create_subprocess_exec(
            "bash",
            "-lc",
            call.command,
            cwd=self.workspace,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            output, _ = await asyncio.wait_for(process.communicate(), timeout=30)
        except TimeoutError:
            process.kill()
            await process.wait()
            return "timeout\n"
        text = (output or b"").decode(errors="replace")
        return text[-2000:]

    async def grade(self) -> bool:
        """Grade the workspace file the hello-world tests look for."""
        return self.passed()

    def passed(self) -> bool:
        """True when hello-world left the expected file in this workspace."""
        if self.task_id != "hello-world" or self.workspace is None:
            return False
        path = self.workspace / "hello.txt"
        if not path.is_file():
            return False
        return path.read_text().strip() == "Hello, world!"

    async def stop(self) -> None:
        if self.workspace is not None:
            shutil.rmtree(self.workspace, ignore_errors=True)
            self.workspace = None
