"""Execute one rollout's bash commands against a shared TCG.

Warm sandboxes come from the step's shelf, so ``/start`` is not part of
``tool_ms``. The no-cache arm never calls ``find`` or ``insert``.
"""

from __future__ import annotations

import time
from typing import Optional

from terminal_bench_grpo.bash_tool import BashToolCall
from terminal_bench_grpo.grpo.reward import terminal_bench_reward
from terminal_bench_grpo.grpo.shelf import attach_fork_bank
from terminal_bench_grpo.grpo.tcg import InProcessTcg
from terminal_bench_grpo.parallel_batch import _prefix_hash, _singleflight
from terminal_bench_grpo.tb_tasks import TbTask
from tvclient import Sandbox, TvcacheToolExecutor


class MemoryRuntime:
    """CPU runtime: in-process TCG plus sandboxes from the warm shelf."""

    def __init__(
        self,
        tcg: InProcessTcg,
        sandbox_cls: type,
        *,
        use_cache: bool,
        bank=None,
    ):
        self.tcg = tcg
        self.sandbox_cls = sandbox_cls
        self.use_cache = use_cache
        self.bank = bank

    async def run(
        self,
        task: TbTask,
        commands: Optional[list[str]],
        *,
        trial: int,
        epoch: int,
        policy_version: int,
    ) -> dict:
        """Run one rollout and return a trajectory row."""
        format_ok = commands is not None
        warmup_ms = 0.0
        environment = self.bank.take(task.task_id) if self.bank is not None else None
        if environment is None:
            environment = self.sandbox_cls(task.task_id)
            started = time.perf_counter()
            await environment.start()
            warmup_ms = (time.perf_counter() - started) * 1000
        calls = []
        history: list[BashToolCall] = []
        try:
            for command in commands or []:
                call = BashToolCall(command)
                observation = await self._one(task.task_id, history, call, environment)
                history.append(call)
                calls.append(observation)
            tests_passed = False
            if format_ok:
                tests_passed, _text = await environment.run_tests()
        finally:
            await environment.stop()
        reward = terminal_bench_reward(format_ok=format_ok, tests_passed=tests_passed)
        return {
            "task_id": task.task_id,
            "trial": trial,
            "epoch": epoch,
            "reward": reward,
            "policy_version": policy_version,
            "warmup_ms": warmup_ms,
            "format_ok": format_ok,
            "turns": [
                {
                    "step": index,
                    "n_calls": 1,
                    "is_parallel": False,
                    "calls": [call],
                }
                for index, call in enumerate(calls)
            ],
        }

    async def _one(
        self,
        task_id: str,
        history: list[BashToolCall],
        call: BashToolCall,
        environment: Sandbox,
    ) -> dict:
        path = [item.serialize() for item in history] + [call.serialize()]
        started = time.perf_counter()
        cache_hit = False
        if self.use_cache:
            cached = await self.tcg.find(task_id, path)
            if cached is not None:
                value = cached
                cache_hit = True
            else:
                value = await environment.execute(call)
                await self.tcg.insert(task_id, path, value)
        else:
            value = await environment.execute(call)
        tool_ms = (time.perf_counter() - started) * 1000
        return {
            "call_id": call.call_id,
            "name": "bash",
            "args": {"command": call.command},
            "cache_hit": cache_hit,
            "latency_ms": tool_ms,
            "tool_ms": tool_ms,
            "warmup_ms": 0.0,
            "result_preview": (value or "")[:500],
        }


async def observe_cached_call(
    executor: TvcacheToolExecutor,
    history: list[BashToolCall],
    call: BashToolCall,
    *,
    join: bool = True,
    producers: dict[tuple[str, tuple[str, ...]], tuple[int, float]] | None = None,
) -> dict:
    """One TVCache lookup. Identical in-flight calls share that execution.

    Design A: concurrent rollouts in this process that miss the same bash key
    wait on the leader instead of starting a second sandbox command. ``/start``
    inside a miss is removed from ``tool_ms``. A join is ``source=inflight``.
    ``producers`` records the epoch and command time of a miss so a later hit
    can report the work it did not run again. The MLX run passes that map.
    """
    stateful = [item for item in history if item.will_mutate_state()]
    key = (executor.task_name, _prefix_hash(stateful), call.serialize())
    path = tuple(item.serialize() for item in [*stateful, call])

    async def _do() -> tuple[str, dict]:
        started = time.perf_counter()
        before = executor.total_executions
        value = await executor.lookup_or_execute(history + [call])
        wall_ms = (time.perf_counter() - started) * 1000
        warmup_ms = float(getattr(executor, "last_warmup_ms", 0.0) or 0.0)
        tool_ms = max(0.0, wall_ms - warmup_ms)
        hit = executor.total_executions == before
        producer = producers.get((executor.task_name, path)) if hit and producers is not None else None
        return value, {
            "producer_epoch": producer[0] if producer is not None else None,
            "producer_command_ms": producer[1] if producer is not None else None,
            "call_id": call.call_id,
            "name": "bash",
            "args": {"command": call.command},
            "cache_hit": hit,
            "coalesced": False,
            "source": "hit" if hit else "miss",
            "latency_ms": tool_ms,
            "tool_ms": tool_ms,
            "leader_tool_ms": tool_ms,
            "avoided_tool_ms": 0.0,
            "warmup_ms": warmup_ms,
            "result_preview": (value or "")[:500],
        }

    _value, meta = await _singleflight(key, _do) if join else await _do()
    if meta.get("coalesced"):
        meta["source"] = "inflight"
    return meta


class ExecutorRuntime:
    """Live runtime: one TvcacheToolExecutor per rollout and a shared ForkBank.

    The bank is warmed by the training step before rollouts start. This runtime
    does not open or close the TVCache server.
    """

    def __init__(self, sandbox_cls: type, bank, *, host: str, port: int):
        self.sandbox_cls = sandbox_cls
        self.bank = bank
        self.host = host
        self.port = port

    async def run(
        self,
        task: TbTask,
        commands: Optional[list[str]],
        *,
        trial: int,
        epoch: int,
        policy_version: int,
    ) -> dict:
        format_ok = commands is not None
        calls = []
        history: list[BashToolCall] = []
        warmup_ms = 0.0
        async with TvcacheToolExecutor(
            self.sandbox_cls,
            BashToolCall,
            task.task_id,
            host=self.host,
            port=self.port,
        ) as executor:
            executor.set_rollout_id(f"{task.task_id}-e{epoch}-t{trial}")
            attach_fork_bank(executor, self.bank)
            for command in commands or []:
                call = BashToolCall(command)
                observation = await observe_cached_call(executor, history, call)
                warmup_ms += float(observation["warmup_ms"])
                history.append(call)
                calls.append(observation)
            tests_passed = False
            if format_ok:
                tests_passed = await _grade(executor.rollout_sandbox, self.sandbox_cls, task.task_id)
        reward = terminal_bench_reward(format_ok=format_ok, tests_passed=tests_passed)
        return {
            "task_id": task.task_id,
            "trial": trial,
            "epoch": epoch,
            "reward": reward,
            "policy_version": policy_version,
            "warmup_ms": warmup_ms,
            "format_ok": format_ok,
            "turns": [
                {"step": index, "n_calls": 1, "is_parallel": False, "calls": [call]}
                for index, call in enumerate(calls)
            ],
        }


async def _grade(sandbox: Optional[Sandbox], sandbox_cls: type, task_id: str) -> bool:
    """Run ``/test`` on the rollout sandbox, starting a fresh one if needed."""
    owns = False
    if sandbox is None:
        sandbox = sandbox_cls(task_id)
        await sandbox.start()
        owns = True
    try:
        passed, _text = await sandbox.run_tests()
        return passed
    finally:
        if owns:
            await sandbox.stop()
