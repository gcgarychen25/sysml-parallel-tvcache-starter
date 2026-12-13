"""CPU checks for the terminal-bench GRPO protocol."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

pytest.importorskip("yaml")
pytest.importorskip("httpx")
pytest.importorskip("pyarrow")
pytest.importorskip("tvclient")

from tvclient import Sandbox

from terminal_bench_grpo.analyze import epoch_stats
from terminal_bench_grpo.bash_tool import BashToolCall
from terminal_bench_grpo.grpo.runtime import observe_cached_call
from terminal_bench_grpo.grpo.advantages import grpo_advantages
from terminal_bench_grpo.grpo.dataset import write_tb_parquet
from terminal_bench_grpo.grpo.loop import run_training
from terminal_bench_grpo.grpo.reward import compute_score, terminal_bench_reward
from terminal_bench_grpo.grpo.shelf import WarmShelf, attach_fork_bank
from terminal_bench_grpo.grpo.tcg import InProcessTcg
from terminal_bench_grpo.sandbox import grade_test_payload
from terminal_bench_grpo.tb_tasks import TbTask, load_tasks


class FakeSandbox(Sandbox):
    """In-memory sandbox with no sleep. Tests pass only after a bash command."""

    def __init__(self, task_name: str, env_id: str | None = None):
        super().__init__(task_name, env_id)
        self.commands: list[str] = []
        self.started = False

    async def start(self) -> None:
        self.started = True
        self.env_id = self.env_id or f"live-{id(self)}"

    async def fork(self) -> "FakeSandbox":
        child = FakeSandbox(self.task_name)
        child.commands = list(self.commands)
        return child

    async def execute(self, tool_call) -> str:
        self.commands.append(tool_call.command)
        return "ok"

    async def run_tests(self) -> tuple[bool, str]:
        passed = bool(self.commands)
        return passed, "pass\n" if passed else "fail\n"

    async def stop(self) -> None:
        self.started = False


class ScriptedPolicy:
    """Fixed bash script used only by these tests. A zero advantage does not bump the version."""

    def __init__(self, commands: list[str] | None = None):
        self.commands = list(commands or ["echo ready", "pwd"])
        self.version = 0
        self.sampler_version = 0
        self.updates: list[list[float]] = []

    async def sample(self, task: TbTask, trial: int) -> list[str] | None:
        """Return the fixed commands. The task and trial do not change the script."""
        del task, trial
        return list(self.commands)

    async def update(self, rows: list[dict], grouped_advantages: list[list[float]]) -> None:
        """Record the step. A zero-advantage group leaves the version unchanged."""
        del rows
        flat = [advantage for group in grouped_advantages for advantage in group]
        self.updates.append(flat)
        if any(advantage != 0.0 for advantage in flat):
            self.version += 1
            self.sampler_version = self.version


class AlternatingPolicy(ScriptedPolicy):
    """Even trials run bash. Odd trials are a bad tool format, so the group has spread."""

    async def sample(self, task: TbTask, trial: int) -> list[str] | None:
        del task
        if trial % 2 == 1:
            return None
        return ["echo ready", "pwd"]


def test_grpo_advantages_are_group_mean_centered():
    assert grpo_advantages([1, 0, 1, 0]) == [0.5, -0.5, 0.5, -0.5]


def test_reward_mapping():
    assert terminal_bench_reward(format_ok=True, tests_passed=True) == 1.0
    assert terminal_bench_reward(format_ok=True, tests_passed=False) == 0.0
    assert terminal_bench_reward(format_ok=False, tests_passed=True) == -1.0
    assert grade_test_payload(200, {"passed": True}) == (True, "pass\n")
    assert grade_test_payload(200, {"passed": False}) == (False, "fail\n")
    assert compute_score(solution_str="done [[TB_REWARD:1]]") == 1.0
    assert compute_score(solution_str="no mark") == -1.0


@pytest.mark.skipif(
    not Path("vendor/container-manager/tasks_medium_network_skip").is_dir(),
    reason="container-manager task tree is not checked out",
)
def test_load_one_medium_task():
    tasks = load_tasks(Path("vendor/container-manager/tasks_medium_network_skip"), limit=1)
    assert tasks[0].task_id
    assert tasks[0].instruction


def test_attach_fork_bank():
    class Stub:
        def __init__(self):
            self.bank = None

        def set_fork_bank(self, bank):
            self.bank = bank

    bank = object()
    executor = Stub()
    attach_fork_bank(executor, bank)
    assert executor.bank is bank


def test_epochs_share_one_tcg_and_hits_rise():
    task = TbTask(task_id="demo", instruction="say ready", task_dir=Path("."))
    tcg = InProcessTcg()
    identity = tcg.identity
    policy = AlternatingPolicy()
    bank = WarmShelf(FakeSandbox, copies=2)
    rows = asyncio.run(
        run_training(
            tasks=[task],
            policy=policy,
            tcg=tcg,
            sandbox_cls=FakeSandbox,
            epochs=2,
            batch_size=1,
            group_size=2,
            use_cache=True,
            bank=bank,
        )
    )
    assert tcg.identity == identity
    assert bank.warm_calls == 2
    assert all(row["warmup_ms"] == 0.0 for row in rows)
    assert policy.version == 2
    assert policy.sampler_version == policy.version
    by_epoch = epoch_stats(rows)
    assert by_epoch["1"]["hit_rate"] > by_epoch["0"]["hit_rate"]
    assert by_epoch["0"]["n_calls"] > 0


def test_no_cache_does_not_touch_the_tcg():
    task = TbTask(task_id="demo", instruction="say ready", task_dir=Path("."))
    tcg = InProcessTcg()
    asyncio.run(
        run_training(
            tasks=[task],
            policy=ScriptedPolicy(["echo ready"]),
            tcg=tcg,
            sandbox_cls=FakeSandbox,
            epochs=1,
            batch_size=1,
            group_size=2,
            use_cache=False,
            bank=WarmShelf(FakeSandbox, copies=2),
        )
    )
    assert tcg.find_calls == 0
    assert tcg.insert_calls == 0


def test_inflight_join_runs_the_command_once():
    class SlowExecutor:
        def __init__(self):
            self.task_name = "demo"
            self.total_executions = 0
            self.last_warmup_ms = 0.0
            self.starts = 0

        async def lookup_or_execute(self, calls):
            self.starts += 1
            await asyncio.sleep(0.05)
            self.total_executions += 1
            return calls[-1].command

    async def _both():
        return await asyncio.gather(
            observe_cached_call(executor, [], call),
            observe_cached_call(executor, [], call),
        )

    executor = SlowExecutor()
    call = BashToolCall("echo ready")
    first, second = asyncio.run(_both())
    assert executor.starts == 1
    sources = {first["source"], second["source"]}
    assert sources == {"miss", "inflight"}
    assert first["result_preview"] == "echo ready"
    assert second["result_preview"] == "echo ready"


def test_parquet_roundtrip(tmp_path: Path):
    task = TbTask(task_id="demo", instruction="do the thing", task_dir=Path("."))
    path = write_tb_parquet([task], tmp_path / "train.parquet")
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    assert table.column("agent_name")[0].as_py() == "terminal_bench"
    assert table.column("data_source")[0].as_py() == "terminal-bench"
    prompt = table.column("prompt")[0].as_py()
    assert prompt[1]["content"].startswith("task_id: demo")
