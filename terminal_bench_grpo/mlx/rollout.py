"""One-task GRPO measurement on Apple MLX.

veRL stays on the GPU node. This runner samples bash with MLX, runs the k
rollouts of one task at the same time, and keeps one in-process TCG across
epochs. Design A joins through ``observe_cached_call``. The sampler weights
are not updated; advantages are recorded so the trajectory matches the GRPO
group.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Protocol

from terminal_bench_grpo.analyze import epoch_stats, inflight_stats
from terminal_bench_grpo.bash_tool import BashToolCall
from terminal_bench_grpo.grpo.advantages import grpo_advantages
from terminal_bench_grpo.mlx.workspace import LocalWorkspace
from terminal_bench_grpo.sandbox import ContainerSandbox
from terminal_bench_grpo.grpo.prompts import TB_SYSTEM, user_message
from terminal_bench_grpo.grpo.reward import terminal_bench_reward
from terminal_bench_grpo.grpo.runtime import observe_cached_call
from terminal_bench_grpo.grpo.tcg import InProcessTcg
from terminal_bench_grpo.tb_tasks import TbTask

_FENCE = re.compile(r"```(?:bash|sh)?\s*\n(.*?)```", re.DOTALL)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_DONE = re.compile(r"^(done|finish|finished|no more tools)\.?$", re.IGNORECASE)
_DEFAULT_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"


class BashSampler(Protocol):
    """Next bash command, or None when the rollout should stop."""

    async def next_command(self, task: TbTask, transcript: str) -> str | None:
        """Return one command for this rollout."""


def parse_bash_command(text: str) -> str | None:
    """Pull the shell script out of a model reply. DONE means stop.

    A fenced bash block is one script. Taking only its first line dropped the
    rest of the solution, and a block that was cut off at the opening fence
    became the command ``bash``.
    """
    body = _THINK.sub("", text or "")
    fenced = _FENCE.search(body)
    if fenced is not None:
        script = fenced.group(1).strip()
        if not script or script.lower() in {"bash", "sh", "shell"}:
            return None
        return script
    for line in body.splitlines():
        command = line.strip().strip("`")
        if not command or command.startswith("#"):
            continue
        if command.lower().startswith("command:"):
            command = command.split(":", 1)[1].strip()
        command = _unwrap_tool_json(command)
        if command is None or _DONE.match(command) or command.lower().startswith("the command"):
            continue
        if command.lower() in {"bash", "sh", "shell"}:
            continue
        return command
    return None


def _unwrap_tool_json(command: str) -> str | None:
    """Use the shell string when the model returns a bash tool-call object.

    A bare tool name or a JSON object with no command is skipped. Running that
    text starts an interactive shell and waits until the sandbox timeout.
    """
    if not (command.startswith("{") and command.endswith("}")):
        return command
    try:
        payload = json.loads(command)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    found = _shell_from_payload(payload)
    return found


def _shell_from_payload(payload: dict) -> str | None:
    for key in ("argument", "arguments", "args"):
        found = _shell_from_value(payload.get(key))
        if found:
            return found
    for key in ("command", "cmd"):
        found = _shell_from_value(payload.get(key))
        if found:
            return found
    return None


def _shell_from_value(value: object) -> str | None:
    if isinstance(value, str):
        text = value.strip()
        if text and text.lower() not in {"bash", "sh", "shell"}:
            return text
        return None
    if isinstance(value, list):
        for item in value:
            found = _shell_from_value(item)
            if found:
                return found
        return None
    if isinstance(value, dict):
        return _shell_from_payload(value)
    return None


def render_prompt(tokenizer, task: TbTask, transcript: str) -> str:
    """Chat prompt shared by sampling and the GRPO loss."""
    messages = [
        {
            "role": "system",
            "content": (
                TB_SYSTEM
                + "Reply with the shell command itself. "
                + "Reply DONE when the task is finished."
            ),
        },
        {"role": "user", "content": f"{user_message(task)}\n\n{transcript}".strip()},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )


class MlxBashSampler:
    """MLX chat sampler. Generation is serialized; tool calls stay concurrent."""

    def __init__(
        self,
        model_id: str = _DEFAULT_MODEL,
        *,
        temperature: float = 1.0,
        max_tokens: int = 80,
        model=None,
        tokenizer=None,
    ):
        self.model_id = model_id
        self.temperature = temperature
        self.max_tokens = max_tokens
        if model is None or tokenizer is None:
            from mlx_lm import load

            model, tokenizer = load(model_id)
        self.model = model
        self.tokenizer = tokenizer
        self._lock = asyncio.Lock()
        self.version = 0

    async def next_command(self, task: TbTask, transcript: str) -> str | None:
        prompt = render_prompt(self.tokenizer, task, transcript)
        async with self._lock:
            # MLX metal state is thread-local. Keep generation on this thread.
            text = self._generate(prompt)
        return parse_bash_command(text)

    def _generate(self, prompt: str) -> str:
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        return generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=self.max_tokens,
            sampler=make_sampler(temp=self.temperature),
            verbose=False,
        )


class _TcgExecutor:
    """Duck-typed executor for ``observe_cached_call`` over the in-process TCG."""

    def __init__(self, tcg: InProcessTcg, sandbox: LocalWorkspace, *, use_cache: bool):
        self.tcg = tcg
        self.sandbox = sandbox
        self.use_cache = use_cache
        self.task_name = sandbox.task_id
        self.total_executions = 0
        self.last_warmup_ms = 0.0

    async def lookup_or_execute(self, calls: list[BashToolCall]) -> str:
        path = [call.serialize() for call in calls]
        if self.use_cache:
            cached = await self.tcg.find(self.task_name, path)
            if cached is not None:
                return cached
        self.total_executions += 1
        value = await self.sandbox.execute(calls[-1])
        if self.use_cache:
            await self.tcg.insert(self.task_name, path, value)
        return value


async def run_mlx_measurement(
    *,
    task: TbTask,
    sampler: BashSampler,
    epochs: int,
    group_size: int,
    max_turns: int,
    use_cache: bool,
    join: bool,
    out_path: Path,
    sandbox: str = "local",
) -> list[dict]:
    """Run k concurrent rollouts for several epochs on one shared TCG."""
    tcg = InProcessTcg()
    producers: dict[tuple[str, tuple[str, ...]], tuple[int, float]] = {}
    rows: list[dict] = []
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as stream:
        for epoch in range(epochs):
            group = await _one_epoch(
                task=task,
                sampler=sampler,
                tcg=tcg,
                producers=producers,
                epoch=epoch,
                group_size=group_size,
                max_turns=max_turns,
                use_cache=use_cache,
                join=join,
                sandbox=sandbox,
            )
            advantages = grpo_advantages([float(row["reward"]) for row in group])
            for row, advantage in zip(group, advantages):
                row["advantage"] = advantage
                row["tcg_identity"] = tcg.identity
                rows.append(row)
                stream.write(json.dumps(row) + "\n")
            stream.flush()
    summary = {"inflight": inflight_stats(rows), "epochs": epoch_stats(rows), "n_rollouts": len(rows)}
    print(json.dumps(summary, indent=2))
    return rows


async def _one_epoch(
    *,
    task: TbTask,
    sampler: BashSampler,
    tcg: InProcessTcg,
    producers: dict,
    epoch: int,
    group_size: int,
    max_turns: int,
    use_cache: bool,
    join: bool,
    sandbox: str,
) -> list[dict]:
    sandboxes = [_open_sandbox(sandbox, task.task_id) for _ in range(group_size)]
    await asyncio.gather(*[box.start() for box in sandboxes])
    executors = [_TcgExecutor(tcg, box, use_cache=use_cache) for box in sandboxes]
    histories: list[list[BashToolCall]] = [[] for _ in range(group_size)]
    observations: list[list[dict]] = [[] for _ in range(group_size)]
    active = [True] * group_size
    try:
        for _turn in range(max_turns):
            commands = await asyncio.gather(
                *[
                    _next(sampler, task, histories[index], observations[index]) if active[index] else _none()
                    for index in range(group_size)
                ]
            )
            pending = [index for index, command in enumerate(commands) if command]
            if not pending:
                break
            results = await asyncio.gather(
                *[
                    _call(
                        executors[index],
                        histories[index],
                        commands[index] or "",
                        producers,
                        join=join,
                    )
                    for index in pending
                ]
            )
            for index, observation in zip(pending, results):
                command = commands[index] or ""
                call = BashToolCall(command)
                histories[index].append(call)
                observations[index].append(observation)
                if observation["source"] == "miss":
                    path = tuple(item.serialize() for item in histories[index])
                    producers[(task.task_id, path)] = (epoch, float(observation["tool_ms"]))
            for index, command in enumerate(commands):
                if active[index] and not command:
                    active[index] = False
        rows = []
        for trial, box in enumerate(sandboxes):
            calls = observations[trial]
            if _side_effects_missing(calls):
                await box.materialize([call["args"]["command"] for call in calls])
            format_ok = bool(calls)
            passed = await box.grade() if format_ok else False
            rows.append(
                {
                    "task_id": task.task_id,
                    "trial": trial,
                    "epoch": epoch,
                    "reward": terminal_bench_reward(format_ok=format_ok, tests_passed=passed),
                    "policy_version": getattr(sampler, "version", 0),
                    "format_ok": format_ok,
                    "sandbox_executions": box.executions,
                    "turns": [
                        {"step": step, "n_calls": 1, "calls": [call]}
                        for step, call in enumerate(observations[trial])
                    ],
                }
            )
        return rows
    finally:
        for sandbox in sandboxes:
            await sandbox.stop()


class _ContainerToolSandbox:
    """One container-manager sandbox. ``/start`` is outside the tool timer."""

    def __init__(self, task_id: str):
        self.task_id = task_id
        self.inner = ContainerSandbox(task_id)
        self.executions = 0
        self._started = False

    async def start(self) -> None:
        if not self._started:
            await self.inner.start()
            self._started = True

    async def execute(self, call: BashToolCall) -> str:
        await self.start()
        self.executions += 1
        return await self.inner.execute(call)

    async def materialize(self, commands: list[str]) -> None:
        """Replay the rollout onto a fresh container before ``/test``.

        A cache hit returns stored stdout and does not write this container.
        The replay is off the tool clock and does not count as a cache miss.
        """
        if self._started:
            await self.stop()
        # stop() leaves the old env id set, and start() would fork that dead terminal.
        self.inner = ContainerSandbox(self.task_id)
        self._started = False
        await self.start()
        for command in commands:
            await self.inner.execute(BashToolCall(command))

    async def grade(self) -> bool:
        if not self._started:
            return False
        passed, _text = await self.inner.run_tests()
        return passed

    async def stop(self) -> None:
        if self._started:
            await self.inner.stop()
            self._started = False


def _open_sandbox(kind: str, task_id: str):
    """Local temp directory, or a real task container on :9901."""
    if kind == "container":
        return _ContainerToolSandbox(task_id)
    if kind == "local":
        return LocalWorkspace(task_id)
    raise ValueError(f"Unknown sandbox kind: {kind}")


async def _none() -> None:
    return None


async def _next(sampler: BashSampler, task: TbTask, history: list[BashToolCall], observations: list[dict]) -> str | None:
    lines = []
    for call, observation in zip(history, observations):
        lines.append(f"$ {call.command}\n{observation.get('result_preview', '')}")
    return await sampler.next_command(task, "\n".join(lines))


def _side_effects_missing(calls: list[dict]) -> bool:
    """True when this container did not run every command in the rollout."""
    return any(call.get("source") in {"hit", "inflight"} for call in calls)


async def _call(executor: _TcgExecutor, history: list[BashToolCall], command: str, producers: dict, *, join: bool) -> dict:
    call = BashToolCall(command)
    return await observe_cached_call(executor, history, call, join=join, producers=producers)
