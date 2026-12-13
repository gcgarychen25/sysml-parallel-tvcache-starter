"""veRL agent loop: bash in container-manager, shared TCG, then a reward mark.

veRL's stock tool loop creates and releases a tool on every call. Terminal-bench
needs one sandbox for the rollout and one TCG for the task, so this loop owns
a ``TvcacheToolExecutor`` and a process-local ``ForkBank``. The GRPO weight
update stays in veRL's trainer (``update_actor``); this file only rolls out.
"""

from __future__ import annotations

import json
import os
from typing import Any
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register
from verl.experimental.agent_loop.tool_parser import ToolParser
from verl.utils.profiler import simple_timer

from terminal_bench_grpo.bash_tool import BashToolCall
from terminal_bench_grpo.grpo.prompts import task_id_from_messages
from terminal_bench_grpo.grpo.reward import format_reward_mark, terminal_bench_reward
from terminal_bench_grpo.grpo.runtime import observe_cached_call
from terminal_bench_grpo.grpo.session import cache_enabled, get_worker_session, sandbox_cls
from terminal_bench_grpo.grpo.shelf import attach_fork_bank
from tvclient import TvcacheToolExecutor

_BASH_SCHEMA = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run one shell command in the task sandbox.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "The shell command."}},
            "required": ["command"],
        },
    },
}


@register("terminal_bench")
class TerminalBenchAgentLoop(AgentLoopBase):
    """Multi-turn bash rollout. The TCG server is external and is not restarted."""

    @classmethod
    def init_class(cls, config, tokenizer, **kwargs):
        if cls._class_initialized:
            return
        cls._class_initialized = True
        cls.tokenizer = tokenizer
        multi = config.actor_rollout_ref.rollout.multi_turn
        cls.max_user_turns = multi.max_user_turns
        cls.max_assistant_turns = multi.max_assistant_turns
        cls.max_parallel_calls = multi.max_parallel_calls
        cls.max_tool_response_length = multi.max_tool_response_length
        cls.tool_response_truncate_side = multi.tool_response_truncate_side
        cls.tool_schemas = [_BASH_SCHEMA]
        cls.tool_parser = ToolParser.get_tool_parser(multi.format, tokenizer)
        cls.prompt_length = config.actor_rollout_ref.rollout.prompt_length
        cls.response_length = config.actor_rollout_ref.rollout.response_length
        cls.system_prompt = tokenizer.apply_chat_template(
            [{}], add_generation_prompt=False, tokenize=True
        )
        cls.host = os.environ.get("TVCACHE_HOST", "127.0.0.1")
        cls.port = int(os.environ.get("TVCACHE_PORT", "7878"))

    async def run(self, messages: list[dict[str, Any]], sampling_params: dict[str, Any]) -> AgentLoopOutput:
        metrics: dict[str, float] = {}
        request_id = uuid4().hex
        task_id = task_id_from_messages(messages)
        session = get_worker_session()
        warmup_ms = await session.ensure_warm(task_id)
        prompt_ids = await self.loop.run_in_executor(
            None,
            lambda: self.tokenizer.apply_chat_template(
                messages,
                tools=self.tool_schemas,
                add_generation_prompt=True,
                tokenize=True,
            ),
        )
        response_mask: list[int] = []
        user_turns = 0
        assistant_turns = 0
        history: list[BashToolCall] = []
        observations: list[dict] = []
        format_ok = True
        use_cache = cache_enabled()

        async with TvcacheToolExecutor(
            sandbox_cls(),
            BashToolCall,
            task_id,
            host=self.host,
            port=self.port,
        ) as executor:
            executor.set_rollout_id(request_id)
            if use_cache:
                attach_fork_bank(executor, session.bank)
            while True:
                with simple_timer("generate_sequences", metrics):
                    response_ids = await self.server_manager.generate(
                        request_id=request_id,
                        prompt_ids=prompt_ids,
                        sampling_params=sampling_params,
                    )
                prompt_ids += response_ids
                response_mask += [1] * len(response_ids)
                assistant_turns += 1
                if len(response_mask) >= self.response_length:
                    break
                if self.max_assistant_turns and assistant_turns >= self.max_assistant_turns:
                    break
                if self.max_user_turns and user_turns >= self.max_user_turns:
                    break
                _content, tool_calls = await self.tool_parser.extract_tool_calls(response_ids)
                if not tool_calls:
                    break
                tool_messages = []
                with simple_timer("tool_calls", metrics):
                    for tool_call in tool_calls[: self.max_parallel_calls or len(tool_calls)]:
                        observation, ok = await self._bash(executor, history, tool_call, use_cache)
                        format_ok = format_ok and ok
                        if observation is None:
                            tool_messages.append({"role": "tool", "content": "invalid bash tool call"})
                            continue
                        history.append(BashToolCall(observation["args"]["command"]))
                        observations.append(observation)
                        tool_messages.append(
                            {"role": "tool", "content": observation["result_preview"]}
                        )
                if not tool_messages:
                    break
                tool_response_ids = await self.loop.run_in_executor(
                    None,
                    lambda messages=tool_messages: self.tokenizer.apply_chat_template(
                        messages, add_generation_prompt=True, tokenize=True
                    ),
                )
                tool_response_ids = tool_response_ids[len(self.system_prompt) :]
                if len(response_mask) + len(tool_response_ids) >= self.response_length:
                    break
                prompt_ids += tool_response_ids
                response_mask += [0] * len(tool_response_ids)
                user_turns += 1

            tests_passed = False
            if format_ok:
                tests_passed = await _grade_executor(executor, task_id)
            reward = terminal_bench_reward(format_ok=format_ok, tests_passed=tests_passed)
            self._append_mark(prompt_ids, response_mask, reward)
            self._log_row(
                task_id=task_id,
                reward=reward,
                warmup_ms=warmup_ms,
                observations=observations,
                format_ok=format_ok,
            )

        response_ids = prompt_ids[-len(response_mask) :]
        prompt_ids = prompt_ids[: len(prompt_ids) - len(response_mask)]
        return AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids[: self.response_length],
            response_mask=response_mask[: self.response_length],
            num_turns=user_turns + assistant_turns + 1,
            metrics=metrics,
        )

    async def _bash(self, executor, history, tool_call, use_cache: bool) -> tuple[dict | None, bool]:
        command = _command_from_call(tool_call)
        if command is None:
            return None, False
        call = BashToolCall(command)
        if not use_cache:
            sandbox = executor.rollout_sandbox
            if sandbox is None:
                sandbox = sandbox_cls()(executor.task_name)
                await sandbox.start()
                executor.rollout_sandbox = sandbox
            import time

            started = time.perf_counter()
            value = await sandbox.execute(call)
            tool_ms = (time.perf_counter() - started) * 1000
            observation = {
                "call_id": call.call_id,
                "name": "bash",
                "args": {"command": command},
                "cache_hit": False,
                "latency_ms": tool_ms,
                "tool_ms": tool_ms,
                "warmup_ms": 0.0,
                "result_preview": (value or "")[:500],
            }
            return observation, True
        observation = await observe_cached_call(executor, history, call)
        return observation, True

    def _append_mark(self, prompt_ids: list[int], response_mask: list[int], reward: float) -> None:
        mark_ids = self.tokenizer.encode(format_reward_mark(reward), add_special_tokens=False)
        if len(response_mask) + len(mark_ids) > self.response_length:
            return
        prompt_ids.extend(mark_ids)
        response_mask.extend([0] * len(mark_ids))

    def _log_row(self, **payload) -> None:
        path = os.environ.get("TB_TRAJ_PATH")
        if not path:
            return
        payload["epoch"] = int(os.environ.get("TB_EPOCH", "0"))
        payload["turns"] = [
            {"step": index, "n_calls": 1, "calls": [call]}
            for index, call in enumerate(payload.pop("observations"))
        ]
        with open(path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload) + "\n")


def _command_from_call(tool_call) -> str | None:
    if getattr(tool_call, "name", "") != "bash":
        return None
    try:
        arguments = json.loads(tool_call.arguments or "{}")
    except (TypeError, json.JSONDecodeError):
        return None
    command = arguments.get("command") if isinstance(arguments, dict) else None
    if not isinstance(command, str) or not command.strip():
        return None
    return command


async def _grade_executor(executor: TvcacheToolExecutor, task_id: str) -> bool:
    from terminal_bench_grpo.grpo.runtime import _grade

    return await _grade(executor.rollout_sandbox, sandbox_cls(), task_id)
