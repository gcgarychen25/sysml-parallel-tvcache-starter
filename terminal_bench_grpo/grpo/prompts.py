"""Chat prompts for the terminal-bench GRPO agent."""

from __future__ import annotations

from terminal_bench_grpo.tb_tasks import TbTask

TB_SYSTEM = """You solve the task in a Linux sandbox by calling the bash tool.
Each call is a JSON tool call named bash with a single string argument, command.
Do not invent other tools. When the task is finished, stop calling tools so the tests can run.
"""


def user_message(task: TbTask) -> str:
    """User turn. The first line is the stable task id, not a container id."""
    return f"task_id: {task.task_id}\n\n{task.instruction}"


def task_id_from_messages(messages: list[dict]) -> str:
    """Read the task id the dataset embedded in the user message."""
    for message in messages:
        if message.get("task_id"):
            return str(message["task_id"])
        content = message.get("content") or ""
        first = content.splitlines()[0] if content else ""
        if first.startswith("task_id:"):
            return first.split(":", 1)[1].strip()
    raise ValueError("terminal-bench rollout is missing task_id")


def chat_messages(task: TbTask) -> list[dict[str, str]]:
    """System plus user messages stored in the veRL parquet."""
    return [
        {"role": "system", "content": TB_SYSTEM},
        {"role": "user", "content": user_message(task)},
    ]
