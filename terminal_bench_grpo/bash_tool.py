"""One bash command as a TVCache tool key.

Paper terminal-bench tool calls are shell commands (Section 4.1), not DeepSWE
editor XML and not tmux keystroke prefixes. Every command is stateful unless
it is listed in ``READONLY_COMMANDS``. That set is empty on purpose: a later
allowlist can opt commands out of the stateful prefix without changing callers.
"""

from __future__ import annotations

from typing import Optional

from tvclient import ToolCall

# Exact command strings that do not extend the stateful cache prefix.
READONLY_COMMANDS: frozenset[str] = frozenset()


class BashToolCall(ToolCall):
    """A single shell command executed in the task sandbox."""

    def __init__(self, command: str, call_id: Optional[str] = None):
        self.command = command
        self.call_id = call_id or "bash"

    def to_dict(self) -> dict:
        return {"function": "bash", "command": self.command}

    def will_mutate_state(self) -> bool:
        return self.command not in READONLY_COMMANDS
