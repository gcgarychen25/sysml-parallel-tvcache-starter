"""BaseTool schema veRL's SGLang worker loads at startup.

Execution for a rollout goes through ``TerminalBenchAgentLoop``, which keeps
the sandbox and the TCG prefix. This class only has to construct so the
tool config is valid. ``execute`` reports that, and does not call find/insert.
"""

from __future__ import annotations

from typing import Any

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema


class BashTool(BaseTool):
    """Advertises the bash tool. The agent loop performs the cached call."""

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs):
        del instance_id, kwargs
        command = parameters.get("command") if isinstance(parameters, dict) else None
        if not isinstance(command, str) or not command.strip():
            return "invalid bash tool call", -1.0, {}
        return "bash runs inside TerminalBenchAgentLoop", 0.0, {"command": command}
