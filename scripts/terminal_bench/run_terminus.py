import hashlib
import io
import json
import os
import urllib.request
import tarfile
import shlex
import time

from contextvars import ContextVar
from functools import partial
from pathlib import Path

import litellm
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from terminal_bench.agents.terminus_2.terminus_2 import Terminus2
from terminal_bench.cli.tb.main import app
from terminal_bench.llms.chat import Chat
from terminal_bench.terminal.docker_compose_manager import DockerComposeManager
from terminal_bench.terminal.tmux_session import TmuxSession

create_archive = DockerComposeManager._create_tar_archive

def create_rootless_archive(paths, container_filename=None):
    output = io.BytesIO()
    with create_archive(paths, container_filename) as original:
        with tarfile.open(fileobj=original, mode="r:*") as source:
            with tarfile.open(fileobj=output, mode="w") as destination:
                for member in source:
                    member.uid = member.gid = 0
                    member.uname = member.gname = "root"
                    destination.addfile(member, source.extractfile(member) if member.isfile() else None)
    output.seek(0)
    return output

DockerComposeManager._create_tar_archive = staticmethod(create_rootless_archive)

start_session = TmuxSession.start

def start_with_recording(session):
    start_session(session)
    recording = session._recording_path
    if recording is None:
        return
    session.send_keys([f"asciinema rec --stdin {shlex.quote(str(recording))}", "Enter"])
    for _ in range(40):
        result = session._exec_run(["test", "-s", str(recording)])
        if result.exit_code == 0:
            return
        time.sleep(0.25)
    raise RuntimeError(f"asciinema failed to create {recording}: {session.capture_pane()}")

TmuxSession.start = start_with_recording

start_container = DockerComposeManager.start

def start_container_with_trace(manager):
    started_at = time.time()
    timer = time.monotonic()
    status = "failed"
    try:
        container = start_container(manager)
        status = "ready"
        return container
    finally:
        if manager._sessions_logs_path is not None:
            path = Path(manager._sessions_logs_path).parent / "container-start.json"
            event = {"started_at_s": started_at, "elapsed_s": time.monotonic() - timer, "status": status}
            path.write_text(json.dumps(event) + "\n")

DockerComposeManager.start = start_container_with_trace

context_limit = int(os.environ["SYSML_MAX_MODEL_LEN"])
completion_limit = 2048
prompt_limit = context_limit - completion_limit - 256
Terminus2._get_model_context_limit = lambda self: context_limit

completion = partial(litellm.completion, max_tokens=completion_limit, timeout=135, num_retries=0)

def count_prompt_tokens(model, messages, api_base):
    base_url = api_base.rstrip("/").removesuffix("/v1")
    request = urllib.request.Request(
        base_url + "/tokenize",
        data=json.dumps({"model": model.removeprefix("openai/"), "messages": messages}).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
        },
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        return int(json.load(response)["count"])

class ToolCommand(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    keystrokes: str
    duration: float = Field(ge=0)

class ToolResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    analysis: str
    plan: str
    commands: list[ToolCommand]
    task_complete: bool

tool_response_format = {
    "type": "json_schema",
    "json_schema": {
        "name": "terminus_tool_response",
        "strict": True,
        "schema": ToolResponse.model_json_schema(),
    },
}
is_tool_turn = ContextVar("is_tool_turn", default=None)
chat_turn = Chat.chat
failed_calls_path = Path(os.environ["TB_FAILED_TOOL_CALLS"])

def chat_with_tool_format(self, prompt, logging_path=None, **kwargs):
    # Terminus logs tool turns. Its internal summarization calls use no path.
    token = is_tool_turn.set(logging_path)
    try:
        if is_tool_turn.get():
            prompt += (
                "\n\nReturn exactly one JSON object with analysis, plan, commands, "
                "and task_complete. Keep analysis and plan to one short sentence each. "
                "Set task_complete to true once the requested "
                "output is ready. When confirming completion, use an empty commands list."
            )
        return chat_turn(self, prompt, logging_path=logging_path, **kwargs)
    finally:
        is_tool_turn.reset(token)

def validate_tool_completion(response):
    choice = response["choices"][0]
    message = choice["message"]
    finish_reason = choice["finish_reason"]
    if finish_reason == "stop":
        try:
            ToolResponse.model_validate_json(message["content"] or "")
            return response
        except ValidationError as error:
            reason = error.errors(include_input=False, include_context=False)[0]["type"]
    else:
        reason = f"finish_reason:{finish_reason}"

    event = {
        "event": "tool",
        "tool": "terminus_response",
        "episode": str(Path(is_tool_turn.get()).relative_to(failed_calls_path.parent)),
        "status": "failed",
        "reason": reason,
        "commands_executed": 0,
        "timestamp": time.time(),
    }
    with failed_calls_path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(event) + "\n")
    print(f"Failed tool call: rejected model response ({reason})", flush=True)
    # Force the existing agent parser to return feedback with zero commands.
    # A truncated completion must not go through the harness salvage path.
    message["content"] = ""
    choice["finish_reason"] = "stop"
    return response

handle_tool_turn = Terminus2._handle_llm_interaction

def handle_tool_turn_with_confirmation(
    self, chat, prompt, logging_paths, original_instruction="", session=None
):
    debug_path = logging_paths[0]
    self._trace_episode = Path(debug_path).parent.name if debug_path else None
    commands, complete, feedback = handle_tool_turn(
        self, chat, prompt, logging_paths, original_instruction, session
    )
    if feedback.startswith("ERROR:"):
        self._pending_completion = False
    return commands, complete, feedback

Chat.chat = chat_with_tool_format
Terminus2._handle_llm_interaction = handle_tool_turn_with_confirmation

def complete_with_context_budget(*, model, messages, api_base, **kwargs):
    # Keep the original task and first answer, then discard the oldest turns.
    # Copy the list so Terminus can still log and summarize its own history.
    bounded = list(messages)
    tokens = count_prompt_tokens(model, bounded, api_base)
    original_tokens = tokens
    while tokens > prompt_limit and len(bounded) >= 5:
        del bounded[2:4]
        tokens = count_prompt_tokens(model, bounded, api_base)
    if tokens > prompt_limit:
        raise ValueError(f"Prompt cannot fit: {tokens} tokens for a {prompt_limit}-token budget")
    if len(bounded) != len(messages):
        print(f"Context budget: trimmed {len(messages) - len(bounded)} messages "
              f"({original_tokens} -> {tokens} prompt tokens)", flush=True)
    if is_tool_turn.get():
        kwargs["response_format"] = tool_response_format
    response = completion(model=model, messages=bounded, api_base=api_base, **kwargs)
    return validate_tool_completion(response) if is_tool_turn.get() else response

litellm.completion = complete_with_context_budget
dispatch_trace = ContextVar("dispatch_trace", default=None)
execute_commands = Terminus2._execute_commands
if commands := os.environ.get("TB_COMPLETION_WAIT_COMMANDS"):
    from completion_wait import install
    install(TmuxSession, json.loads(commands))
send_keys = TmuxSession.send_keys

def execute_with_trace(self, commands, session):
    turn = {"episode": getattr(self, "_trace_episode", None), "call_count": 0}
    token = dispatch_trace.set(turn)
    started_at = time.time()
    timer = time.monotonic()
    try:
        timed_out, output = execute_commands(self, commands, session)
    finally:
        dispatch_trace.reset(token)
    if commands:
        record = {
            "episode": turn["episode"],
            "commands_proposed": len(commands),
            "commands_dispatched": turn["call_count"],
            "started_at_s": started_at,
            "turn_wait_s": time.monotonic() - timer,
            "timed_out": timed_out,
            "observed_turn_output_sha256": hashlib.sha256(output.encode()).hexdigest(),
        }
        trace_path = session._commands_path.with_name("terminal-turns.jsonl")
        with trace_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
    return timed_out, output


def send_keys_with_trace(self, keys, *args, **kwargs):
    turn = dispatch_trace.get()
    if turn is None:
        return send_keys(self, keys, *args, **kwargs)
    call_index = turn["call_count"]
    turn["call_count"] += 1
    started_at = time.time()
    timer = time.monotonic()
    status = "failed"
    try:
        result = send_keys(self, keys, *args, **kwargs)
        status = "returned"
        return result
    finally:
        record = {
            "episode": turn["episode"],
            "call_index": call_index,
            "tool": "bash",
            "arguments": {"keystrokes": keys},
            "started_at_s": started_at,
            "terminal_wait_s": time.monotonic() - timer,
            "requested_wait_s": kwargs.get("min_timeout_sec"),
            "dispatch_status": status,
        }
        trace_path = self._commands_path.with_name("terminal-tool-calls.jsonl")
        with trace_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")


Terminus2._execute_commands = execute_with_trace
TmuxSession.send_keys = send_keys_with_trace

app()
