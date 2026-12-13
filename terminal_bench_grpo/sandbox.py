"""Sandboxes for TVCache: container-manager HTTP + in-process mock."""

from __future__ import annotations

import asyncio
import hashlib
import os
import time
from typing import Dict, Optional

import httpx

from terminal_bench_grpo.bash_tool import BashToolCall
from terminal_bench_grpo.tool_call import R2EToolCall
from tvclient import Sandbox, TestToolCall, ToolCall


def grade_test_payload(
    status_code: int,
    payload: Optional[dict],
    error_text: str = "",
) -> tuple[bool, str]:
    """Map a container-manager ``/test`` response to a pass bit and log text."""
    if status_code >= 400 or not isinstance(payload, dict) or "passed" not in payload:
        detail = error_text.strip()
        return False, f"fail\n{detail}".rstrip() + "\n"
    passed = bool(payload.get("passed"))
    return passed, "pass\n" if passed else "fail\n"


class ContainerSandbox(Sandbox):
    """Sandbox backed by container-manager rlhf_server (:9901)."""

    def __init__(
        self,
        task_name: str,
        env_id: Optional[str] = None,
        base_url: str = "http://127.0.0.1:9901",
        timeout: float = 120.0,
    ):
        super().__init__(task_name, env_id)
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._http: Optional[httpx.AsyncClient] = None
        self.last_start_ms = 0.0

    def _client(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout)
        return self._http

    async def start(self) -> None:
        c = self._client()
        started = time.perf_counter()
        if self.env_id is None:
            r = await c.post("/start", json={"task_name": self.task_name})
            r.raise_for_status()
            self.env_id = r.json()["id"]
            self.last_start_ms = (time.perf_counter() - started) * 1000
            return
        # Restore a cold fork handle into a live sandbox.
        r = await c.post("/fork", json={"id": self.env_id})
        r.raise_for_status()
        self.env_id = r.json()["id"]
        self.last_start_ms = (time.perf_counter() - started) * 1000

    async def fork(self) -> "ContainerSandbox":
        c = self._client()
        r = await c.post("/fork_async", json={"id": self.env_id})
        r.raise_for_status()
        handle = r.json()["id"]
        # Wait until fork materializes (cold handle ready).
        for _ in range(600):
            done = await c.post("/done_forking", json={"id": handle})
            if done.json().get("done"):
                break
            await asyncio.sleep(0.25)
        child = ContainerSandbox(self.task_name, env_id=handle, base_url=self.base_url)
        return child

    async def run_tests(self) -> tuple[bool, str]:
        """Run the task's tests via container-manager ``/test``.

        Returns the pass bit and a ``pass``/``fail`` prefix the agent loop already
        understands. This is the Appendix C terminal-bench grade, not ``echo pass``.
        """
        if not self.env_id:
            return False, "fail\nno sandbox"
        c = self._client()
        try:
            response = await c.post("/test", json={"id": self.env_id})
        except Exception as error:  # noqa: BLE001
            return False, f"fail\n{error}"
        payload = None
        if response.status_code < 400:
            try:
                payload = response.json()
            except Exception:  # noqa: BLE001
                payload = None
        return grade_test_payload(response.status_code, payload, response.text)

    async def execute(self, tool_call: ToolCall) -> str:
        if isinstance(tool_call, TestToolCall):
            _passed, text = await self.run_tests()
            return text
        if isinstance(tool_call, BashToolCall):
            cmd = tool_call.command
        elif isinstance(tool_call, R2EToolCall):
            cmd = tool_call.to_bash()
        else:
            return f"Failed to execute: unsupported tool {type(tool_call)}"
        if not cmd:
            return ""
        c = self._client()
        try:
            r = await c.post(
                "/execute",
                json={
                    "id": self.env_id,
                    "command": cmd,
                    "blocking": True,
                    "timeout": int(self.timeout),
                },
                timeout=self.timeout + 15,
            )
            if r.status_code >= 400:
                return f"Failed to execute: {r.text}"
            logs = await c.post("/get_pane_logs", json={"id": self.env_id})
            return logs.json().get("logs") or logs.text
        except Exception as e:  # noqa: BLE001
            return f"Failed to execute: {e}"

    async def stop(self) -> None:
        if not self.env_id:
            return
        c = self._client()
        try:
            await c.post("/stop", json={"id": self.env_id})
        finally:
            if self._http is not None:
                await self._http.aclose()
                self._http = None


class MockSandbox(Sandbox):
    """Deterministic in-process sandbox for smoke tests without Docker tasks."""

    _FS: Dict[str, Dict[str, str]] = {}  # task_name -> path -> content
    _SNAPSHOTS: Dict[str, Dict[str, str]] = {}

    def __init__(self, task_name: str, env_id: Optional[str] = None):
        super().__init__(task_name, env_id)
        self._files: Dict[str, str] = {}
        self._commands: list[str] = []
        self.last_start_ms = 0.0

    async def start(self) -> None:
        started = time.perf_counter()
        if self.env_id and self.env_id in MockSandbox._SNAPSHOTS:
            self._files = dict(MockSandbox._SNAPSHOTS[self.env_id])
            self.env_id = f"live_{time.time_ns()}"
            MockSandbox._FS[self.env_id] = self._files
            self.last_start_ms = (time.perf_counter() - started) * 1000
            return
        self.env_id = f"live_{time.time_ns()}"
        # Seed a tiny "repo" so setup/read tools have something to do.
        self._files = {
            "README.md": f"# {self.task_name}\n",
            "src/main.py": "def add(a, b):\n    return a + b\n",
            "tests/test_main.py": "from src.main import add\n\ndef test_add():\n    assert add(1, 2) == 3\n",
        }
        MockSandbox._FS[self.env_id] = self._files
        self.last_start_ms = (time.perf_counter() - started) * 1000

    async def run_tests(self) -> tuple[bool, str]:
        """Pass when a bash command ran, else fall back to the seeded ``add`` check."""
        if self._commands:
            return True, "pass\n"
        body = self._files.get("src/main.py", "")
        passed = "return a + b" in body
        return passed, "pass\n" if passed else "fail\n"

    async def fork(self) -> "MockSandbox":
        handle = f"snap_{hashlib.sha1(repr(sorted(self._files.items())).encode()).hexdigest()[:12]}_{time.time_ns()}"
        MockSandbox._SNAPSHOTS[handle] = dict(self._files)
        return MockSandbox(self.task_name, env_id=handle)

    async def execute(self, tool_call: ToolCall) -> str:
        if isinstance(tool_call, TestToolCall):
            await asyncio.sleep(0.01)
            # Pass if add looks correct in the mock FS.
            body = self._files.get("src/main.py", "")
            return "pass" if "return a + b" in body else "fail"
        if isinstance(tool_call, BashToolCall):
            await asyncio.sleep(float(os.environ.get("MOCK_TOOL_LATENCY_MS", "50")) / 1000.0)
            self._commands.append(tool_call.command)
            return f"$ {tool_call.command}\n(exit 0)"
        if not isinstance(tool_call, R2EToolCall):
            return f"Failed to execute: unsupported tool {type(tool_call)}"
        # Simulate tool latency (MOCK_TOOL_LATENCY_MS) so cache A/B is meaningful.
        await asyncio.sleep(float(os.environ.get("MOCK_TOOL_LATENCY_MS", "50")) / 1000.0)
        fn = tool_call.function_name
        p = tool_call.parameters
        if fn == "execute_bash":
            cmd = p.get("cmd") or p.get("command") or ""
            if cmd.startswith("git clone") or "clone" in cmd:
                self._files[".git/HEAD"] = "ref: refs/heads/main\n"
                return "Cloning into 'repo'...\nDone."
            if "pip install" in cmd or "npm install" in cmd or "make" in cmd:
                self._files[".built"] = "1"
                return f"ran: {cmd}\nOK"
            if cmd.startswith("ls"):
                return "\n".join(sorted(self._files))
            if cmd.startswith("cat "):
                path = cmd.split(None, 1)[1].strip()
                return self._files.get(path, f"cat: {path}: No such file")
            return f"$ {cmd}\n(exit 0)"
        if fn == "search":
            term = p.get("search_term", "")
            hits = [f"{path}:{i}:{line}" for path, body in self._files.items()
                    for i, line in enumerate(body.splitlines(), 1) if term in line]
            return "\n".join(hits[:50]) or "No matches found"
        if fn == "file_editor":
            path = p.get("path", "")
            cmd = p.get("command", "view")
            if cmd == "view":
                return self._files.get(path, f"ERROR: {path} not found")
            if cmd == "create":
                self._files[path] = p.get("file_text", "")
                return f"created {path}"
            if cmd == "str_replace":
                old, new = p.get("old_str", ""), p.get("new_str", "")
                body = self._files.get(path, "")
                if old not in body:
                    return f"Failed to execute: old_str not found in {path}"
                self._files[path] = body.replace(old, new, 1)
                return f"replaced in {path}"
            return f"file_editor {cmd} ok"
        if fn in ("finish", "submit"):
            return "<<<Finished>>>"
        return f"unknown tool {fn}"

    async def stop(self) -> None:
        if self.env_id and self.env_id in MockSandbox._FS:
            del MockSandbox._FS[self.env_id]
        self.env_id = None
