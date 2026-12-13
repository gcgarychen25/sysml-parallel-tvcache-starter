"""Opt-in TVCache integration for declared initial task files in Terminus-2."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from concurrent.futures import Future
import hashlib
import json
import os
from threading import Lock
from time import perf_counter, time_ns

from terminal_bench.agents.terminus_2.terminus_2 import Terminus2
from tvclient.client import TVCacheClient

from terminal_bench_grpo.terminal_bench_cache_scope import (
    approved_read_paths,
    cache_task_key,
    declared_mounts,
    image_baked_paths,
    load_fixed_image_id,
)


class TerminalReadCache:
    """Per-rollout cache client with process-wide, event-driven joins."""

    _pending: dict[tuple[str, str], Future] = {}
    _lock = Lock()

    def __init__(self, mode: str, task_key: str, port: int):
        if mode not in {"none", "sequential", "parallel"}:
            raise ValueError(f"Unknown Terminal-Bench cache mode: {mode}")
        self.mode = mode
        self.task_key = task_key
        self.loop = asyncio.new_event_loop() if mode != "none" else None
        self.client = TVCacheClient(port=port) if self.loop else None

    def __enter__(self):
        try:
            if self.loop:
                self.loop.run_until_complete(self.client.connect())
        except BaseException:
            self.loop.close()
            raise
        return self

    def __exit__(self, *exc):
        if self.loop:
            try:
                self.loop.run_until_complete(self.client.close())
            finally:
                self.loop.close()

    def _find_value(self, path: str):
        """Value-only find. These reads never store a sandbox, so skip the lease wrapper."""
        return self.loop.run_until_complete(
            self.client.find_unmanaged(self.task_key, [path])
        ).value

    def lookup(self, path: str, read: Callable[[], tuple[bool, str]]):
        if self.mode == "none":
            return "direct", *read()

        def read_and_store():
            started = perf_counter()
            ok, output = read()
            if ok:
                self.loop.run_until_complete(self.client.insert(
                    self.task_key, [path], output, None, int((perf_counter() - started) * 1000)
                ))
            return ok, output

        # Terminus-2 is sync, so one persistent loop plus run_until_complete is required.
        existing = self._find_value(path)
        if existing is not None:
            return "hit", True, existing
        if self.mode == "sequential":
            return "miss", *read_and_store()

        key = self.task_key, path
        with self._lock:
            pending = self._pending.get(key)
            leader = pending is None
            if leader:
                pending = Future()
                self._pending[key] = pending
        if not leader:
            return "inflight", *pending.result()

        try:
            existing = self._find_value(path)
            if existing is not None:
                source, result = "hit", (True, existing)
            else:
                source, result = "miss", read_and_store()
        except BaseException as exc:
            with self._lock:
                del self._pending[key]
            pending.set_exception(exc)
            raise

        # Remove the old future before releasing followers. Their next command
        # must look up the published value rather than join a completed future.
        with self._lock:
            del self._pending[key]
        pending.set_result(result)
        return source, *result


_READ = '''
path=$1
[ "$(readlink -f -- "$path")" = "$path" ] && [ -f "$path" ] || exit 2
head -c 8193 -- "$path"
'''


def read_file(session, path: str) -> tuple[bool, str]:
    result = session._exec_run(["timeout", "10s", "/bin/sh", "-c", _READ, "read-file", path])
    if result.exit_code != 0:
        return False, f"Could not read approved regular file {path} (exit {result.exit_code})."
    output = result.output
    if len(output) > 8192:
        return False, f"Approved file exceeds the 8192-byte read limit: {path}"
    return True, output.decode("utf-8", errors="replace")


class LiveCachedTerminus2(Terminus2):
    """Terminus-2 with an explicit read tool alongside its normal tmux commands."""

    def perform_task(self, instruction, session, logging_dir=None, time_limit_seconds=None):
        paths = approved_read_paths(os.environ.get("TB_CACHE_READ_PATHS", "[]"))
        self._approved_paths = paths
        self._cache_eligible = True
        self._read_cache_log = None if logging_dir is None else logging_dir / "live-tvcache.jsonl"
        if self._read_cache_log is not None:
            self._read_cache_log.parent.mkdir(parents=True, exist_ok=True)
        # Identity is fixed before the allocation's trials start. Looking up
        # session.container.attrs or a live container id would reintroduce the
        # inspect cost and would also prevent cross-trial reuse.
        self._image_paths = image_baked_paths(paths, declared_mounts(os.environ.get("TB_CACHE_MOUNTS", "[]")))
        task_key = cache_task_key(
            os.environ.get("TB_CACHE_NAMESPACE", ""),
            load_fixed_image_id(),
            instruction,
            os.environ.get("TB_CACHE_USER", ""),
        )
        original_prompt = self._prompt_template
        self._prompt_template += (
            "\nYou may read an approved file without changing the terminal. Submit one command whose "
            "keystrokes are @read followed by a space, the exact path, and a newline. "
            "Use duration 0 for @read. Send it alone. Approved paths: " + ", ".join(sorted(paths)) + "\n"
        )
        try:
            with TerminalReadCache(os.environ.get("TB_CACHE_MODE", "none"), task_key,
                                   int(os.environ.get("TB_CACHE_PORT", "7878"))) as cache:
                self._live_cache = cache
                return super().perform_task(instruction, session, logging_dir, time_limit_seconds)
        finally:
            self._prompt_template = original_prompt

    def _log_event(self, record):
        if self._read_cache_log is not None:
            with self._read_cache_log.open("a", encoding="utf-8") as log:
                log.write(json.dumps(record) + "\n")

    def _execute_commands(self, commands, session):
        read_commands = [c for c in commands if c.keystrokes.startswith("@read ")]
        if not read_commands:
            if not commands:
                return super()._execute_commands(commands, session)
            self._cache_eligible = False
            started, timer = time_ns(), perf_counter()
            timed_out, output = super()._execute_commands(commands, session)
            self._log_event({
                "tool": "terminal_turn", "source": "tmux", "ok": not timed_out,
                "commands_proposed": len(commands), "elapsed_s": perf_counter() - timer,
                "started_unix_ns": started, "finished_unix_ns": time_ns(),
            })
            return timed_out, output
        if len(commands) != 1:
            return False, "Send @read by itself, then send any terminal commands in a separate turn."
        path = read_commands[0].keystrokes.removeprefix("@read ").strip()
        if path not in self._approved_paths:
            return False, "That path is outside the approved @read file list."

        started, timer = time_ns(), perf_counter()
        if self._cache_eligible and path in self._image_paths:
            source, ok, output = self._live_cache.lookup(path, lambda: read_file(session, path))
        else:
            source = "bypass"
            ok, output = read_file(session, path)
        elapsed_s = perf_counter() - timer
        self._log_event({
            "tool": "read_file", "path": path, "source": source, "ok": ok,
            "elapsed_s": elapsed_s, "started_unix_ns": started,
            "finished_unix_ns": time_ns(),
            "output_sha256": hashlib.sha256(output.encode()).hexdigest(),
        })
        return False, self._limit_output_length(f"Read {path}:\n{output}")
