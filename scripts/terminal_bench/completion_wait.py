"""Opt-in completion wait for explicitly selected foreground commands."""

from collections.abc import Collection
from uuid import uuid4


def install(session_type, commands: Collection[str]):
    original = session_type.send_keys
    allowed = frozenset(commands)

    def send_keys(session, keys, block=False, min_timeout_sec=0.0, max_timeout_sec=180.0):
        if (
            block or not isinstance(keys, str) or not keys.endswith("\n")
            or "\n" in keys[:-1] or keys[:-1] not in allowed or min_timeout_sec <= 0
        ):
            return original(session, keys, block, min_timeout_sec, max_timeout_sec)

        channel = f"sysml-done-{uuid4().hex}"
        if session._commands_path:
            with session._commands_path.open("a") as log:
                log.write(f"{keys!r}\n")
        # Keep the shell's last exit status and publish on a per-attempt channel.
        suffix = f'; __sysml_status=$?; tmux wait -S {channel}; (exit "$__sysml_status")'
        dispatched = session._exec_run(session._tmux_send_keys([keys[:-1] + suffix, "Enter"]))
        if dispatched.exit_code != 0:
            raise RuntimeError("Failed to dispatch completion-aware terminal command")
        result = session._exec_run(["timeout", f"{min_timeout_sec}s", "tmux", "wait", channel])
        if result.exit_code != 0:
            raise TimeoutError(f"Command completion was not observed within {min_timeout_sec}s")

    session_type.send_keys = send_keys
