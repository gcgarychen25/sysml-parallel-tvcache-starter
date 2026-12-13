"""Cache keys, read-only classification, and command classes for tool calls.

Keys mirror tvclient: ``json.dumps({"name": ..., "arguments": ...}, sort_keys=True)``
(``args_mode="sorted"``). Pi keeps the tool-call id outside ``arguments``, so
call ids never enter the key.
"""

from __future__ import annotations

import json
import re
import shlex
from typing import Any

# Same default as parallel_tvcache.cache.pi_tool_call (SYSML_TVCACHE_READONLY_TOOLS).
READONLY_TOOLS = frozenset({"read", "grep", "find", "ls", "search"})

ARGS_MODES = ("raw", "sorted", "normalized")
MUTATE_CLASSIFIERS = ("tool", "tool+bash", "all")


# --------------------------------------------------------------------------- keys


def _normalize_value(v: Any) -> Any:
    if isinstance(v, str):
        lines = [re.sub(r"[ \t]+", " ", ln).rstrip() for ln in v.strip().splitlines()]
        return "\n".join(lines).strip()
    if isinstance(v, dict):
        return {k: _normalize_value(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_normalize_value(x) for x in v]
    return v


def call_key(tool: str, args: dict[str, Any] | None, args_mode: str = "sorted") -> str:
    """Serialized cache key for one call.

    raw        -- argument order as emitted (no canonicalization)
    sorted     -- tvclient default: JSON with sorted keys
    normalized -- sorted keys + whitespace-normalized string values
    """
    args = dict(args or {})
    if args_mode == "raw":
        return json.dumps({"name": tool, "arguments": args})
    if args_mode == "sorted":
        return json.dumps({"name": tool, "arguments": args}, sort_keys=True)
    if args_mode == "normalized":
        return json.dumps({"name": tool, "arguments": _normalize_value(args)}, sort_keys=True)
    raise ValueError(f"unknown args_mode {args_mode!r}")


# ---------------------------------------------------------------- bash read-only

_READONLY_CMDS = frozenset(
    """
    cat head tail less more ls ll pwd echo printf grep egrep fgrep rg ag find fd
    wc sort uniq cut tr diff cmp file stat du df tree which type whereis env
    printenv date whoami id uname hostname realpath dirname basename readlink nl
    column jq true false test [ md5sum sha256sum sha1sum od xxd hexdump strings
    cd set export sed awk
    """.split()
)
_GIT_READONLY = frozenset(
    """
    status log diff show rev-parse ls-files ls-tree blame describe shortlog
    cat-file grep reflog
    """.split()
)
_ENV_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_SEPARATORS = frozenset({";", "&&", "||", "|", "&", ";;", "(", ")"})


def _segments(command: str) -> list[list[str]] | None:
    """Split a shell command into simple-command word lists, respecting quotes.

    Returns None when the command cannot be tokenized (unbalanced quotes) or uses
    a file redirection. ``>/dev/null``, ``2>&1`` and ``<file`` are allowed.
    """
    lex = shlex.shlex(command.replace("\n", " ; "), posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    try:
        tokens = list(lex)
    except ValueError:
        return None
    segs: list[list[str]] = [[]]
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in _SEPARATORS:
            segs.append([])
        elif set(tok) <= set("<>&") and (">" in tok):
            target = tokens[i + 1] if i + 1 < len(tokens) else ""
            if tok.endswith("&") or target == "/dev/null" or target.isdigit() or target.startswith("&"):
                i += 1  # harmless redirect; drop target
            else:
                return None  # writes a file
        elif tok in ("<<", "<<<", "<<-"):
            return None
        elif tok == "<":
            i += 1  # input redirect: read-only
        else:
            # "2" immediately before ">" is an fd number, not an argument
            if tok.isdigit() and i + 1 < len(tokens) and tokens[i + 1].startswith(">"):
                pass
            else:
                segs[-1].append(tok)
        i += 1
    return [s for s in segs if s]


def is_readonly_bash(command: str) -> bool:
    """Conservative: True only if every simple command is a known read-only one.

    Any file redirection, heredoc, command substitution, ``sed -i``, ``find -exec``
    or unknown program makes the whole command state-changing.
    """
    if not command or not command.strip():
        return False
    if "$(" in command or "`" in command:
        return False
    segs = _segments(command)
    if segs is None:
        return False
    for words in segs:
        while words and _ENV_ASSIGN.match(words[0]):
            words = words[1:]
        if not words:
            continue
        head = words[0].rsplit("/", 1)[-1]
        if head == "git":
            sub = next((w for w in words[1:] if not w.startswith("-")), "")
            if sub == "branch":
                if any(not w.startswith("-") for w in words[2:]):
                    return False
                continue
            if sub == "remote" and all(w in ("-v", "remote") for w in words[1:]):
                continue
            if sub == "config" and "--get" in words:
                continue
            if sub not in _GIT_READONLY:
                return False
            continue
        if head not in _READONLY_CMDS:
            return False
        if head == "sed" and (any(w.startswith("-i") or w.startswith("--in-place") for w in words) or "-n" not in words):
            return False
        if head == "awk" and any("system(" in w or "print >" in w for w in words):
            return False
        if head == "find" and any(w in ("-exec", "-execdir", "-delete", "-ok", "-okdir", "-fprint", "-fprintf", "-fls") for w in words):
            return False
        if head == "sort" and any(w == "-o" or w.startswith("--output") for w in words):
            return False
    return True


def bash_command(args: dict[str, Any] | None) -> str:
    args = args or {}
    return str(args.get("command") or args.get("cmd") or "")


def mutates(tool: str, args: dict[str, Any] | None, classifier: str = "tool") -> bool:
    """Whether a call extends the TVCache stateful chain.

    tool      -- tvclient/Pi default: read/grep/find/ls/search are read-only, the rest mutate
    tool+bash -- also treat read-only bash commands (cat, ls, git status, ...) as read-only
    all       -- conservative: every call extends the chain
    """
    if classifier == "all":
        return True
    if tool in READONLY_TOOLS:
        return False
    if classifier == "tool+bash" and tool == "bash":
        return not is_readonly_bash(bash_command(args))
    if classifier not in MUTATE_CLASSIFIERS:
        raise ValueError(f"unknown classifier {classifier!r}")
    return True


# -------------------------------------------------------------- command classes

COMMAND_CLASSES = (
    "git_clone_fetch",
    "install",
    "test",
    "build",
    "read",
    "search",
    "git_read",
    "edit_write",
    "exec",
    "invalid",
    "other",
)

_RX = {
    "git_clone_fetch": re.compile(r"\bgit\s+(clone|fetch|pull|checkout|reset|submodule|switch)\b"),
    "install": re.compile(
        r"\b(pip3?\s+install|python3?\s+-m\s+pip\s+install|uv\s+(pip|sync|add|venv)|poetry\s+install|"
        r"npm\s+(i|install|ci)\b|yarn(\s+install)?\s*($|&&|;)|pnpm\s+(i|install)\b|apt(-get)?\s+(install|update)|"
        r"cargo\s+fetch|go\s+mod\s+(download|tidy)|bundle\s+install|conda\s+install|corepack|bun\s+install)"
    ),
    "test": re.compile(
        r"\b(pytest|py\.test|-m\s+pytest|unittest|npm\s+(run\s+)?test|yarn\s+(run\s+)?test|pnpm\s+(run\s+)?test|"
        r"go\s+test|cargo\s+test|jest|vitest|mocha|tox\b|make\s+test|bun\s+test)"
    ),
    "build": re.compile(
        r"\b(make\b|cmake|cargo\s+build|go\s+build|npm\s+run\s+build|yarn\s+(run\s+)?build|pnpm\s+(run\s+)?build|"
        r"tsc\b|gcc\b|g\+\+|mvn\b|gradle|setup\.py)"
    ),
    "edit_write": re.compile(
        r"(\bsed\s+-i|\btee\b|<<|\bperl\s+-p?i|\bmv\s|\bcp\s|\brm\s|\bmkdir\b|\btouch\b|\bpatch\b|\bgit\s+(apply|add|commit|stash))"
    ),
    "exec": re.compile(r"(\bpython3?\b|\bnode\b|\bbash\s+\S+\.sh|\./\S+|\bnpx\b|\bdeno\b)"),
}


def command_class(tool: str, args: dict[str, Any] | None) -> str:
    """Coarse class used for latency tables and the latency-regime breakdown."""
    if tool == "read":
        return "read"
    if tool in ("edit", "write", "append", "str_replace_editor_edit"):
        return "edit_write"
    if tool in ("grep", "find", "ls", "search"):
        return "search"
    if tool != "bash":
        return "other"
    cmd = bash_command(args)
    if not cmd.strip():
        return "invalid"
    low = cmd.lower()
    for cls in ("git_clone_fetch", "install", "test", "build"):
        if _RX[cls].search(low):
            return cls
    if is_readonly_bash(cmd):
        heads = [w[0] for w in (_segments(cmd) or []) if w]
        heads = [h for h in heads if h not in ("cd", "set", "export")]
        if heads and heads[0] == "git":
            return "git_read"
        if heads and heads[0] in ("cat", "head", "tail", "nl", "sed", "less", "more"):
            return "read"
        return "search"
    if _RX["edit_write"].search(low) or re.search(r"(?<![0-9&])>{1,2}\s*(?!&|/dev/null)\S", low):
        return "edit_write"
    if _RX["exec"].search(low):
        return "exec"
    return "other"
