"""R2E-style tool calls as TVCache ToolCall keys."""

from __future__ import annotations

import base64
import json
import re
import shlex
from typing import Dict, List, Optional

from tvclient import ToolCall

# Read-only file_editor commands do not mutate sandbox state.
_READONLY_EDITOR = frozenset({"view"})
_READONLY_FUNCS = frozenset({"search"})


class R2EToolCall(ToolCall):
    def __init__(
        self,
        function_name: str,
        parameters: Optional[Dict[str, str]] = None,
        call_id: Optional[str] = None,
    ):
        self.function_name = function_name
        self.parameters = parameters or {}
        self.call_id = call_id or function_name

    def to_dict(self) -> dict:
        return {"function": self.function_name, "parameters": self.parameters}

    def will_mutate_state(self) -> bool:
        if self.function_name in _READONLY_FUNCS:
            return False
        if self.function_name == "file_editor":
            return self.parameters.get("command", "") not in _READONLY_EDITOR
        if self.function_name in ("finish", "submit"):
            return False
        return True

    def to_bash(self) -> str:
        """Best-effort shell form for container-manager /execute."""
        fn = self.function_name
        p = self.parameters
        if fn == "execute_bash":
            return p.get("cmd") or p.get("command") or ""
        if fn == "search":
            term = shlex.quote(p.get("search_term", ""))
            path = shlex.quote(p.get("path", ".") or ".")
            return f"grep -rn -- {term} {path} 2>/dev/null | head -100"
        if fn == "file_editor":
            cmd = p.get("command", "view")
            raw_path = p.get("path", ".") or "."
            qpath = shlex.quote(raw_path)
            if cmd == "view":
                vr = p.get("view_range", "")
                m = re.findall(r"\d+", str(vr))
                lo, hi = (int(m[0]), int(m[1])) if len(m) >= 2 else (1, 250)
                if hi < lo:
                    hi = lo + 250
                return (
                    f"if [ -d {qpath} ]; then ls -la {qpath}; "
                    f"elif [ -f {qpath} ]; then nl -ba {qpath} | sed -n '{lo},{hi}p'; "
                    f"else echo 'No such file or directory: '{qpath}; fi"
                )
            if cmd == "create":
                b64 = base64.b64encode(p.get("file_text", "").encode()).decode()
                return (
                    f"mkdir -p \"$(dirname {qpath})\" && "
                    f"printf %s {shlex.quote(b64)} | base64 -d > {qpath} && "
                    f"echo 'Created '{qpath}"
                )
            if cmd in ("str_replace", "insert"):
                payload = base64.b64encode(
                    json.dumps(
                        {
                            "cmd": cmd,
                            "path": raw_path,
                            "old_str": p.get("old_str", ""),
                            "new_str": p.get("new_str", ""),
                            "insert_line": p.get("insert_line", "0"),
                        }
                    ).encode()
                ).decode()
                return (
                    f"if command -v python3 >/dev/null 2>&1; then "
                    f"python3 -c \"import base64,json,pathlib,sys; "
                    f"d=json.loads(base64.b64decode('{payload}')); "
                    f"p=pathlib.Path(d['path']); t=p.read_text(); "
                    f"c=d['cmd']; "
                    f"((sys.exit('old_str not found') if d['old_str'] not in t else "
                    f"(p.write_text(t.replace(d['old_str'],d['new_str'],1)), print('Replaced in', p))) "
                    f"if c=='str_replace' else "
                    f"(ls:=t.splitlines(True), i:=max(0,min(len(ls),int(d['insert_line'] or 0))), "
                    f"ls.insert(i, d['new_str'] + ('' if d['new_str'].endswith('\\n') else '\\n')), "
                    f"p.write_text(''.join(ls)), print('Inserted in', p)))\"; "
                    f"else echo 'python3 unavailable; use execute_bash to edit files'; exit 1; fi"
                )
            return f"echo 'Unsupported file_editor command: {cmd}; use execute_bash'"
        if fn in ("finish", "submit"):
            return "echo '<<<Finished>>>'"
        return f"echo unsupported_tool_{fn}"

    @classmethod
    def from_xml_block(cls, block: str, call_id: Optional[str] = None) -> "R2EToolCall":
        fn_m = re.search(r"<function\s*=\s*([^>]+)>", block)
        function_name = fn_m.group(1).strip() if fn_m else ""
        params = {
            k.strip(): v.strip()
            for k, v in re.findall(
                r"<parameter\s*=\s*([^>]+)>(.*?)</parameter>", block, flags=re.DOTALL
            )
        }
        return cls(function_name, params, call_id=call_id)


def parse_tool_calls(text: str) -> List[R2EToolCall]:
    """Extract all <function=...>...</function> blocks (multi-tool turns allowed)."""
    blocks = re.findall(r"<function\s*=\s*[^>]+>.*?</function>", text, flags=re.DOTALL)
    return [R2EToolCall.from_xml_block(b, call_id=f"call_{i}") for i, b in enumerate(blocks)]
