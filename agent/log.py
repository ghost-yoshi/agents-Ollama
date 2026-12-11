"""Journalisation des actions de l'agent (cahier des charges §7.3)."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


class Logger:
    def __init__(self, path: Path, verbose: bool = False) -> None:
        self.path = path
        self.verbose = verbose

    def _write(self, line: str) -> None:
        try:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError:
            pass

    def event(self, kind: str, **fields: Any) -> None:
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        parts = [f"[{stamp}] {kind}"]
        for key, value in fields.items():
            if isinstance(value, str):
                value = value.replace("\n", "\\n")
            parts.append(f"{key}={value}")
        line = "  ".join(parts)
        self._write(line)
        if self.verbose:
            print(line, file=sys.stderr)

    def tool_call(self, name: str, arguments: dict[str, Any]) -> None:
        self.event("TOOL_CALL", name=name,
                   args=json.dumps(arguments, ensure_ascii=False)[:500])

    def tool_result(self, name: str, ok: bool, result: str) -> None:
        self.event("TOOL_RESULT", name=name, ok=ok,
                   chars=len(result), preview=result[:200])

    def response(self, model: str, wall: float, tokens: int, content: str) -> None:
        self.event("MODEL", model=model, wall_s=round(wall, 2),
                   tokens=tokens, out=content[:200])
