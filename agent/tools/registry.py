"""Registre d'outils : schémas JSON, contexte d'exécution, dispatch."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..log import Logger

ToolFunc = Callable[..., str]


@dataclass
class ToolContext:
    """État partagé par tous les outils."""

    cwd: Path
    logger: Logger
    interactive: bool = True
    auto_approve: bool = False
    todos: list[dict[str, Any]] = field(default_factory=list)
    processes: dict[int, dict[str, Any]] = field(default_factory=dict)
    # fichiers lus pendant la session : condition pour pouvoir les modifier
    read_files: set[str] = field(default_factory=set)
    _next_pid: int = 1

    def confirm(self, question: str) -> bool:
        if self.auto_approve:
            self.logger.event("APPROVAL", auto=True, question=question)
            return True
        if not self.interactive:
            self.logger.event("APPROVAL", auto=False, question=question)
            return False
        try:
            answer = input(f"  [autorisation] {question} [o/N] ").strip().lower()
        except EOFError:
            return False
        return answer in ("o", "oui", "y", "yes")

    def ask(self, question: str) -> str:
        if not self.interactive:
            return ""
        try:
            return input(f"  [question] {question} ").strip()
        except EOFError:
            return ""


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    func: ToolFunc
    category: str = "core"

    def definition(self) -> dict[str, Any]:
        return {"type": "function", "function": {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }}


class Registry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"outil déjà enregistré: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def has(self, name: str) -> bool:
        return name in self._tools

    def names(self) -> list[str]:
        return list(self._tools)

    def definitions(self, names: list[str] | None = None) -> list[dict[str, Any]]:
        if names is None:
            return [tool.definition() for tool in self._tools.values()]
        return [self._tools[n].definition() for n in names if n in self._tools]


def _schema(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": properties,
            "required": required, "additionalProperties": False}


def str_prop(description: str) -> dict[str, str]:
    return {"type": "string", "description": description}


def int_prop(description: str, default: int | None = None) -> dict[str, Any]:
    prop: dict[str, Any] = {"type": "integer", "description": description}
    if default is not None:
        prop["default"] = default
    return prop


def bool_prop(description: str, default: bool = False) -> dict[str, Any]:
    return {"type": "boolean", "description": description, "default": default}


SCHEMA = _schema
