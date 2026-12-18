"""Parseur de secours : JSON nu dans `content` au lieu de `tool_calls`.

Mesuré : llama3.2:3b sort parfois `{"name": "date", "parameters": {}}` en texte,
et les qwen2.5-coder font de même avec un bloc ```json. À n'utiliser qu'en
fallback, jamais comme mode principal (cahier des charges §7.1).

Le découpage des objets JSON se fait par profondeur d'accolades, sinon un objet
imbriqué est coupé au premier `}` et devient illisible.
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterator

from .models import ToolCall

_FENCE = re.compile(r"```(?:json|tool_code|jsonc)?\s*(.*?)```", re.S)
_ALIASES = ("arguments", "parameters", "args", "params")


def _iter_json_objects(text: str) -> Iterator[str]:
    """Génère chaque objet JSON équilibré trouvé dans le texte."""
    index, length = 0, len(text)
    while index < length:
        if text[index] != "{":
            index += 1
            continue
        depth, in_string, escaped, cursor = 0, False, False, index
        while cursor < length:
            char = text[cursor]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    yield text[index:cursor + 1]
                    break
            cursor += 1
        index = cursor + 1


def _candidate_calls(obj: Any) -> list[ToolCall]:
    """Extrait les appels d'un objet JSON quelconque."""
    if isinstance(obj, list):
        found: list[ToolCall] = []
        for item in obj:
            found.extend(_candidate_calls(item))
        return found

    if not isinstance(obj, dict):
        return []

    # {"tool_calls": [...]} / {"calls": [...]}
    for key in ("tool_calls", "calls", "tools"):
        if isinstance(obj.get(key), list):
            return _candidate_calls(obj[key])

    # {"function": {"name": ..., "arguments": ...}}
    if isinstance(obj.get("function"), dict):
        return _candidate_calls(obj["function"])

    # {"tool": "nom", "arguments": {...}} ou {"name": "nom", "parameters": {...}}
    name = obj.get("name") or obj.get("tool") or obj.get("tool_name")
    if not isinstance(name, str) or not name.strip():
        return []

    arguments: dict[str, Any] = {}
    for key in _ALIASES:
        if isinstance(obj.get(key), dict):
            arguments = obj[key]
            break
    if not arguments and isinstance(obj.get("input"), dict):
        arguments = obj["input"]

    return [ToolCall(name=name.strip(), arguments=arguments)]


# qwen2.5-coder écrit parfois le nom d'outil sans guillemets :
# `{"name": read_file, "arguments": ...}`. JSON invalide, mais sans ambiguïté.
_UNQUOTED_NAME = re.compile(r'("(?:name|tool|tool_name)"\s*:\s*)([A-Za-z_][\w.-]*)')


def _repair(blob: str) -> str:
    return _UNQUOTED_NAME.sub(r'\1"\2"', blob)


def _decode(blob: str) -> list[ToolCall]:
    try:
        obj = json.loads(blob)
    except json.JSONDecodeError:
        try:
            obj = json.loads(_repair(blob))
        except json.JSONDecodeError:
            return []
    return _candidate_calls(obj)


def parse(content: str) -> list[ToolCall]:
    """Cherche des appels d'outils écrits en texte. Retourne [] si rien."""
    if not content or "{" not in content:
        return []

    # 1. blocs de code explicites
    for match in _FENCE.finditer(content):
        for blob in _iter_json_objects(match.group(1)):
            found = _decode(blob)
            if found:
                return found

    # 2. objets JSON nus, y compris entourés de prose
    for blob in _iter_json_objects(content):
        found = _decode(blob)
        if found:
            return found

    return []


def looks_like_call(content: str) -> bool:
    return bool(parse(content))
