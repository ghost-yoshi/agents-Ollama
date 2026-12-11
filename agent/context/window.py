"""Fenêtre glissante du contexte (cahier des charges §6.1)."""

from __future__ import annotations

import json
from typing import Any

from .. import config


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Estimation grossière : ~4 caractères par token, plus les appels d'outils."""
    total = 0
    for message in messages:
        total += len(str(message.get("content") or ""))
        calls = message.get("tool_calls")
        if calls:
            total += len(json.dumps(calls, ensure_ascii=False))
        total += 8  # enveloppe du message
    return total // 4


def _drop_leading_tool(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ne jamais laisser un message `tool` orphelin en tête de fenêtre."""
    while len(messages) > 1 and messages[0].get("role") not in ("user", "system"):
        messages = messages[1:]
    return messages


def trim(messages: list[dict[str, Any]],
         limit: int = config.CONTEXT_SOFT_LIMIT) -> tuple[list[dict[str, Any]], bool]:
    """Tronque l'historique en gardant le système et les derniers échanges."""
    if estimate_tokens(messages) <= limit:
        return messages, False

    system = [m for m in messages[:1] if m.get("role") == "system"]
    rest = messages[len(system):]
    working = list(rest)

    while working and estimate_tokens(system + working) > limit:
        working = working[1:]
        working = _drop_leading_tool(working)

    # garde-fou : on garde au minimum les derniers échanges
    minimum = config.KEEP_LAST_TURNS * 2
    if not working and len(rest) > minimum:
        working = _drop_leading_tool(rest[-minimum:])

    return system + working, True


def needs_compaction(messages: list[dict[str, Any]],
                     limit: int = config.CONTEXT_SOFT_LIMIT) -> bool:
    return estimate_tokens(messages) > limit
