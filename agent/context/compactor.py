"""Compaction de l'historique (cahier des charges §6.2)."""

from __future__ import annotations

from typing import Any

from .. import config
from ..models import OllamaClient, OllamaError

SUMMARY_PROMPT = """Résume en 120 mots maximum les actions effectuées jusqu'ici et leurs résultats.
Format : liste courte, faits concrets, chemins de fichiers modifiés, erreurs rencontrées.
Pas d'introduction, pas de conclusion.

Historique :
{history}"""


def _render(messages: list[dict[str, Any]], max_chars: int = 6000) -> str:
    lines: list[str] = []
    for message in messages:
        role = message.get("role")
        if role == "system":
            continue
        content = str(message.get("content") or "")[:600]
        if message.get("tool_calls"):
            names = ", ".join(
                str((call.get("function") or {}).get("name"))
                for call in message["tool_calls"])
            lines.append(f"assistant -> appels: {names}")
        if content and role in ("user", "assistant"):
            lines.append(f"{role}: {content}")
        elif content and role == "tool":
            lines.append(f"resultat[{message.get('tool_name', '?')}]: {content[:300]}")
    text = "\n".join(lines)
    return text[-max_chars:]


def summarize(client: OllamaClient, messages: list[dict[str, Any]],
              model: str = config.PLANNER_MODEL) -> str | None:
    """Retourne un résumé, ou None si le modèle échoue."""
    history = _render(messages)
    if not history.strip():
        return None
    try:
        response = client.chat(
            model,
            [{"role": "user", "content": SUMMARY_PROMPT.format(history=history)}],
            tools=None)
    except OllamaError:
        return None
    text = response.content.strip()
    return text or None
