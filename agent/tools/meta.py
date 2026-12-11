"""Outils méta : todo, question utilisateur, mémoire persistante."""

from __future__ import annotations

import json
from typing import Any

from ..safety.path_jail import SecurityError, resolve_and_check
from .registry import SCHEMA, Tool, ToolContext, str_prop

_MEMORY_FILE = ".agent_memory.json"


def _memory_path(ctx: ToolContext):
    return resolve_and_check(_MEMORY_FILE, ctx.cwd)


def _load_memory(ctx: ToolContext) -> dict[str, str]:
    path = _memory_path(ctx)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def todo_write(ctx: ToolContext, todos: list[dict[str, Any]] | str) -> str:
    if isinstance(todos, str):
        try:
            todos = json.loads(todos)
        except json.JSONDecodeError as exc:
            raise SecurityError(f"todos doit être une liste JSON: {exc}") from exc
    if not isinstance(todos, list):
        raise SecurityError("todos doit être une liste")
    cleaned = []
    for index, item in enumerate(todos, 1):
        if not isinstance(item, dict):
            raise SecurityError(f"todo #{index} doit être un objet")
        text = str(item.get("text") or item.get("content") or "").strip()
        status = str(item.get("status") or "pending").strip().lower()
        if status not in ("pending", "in_progress", "done"):
            status = "pending"
        if text:
            cleaned.append({"id": item.get("id", index), "text": text, "status": status})
    ctx.todos = cleaned
    if not cleaned:
        return "Liste de tâches vidée."
    marks = {"pending": "[ ]", "in_progress": "[~]", "done": "[x]"}
    rendering = "\n".join(f"{marks[t['status']]} {t['id']}. {t['text']}" for t in cleaned)
    return f"Liste de tâches mise à jour :\n{rendering}"


def ask_user(ctx: ToolContext, question: str, options: str = "") -> str:
    """Question à l'utilisateur, avec des choix courts quand c'est possible.

    Un petit modèle sait mal formuler une question précise ; lui donner des
    options numérotées rend la réponse utilisable telle quelle.
    """
    prompt = question
    choices = [o.strip() for o in str(options or "").split("|") if o.strip()]
    if choices:
        listing = " ; ".join(f"{i}) {choice}" for i, choice in enumerate(choices, 1))
        prompt = f"{question} [{listing}]"
    answer = ctx.ask(prompt)
    if choices and answer.isdigit() and 1 <= int(answer) <= len(choices):
        return choices[int(answer) - 1]
    if not answer:
        return ("Aucune réponse de l'utilisateur (session non interactive). "
                "Continue avec l'hypothèse la plus raisonnable et signale-la à la fin.")
    return answer


def memory_read(ctx: ToolContext, key: str) -> str:
    store = _load_memory(ctx)
    if key not in store:
        known = ", ".join(sorted(store)) or "aucune"
        return f"Clé absente: {key} (clés connues: {known})"
    return str(store[key])


def memory_write(ctx: ToolContext, key: str, value: str) -> str:
    store = _load_memory(ctx)
    store[str(key)] = str(value)
    path = _memory_path(ctx)
    try:
        path.write_text(json.dumps(store, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as exc:
        raise SecurityError(f"écriture mémoire impossible: {exc}") from exc
    return f"Mémorisé: {key}"


def register(registry) -> None:
    registry.register(Tool(
        name="todo_write",
        description="Remplace la liste de tâches de travail. Utile pour suivre une tâche en plusieurs étapes.",
        parameters=SCHEMA({
            "todos": {
                "type": "array",
                "description": "Liste des tâches",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "text": {"type": "string"},
                        "status": {"type": "string",
                                   "enum": ["pending", "in_progress", "done"]},
                    },
                    "required": ["text"],
                },
            },
        }, ["todos"]),
        func=todo_write))

    registry.register(Tool(
        name="ask_user",
        description="Pose une question à l'utilisateur quand une information indispensable manque.",
        parameters=SCHEMA({
            "question": str_prop("Question à poser"),
            "options": str_prop("Choix proposés, séparés par '|' (facultatif)"),
        }, ["question"]),
        func=ask_user))

    registry.register(Tool(
        name="memory_read",
        description="Lit une note persistante enregistrée entre les sessions.",
        parameters=SCHEMA({"key": str_prop("Nom de la note")}, ["key"]),
        func=memory_read, category="extra"))

    registry.register(Tool(
        name="memory_write",
        description="Enregistre une note persistante réutilisable plus tard.",
        parameters=SCHEMA({
            "key": str_prop("Nom de la note"),
            "value": str_prop("Contenu de la note"),
        }, ["key", "value"]),
        func=memory_write, category="extra"))
