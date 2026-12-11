"""Validation du nom d'outil et des arguments (cahier des charges §5.3)."""

from __future__ import annotations

from typing import Any

import jsonschema

from .path_jail import SecurityError


# Synonymes d'arguments observés en pratique : llama3.2:3b écrit souvent
# `old`/`new`/`file` au lieu des noms exacts du schéma.
_ALIASES: dict[str, tuple[str, ...]] = {
    "path": ("file", "filepath", "file_path", "filename", "chemin", "nom_fichier"),
    "old_string": ("old", "old_text", "oldtext", "search", "find", "before",
                   "ancien", "ancien_texte"),
    "new_string": ("new", "new_text", "newtext", "replace", "replacement", "after",
                   "nouveau", "nouveau_texte"),
    "content": ("text", "text_content", "data", "body", "contenu"),
    "command": ("cmd", "shell", "commande"),
    "pattern": ("query", "regex", "motif", "recherche"),
    "question": ("q", "prompt"),
    "todos": ("tasks", "items"),
    "diff": ("patch"),
    "line_number": ("line", "lineno", "ligne"),
}


def _describe(schema: dict[str, Any]) -> str:
    props = schema.get("properties") or {}
    required = schema.get("required") or []
    rendered = []
    for name in props:
        rendered.append(name if name in required else f"{name}?")
    return ", ".join(rendered)


def validate_arguments(schema: dict[str, Any], arguments: dict[str, Any]) -> None:
    """Lève SecurityError si les arguments ne respectent pas le schéma."""
    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(arguments), key=lambda e: list(e.path))
    if not errors:
        return
    first = errors[0]
    location = ".".join(str(p) for p in first.path) or "(racine)"
    raise SecurityError(
        f"arguments invalides sur {location}: {first.message} | "
        f"arguments attendus: {_describe(schema)}")


def coerce(arguments: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    """Nettoie et adapte les arguments bruts du modèle au schéma de l'outil.

    - supprime les valeurs nulles (un 3B envoie `null` pour les paramètres
      optionnels qu'il ne veut pas remplir) ;
    - mappe les synonymes connus (old -> old_string, file -> path, ...) ;
    - convertit les scalaires renvoyés en texte ('1', 'true', 'a,b').
    """
    props = schema.get("properties") or {}
    source = {k: v for k, v in (arguments or {}).items() if v is not None and v != ""}
    out: dict[str, Any] = {}

    # 1. correspondance exacte (insensible à la casse)
    lowered = {str(k).lower(): k for k in source}
    for name in props:
        if name in source:
            out[name] = source[name]
        elif name.lower() in lowered:
            out[name] = source[lowered[name.lower()]]

    # 2. synonymes
    for name, aliases in _ALIASES.items():
        if name in out or name not in props:
            continue
        for alias in aliases:
            if alias in source:
                out[name] = source[alias]
                break
            if alias in lowered:
                out[name] = source[lowered[alias]]
                break

    # 3. clés inconnues conservées pour que la validation les signale
    for key, value in source.items():
        if key not in out and key not in props and key.lower() in lowered:
            out.setdefault(key, value)

    for key, spec in props.items():
        if key not in out:
            continue
        value, kind = out[key], (spec or {}).get("type")
        if kind == "boolean" and isinstance(value, str):
            low = value.strip().lower()
            if low in ("true", "oui", "yes", "1"):
                out[key] = True
            elif low in ("false", "non", "no", "0"):
                out[key] = False
        elif kind == "integer" and isinstance(value, str):
            try:
                out[key] = int(value.strip())
            except ValueError:
                pass
        elif kind == "number" and isinstance(value, str):
            try:
                out[key] = float(value.strip())
            except ValueError:
                pass
        elif kind == "array" and isinstance(value, str):
            out[key] = [item.strip() for item in value.split(",") if item.strip()]
    return out
