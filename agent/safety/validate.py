"""Validation du nom d'outil et des arguments (cahier des charges §5.3)."""

from __future__ import annotations

import json
from typing import Any

import jsonschema

from .path_jail import SecurityError


# Synonymes d'arguments observés en pratique : llama3.2:3b écrit souvent
# `old`/`new`/`file` au lieu des noms exacts du schéma.
_ALIASES: dict[str, tuple[str, ...]] = {
    "path": ("file", "filepath", "file_path", "filename", "chemin", "nom_fichier"),
    "old_string": ("old", "old_str", "old_text", "oldtext", "search", "find",
                   "before", "ancien", "ancien_texte"),
    "new_string": ("new", "new_str", "new_text", "newtext", "replace",
                   "replacement", "after", "nouveau", "nouveau_texte"),
    "content": ("text", "text_content", "data", "body", "contenu"),
    "command": ("cmd", "shell", "commande"),
    "pattern": ("query", "regex", "motif", "recherche"),
    "query": ("q", "search", "requete", "requête", "recherche", "keywords"),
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


# Valeurs d'exemple par paramètre : un 3B-4B recopie mieux un appel montré
# en clair qu'un schéma JSON.
_EXAMPLE_VALUES: dict[str, Any] = {
    "path": "exemple.py",
    "old_string": "ligne existante",
    "new_string": "ligne modifiée",
    "content": "nouvelle ligne",
    "line_number": 3,
    "line": 3,
    "after": "ligne existante",
    "new": "ligne modifiée",
    "position": "after",
    "diff": "--- a/exemple.py\n+++ b/exemple.py\n@@ -1 +1 @@\n-ancien\n+nouveau",
    "command": "ls",
    "query": "actualité python",
    "pattern": "def main",
    "question": "Quel fichier dois-je modifier ?",
    "key": "projet",
    "value": "valeur",
    "pid": 1,
    "todos": [{"text": "étape 1", "status": "pending"}],
}


def _default_for(prop: dict[str, Any]) -> Any:
    kind = (prop or {}).get("type")
    return {"string": "valeur", "integer": 1, "number": 1,
            "boolean": False, "array": [], "object": {}}.get(kind, "valeur")


def example_call(tool_name: str, schema: dict[str, Any]) -> str:
    """Exemple d'appel valide, en texte, pour guider un petit modèle."""
    props = schema.get("properties") or {}
    required = schema.get("required") or []
    args = {name: _EXAMPLE_VALUES.get(name, _default_for(props.get(name) or {}))
            for name in required}
    return f"{tool_name}({json.dumps(args, ensure_ascii=False)})"


def validate_arguments(schema: dict[str, Any], arguments: dict[str, Any],
                       tool_name: str = "") -> None:
    """Lève SecurityError si les arguments ne respectent pas le schéma.

    Le message dit ce qui manque ou cloche, rappelle les paramètres attendus
    et donne un exemple valide : un 3B-4B corrige mieux avec un exemple.
    """
    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(arguments), key=lambda e: list(e.path))
    if not errors:
        return
    first = errors[0]
    location = ".".join(str(p) for p in first.path) or "(racine)"
    props = schema.get("properties") or {}
    required = schema.get("required") or []
    if first.validator == "required":
        missing = [n for n in required if n not in arguments]
        detail = f"paramètre obligatoire manquant: {', '.join(missing)}"
    elif first.validator == "additionalProperties":
        unknown = [k for k in arguments if k not in props]
        detail = f"argument inconnu: {', '.join(unknown)}"
    else:
        detail = f"valeur invalide pour {location}: {first.message}"
    prefix = f"{tool_name}: " if tool_name else ""
    example = example_call(tool_name or "outil", schema)
    raise SecurityError(
        f"{prefix}{detail} | Paramètres attendus: {_describe(schema)} | "
        f"Exemple valide: {example}")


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
