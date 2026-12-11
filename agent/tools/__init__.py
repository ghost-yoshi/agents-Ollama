"""Assemblage du registre par défaut."""

from __future__ import annotations

from . import edit, fs, meta, shell
from .registry import Registry, ToolContext

# Jeu exposé au modèle : 8 outils maximum (au-delà, un 3B-4B se trompe
# d'outil ou hallucine les arguments : mesuré sur qwen3:4b et llama3.2:3b).
CORE_TOOLS = [
    "read_file", "code_search", "write_file", "str_replace",
    "run_terminal", "list_dir", "todo_write", "ask_user",
]

# Variante sans `write_file` : un petit modèle ne sait pas produire un gros
# contenu en JSON valide (guillemets non échappés) et écrase le fichier.
# On expose à la place des outils d'édition ciblée, qui demandent de petits
# arguments : apply_patch et insert_lines.
PATCH_TOOLS = [
    "read_file", "code_search", "apply_patch", "insert_lines", "str_replace",
    "run_terminal", "list_dir", "todo_write",
]

__all__ = ["build_registry", "ToolContext", "Registry", "CORE_TOOLS", "PATCH_TOOLS"]


def build_registry() -> Registry:
    registry = Registry()
    for module in (fs, edit, shell, meta):
        module.register(registry)
    return registry
