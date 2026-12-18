"""Assemblage du registre par défaut."""

from __future__ import annotations

from . import edit, fs, meta, shell, web
from .registry import Registry, ToolContext

# Jeu exposé au modèle : 8 outils maximum (au-delà, un 3B-4B se trompe
# d'outil ou hallucine les arguments : mesuré sur qwen3:4b et llama3.2:3b).
CORE_TOOLS = [
    "read_file", "code_search", "write_file", "str_replace",
    "undo_last", "run_terminal", "run_background", "read_process",
    "stop_process", "list_dir", "todo_write", "ask_user", "web_search",
]

# Variante sans `write_file` : un petit modèle ne sait pas produire un gros
# contenu en JSON valide (guillemets non échappés) et écrase le fichier.
# On expose à la place des outils d'édition ciblée.
PATCH_TOOLS = [
    "read_file", "show_lines", "apply_patch", "insert_after", "insert_lines",
    "str_replace", "undo_last", "run_terminal", "run_background",
    "read_process", "stop_process", "ask_user", "web_search",
]

# Variante la plus petite possible : chaque appel ne demande qu'une ligne
# existante recopiée et une ligne à écrire. Mesuré : le 3B recopie bien une
# ligne, mais ne compte pas les lignes ni n'écrit un diff.
TINY_TOOLS = [
    "read_file", "show_lines", "insert_after", "replace_line", "delete_line",
    "undo_last", "run_terminal", "run_background", "read_process",
    "stop_process", "ask_user", "web_search",
]

# Familles d'outils, choisies selon la tâche : un 3B-4B se trompe d'outil
# quand il en voit trop, et un 3B écrit dans un fichier sur une simple demande
# de recherche (mesuré).
TOOL_GROUPS: dict[str, set[str]] = {
    "read": {"list_dir", "read_file", "code_search", "show_lines", "glob"},
    "modify": {"write_file", "str_replace", "insert_lines", "apply_patch",
               "insert_after", "replace_line", "delete_line", "undo_last"},
    "exec": {"run_terminal", "run_background", "read_process", "stop_process"},
    "web": {"web_search"},
    "plan": {"todo_write"},
}
# ask_user reste toujours disponible : poser une question n'écrit rien.
# run_terminal l'est aussi : le modèle doit pouvoir lancer pwd, date, cat, etc.
# même quand le routeur n'a pas reconnu de mot-clé d'exécution (mesuré :
# chemin absolu + liste -> run_terminal absent, le modèle hallucinait un chemin).
ALWAYS_TOOLS = {"ask_user", "run_terminal"}

__all__ = ["build_registry", "ToolContext", "Registry", "CORE_TOOLS",
           "PATCH_TOOLS", "TINY_TOOLS", "TOOL_GROUPS", "ALWAYS_TOOLS",
           "tools_for"]


def tools_for(categories: set[str], expose: list[str]) -> list[str]:
    """Garde, dans `expose`, les outils des catégories demandées."""
    allowed = set(ALWAYS_TOOLS)
    for name in categories:
        allowed |= TOOL_GROUPS.get(name, set())
    kept = [name for name in expose if name in allowed]
    return kept or list(expose)


def build_registry() -> Registry:
    registry = Registry()
    for module in (fs, edit, shell, meta, web):
        module.register(registry)
    return registry
