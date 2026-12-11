"""Routage déterministe entre conversation et exécution d'outils.

Le routeur est une heuristique, jamais un appel modèle : mesuré, un 3B ne sait
pas router de façon fiable (llama3.2:3b répond NO_TOOL sur "Lis /etc/hostname").
"""

from __future__ import annotations

import re

TASK_VERBS = (
    "lis", "lit", "lire", "ouvre", "ouvrir", "modifie", "modifier", "remplace",
    "remplacer", "crée", "creer", "créé", "ajoute", "supprime", "supprimer",
    "édite", "edite", "renomme", "corrige", "refactor", "refactorise", "debug",
    "exécute", "execute", "lance", "lancer", "installe", "compile", "teste",
    "cherche", "chercher", "trouve", "explore", "inspecte", "commit", "montre",
    "affiche", "liste", "compte", "vérifie", "verifie", "écris", "ecris",
    "génère", "genere", "documente", "migre", "déplace", "sauvegarde",
    "read", "write", "edit", "create", "delete", "remove", "run", "exec",
    "search", "find", "fix", "add", "update", "rename", "install", "build",
    "test", "check", "list", "show", "open", "move", "apply", "patch", "commit",
)

# Familles d'actions, pour ne donner à l'executor que les outils utiles.
READ_WORDS = (
    "lis", "lire", "lit", "affiche", "montre", "liste", "cherche", "chercher",
    "trouve", "où est", "ou est", "défini", "defini", "définie", "contenu",
    "explore", "inspecte", "compte", "read", "show", "list", "search", "find",
    "grep",
)
MODIFY_WORDS = (
    "écris", "ecris", "écrire", "crée", "creer", "créé", "modifie", "modifier",
    "remplace", "remplacer", "ajoute", "ajouter", "supprime", "supprimer", "édite",
    "edite", "corrige", "corriger", "renomme", "refactor", "refactorise", "déplace",
    "write", "create", "edit", "replace", "delete", "remove", "fix", "add",
    "update", "rename", "patch", "apply",
)
EXEC_WORDS = (
    "exécute", "execute", "lance", "lancer", "installe", "compile", "teste",
    "tester", "vérifie", "verifie", "run", "exec", "build", "install", "test",
    "check",
)


def _has_word(text: str, words: tuple[str, ...]) -> bool:
    for word in words:
        if re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", text, re.I):
            return True
    return False


def tool_categories(text: str, want_plan: bool = False) -> set[str]:
    """Catégories d'outils utiles : read, modify, exec, plan.

    `read` est toujours inclus : sans lecture, aucun outil d'édition ne peut
    fonctionner (la garde exige un fichier lu). `plan` n'est ajouté que si le
    planner a réellement produit un plan : sinon, un 3B écrit des todos au lieu
    de chercher la réponse (mesuré).
    """
    source = text or ""
    groups = {"read"}
    if _has_word(source, MODIFY_WORDS):
        groups.add("modify")
    if _has_word(source, EXEC_WORDS):
        groups.add("exec")
    if want_plan:
        groups.add("plan")
    return groups


_VERB_PATTERN = re.compile(r"\b(" + "|".join(TASK_VERBS) + r")\b", re.I)
_CODE_FENCE = re.compile(r"```")
_PATH_LIKE = re.compile(
    r"(^|\s)(\.{0,2}/[\w./-]+|[\w-]+\.(py|js|ts|jsx|tsx|md|json|toml|yaml|yml|"
    r"sh|txt|html|css|rs|go|java|c|cpp|h|sql|ini|cfg|env))\b", re.I)
_EXPLAIN = re.compile(
    r"^\s*(qu'est-ce|qu est ce|c'est quoi|explique|pourquoi|comment fonctionne|"
    r"quelle est la différence|what is|explain|why|how does|difference)\b", re.I)
_CALL_PREFIX = re.compile(r"^\s*[/!>]\S")
# Questions dont la réponse vit dans la machine, pas dans le modèle.
_SYSTEM_QUERY = re.compile(
    r"\b(heure|date|aujourd'hui|maintenant|fuseau|uptime|espace disque|"
    r"disque|ram|mémoire utilisée|memoire utilisee|cpu|processus|version de|"
    r"quel jour|combien de fichiers|git (status|log|diff))\b", re.I)


def classify(message: str) -> str:
    """Retourne 'task' ou 'chat'."""
    text = (message or "").strip()
    if not text:
        return "chat"

    if _CALL_PREFIX.match(text):
        return "task"
    if _CODE_FENCE.search(text):
        return "task"
    if _PATH_LIKE.search(text):
        return "task"
    if _SYSTEM_QUERY.search(text):
        return "task"
    if _EXPLAIN.match(text):
        return "chat"
    if _VERB_PATTERN.search(text):
        return "task"
    return "chat"


def is_slash_command(message: str) -> bool:
    return message.strip().startswith("/")


def should_plan(message: str) -> bool:
    """Planification seulement si la demande a plusieurs étapes apparentes."""
    text = (message or "").strip()
    if len(text) > 220:
        return True
    return len({m.group(1).lower() for m in _VERB_PATTERN.finditer(text)}) >= 2
