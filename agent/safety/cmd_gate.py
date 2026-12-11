"""Contrôle des commandes shell (cahier des charges §5.2)."""

from __future__ import annotations

import re
from dataclasses import dataclass

ALLOW_PREFIXES = (
    "git", "ls", "cat", "head", "tail", "wc", "find", "grep", "rg", "sed", "awk",
    "diff", "sort", "uniq", "cut", "tr", "echo", "printf", "pwd", "cd", "mkdir",
    "touch", "cp", "mv", "python", "python3", "pip", "pip3", "node", "npm", "npx",
    "pytest", "cargo", "go", "make", "ollama", "which", "stat", "file", "tree",
    "date", "env", "uname", "df", "du", "ps", "jq", "yq", "tar", "unzip", "zip",
)

DENY_PATTERNS = (
    r"\brm\s+(-[a-zA-Z]*\s+)*(-[a-zA-Z]*r[a-zA-Z]*|-[a-zA-Z]*f[a-zA-Z]*)",
    r"\bsudo\b", r"\bsu\b", r"\bdoas\b", r"\bpkexec\b",
    r"\bdd\b", r"\bmkfs", r"\bfdisk", r"\bparted\b", r"\bwipefs\b",
    r"\b(shutdown|reboot|halt|poweroff|init)\b",
    r">\s*/dev/", r"\bchmod\s+0?777\b", r"\bchown\b",
    r"\bcurl\b[^|]*\|\s*(sh|bash|zsh)", r"\bwget\b[^|]*\|\s*(sh|bash|zsh)",
    r":\(\)\s*\{.*\};", r"\bmv\s+[^;]*\s+/(bin|boot|etc|lib|usr|var)\b",
    r"\btruncate\b", r"\bshred\b", r"\bcrontab\b", r"\bsystemctl\b",
    r"\bkill\s+-9\s+1\b", r"\bhistory\s+-c\b",
)

_DENY = tuple(re.compile(p) for p in DENY_PATTERNS)


@dataclass
class Decision:
    action: str   # "allow" | "confirm" | "deny"
    reason: str = ""

    @property
    def allowed(self) -> bool:
        return self.action == "allow"


def _first_token(command: str) -> str:
    cleaned = command.strip().lstrip("(").strip()
    for part in re.split(r"[\s;|&]+", cleaned):
        if not part:
            continue
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=\S*", part):
            continue  # variable d'environnement en préfixe
        return part.rsplit("/", 1)[-1]
    return ""


def classify(command: str) -> Decision:
    command = (command or "").strip()
    if not command:
        return Decision("deny", "commande vide")

    for pattern in _DENY:
        if pattern.search(command):
            return Decision("deny", f"motif interdit: {pattern.pattern}")

    if "\n" in command:
        return Decision("confirm", "commande multi-lignes")

    head = _first_token(command)
    if head in ALLOW_PREFIXES:
        # une commande autorisée peut cacher un enchaînement dangereux
        for chunk in re.split(r"&&|\|\||;|\|", command):
            sub = _first_token(chunk)
            if sub and sub not in ALLOW_PREFIXES:
                return Decision("confirm", f"commande imbriquée non listée: {sub}")
        return Decision("allow", f"préfixe autorisé: {head}")

    return Decision("confirm", f"commande non listée: {head or command[:40]}")
