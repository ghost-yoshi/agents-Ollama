"""Confinement des chemins sous le répertoire de travail (cahier des charges §5.1).

Justification : llama3.2:3b a inventé `C:\\Users\\user\\Documents\\file.txt`
pendant les tests. Sans confinement il écrirait n'importe où.
"""

from __future__ import annotations

from pathlib import Path


class SecurityError(RuntimeError):
    """Action refusée par la couche de sécurité."""


def resolve_and_check(path: str, cwd: Path, must_exist: bool = False) -> Path:
    root = cwd.resolve()
    if not path or not str(path).strip():
        raise SecurityError("chemin vide")

    raw = Path(str(path).strip())
    candidate = raw if raw.is_absolute() else (root / raw)

    try:
        resolved = candidate.resolve()
    except (OSError, RuntimeError) as exc:
        raise SecurityError(f"chemin invalide: {path}") from exc

    if resolved != root and not resolved.is_relative_to(root):
        raise SecurityError(
            f"chemin hors du répertoire de travail: {path} "
            f"(résolu en {resolved}, autorisé sous {root})")

    if must_exist and not resolved.exists():
        raise SecurityError(f"chemin inexistant: {path}")

    return resolved


def relative(path: Path, cwd: Path) -> str:
    try:
        return str(path.resolve().relative_to(cwd.resolve()))
    except ValueError:
        return str(path)
