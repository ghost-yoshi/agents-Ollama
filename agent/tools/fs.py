"""Outils de lecture du système de fichiers."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from .. import config
from ..safety.path_jail import SecurityError, relative, resolve_and_check
from .registry import SCHEMA, Tool, ToolContext, bool_prop, int_prop, str_prop

_HAS_RG = shutil.which("rg") is not None


def _truncate(text: str) -> str:
    if len(text) <= config.MAX_OUTPUT_CHARS:
        return text
    keep = config.MAX_OUTPUT_CHARS
    return (text[:keep] +
            f"\n... [sortie tronquée : {len(text) - keep} caractères omis]")


def read_file(ctx: ToolContext, path: str, offset: int = 0, limit: int = 2000) -> str:
    target = resolve_and_check(path, ctx.cwd, must_exist=True)
    if target.is_dir():
        raise SecurityError(f"{path} est un répertoire, pas un fichier")
    try:
        text = target.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise SecurityError(f"lecture impossible: {exc}") from exc
    ctx.read_files.add(relative(target, ctx.cwd))
    lines = text.splitlines()
    start = max(0, offset)
    chunk = lines[start:start + limit]
    total = len(lines)
    body = "\n".join(chunk)
    header = f"[{relative(target, ctx.cwd)} : lignes {start + 1}-{start + len(chunk)} sur {total}]"
    return _truncate(f"{header}\n{body}")


def list_dir(ctx: ToolContext, path: str = ".", recursive: bool = False) -> str:
    target = resolve_and_check(path, ctx.cwd, must_exist=True)
    if not target.is_dir():
        raise SecurityError(f"{path} n'est pas un répertoire")
    entries: list[str] = []
    skip = {".git", "__pycache__", "node_modules", ".venv", ".freebuff"}
    iterator = target.rglob("*") if recursive else target.iterdir()
    for item in sorted(iterator, key=lambda p: str(p)):
        if any(part in skip for part in item.relative_to(target).parts):
            continue
        suffix = "/" if item.is_dir() else ""
        entries.append(f"{relative(item, ctx.cwd)}{suffix}")
        if len(entries) >= 500:
            entries.append("... [liste tronquée à 500 entrées]")
            break
    return _truncate("\n".join(entries) or "(répertoire vide)")


def glob_files(ctx: ToolContext, pattern: str) -> str:
    root = ctx.cwd.resolve()
    matches = []
    try:
        for item in root.glob(pattern):
            if ".git" in item.parts:
                continue
            matches.append(relative(item, ctx.cwd))
            if len(matches) >= 200:
                break
    except (OSError, ValueError) as exc:
        raise SecurityError(f"motif invalide: {exc}") from exc
    return _truncate("\n".join(sorted(matches)) or "(aucun fichier ne correspond)")


def code_search(ctx: ToolContext, pattern: str, path: str = ".",
                file_glob: str = "*", max_results: int = 60) -> str:
    target = resolve_and_check(path, ctx.cwd, must_exist=True)
    if _HAS_RG:
        command = ["rg", "-n", "--no-heading", "--color", "never",
                   "--max-count", str(max_results), "-g", file_glob, pattern, str(target)]
        try:
            proc = subprocess.run(command, capture_output=True, text=True, timeout=20)
        except subprocess.TimeoutExpired as exc:
            raise SecurityError("recherche expirée") from exc
        if proc.returncode not in (0, 1):
            raise SecurityError(f"rg a échoué: {proc.stderr[:300]}")
        output = proc.stdout.strip()
        if not output:
            return "(aucune correspondance)"
        return _truncate(output.replace(str(ctx.cwd.resolve()) + "/", ""))

    # Repli sans ripgrep : parcours Python.
    import re
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        raise SecurityError(f"motif regex invalide: {exc}") from exc
    hits: list[str] = []
    candidates = [target] if target.is_file() else [
        p for p in target.rglob(file_glob) if p.is_file() and ".git" not in p.parts]
    for file in candidates:
        try:
            content = file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for number, line in enumerate(content.splitlines(), 1):
            if regex.search(line):
                hits.append(f"{relative(file, ctx.cwd)}:{number}:{line[:300]}")
                if len(hits) >= max_results:
                    return _truncate("\n".join(hits))
    return _truncate("\n".join(hits) or "(aucune correspondance)")


def register(registry) -> None:
    registry.register(Tool(
        name="read_file",
        description=("Lit un fichier texte du projet. À utiliser pour voir le contenu d'un "
                     "fichier avant de le modifier. Exemple : path=\"main.py\"."),
        parameters=SCHEMA({
            "path": str_prop("Chemin relatif du fichier"),
            "offset": int_prop("Première ligne à lire (0 = début)", 0),
            "limit": int_prop("Nombre maximum de lignes", 2000),
        }, ["path"]),
        func=read_file))

    registry.register(Tool(
        name="list_dir",
        description=("Liste les fichiers et dossiers d'un répertoire. À utiliser pour "
                     "« liste les fichiers ». Exemple : path=\".\"."),
        parameters=SCHEMA({
            "path": str_prop("Chemin relatif du répertoire ('.' par défaut)"),
            "recursive": bool_prop("Lister récursivement", False),
        }, []),
        func=list_dir, category="extra"))

    registry.register(Tool(
        name="code_search",
        description=("Cherche un texte ou une expression régulière dans les fichiers du "
                     "projet. À utiliser pour trouver où est défini un mot ou une "
                     "fonction. Exemple : pattern=\"ask_user\"."),
        parameters=SCHEMA({
            "pattern": str_prop("Expression régulière à chercher"),
            "path": str_prop("Répertoire de départ ('.' par défaut)"),
            "file_glob": str_prop("Filtre de fichiers, par exemple '*.py'"),
            "max_results": int_prop("Nombre maximum de résultats", 60),
        }, ["pattern"]),
        func=code_search, category="extra"))

    registry.register(Tool(
        name="glob",
        description=("Liste les fichiers dont le nom correspond à un motif. "
                     "Exemple : pattern=\"**/*.py\"."),
        parameters=SCHEMA({"pattern": str_prop("Motif glob, par exemple '**/*.py'")},
                          ["pattern"]),
        func=glob_files, category="extra"))
