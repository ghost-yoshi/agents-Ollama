"""Outils d'écriture et d'édition de fichiers.

Gardes-fous (cahier des charges §10, risque "fichier corrompu") :
- sauvegarde automatique dans `.agent-backups/` avant toute écriture ;
- un fichier existant doit avoir été lu dans la session avant d'être modifié ;
- `str_replace` refuse les motifs trop courts, qui remplacent n'importe quoi ;
- un fichier `.py` dont le résultat ne compile pas est restauré et l'erreur
  est rendue au modèle.
"""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

from .. import config
from ..safety.path_jail import SecurityError, relative, resolve_and_check
from .registry import SCHEMA, Tool, ToolContext, bool_prop, int_prop, str_prop

BACKUP_DIR = ".agent-backups"
MIN_OLD_STRING = 4
# Une réécriture complète qui garde moins de la moitié des lignes d'un fichier
# déjà long est presque toujours une troncature accidentelle d'un petit modèle.
MIN_SHRINK_RATIO = 0.5
SHRINK_GUARD_LINES = 20


def _backup(target: Path, ctx: ToolContext) -> Path | None:
    if not target.exists():
        return None
    backup_dir = ctx.cwd / BACKUP_DIR
    try:
        backup_dir.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        destination = backup_dir / f"{target.name}.{stamp}"
        shutil.copy2(target, destination)
        ctx.logger.event("BACKUP", file=relative(target, ctx.cwd),
                         copy=relative(destination, ctx.cwd))
        return destination
    except OSError:
        return None


def _restore(target: Path, backup: Path | None) -> None:
    try:
        if backup and backup.exists():
            shutil.copy2(backup, target)
        elif target.exists():
            target.unlink()  # fichier créé pendant l'opération : on l'annule
    except OSError:
        pass


def _preview(target: Path, max_lines: int = 40) -> str:
    """Contenu numéroté, pour que le modèle construise un old_string correct."""
    try:
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    shown = lines[:max_lines]
    body = "\n".join(f"{i:>4}| {line}" for i, line in enumerate(shown, 1))
    if len(lines) > max_lines:
        body += f"\n... ({len(lines) - max_lines} lignes de plus)"
    return f"\nContenu actuel de {target.name}:\n{body}"


def _check_read(ctx: ToolContext, target: Path) -> None:
    key = relative(target, ctx.cwd)
    if target.exists() and key not in ctx.read_files:
        raise SecurityError(
            f"fichier non lu dans cette session: {key}. "
            "Appelle read_file d'abord pour voir le contenu réel.")


def _write(target: Path, text: str, ctx: ToolContext) -> None:
    if len(text.encode("utf-8")) > config.MAX_FILE_BYTES:
        raise SecurityError(
            f"contenu trop volumineux ({len(text)} octets, max {config.MAX_FILE_BYTES})")
    target.parent.mkdir(parents=True, exist_ok=True)
    backup = _backup(target, ctx)
    try:
        target.write_text(text, encoding="utf-8")
    except OSError as exc:
        raise SecurityError(f"écriture impossible: {exc}") from exc

    if target.suffix == ".py":
        try:
            compile(text, str(target), "exec")
        except SyntaxError as exc:
            _restore(target, backup)
            raise SecurityError(
                f"le résultat n'est pas du Python valide (ligne {exc.lineno}: "
                f"{exc.msg}). Modification annulée, fichier restauré.") from exc


def write_file(ctx: ToolContext, path: str, content: str, force: bool = False) -> str:
    target = resolve_and_check(path, ctx.cwd)
    _check_read(ctx, target)

    if target.exists() and not force:
        original = target.read_text(encoding="utf-8", errors="replace")
        before = original.count("\n") + 1
        after = content.count("\n") + 1
        if before >= SHRINK_GUARD_LINES and after < before * MIN_SHRINK_RATIO:
            raise SecurityError(
                f"réécriture partielle refusée: {relative(target, ctx.cwd)} a {before} "
                f"lignes, ton contenu n'en a que {after}. Le fichier serait tronqué. "
                "Utilise str_replace pour une modification ciblée, ou passe force=true "
                "si tu veux vraiment remplacer tout le fichier.")

    _write(target, content, ctx)
    lines = content.count("\n") + 1
    return f"Écrit {relative(target, ctx.cwd)} ({lines} lignes, {len(content)} caractères)."


def str_replace(ctx: ToolContext, path: str, old_string: str,
                new_string: str, replace_all: bool = False) -> str:
    target = resolve_and_check(path, ctx.cwd, must_exist=True)
    _check_read(ctx, target)

    if old_string == new_string:
        raise SecurityError("old_string et new_string sont identiques : rien à faire")
    if len(old_string.strip()) < MIN_OLD_STRING:
        raise SecurityError(
            f"old_string trop court ('{old_string}'). Donne au moins {MIN_OLD_STRING} "
            "caractères avec du contexte, sinon le remplacement détruit le fichier."
            + _preview(target))

    text = target.read_text(encoding="utf-8", errors="replace")
    occurrences = text.count(old_string)
    if occurrences == 0:
        raise SecurityError(
            f"old_string introuvable dans {relative(target, ctx.cwd)}."
            + _preview(target))
    if occurrences > 1 and not replace_all:
        raise SecurityError(
            f"old_string apparaît {occurrences} fois dans {relative(target, ctx.cwd)}. "
            "Ajoute du contexte pour le rendre unique, ou passe replace_all=true.")

    updated = text.replace(old_string, new_string) if replace_all else \
        text.replace(old_string, new_string, 1)
    _write(target, updated, ctx)
    return (f"Remplacé {occurrences if replace_all else 1} occurrence(s) "
            f"dans {relative(target, ctx.cwd)}.")


def insert_lines(ctx: ToolContext, path: str, line_number: int, content: str) -> str:
    target = resolve_and_check(path, ctx.cwd, must_exist=True)
    _check_read(ctx, target)
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    index = max(0, min(line_number - 1, len(lines)))
    block = content.splitlines()
    lines[index:index] = block
    _write(target, "\n".join(lines) + "\n", ctx)
    return (f"Inséré {len(block)} ligne(s) dans {relative(target, ctx.cwd)} "
            f"à la ligne {index + 1}.")


def apply_patch(ctx: ToolContext, path: str, diff: str) -> str:
    """Applique un diff unifié simple (+/-), sans en-tête git."""
    target = resolve_and_check(path, ctx.cwd, must_exist=True)
    _check_read(ctx, target)
    current = target.read_text(encoding="utf-8", errors="replace").splitlines()

    removed: list[str] = []
    added: list[str] = []
    for line in diff.splitlines():
        if line.startswith(("---", "+++", "@@")):
            continue
        if line.startswith("-"):
            removed.append(line[1:])
        elif line.startswith("+"):
            added.append(line[1:])
        elif line.startswith(" "):
            removed.append(line[1:])
            added.append(line[1:])

    if not removed:
        raise SecurityError("diff sans lignes à remplacer")
    old_text = "\n".join(removed)
    new_text = "\n".join(added)
    current_text = "\n".join(current)
    if old_text not in current_text:
        raise SecurityError("le bloc à remplacer du diff est absent du fichier")
    _write(target, current_text.replace(old_text, new_text, 1), ctx)
    return f"Diff appliqué à {relative(target, ctx.cwd)}."


# -- outils interactifs ---------------------------------------------------
# Petits arguments faciles à produire pour un 3B-4B : on n'ancre plus par
# numéro de ligne calculé de tête, mais par le texte d'une ligne existante
# (mesuré : le modèle sait recopier une ligne, il ne sait pas compter).

SHOW_MAX_LINES = 60


def _file_lines(target: Path, ctx: ToolContext) -> list[str]:
    return target.read_text(encoding="utf-8", errors="replace").splitlines()


def _write_lines(target: Path, lines: list[str], ctx: ToolContext) -> None:
    _write(target, "\n".join(lines) + "\n", ctx)


def _unescape_newlines(text: str) -> str:
    """Transforme un `\\n` littéré en vrai retour à la ligne.

    Mesuré (qwen3:4b, mode tiny) : le modèle double l'échappement et envoie
    `if x:\\n    y` ; le fichier reçoit alors un antislash-n et ne compile plus.
    On ne touche à rien si le texte contient déjà un vrai retour à la ligne.
    """
    raw = text or ""
    if "\n" in raw or "\\n" not in raw:
        return raw
    return raw.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "    ")


def _normalize_anchor(text: str) -> str:
    """Enlève les guillemets que le modèle ajoute autour d'une ancre.

    Mesuré (llama3.2:3b, mode tiny) : il recopie l'ancre entre guillemets,
    `"parser.add_argument(...)"`, et l'ancre n'est alors jamais trouvée.
    """
    cleaned = (text or "").strip()
    while len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in "\"'`":
        cleaned = cleaned[1:-1].strip()
    return cleaned


def _check_number(lines: list[str], number: int, target: Path, ctx: ToolContext) -> int:
    if not 1 <= number <= len(lines):
        raise SecurityError(
            f"ligne {number} hors limites : {relative(target, ctx.cwd)} a "
            f"{len(lines)} lignes (1 à {len(lines)}).")
    return number - 1


def show_lines(ctx: ToolContext, path: str, start: int = 1, end: int | None = None) -> str:
    """Extrait numéroté court : donne au modèle le texte exact à recopier."""
    target = resolve_and_check(path, ctx.cwd, must_exist=True)
    lines = _file_lines(target, ctx)
    ctx.read_files.add(relative(target, ctx.cwd))
    first = max(1, start)
    last = min(len(lines), end if end is not None else first + 29)
    last = min(last, first + SHOW_MAX_LINES - 1)
    if first > len(lines):
        raise SecurityError(f"début {first} au-delà des {len(lines)} lignes du fichier")
    body = "\n".join(f"{i:>4}| {lines[i - 1]}" for i in range(first, last + 1))
    return (f"[{relative(target, ctx.cwd)} : lignes {first}-{last} sur {len(lines)}]\n"
            f"{body}")


def insert_after(ctx: ToolContext, path: str, after: str, content: str,
                 position: str = "after") -> str:
    """Insère des lignes autour d'une ligne existante, désignée par son texte.

    `after` doit être le texte exact d'une ligne du fichier (les espaces de
    début et de fin sont ignorés). Aucun numéro de ligne à calculer.
    """
    target = resolve_and_check(path, ctx.cwd, must_exist=True)
    # Pas de lecture préalable exigée : l'ancre doit exister exactement dans le
    # fichier, ce qui prouve déjà que le modèle connaît la ligne. Mesuré : le
    # 3B émet l'appel, se le voit refuser faute de lecture, puis abandonne.
    lines = _file_lines(target, ctx)
    needle = _normalize_anchor(after)
    if not needle:
        raise SecurityError("after est vide : donne le texte d'une ligne existante")
    hits = [i for i, line in enumerate(lines) if line.strip() == needle]
    if not hits:
        partial = [i for i, line in enumerate(lines) if needle in line]
        if partial:
            shown = ", ".join(str(i + 1) for i in partial[:5])
            raise SecurityError(
                f"aucune ligne n'est exactement '{needle}'. Lignes qui la "
                f"contiennent : {shown}. Utilise le texte complet d'une ligne.")
        raise SecurityError(f"aucune ligne ne contient '{needle}' dans "
                            f"{relative(target, ctx.cwd)}")
    if len(hits) > 1:
        shown = ", ".join(str(i + 1) for i in hits[:6])
        raise SecurityError(
            f"'{needle}' apparaît {len(hits)} fois (lignes {shown}). "
            "Donne un texte plus long, unique.")
    block = _unescape_newlines(content).splitlines()
    if not block:
        raise SecurityError("content est vide : rien à insérer")
    # Mesuré (llama3.2:3b) : le contenu arrive sans l'indentation de l'ancre, le
    # résultat ne compile pas. On aligne le bloc sur l'ancre, uniformément.
    anchor_line = lines[hits[0]]
    anchor_indent = len(anchor_line) - len(anchor_line.lstrip())
    first = block[0]
    block_indent = len(first) - len(first.lstrip())
    if first.strip() and block_indent < anchor_indent:
        pad = " " * (anchor_indent - block_indent)
        block = [pad + line if line.strip() else line for line in block]
    index = hits[0] + (1 if position != "before" else 0)
    lines[index:index] = block
    _write_lines(target, lines, ctx)
    return (f"Inséré {len(block)} ligne(s) dans {relative(target, ctx.cwd)} "
            f"{'après' if position != 'before' else 'avant'} la ligne {hits[0] + 1}.")


def replace_line(ctx: ToolContext, path: str, line: int, new: str) -> str:
    """Remplace une ligne par son numéro (1 = première ligne)."""
    target = resolve_and_check(path, ctx.cwd, must_exist=True)
    _check_read(ctx, target)
    lines = _file_lines(target, ctx)
    index = _check_number(lines, line, target, ctx)
    block = _unescape_newlines(new).splitlines()
    if not block:
        raise SecurityError("new est vide : utilise delete_line")
    old = lines[index]
    lines[index:index + 1] = block
    try:
        _write_lines(target, lines, ctx)
    except SecurityError as exc:
        if "Python valide" not in str(exc):
            raise
        indent = len(old) - len(old.lstrip())
        raise SecurityError(
            f"{exc} La ligne remplacée avait {indent} espace(s) d'indentation : "
            "la première ligne de `new` doit commencer par le même nombre "
            "d'espaces, et les lignes suivantes doivent former un bloc "
            "correctement indenté. Fichier inchangé.") from exc
    return (f"Ligne {line} remplacée par {len(block)} ligne(s) dans "
            f"{relative(target, ctx.cwd)}. Avant : {old.strip()[:80]}")


def delete_line(ctx: ToolContext, path: str, line: int) -> str:
    target = resolve_and_check(path, ctx.cwd, must_exist=True)
    _check_read(ctx, target)
    lines = _file_lines(target, ctx)
    index = _check_number(lines, line, target, ctx)
    removed = lines.pop(index)
    _write_lines(target, lines, ctx)
    return f"Ligne {line} supprimée de {relative(target, ctx.cwd)} : {removed.strip()[:80]}"


def undo_last(ctx: ToolContext, path: str) -> str:
    """Restaure la dernière sauvegarde de ce fichier."""
    target = resolve_and_check(path, ctx.cwd)
    backup_dir = ctx.cwd / BACKUP_DIR
    if not backup_dir.is_dir():
        raise SecurityError("aucune sauvegarde : rien à annuler")
    copies = sorted(backup_dir.glob(f"{target.name}.*"))
    if not copies:
        raise SecurityError(f"aucune sauvegarde pour {target.name}")
    latest = copies[-1]
    try:
        shutil.copy2(latest, target)
    except OSError as exc:
        raise SecurityError(f"restauration impossible: {exc}") from exc
    ctx.logger.event("RESTORE", file=relative(target, ctx.cwd),
                     copy=relative(latest, ctx.cwd))
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    return (f"{relative(target, ctx.cwd)} restauré depuis "
            f"{relative(latest, ctx.cwd)} ({len(lines)} lignes).")


def register(registry) -> None:
    registry.register(Tool(
        name="write_file",
        description=("Crée un nouveau fichier avec son contenu complet. Pour modifier "
                     "un fichier existant, préfère str_replace : un écrasement complet "
                     "est refusé s'il raccourcit beaucoup le fichier, sauf avec "
                     "force=true. Exemple : path=\"note.txt\", content=\"hello\"."),
        parameters=SCHEMA({
            "path": str_prop("Chemin relatif du fichier"),
            "content": str_prop("Contenu complet du fichier"),
            "force": bool_prop("Autoriser le remplacement complet d'un fichier long", False),
        }, ["path", "content"]),
        func=write_file))

    registry.register(Tool(
        name="str_replace",
        description=("Remplace un texte exact par un autre dans un fichier déjà lu. "
                     "À utiliser pour « remplace X par Y ». old_string doit être "
                     "unique et faire au moins 4 caractères. Exemple : path=\"a.py\", "
                     "old_string=\"x = 1\", new_string=\"x = 2\"."),
        parameters=SCHEMA({
            "path": str_prop("Chemin relatif du fichier"),
            "old_string": str_prop("Texte exact à remplacer, avec assez de contexte pour être unique"),
            "new_string": str_prop("Texte de remplacement"),
            "replace_all": bool_prop("Remplacer toutes les occurrences", False),
        }, ["path", "old_string", "new_string"]),
        func=str_replace))

    registry.register(Tool(
        name="insert_lines",
        description="Insère des lignes à un numéro de ligne précis dans un fichier existant déjà lu.",
        parameters=SCHEMA({
            "path": str_prop("Chemin relatif du fichier"),
            "line_number": int_prop("Numéro de ligne avant laquelle insérer (1 = début)"),
            "content": str_prop("Lignes à insérer"),
        }, ["path", "line_number", "content"]),
        func=insert_lines, category="extra"))

    registry.register(Tool(
        name="apply_patch",
        description="Applique un diff unifié simple (+/-) à un fichier existant déjà lu.",
        parameters=SCHEMA({
            "path": str_prop("Chemin relatif du fichier"),
            "diff": str_prop("Diff au format unifié"),
        }, ["path", "diff"]),
        func=apply_patch, category="extra"))

    registry.register(Tool(
        name="show_lines",
        description=("Affiche des lignes numérotées d'un fichier (30 lignes par défaut, "
                     "60 maximum). À utiliser avant toute édition par numéro de ligne. "
                     "Exemple : path=\"main.py\"."),
        parameters=SCHEMA({
            "path": str_prop("Chemin relatif du fichier"),
            "start": int_prop("Première ligne à afficher (1 = début)", 1),
            "end": int_prop("Dernière ligne à afficher"),
        }, ["path"]),
        func=show_lines, category="tiny"))

    registry.register(Tool(
        name="insert_after",
        description=("Insère des lignes après (ou avant) une ligne existante, désignée "
                     "par son texte exact. Pas de numéro de ligne à calculer. Exemple : "
                     "path=\"a.py\", after=\"x = 1\", content=\"y = 2\"."),
        parameters=SCHEMA({
            "path": str_prop("Chemin relatif du fichier"),
            "after": str_prop("Texte exact d'une ligne existante du fichier"),
            "content": str_prop("Ligne(s) à insérer, séparées par \\n"),
            "position": str_prop("'after' (défaut) ou 'before' le point d'ancrage"),
        }, ["path", "after", "content"]),
        func=insert_after, category="tiny"))

    registry.register(Tool(
        name="replace_line",
        description=("Remplace une ligne désignée par son numéro (voir show_lines). "
                     "La ligne peut devenir plusieurs lignes."),
        parameters=SCHEMA({
            "path": str_prop("Chemin relatif du fichier"),
            "line": int_prop("Numéro de la ligne à remplacer (1 = première)"),
            "new": str_prop("Nouveau contenu de la ligne"),
        }, ["path", "line", "new"]),
        func=replace_line, category="tiny"))

    registry.register(Tool(
        name="delete_line",
        description="Supprime une ligne désignée par son numéro (voir show_lines).",
        parameters=SCHEMA({
            "path": str_prop("Chemin relatif du fichier"),
            "line": int_prop("Numéro de la ligne à supprimer"),
        }, ["path", "line"]),
        func=delete_line, category="tiny"))

    registry.register(Tool(
        name="undo_last",
        description=("Annule la dernière modification d'un fichier en restaurant sa "
                     "sauvegarde."),
        parameters=SCHEMA({"path": str_prop("Chemin relatif du fichier à restaurer")},
                          ["path"]),
        func=undo_last, category="tiny"))
