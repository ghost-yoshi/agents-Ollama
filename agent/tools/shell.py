"""Outils d'exécution de commandes shell, avec garde-fous."""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from .. import config
from ..safety.cmd_gate import classify
from ..safety.path_jail import SecurityError
from .registry import SCHEMA, Tool, ToolContext, int_prop, str_prop


def _truncate(text: str) -> str:
    if len(text) <= config.MAX_OUTPUT_CHARS:
        return text
    keep = config.MAX_OUTPUT_CHARS
    return text[:keep] + f"\n... [sortie tronquée : {len(text) - keep} caractères omis]"


def _authorize(ctx: ToolContext, command: str) -> None:
    decision = classify(command)
    if decision.action == "deny":
        raise SecurityError(f"commande refusée ({decision.reason})")
    if decision.action == "confirm" and not ctx.confirm(
            f"exécuter `{command[:120]}` ? ({decision.reason})"):
        raise SecurityError("exécution refusée par l'utilisateur")


def run_terminal(ctx: ToolContext, command: str, timeout: float | None = None) -> str:
    _authorize(ctx, command)
    limit = float(timeout or config.CMD_TIMEOUT)
    try:
        proc = subprocess.run(
            command, shell=True, cwd=ctx.cwd, capture_output=True,
            text=True, timeout=limit,
            env={**os.environ, "PYTHONIOENCODING": "utf-8", "GIT_PAGER": "cat"})
    except subprocess.TimeoutExpired:
        return f"ERREUR: commande interrompue après {limit:.0f}s (timeout)."
    except OSError as exc:
        raise SecurityError(f"exécution impossible: {exc}") from exc

    parts = [f"code de sortie: {proc.returncode}"]
    if proc.stdout.strip():
        parts.append(f"stdout:\n{proc.stdout.rstrip()}")
    if proc.stderr.strip():
        parts.append(f"stderr:\n{proc.stderr.rstrip()}")
    return _truncate("\n".join(parts))


def run_background(ctx: ToolContext, command: str) -> str:
    _authorize(ctx, command)
    handle = tempfile.NamedTemporaryFile(
        mode="w+", prefix="agent-proc-", suffix=".log", delete=False)
    try:
        proc = subprocess.Popen(
            command, shell=True, cwd=ctx.cwd, stdout=handle, stderr=subprocess.STDOUT,
            text=True, start_new_session=True,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    except OSError as exc:
        handle.close()
        raise SecurityError(f"lancement impossible: {exc}") from exc

    pid = ctx._next_pid
    ctx._next_pid += 1
    ctx.processes[pid] = {"proc": proc, "command": command,
                          "log": Path(handle.name), "started": time.time()}
    return (f"Processus lancé avec pid={pid} ({command[:80]}). "
            f"Utilise read_process(pid={pid}) pour lire sa sortie.")


def read_process(ctx: ToolContext, pid: int, max_lines: int = 100) -> str:
    entry = ctx.processes.get(pid)
    if not entry:
        known = ", ".join(str(k) for k in ctx.processes) or "aucun"
        raise SecurityError(f"pid inconnu: {pid} (connus: {known})")
    proc: subprocess.Popen = entry["proc"]
    try:
        text = entry["log"].read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise SecurityError(f"lecture du journal impossible: {exc}") from exc
    lines = text.splitlines()[-max_lines:]
    state = "en cours" if proc.poll() is None else f"terminé (code {proc.returncode})"
    return _truncate(f"pid={pid} [{state}]\n" + ("\n".join(lines) or "(aucune sortie)"))


def stop_process(ctx: ToolContext, pid: int) -> str:
    entry = ctx.processes.get(pid)
    if not entry:
        raise SecurityError(f"pid inconnu: {pid}")
    proc: subprocess.Popen = entry["proc"]
    if proc.poll() is not None:
        return f"pid={pid} déjà terminé (code {proc.returncode})."
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except OSError:
        proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
    return f"pid={pid} arrêté."


def register(registry) -> None:
    registry.register(Tool(
        name="run_terminal",
        description=("Exécute une commande shell et retourne sa sortie. À utiliser pour "
                     "l'heure ou la date (command=\"date\"), le disque, les processus, "
                     "les tests (python3 tests/test_offline.py). Ne pas utiliser pour "
                     "chercher sur internet ni pour lire un fichier."),
        parameters=SCHEMA({
            "command": str_prop("Commande shell à exécuter"),
            "timeout": int_prop(f"Délai maximum en secondes (défaut {int(config.CMD_TIMEOUT)})"),
        }, ["command"]),
        func=run_terminal))

    registry.register(Tool(
        name="run_background",
        description=("Lance une commande longue en arrière-plan (serveur, script lent) "
                     "et retourne son identifiant pid."),
        parameters=SCHEMA({"command": str_prop("Commande shell à lancer")}, ["command"]),
        func=run_background, category="extra"))

    registry.register(Tool(
        name="read_process",
        description=("Lit la sortie récente d'un processus lancé par run_background. "
                     "Exemple : pid=1."),
        parameters=SCHEMA({
            "pid": int_prop("Identifiant retourné par run_background"),
            "max_lines": int_prop("Nombre de lignes à lire", 100),
        }, ["pid"]),
        func=read_process, category="extra"))

    registry.register(Tool(
        name="stop_process",
        description="Arrête un processus lancé par run_background. Exemple : pid=1.",
        parameters=SCHEMA({"pid": int_prop("Identifiant du processus")}, ["pid"]),
        func=stop_process, category="extra"))
