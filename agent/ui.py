"""Affichage terminal (style opencode/freebuff) : couleurs ANSI sans dépendance.

Les couleurs sont coupées automatiquement si la sortie n'est pas un terminal,
si NO_COLOR est défini ou si TERM=dumb. FORCE_COLOR=1 force les couleurs.
"""

from __future__ import annotations

import os
import sys

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
GRAY = "\033[38;5;245m"
CYAN = "\033[38;5;39m"
BLUE = "\033[38;5;75m"
GREEN = "\033[38;5;42m"
RED = "\033[38;5;203m"
YELLOW = "\033[38;5;220m"
MAGENTA = "\033[38;5;141m"

_TOOL_ICONS = {
    "read_file": "▤", "show_lines": "▤", "list_dir": "▸", "glob": "▸",
    "code_search": "⌕", "write_file": "✎", "str_replace": "⇄",
    "insert_after": "✎", "insert_lines": "✎", "replace_line": "✎",
    "delete_line": "✎", "apply_patch": "✎", "undo_last": "↺",
    "run_terminal": "❯", "run_background": "❯", "read_process": "▸",
    "stop_process": "■", "web_search": "◎", "ask_user": "?", "todo_write": "☰",
}


def enabled() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    if os.environ.get("TERM", "") == "dumb":
        return False
    try:
        return sys.stdout.isatty()
    except Exception:
        return False


def paint(text: str, *codes: str) -> str:
    if not enabled() or not codes:
        return text
    return "".join(codes) + text + RESET


def banner(executor: str, planner: str, cwd: str) -> str:
    title = paint("  ✦ Agent de codage local", BOLD, MAGENTA)
    rule = paint("  " + "─" * 58, GRAY)
    model = paint("  modèle  ", GRAY) + paint(executor, CYAN)
    if planner and planner != executor:
        model += paint("  ·  planner ", GRAY) + paint(planner, CYAN)
    folder = paint("  dossier ", GRAY) + paint(cwd, BLUE)
    cmds = ("  " + paint("/exit", CYAN) + paint(" quitter  ", GRAY)
            + paint("/chat <msg>", CYAN) + paint(" discussion  ", GRAY)
            + paint("/tools", CYAN) + paint(" outils  ", GRAY)
            + paint("/todos", CYAN) + paint(" tâches  ", GRAY)
            + paint("/log", CYAN) + paint(" journal", GRAY))
    return "\n".join([rule, title, rule, model, folder, cmds, rule])


PROMPT = "❯ "


def prompt() -> str:
    return paint(PROMPT, BOLD, CYAN)


def user_message(text: str) -> None:
    print(paint("❯ ", BOLD, CYAN) + paint(text, BOLD), flush=True)


def _tool_line(name: str, args: str) -> str:
    icon = _TOOL_ICONS.get(name, "⚙")
    return (paint(f"  {icon} {name}", BOLD, CYAN) + " "
            + paint(args, GRAY))


def progress(text: str) -> None:
    """Traduit un événement de la boucle en ligne terminal colorée."""
    line = text.rstrip("\n")
    if line.startswith("🧭"):
        body = line.split("—", 1)[-1].strip()
        print(paint("  ▸ ", GRAY) + paint("mode tâche", BOLD, BLUE)
              + paint(" · " + body, GRAY), flush=True)
    elif line.startswith("🗺️"):
        rest = line.split("🗺️", 1)[1].strip()
        if rest.startswith("Plan"):
            print(paint("  ▸ ", GRAY) + paint("plan", BOLD, BLUE), flush=True)
            body = rest.split(":", 1)[-1]
            for part in body.splitlines():
                if part.strip():
                    print(paint("    │ " + part.strip(), GRAY), flush=True)
        else:
            print(paint("  ▸ ", GRAY) + paint(rest, GRAY), flush=True)
    elif line.startswith("🤔"):
        step = line.split("🤔", 1)[1].strip()
        print("\n" + paint("  ── " + step.replace(" : ", " · ")
                           .replace(":", " ·"), GRAY), flush=True)
    elif line.startswith("🔧"):
        rest = line.split("🔧", 1)[1].strip()
        name, _, args = rest.partition(" ")
        print(_tool_line(name, args.strip()), flush=True)
    elif line.strip().startswith("✅"):
        body = line.replace("✅", "").strip()
        print(paint("    ✔ ", GREEN) + paint(body[:200], GRAY), flush=True)
    elif line.strip().startswith("❌"):
        body = line.replace("❌", "").strip()
        print(paint("    ✖ ", RED) + paint(body[:200], GRAY), flush=True)
    elif line.strip().startswith("🔁"):
        print(paint("    ↻ ", YELLOW) + paint("appel identique déjà fait, ignoré", YELLOW),
              flush=True)
    elif line.strip().startswith("⛔"):
        print(paint("    ⛔ ", YELLOW) + paint("commande déjà refusée, ignorée", YELLOW),
              flush=True)
    elif line.startswith("✍️"):
        print("\n" + paint("  ✎ ", GRAY) + paint("rédaction de la réponse finale…", GRAY),
              flush=True)
    elif line.startswith("💬"):
        print(paint("  ▸ ", GRAY) + paint("réponse directe…", GRAY), flush=True)
    else:
        print(paint("  " + line, GRAY), flush=True)


def answer(text: str) -> None:
    body = text.rstrip("\n")
    lines = body.splitlines() or [""]
    print()
    for line in lines:
        print(paint("  │ ", GRAY) + line)
    print()


def meta_line(result) -> str:
    parts = [result.mode, f"{result.steps} étape" + ("s" if result.steps > 1 else "")]
    if result.tool_calls:
        parts.append(", ".join(dict.fromkeys(result.tool_calls)))
    if result.used_fallback:
        parts.append("fallback")
    if result.truncated:
        parts.append("contexte tronqué")
    return "  " + paint(" · ".join(parts), DIM, GRAY)


def error(text: str) -> None:
    print(paint("  ✖ " + text, RED), file=sys.stderr, flush=True)
