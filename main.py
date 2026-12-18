#!/usr/bin/env python3
"""Point d'entrée de l'agent : REPL, mode one-shot, vérification matérielle."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from agent import config
from agent.loop import Agent
from agent.log import Logger
from agent.models import OllamaClient, OllamaError
from agent.tools import (CORE_TOOLS, PATCH_TOOLS, TINY_TOOLS, ToolContext,
                         build_registry)

BANNER = """Agent de codage local — modèle={executor} (planner={planner})
Répertoire : {cwd}
Commandes : /exit, /chat <msg> (force la conversation), /tools, /todos, /log"""


def show_progress(text: str) -> None:
    print(text, flush=True)


def meta_line(result) -> str:
    meta = f"  [mode={result.mode} étapes={result.steps}"
    if result.tool_calls:
        meta += f" outils={','.join(result.tool_calls)}"
    if result.used_fallback:
        meta += " fallback=oui"
    if result.truncated:
        meta += " contexte=tronqué"
    return meta + "]"


def build_agent(args: argparse.Namespace, logger: Logger) -> Agent:
    client = OllamaClient()
    registry = build_registry()
    cwd = Path(args.cwd).expanduser().resolve()
    if not cwd.is_dir():
        sys.exit(f"Répertoire introuvable: {cwd}")

    context = ToolContext(cwd=cwd, logger=logger,
                          interactive=not bool(args.prompt), auto_approve=args.yes)
    expose = {"patch": PATCH_TOOLS, "tiny": TINY_TOOLS}.get(args.edits, CORE_TOOLS)
    if args.all_tools:
        expose = registry.names()
    return Agent(client=client, registry=registry, cwd=cwd, logger=logger,
                 context=context, planner_model=args.planner,
                 executor_model=args.executor, expose=expose,
                 planner_mode="always" if args.plan else ("never" if args.no_plan else "auto"),
                 max_steps=args.max_steps)


def check(args: argparse.Namespace) -> int:
    client = OllamaClient()
    print(f"Ollama : {config.OLLAMA_URL}")
    try:
        client.chat(args.executor, [{"role": "user", "content": "ok"}],
                    num_predict=config.MIN_NUM_PREDICT)
    except OllamaError as exc:
        print(f"ECHEC: {exc}")
        return 1

    report = client.gpu_report(args.executor)
    if report:
        print(f"{report['model']}: {report['size_gb']} Go alloués, "
              f"{report['vram_gb']} Go en VRAM -> {report['gpu_pct']}% GPU")
        if report["gpu_pct"] < 90:
            print("ATTENTION: offload GPU partiel, la latence va augmenter. "
                  f"Baisse AGENT_NUM_CTX (actuel {config.NUM_CTX}).")
    else:
        print("Modèle non trouvé dans /api/ps (chargement échoué ?)")
        return 1
    print(f"Paramètres : num_ctx={config.NUM_CTX} num_predict={config.NUM_PREDICT} "
          f"max_steps={config.MAX_STEPS}")
    return 0


def repl(agent: Agent) -> None:
    logger = agent.logger
    history: list[dict] = []
    print(BANNER.format(executor=agent.executor_model, planner=agent.planner_model,
                        cwd=agent.cwd))
    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/exit", "/quit"):
            break
        if line == "/tools":
            print(", ".join(agent.expose))
            continue
        if line == "/todos":
            print(agent.context.todos or "(aucune tâche)")
            continue
        if line == "/log":
            print(f"journal : {logger.path.resolve()}")
            continue
        if line.startswith("/edits"):
            wanted = line.split()[1:2]
            modes = {"write": CORE_TOOLS, "patch": PATCH_TOOLS, "tiny": TINY_TOOLS}
            if not wanted or wanted[0] not in modes:
                print("usage : /edits write|patch|tiny")
                continue
            agent.expose = modes[wanted[0]]
            print("outils : " + ", ".join(agent.expose))
            continue
        if line.startswith("/show"):
            parts = line.split()
            if len(parts) < 2:
                print("usage : /show <fichier> [début] [fin]")
                continue
            start = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 1
            end = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else None
            try:
                print(agent.registry.get("show_lines").func(
                    agent.context, path=parts[1], start=start, end=end))
            except Exception as exc:
                print(f"ERREUR: {exc}")
            continue
        if line.startswith("/chat "):
            line = line[6:]
            agent.planner_mode, saved = "never", agent.planner_mode
            agent.executor_model, saved_model = agent.executor_model, agent.executor_model
            try:
                result = agent.handle(line, history)
            finally:
                agent.planner_mode = saved
                agent.executor_model = saved_model
            print(f"\n{result.content}")
            history.extend([{"role": "user", "content": line},
                            {"role": "assistant", "content": result.content}])
            del history[:-4]
            continue

        try:
            result = agent.handle(line, history)
        except OllamaError as exc:
            print(f"\nErreur Ollama : {exc}")
            continue
        except KeyboardInterrupt:
            print("\nInterrompu.")
            continue

        print(f"\n{result.content}")
        # Historique borné : deux tours au maximum, et jamais réinjecté dans une
        # tâche (seule la conversation l'utilise).
        history.extend([{"role": "user", "content": line},
                        {"role": "assistant", "content": result.content}])
        del history[:-4]
        print(meta_line(result))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Agent de codage local sur Ollama.")
    parser.add_argument("prompt", nargs="*", help="Instruction à exécuter (sinon REPL)")
    parser.add_argument("--cwd", default=".", help="Répertoire de travail")
    parser.add_argument("--executor", default=config.EXECUTOR_MODEL)
    parser.add_argument("--planner", default=config.PLANNER_MODEL)
    parser.add_argument("--plan", action="store_true", help="Toujours planifier")
    parser.add_argument("--no-plan", action="store_true", help="Ne jamais planifier")
    parser.add_argument("--max-steps", type=int, default=config.MAX_STEPS)
    parser.add_argument("--yes", action="store_true",
                        help="Approuve les commandes non listées (attention)")
    parser.add_argument("--edits", choices=("write", "patch", "tiny"), default="write",
                        help="Outils d'édition exposés : write_file (write), "
                             "apply_patch + insert_after (patch), ou ligne par ligne (tiny)")
    parser.add_argument("--all-tools", action="store_true",
                        help="Expose tous les outils (au-delà de 8, qualité en baisse)")
    parser.add_argument("--check", action="store_true",
                        help="Vérifie Ollama et l'offload GPU, puis quitte")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    if args.check:
        return check(args)

    logger = Logger(config.LOG_FILE, verbose=args.verbose)
    agent = build_agent(args, logger)
    agent.progress = show_progress

    try:
        if args.prompt:
            print(f"Vous : {' '.join(args.prompt)}\n", flush=True)
            result = agent.handle(" ".join(args.prompt))
            print("\n" + result.content)
            print(meta_line(result))
            return 0 if "ERREUR" not in result.content[:20] else 1
        repl(agent)
    except OllamaError as exc:
        print(f"Erreur Ollama : {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
