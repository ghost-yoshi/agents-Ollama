"""Tests hors-ligne de la boucle : répétitions et refus, sans Ollama.

Un faux client rejoue une liste de réponses préparées. On vérifie que l'agent
n'exécute pas deux fois le même couple (outil, arguments) et qu'un refus
utilisateur n'est jamais redemandé.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.loop import Agent
from agent.log import Logger
from agent.models import ChatResponse, ToolCall
from agent.tools import CORE_TOOLS, ToolContext, build_registry

FAILS: list[str] = []


def check(label: str, condition: bool) -> None:
    print(f"  {'ok  ' if condition else 'FAIL'} {label}")
    if not condition:
        FAILS.append(label)


def reply(content: str = "", calls: list[ToolCall] | None = None) -> ChatResponse:
    return ChatResponse(model="fake", content=content, tool_calls=calls or [],
                        eval_count=1, prompt_eval_count=1, done_reason="stop",
                        wall_s=0.01)


class FakeClient:
    def __init__(self, script: list[ChatResponse]) -> None:
        self.script = list(script)
        self.requests: list[dict] = []

    def chat(self, model, messages, tools=None, num_predict=None,
             temperature=None, think=False):
        self.requests.append({"messages": [dict(m) for m in messages],
                              "tools": tools})
        return self.script.pop(0) if self.script else reply("fini")


def make_agent(root: Path, client: FakeClient, **ctx_kwargs) -> Agent:
    logger = Logger(root / "loop.log")
    ctx = ToolContext(cwd=root, logger=logger, **ctx_kwargs)
    return Agent(client=client, registry=build_registry(), cwd=root, logger=logger,
                 context=ctx, expose=CORE_TOOLS, planner_mode="never", max_steps=6)


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp).resolve()

    print("== appel réussi répété ==")
    same = ToolCall("run_terminal", {"command": "echo bonjour"})
    client = FakeClient([reply(calls=[same]), reply(calls=[same]),
                         reply(calls=[same]), reply("Terminé : bonjour.")])
    agent = make_agent(root, client, interactive=False, auto_approve=True)
    result = agent.handle("lance echo bonjour")
    check("un seul appel exécuté", result.tool_calls == ["run_terminal"])
    check("deuxième envoi reçoit le rappel de répétition",
          "APPEL DÉJÀ EFFECTUÉ" in str(client.requests[2]["messages"]))
    check("réponse finale forcée sans outil", client.requests[-1]["tools"] is None)
    check("texte final conservé", "Terminé" in result.content)

    print("== outils filtrés par catégorie ==")
    client = FakeClient([reply("Rien trouvé.")])
    agent = make_agent(root, client, interactive=False, auto_approve=True)
    agent.handle("cherche où est défini ask_user")
    names = [t["function"]["name"] for t in client.requests[0]["tools"]]
    check("tâche de lecture : pas d'outil d'écriture",
          "write_file" not in names and "str_replace" not in names)
    check("tâche de lecture : code_search présent", "code_search" in names)
    check("ask_user toujours présent", "ask_user" in names)

    print("== refus utilisateur ==")
    risky = ToolCall("run_terminal", {"command": "htop"})
    client = FakeClient([reply(calls=[risky]), reply(calls=[risky]),
                         reply("Je ne peux pas lancer htop.")])
    agent = make_agent(root, client, interactive=False, auto_approve=False)
    result = agent.handle("lance htop")
    check("refus puis réponse", result.content.startswith("Je ne peux pas"))
    check("refus explicite dans le 3e envoi",
          "REFUS" in str(client.requests[2]["messages"]))
    check("pas de second refus demandé", len(client.requests) == 3)

print()
if FAILS:
    print(f"{len(FAILS)} échec(s) : {FAILS}")
    raise SystemExit(1)
print("tous les tests de boucle passent")
