"""Tests hors-ligne des outils : aucun appel à Ollama."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.log import Logger
from agent.safety.path_jail import SecurityError
from agent.tools import ToolContext, build_registry

FAILS: list[str] = []


def check(label: str, condition: bool) -> None:
    print(f"  {'ok  ' if condition else 'FAIL'} {label}")
    if not condition:
        FAILS.append(label)


def expect_error(label: str, func, *args, **kwargs) -> None:
    try:
        func(*args, **kwargs)
    except SecurityError:
        check(label, True)
        return
    check(label, False)


registry = build_registry()

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp).resolve()
    ctx = ToolContext(cwd=root, logger=Logger(root / "test.log"), interactive=False)

    def call(name: str, **kwargs) -> str:
        return registry.get(name).func(ctx, **kwargs)

    print("== write_file ==")
    call("write_file", path="a.py", content="x = 1\n")
    check("fichier créé", (root / "a.py").read_text() == "x = 1\n")
    expect_error("écrasement sans lecture refusé",
                 call, "write_file", path="a.py", content="x = 2\n")
    check("fichier préservé", (root / "a.py").read_text() == "x = 1\n")

    print("== read_file ==")
    out = call("read_file", path="a.py")
    check("lecture ok", "x = 1" in out)
    check("fichier marqué comme lu", "a.py" in ctx.read_files)
    out = call("read_file", path="a.py", offset=0, limit=1)
    check("offset/limit acceptés", "lignes 1-1 sur 1" in out)

    print("== str_replace ==")
    expect_error("old_string trop court refusé",
                 call, "str_replace", path="a.py", old_string="x", new_string="y")
    expect_error("old_string absent refusé",
                 call, "str_replace", path="a.py", old_string="zzzz", new_string="y")
    call("str_replace", path="a.py", old_string="x = 1", new_string="x = 42")
    check("remplacement appliqué", (root / "a.py").read_text() == "x = 42\n")
    backups = list((root / ".agent-backups").glob("a.py.*"))
    check("sauvegarde créée", len(backups) >= 1)

    print("== rollback Python invalide ==")
    call("read_file", path="a.py")
    before = (root / "a.py").read_text()
    expect_error("syntaxe invalide annulée",
                 call, "write_file", path="a.py", content="def (:\n")
    check("contenu restauré", (root / "a.py").read_text() == before)

    print("== path jail sur les outils ==")
    expect_error("lecture hors workspace refusée", call, "read_file", path="../../etc/passwd")
    expect_error("écriture hors workspace refusée",
                 call, "write_file", path="/tmp/evil.txt", content="x")

    print("== shell gate ==")
    expect_error("commande interdite refusée",
                 call, "run_terminal", command="rm -rf /")
    out = call("run_terminal", command="echo bonjour")
    check("commande autorisée exécutée", "bonjour" in out)

    print("== garde de troncature ==")
    big = "line\n" * 40
    call("write_file", path="big.py", content=big)
    call("read_file", path="big.py")
    expect_error("réécriture qui tronque refusée",
                 call, "write_file", path="big.py", content="x = 1\n")
    check("fichier long intact", (root / "big.py").read_text() == big)
    call("write_file", path="big.py", content="x = 1\n", force=True)
    check("force=true accepté", (root / "big.py").read_text() == "x = 1\n")

    print("== outils interactifs (tiny) ==")
    call("write_file", path="t.py", content="a = 1\nif a:\n    a = 2\n")
    out = call("show_lines", path="t.py")
    check("show_lines numérote", "   2| if a:" in out)
    needle = "zzz"
    expect_error("ancre absente refusée",
                 call, "insert_after", path="t.py", after=needle, content="b = 0")
    out = call("insert_after", path="t.py", after="a = 1", content="b = 0")
    check("insertion après une ancre", (root / "t.py").read_text() == "a = 1\nb = 0\nif a:\n    a = 2\n")
    call("insert_after", path="t.py", after="if a:", content="# commentaire",
         position="before")
    check("insertion avant une ancre",
          (root / "t.py").read_text().splitlines()[2] == "# commentaire")
    call("insert_after", path="t.py", after="    a = 2", content="d = 4")
    check("contenu aligné sur l'ancre",
          (root / "t.py").read_text().splitlines()[5] == "    d = 4")
    expect_error("ancre ambiguë refusée",
                 call, "insert_after", path="t.py", after="a", content="x = 0")
    call("insert_after", path="t.py", after='"a = 1"', content="c = 3")
    check("ancre entre guillemets acceptée",
          (root / "t.py").read_text().splitlines()[1] == "c = 3")
    call("replace_line", path="t.py", line=1, new="a = 10")
    check("replace_line appliqué", (root / "t.py").read_text().startswith("a = 10\n"))
    expect_error("numéro de ligne hors limites refusé",
                 call, "replace_line", path="t.py", line=99, new="x")
    call("delete_line", path="t.py", line=4)
    check("delete_line appliqué", "# commentaire" not in (root / "t.py").read_text())
    expect_error("remplacement invalide annulé",
                 call, "replace_line", path="t.py", line=1, new="def (:")
    out = call("undo_last", path="t.py")
    check("undo_last restaure", (root / "t.py").read_text().startswith("a = 10\n"))
    expect_error("undo_last sans sauvegarde refusé",
                 call, "undo_last", path="absent.py")

    call("read_file", path="t.py")
    call("insert_after", path="t.py", after="a = 10", content="if a:\\n    a = 5")
    check("antislash-n litteral converti",
          (root / "t.py").read_text().splitlines()[1:3] == ["if a:", "    a = 5"])

    print("== processus ==")
    (root / "slow.py").write_text("import time\ntime.sleep(3)\nprint('fini')\n")
    out = call("run_background", command="python3 slow.py")
    check("pid retourné", "pid=1" in out)
    out = call("read_process", pid=1)
    check("lecture du processus", "pid=1" in out)
    out = call("stop_process", pid=1)
    check("arrêt du processus", "pid=1" in out)

    print("== todo ==")
    out = call("todo_write", todos=[{"text": "étape 1", "status": "done"}])
    check("todo enregistrée", "[x]" in out and len(ctx.todos) == 1)

print("== schémas et fonctions cohérents ==")
import inspect
from agent.safety.validate import example_call, validate_arguments

for name in registry.names():
    tool = registry.get(name)
    sig = inspect.signature(tool.func)
    params = {p for p in sig.parameters
              if p not in ("ctx", "context") and
              sig.parameters[p].kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                         inspect.Parameter.KEYWORD_ONLY)}
    props = set((tool.parameters.get("properties") or {}).keys())
    check(f"{name}: signature == schéma", params == props)
    example = example_call(name, tool.parameters)
    import json
    payload = json.loads(example[example.index("(") + 1:-1])
    try:
        validate_arguments(tool.parameters, payload, name)
        ok = True
    except SecurityError:
        ok = False
    check(f"{name}: exemple valide", ok)

schema_demo = {"type": "object", "properties": {"path": {"type": "string"}},
               "required": ["path"], "additionalProperties": False}
try:
    validate_arguments(schema_demo, {}, "read_file")
    msg = ""
except SecurityError as exc:
    msg = str(exc)
check("message dit paramètre obligatoire manquant",
      "paramètre obligatoire manquant: path" in msg)
check("message donne un exemple valide", "Exemple valide: read_file(" in msg)
try:
    validate_arguments(schema_demo, {"path": "a", "x": 1}, "read_file")
    msg = ""
except SecurityError as exc:
    msg = str(exc)
check("message dit argument inconnu", "argument inconnu: x" in msg)

print()
if FAILS:
    print(f"{len(FAILS)} échec(s) : {FAILS}")
    raise SystemExit(1)
print("tous les tests d'outils passent")
