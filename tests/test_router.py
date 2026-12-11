"""Test du routeur seul : phrases fixes et classe attendue.

Aucun appel à Ollama : le routage est déterministe, il doit rester vérifiable
sans modèle. Lancement : python3 tests/test_router.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import router

CASES: list[tuple[str, str]] = [
    ("salut, ça va ?", "chat"),
    ("Bonjour !", "chat"),
    ("merci beaucoup", "chat"),
    ("comment vas-tu ?", "chat"),
    ("Explique en une phrase ce qu'est une variable en Python.", "chat"),
    ("Qu'est-ce qu'une fonction récursive ?", "chat"),
    ("liste les fichiers du répertoire courant", "task"),
    ('Où est défini le mot "num_ctx" dans le projet ?', "task"),
    ("cherche où est défini ask_user puis montre-moi cette fonction", "task"),
    ('Crée un fichier /tmp/test_agent.txt avec "hello" puis relis-le', "task"),
    ('Dans /tmp/test_agent.txt, remplace "hello" par "salut"', "task"),
    ("Lis main.py", "task"),
    ("modifie agent/config.py", "task"),
    ("lance les tests", "task"),
    ("git status", "task"),
    ("quelle heure est-il ?", "task"),
    ("corrige le bug de la boucle", "task"),
    ("ajoute une option --version", "task"),
    ("Montre-moi le contenu de demo.py", "task"),
    ("raconte-moi une blague", "task"),
]


def main() -> int:
    passed = 0
    for message, expected in CASES:
        got = router.classify(message)
        ok = got == expected
        passed += ok
        mark = "ok  " if ok else "FAIL"
        print(f"  {mark} {expected:<4} -> {got:<4} | {message}")

    total = len(CASES)
    print(f"\n{passed}/{total} phrases routées correctement "
          f"({round(100 * passed / total)}%)")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
