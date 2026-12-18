"""Constantes et paramètres globaux de l'agent."""

from __future__ import annotations

import os
from pathlib import Path

# --- Ollama ---------------------------------------------------------------
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
PLANNER_MODEL = os.environ.get("AGENT_PLANNER", "qwen2.5-coder:3b")
EXECUTOR_MODEL = os.environ.get("AGENT_EXECUTOR", "qwen2.5-coder:3b")

# --- Paramètres d'inférence (voir cahier des charges §2.4) ----------------
NUM_CTX = int(os.environ.get("AGENT_NUM_CTX", "8192"))
TEMPERATURE = float(os.environ.get("AGENT_TEMPERATURE", "0.1"))
NUM_PREDICT = int(os.environ.get("AGENT_NUM_PREDICT", "2048"))
# num_predict ne doit jamais descendre sous cette valeur sur un modèle qui
# raisonne (qwen3) : la génération serait tronquée en plein CoT et aucun
# appel d'outil ne serait produit (mesuré : 8/8 runs bloqués à done=length).
MIN_NUM_PREDICT = 512

# --- Limites d'exécution (cahier des charges §5.4) ------------------------
MAX_STEPS = int(os.environ.get("AGENT_MAX_STEPS", "12"))
MAX_OUTPUT_CHARS = int(os.environ.get("AGENT_MAX_OUTPUT", "8000"))
CMD_TIMEOUT = float(os.environ.get("AGENT_CMD_TIMEOUT", "30"))
MAX_FILE_BYTES = 100_000
MAX_CALLS_PER_TURN = 4

# --- Contexte (cahier des charges §6) ------------------------------------
CONTEXT_SOFT_LIMIT = int(os.environ.get("AGENT_CONTEXT_LIMIT", "7000"))
KEEP_LAST_TURNS = 6

# --- Journalisation -------------------------------------------------------
LOG_FILE = Path(os.environ.get("AGENT_LOG", "agent.log"))

# --- Prompts système ------------------------------------------------------
SYSTEM_CHAT = (
    "Tu es un assistant utile. Réponds en français, brièvement et précisément. "
    "N'expose jamais ton raisonnement, ne fais pas de plan, ne commente pas tes "
    "propres réponses."
)

# Synthèse finale : contexte reconstruit à partir de la seule tâche en cours.
# Mesuré : sans cette isolation, llama3.2:3b recopie l'ambiance de la
# conversation précédente (« Bonjour ! ») et invente des appels d'outils.
SYSTEM_SYNTH = (
    "Tu rédiges la réponse finale à l'utilisateur à partir des résultats "
    "d'outils fournis. Ne salue pas, n'écris pas 'Bonjour'. N'invente rien : "
    "recopie exactement les versions, nombres, chemins et liens présents dans "
    "les résultats. N'ajoute aucun chiffre ni nom qui n'y figure pas. Si une "
    "information n'est pas dans les résultats, dis clairement qu'elle n'a pas "
    "été trouvée. Réponds en français, en 5 lignes maximum."
)

SYNTH_PROMPT = """Question de l'utilisateur : {question}

Résultats d'outils de cette tâche :
{results}

Réponds uniquement à partir de ces résultats. Si la réponse n'y est pas, dis-le."""

SYSTEM_TASK_TEMPLATE = """Tu es un agent de codage. Tu travailles dans le répertoire courant et tu disposes d'outils pour lire et modifier des fichiers et exécuter des commandes.

Règles, par ordre de priorité :
1. N'expose jamais ton raisonnement. Pas de préambule, pas de plan écrit.
2. N'appelle un outil que si l'action est réellement nécessaire pour répondre.
3. Un seul outil à la fois. Tu recevras le résultat avant de continuer.
4. Les chemins sont relatifs au répertoire de travail. N'invente jamais de chemin absolu.
5. Outils disponibles : {tools}. Aucun autre outil n'existe : n'invente jamais un nom d'outil.
5b. Tout appel sur un fichier contient obligatoirement `path`, un chemin relatif (exemple : main.py). Un appel sans `path` est refusé.
5c. Choix de l'outil : heure ou date -> run_terminal avec command="date" ; information externe, actualité ou recherche sur le web -> web_search avec query="..." (jamais run_terminal) ; lire ou chercher dans le projet -> read_file, code_search, list_dir ; modifier un fichier -> str_replace ou write_file.
5d. Exemples :
- « Quelle heure est-il ? » -> run_terminal {{"command": "date"}}
- « Quelle est la dernière version de Python ? » -> web_search {{"query": "dernière version de Python"}}
- « Où est défini ask_user ? » -> code_search {{"pattern": "ask_user"}}
- « Liste les fichiers » -> list_dir {{"path": "."}}
6. Arguments exacts, à recopier tels quels : {signatures}
7. Si un appel échoue, lis le message d'erreur et change les arguments. Ne répète jamais un appel identique.
8. La commande Python de cette machine est `python3`. `python` n'existe pas.
9. Quand la tâche est terminée, réponds en texte clair, sans appel d'outil.

Plan de la tâche (indicatif) :
{plan}"""

# qwen3 écrit son raisonnement avant l'appel d'outil et peut consommer tout
# num_predict en CoT (mesuré : 2048 tokens, 260 s, aucun outil émis).
# Le marqueur /no_think désactive ce raisonnement pour ce modèle.
# Laissé vide : mesuré sans effet via l'API Ollama (qwen3:4b raisonne encore).
# Mettre "/no_think" pour réessayer.
NO_THINK_MARKER = ""
NO_THINK_MODELS = ("qwen3",)

# Nombre d'échecs identiques tolérés avant d'abandonner une piste.
MAX_REPEATED_FAILURES = 2
# Nombre de répétitions d'un appel déjà réussi avant de forcer la réponse.
MAX_REPETITIONS = 2
# Nombre d'échecs distincts tolérés sur un même tour avant d'arrêter la boucle.
MAX_DISTINCT_FAILURES = 4

PLAN_PROMPT = """Décompose la demande suivante en étapes concrètes et numérotées.
Contraintes : 2 à 6 étapes, une ligne par étape, 15 mots maximum par étape.
Réponds uniquement par la liste, sans introduction ni conclusion.
Les seules actions possibles sont : lire un fichier, lister, chercher, écrire, remplacer du texte, exécuter une commande.

Demande : {request}"""
