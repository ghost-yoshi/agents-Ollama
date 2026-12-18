"""Boucle principale de l'agent (cahier des charges §3.2)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import config, fallback, router
from .context import compactor, window
from .log import Logger
from .models import ChatResponse, OllamaClient, ToolCall
from .safety.path_jail import SecurityError
from .safety.validate import coerce, validate_arguments
from .tools import CORE_TOOLS, Registry, ToolContext, tools_for


def _invalid_call_attempt(text: str, tool_names: list[str] | None = None) -> bool:
    """Vrai si le texte ressemble à un appel d'outil mal formé.

    Un 3B produit parfois `{"name": "write_file", "parameters": {"content":
    "print("x")"}}` : JSON invalide, aucun outil exécuté, et rien d'utile pour
    l'utilisateur. On le renvoie au modèle au lieu de l'afficher.

    Variante observée : la clé du nom d'outil remplace `"name"`, par exemple
    `"write_file": {"path": ..., "content": ...}`.
    """
    if not text:
        return False
    if '"name"' in text and ('"parameters"' in text or '"arguments"' in text):
        return True
    for name in tool_names or ():
        if f'"{name}"' in text and text.count(':') >= 1:
            return True
    return False


@dataclass
class TurnResult:
    mode: str
    content: str
    steps: int = 0
    tool_calls: list[str] = field(default_factory=list)
    used_fallback: bool = False
    truncated: bool = False


class Agent:
    def __init__(
        self,
        client: OllamaClient,
        registry: Registry,
        cwd: Path,
        logger: Logger,
        context: ToolContext,
        planner_model: str = config.PLANNER_MODEL,
        executor_model: str = config.EXECUTOR_MODEL,
        expose: list[str] | None = None,
        planner_mode: str = "auto",   # auto | always | never
        max_steps: int = config.MAX_STEPS,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        self.progress = progress
        self.client = client
        self.registry = registry
        self.cwd = cwd
        self.logger = logger
        self.context = context
        self.planner_model = planner_model
        self.executor_model = executor_model
        self.expose = expose or CORE_TOOLS
        self.planner_mode = planner_mode
        self.max_steps = max_steps

    # -- helpers -----------------------------------------------------------
    def _emit(self, text: str) -> None:
        """Affiche une étape en direct si un affichage est branché."""
        if self.progress is None:
            return
        try:
            self.progress(text)
        except Exception:
            pass

    def _signatures(self, names: list[str] | None = None) -> str:
        """Rappel compact des arguments, que les petits modèles suivent mieux
        que les schémas JSON complets."""
        rendered = []
        for name in (names or self.expose):
            tool = self.registry.get(name)
            if not tool:
                continue
            props = tool.parameters.get("properties") or {}
            required = tool.parameters.get("required") or []
            args = ", ".join(required) if required else ""
            rendered.append(f"{name}({args})" if args else f"{name}()")
        return " ; ".join(rendered)

    def _system_task(self, plan: str, tools: list[str] | None = None) -> str:
        names = tools or self.expose
        system = config.SYSTEM_TASK_TEMPLATE.format(
            tools=", ".join(names), signatures=self._signatures(names),
            plan=plan or "(aucun plan)", cwd=str(self.cwd.resolve()))
        if (any(tag in self.executor_model.lower() for tag in config.NO_THINK_MODELS)
                and config.NO_THINK_MARKER):
            # Mesuré : le marqueur /no_think est sans effet via l'API Ollama
            # (qwen3:4b continue de raisonner). Désactivé tant que ce n'est
            # pas vérifié ; le réglage existe pour un essai manuel.
            system += "\n" + config.NO_THINK_MARKER
        return system

    def _plan(self, request: str) -> str:
        want = (self.planner_mode == "always" or
                (self.planner_mode == "auto" and router.should_plan(request)))
        if not want:
            return ""
        try:
            response = self.client.chat(
                self.planner_model,
                [{"role": "user", "content": config.PLAN_PROMPT.format(request=request)}],
                tools=None)
        except Exception as exc:  # planificateur indisponible : on continue
            self.logger.event("PLAN_ERROR", error=str(exc)[:200])
            return ""
        self.logger.event("PLAN", model=self.planner_model,
                          wall_s=round(response.wall_s, 2), plan=response.content[:300])
        return response.content.strip()

    def _execute(self, call: ToolCall, tools: list[str] | None = None) -> str:
        names = tools or self.expose
        tool = self.registry.get(call.name)
        if tool is None or call.name not in names:
            raise SecurityError(
                f"outil inconnu ou indisponible pour cette tâche: {call.name}. "
                f"Outils disponibles: {', '.join(names)}")
        arguments = coerce(call.arguments or {}, tool.parameters)
        validate_arguments(tool.parameters, arguments, tool.name)
        return tool.func(self.context, **arguments)

    def _assistant_message(self, response: ChatResponse, calls: list[ToolCall],
                           from_fallback: bool) -> dict[str, Any]:
        return {
            "role": "assistant",
            "content": "" if from_fallback else response.content,
            "tool_calls": [call.to_message() for call in calls],
        }

    # -- API ---------------------------------------------------------------
    def handle(self, user_message: str, history: list[dict[str, Any]] | None = None) -> TurnResult:
        mode = router.classify(user_message)
        self.logger.event("TURN", mode=mode, input=user_message[:200])

        if mode == "chat":
            self._emit("💬 Réponse directe…")
            messages = [{"role": "system", "content": config.SYSTEM_CHAT}]
            messages += (history or [])[-config.KEEP_LAST_TURNS * 2:]
            messages.append({"role": "user", "content": user_message})
            response = self.client.chat(self.executor_model, messages, tools=None)
            self.logger.response(self.executor_model, response.wall_s,
                                 response.eval_count, response.content)
            return TurnResult(mode="chat", content=response.content or "(réponse vide)")

        if (self.planner_mode == "always" or
                (self.planner_mode == "auto" and router.should_plan(user_message))):
            self._emit("🗺️ Planification de la tâche…")
        plan = self._plan(user_message)
        # Un 3B se trompe d'outil quand la liste est longue : on ne lui donne
        # que les familles utiles à cette demande (voir router.tool_categories).
        categories = router.tool_categories(plan or user_message, want_plan=bool(plan))
        expose = tools_for(categories, self.expose)
        self.logger.event("TOOLSET", categories=",".join(sorted(categories)),
                          tools=",".join(expose))
        self._emit("🧭 Mode tâche — outils : " + ", ".join(expose))
        if plan:
            self._emit("🗺️ Plan :\n" + "\n".join("   " + l for l in plan.splitlines()))
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._system_task(plan, expose)},
        ]
        # Pas d'historique dans une tâche : mesuré, la conversation précédente
        # fait recopier une salutation et inventer des appels d'outils.
        messages.append({"role": "user", "content": user_message})

        definitions = self.registry.definitions(expose)
        executed: list[str] = []
        used_fallback = False
        truncated = False
        failure_counts: dict[str, int] = {}
        distinct_failures: set[str] = set()
        # Couples (outil, arguments) déjà exécutés dans cette tâche, avec un
        # extrait du résultat : rejouer le même appel ne donne rien de neuf.
        executed_cache: dict[str, str] = {}
        tool_notes: list[tuple[str, str]] = []
        refused: set[str] = set()
        repetitions = 0
        force_final = False
        steps_used = 0
        stop_reason = ""
        malformed_attempts = 0

        for step in range(1, self.max_steps + 1):
            steps_used = step
            messages, trimmed = window.trim(messages)
            if trimmed:
                truncated = True
                messages = self._maybe_compact(messages)

            self._emit(f"🤔 Étape {step}/{self.max_steps} : analyse…")
            response = self.client.chat(self.executor_model, messages, tools=definitions)
            self.logger.response(self.executor_model, response.wall_s,
                                 response.eval_count, response.content)

            calls = response.tool_calls
            from_fallback = False
            if not calls and response.content:
                calls = fallback.parse(response.content)
                from_fallback = bool(calls)
                if calls:
                    used_fallback = True
                    self.logger.event("FALLBACK_PARSE", count=len(calls),
                                      raw=response.content[:200])

            if not calls:
                text = response.content.strip()
                if text and _invalid_call_attempt(text, expose):
                    malformed_attempts += 1
                    self.logger.event("MALFORMED_CALL", attempt=malformed_attempts,
                                      out=text[:200])
                    if malformed_attempts <= 2:
                        messages.append({"role": "assistant", "content": text})
                        messages.append({
                            "role": "user",
                            "content": "Ton appel d'outil est mal formé : ce n'est pas "
                                       "du JSON valide. Réessaie avec des guillemets "
                                       "échappés dans les chaînes, ou réponds en texte."})
                        continue
                    stop_reason = "appels d'outils mal formés (JSON invalide)"
                    break
                if text:
                    # Après un appel mal formé, un 3B recopie parfois la demande
                    # au lieu d'appeler l'outil : on lui redemande une fois.
                    if (not executed and malformed_attempts
                            and malformed_attempts < 2
                            and text.strip().lower()
                            == user_message.strip().lower()):
                        malformed_attempts += 1
                        messages.append({"role": "assistant", "content": text})
                        messages.append({
                            "role": "user",
                            "content": "N'écris pas la demande. Appelle l'outil "
                                       "nécessaire (exemple : read_file avec "
                                       "path=\"requirements.txt\") en JSON valide, "
                                       "avec le nom de l'outil entre guillemets."})
                        continue
                    if not executed:
                        return TurnResult("task", text, step, executed,
                                          used_fallback, truncated)
                    text = self._synthesize(user_message, tool_notes, stop_reason)
                    return TurnResult("task", text, step, executed,
                                      used_fallback, truncated)
                break

            messages.append(self._assistant_message(response, calls, from_fallback))

            stop_reason = ""
            for call in calls[: config.MAX_CALLS_PER_TURN]:
                signature = call.name + ":" + repr(sorted(call.arguments.items()))
                self._emit(f"🔧 {call.name} {call.arguments}")
                self.logger.tool_call(call.name, call.arguments)

                if signature in refused:
                    result = ("REFUS: cette commande a déjà été refusée par "
                              "l'utilisateur. Ne la redemande pas : propose autre "
                              "chose ou réponds en texte.")
                    ok = False
                    self._emit("   ⛔ commande déjà refusée, ignorée")
                    self.logger.tool_result(call.name, False, result)
                    messages.append({"role": "tool", "content": result,
                                     "tool_name": call.name})
                    continue

                if signature in executed_cache:
                    repetitions += 1
                    previous = executed_cache[signature]
                    result = ("APPEL DÉJÀ EFFECTUÉ : aucun nouvel appel lancé. "
                              f"Résultat précédent : {previous}\n"
                              "Utilise ce résultat ou réponds à l'utilisateur.")
                    self._emit("   🔁 appel identique déjà fait, ignoré")
                    self.logger.event("REPEATED_CALL", tool=call.name,
                                      count=repetitions)
                    self.logger.tool_result(call.name, False, result)
                    messages.append({"role": "tool", "content": result,
                                     "tool_name": call.name})
                    if repetitions >= config.MAX_REPETITIONS:
                        stop_reason = (f"{repetitions} répétitions d'appels "
                                       "identiques")
                        force_final = True
                    continue

                if failure_counts.get(signature, 0) >= config.MAX_REPEATED_FAILURES:
                    result = ("ERREUR: appel identique déjà échoué "
                              f"{failure_counts[signature]} fois. "
                              "Change les arguments ou choisis un autre outil.")
                    ok = False
                    self._emit("   ❌ appel déjà en échec, ignoré")
                    self.logger.tool_result(call.name, False, result)
                    messages.append({"role": "tool", "content": result,
                                     "tool_name": call.name})
                    distinct_failures.add(signature)
                    continue

                try:
                    result = self._execute(call, expose)
                    ok = True
                except SecurityError as exc:
                    result, ok = f"ERREUR: {exc}", False
                    if "refusée par l'utilisateur" in str(exc):
                        refused.add(signature)
                        result = ("REFUS: exécution refusée par l'utilisateur. "
                                  "Ne réessaie pas cette commande ; propose autre "
                                  "chose ou réponds en texte.")
                except Exception as exc:  # outil cassé : on rend l'erreur au modèle
                    result, ok = f"ERREUR inattendue: {type(exc).__name__}: {exc}", False

                if not ok:
                    failure_counts[signature] = failure_counts.get(signature, 0) + 1
                    distinct_failures.add(signature)

                self._emit(f"   {'✅' if ok else '❌'} " + result[:160].replace("\n", " ⏎ "))
                self.logger.tool_result(call.name, ok, result)
                executed.append(call.name)
                tool_notes.append((call.name, result))
                if ok:
                    executed_cache.setdefault(signature, result[:400])
                hint = ("\n\nRAPPEL: si ce résultat contient toute la réponse "
                        "demandée, réponds maintenant en texte, sans nouvel "
                        "appel d'outil. Sinon, traite la partie restante.") if ok else ""
                messages.append({"role": "tool", "content": result + hint,
                                 "tool_name": call.name})

            if force_final:
                self.logger.event("LOOP_STOP", reason=stop_reason)
                break

            if len(distinct_failures) >= config.MAX_DISTINCT_FAILURES:
                stop_reason = (f"arrêt après {len(distinct_failures)} échecs distincts "
                               "(arguments refusés par la validation)")
                self.logger.event("LOOP_STOP", reason=stop_reason)
                break

        # Plus d'appel d'outil, mais pas de texte : on force la synthèse.
        text = self._synthesize(user_message, tool_notes, stop_reason, expose)
        return TurnResult("task", text, steps_used or self.max_steps, executed,
                          used_fallback, truncated)

    # -- synthèse ----------------------------------------------------------
    @staticmethod
    def _unsupported_claims(text: str, notes: list[tuple[str, str]],
                            question: str = "") -> list[str]:
        """Valeurs précises de la réponse absentes des résultats d'outils.

        Un 3B invente une version (« Python 3.16 ») ou un numéro de ligne.
        Versions, nombres à 2 chiffres et plus, et noms de domaine doivent
        apparaître dans les résultats ou dans la question.
        """
        source = (question + "\n" + "\n".join(t for _, t in notes)).lower()
        tokens = re.findall(r"\b\d+(?:\.\d+)+\b|\b\d{2,}\b", text)
        tokens += re.findall(r"\b[a-z0-9-]+\.(?:org|com|net|fr|io|dev|ai|gov|edu)\b",
                             text, re.I)
        # Noms de modèles ou versions à un seul chiffre : « GPT-4 ».
        tokens += re.findall(
            r"\b(?:gpt|chatgpt|claude|gemini|llama|qwen|python|version|v)[-\s]?"
            r"(\d+(?:\.\d+)?)\b", text, re.I)

        def present(token: str) -> bool:
            if re.fullmatch(r"\d+(?:\.\d+)?", token):
                pattern = r"(?<![\d.])" + re.escape(token) + r"(?![\d.])"
                return re.search(pattern, source) is not None
            return token.lower() in source

        return [t for t in dict.fromkeys(tokens) if not present(t)]

    @staticmethod
    def _raw_results(notes: list[tuple[str, str]]) -> str:
        blocks = []
        for name, text in notes[-4:]:
            blocks.append(f"[{name}]\n{text[:1000]}")
        return "\n\n".join(blocks) or "(aucun résultat d'outil)"

    def _synthesize(self, question: str, notes: list[tuple[str, str]],
                    stop_reason: str = "", tools: list[str] | None = None) -> str:
        """Réponse finale : question + résultats d'outils, rien d'autre."""
        self._emit("✍️ Rédaction de la réponse finale…")
        digest = "\n".join(f"- {name}: {text[:400]}" for name, text in notes[-8:])
        messages = [
            {"role": "system", "content": config.SYSTEM_SYNTH},
            {"role": "user", "content": config.SYNTH_PROMPT.format(
                question=question, results=digest or "(aucun résultat d'outil)")},
        ]
        response = self.client.chat(self.executor_model, messages, tools=None)
        self.logger.response(self.executor_model, response.wall_s,
                             response.eval_count, response.content)
        text = response.content.strip()
        if (not text or fallback.looks_like_call(text)
                or _invalid_call_attempt(text, tools or self.expose)):
            text = ("La tâche n'a pas pu être terminée : les appels d'outils n'ont "
                    "pas convergé. Derniers outils tentés : "
                    + (", ".join(name for name, _ in notes[-4:]) or "aucun")
                    + ". Essaie une demande plus précise, ou donne un extrait de "
                    "fichier pour un remplacement exact."
                    + (f" Cause probable : {stop_reason}." if stop_reason else ""))
            return text
        unsupported = self._unsupported_claims(text, notes, question)
        if unsupported and notes:
            self.logger.event("SYNTH_UNGROUNDED", claims=",".join(unsupported[:5]),
                              answer=text[:200])
            return ("Le modèle a produit une réponse qui ne correspond pas aux "
                    "résultats d'outils ; voici le résultat brut :\n\n"
                    + self._raw_results(notes))
        return text

    # -- compaction --------------------------------------------------------
    def _maybe_compact(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not window.needs_compaction(messages):
            return messages
        summary = compactor.summarize(self.client, messages, self.planner_model)
        if not summary:
            return messages
        self.logger.event("COMPACT", summary_chars=len(summary))
        system = messages[:1]
        tail = messages[1:][-(config.KEEP_LAST_TURNS * 2):]
        return system + [{"role": "assistant",
                          "content": f"Résumé des étapes précédentes :\n{summary}"}] + tail
