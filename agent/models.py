"""Client minimal pour l'API Ollama /api/chat.

Contraintes connues de l'API (Ollama 0.23) :
- `function.arguments` revient déjà désérialisé en objet, mais peut arriver en
  chaîne selon le modèle : on normalise.
- Le message de retour d'outil exige `tool_name`.
- Le défaut `num_ctx` est 4096 : on le passe toujours explicitement.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from . import config


class OllamaError(RuntimeError):
    """Erreur de communication avec le serveur Ollama."""


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def to_message(self) -> dict[str, Any]:
        return {"function": {"name": self.name, "arguments": self.arguments}}


@dataclass
class ChatResponse:
    model: str
    content: str
    tool_calls: list[ToolCall]
    eval_count: int
    prompt_eval_count: int
    done_reason: str
    wall_s: float

    @property
    def tok_s(self) -> float:
        return round(self.eval_count / self.wall_s, 1) if self.wall_s else 0.0


def _normalize_call(raw: dict[str, Any]) -> ToolCall | None:
    """Accepte {function:{...}} et {name:..., arguments:...}."""
    fn = raw.get("function") if isinstance(raw.get("function"), dict) else raw
    name = fn.get("name") or fn.get("tool_name")
    if not name:
        return None
    args = fn.get("arguments")
    if args is None:
        args = fn.get("parameters")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {}
    if not isinstance(args, dict):
        args = {}
    return ToolCall(name=str(name), arguments=args)


class OllamaClient:
    def __init__(self, url: str = config.OLLAMA_URL, timeout: float = 600.0) -> None:
        self.url = url.rstrip("/")
        self.timeout = timeout

    # -- bas niveau --------------------------------------------------------
    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.url}{path}", data=data,
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            raise OllamaError(f"HTTP {exc.code} sur {path}: {body[:400]}") from exc
        except urllib.error.URLError as exc:
            raise OllamaError(
                f"Ollama injoignable sur {self.url}. Lance 'ollama serve'.") from exc

    def _get(self, path: str) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(f"{self.url}{path}", timeout=30) as resp:
                return json.loads(resp.read())
        except urllib.error.URLError as exc:
            raise OllamaError(f"Ollama injoignable sur {self.url}") from exc

    # -- API ---------------------------------------------------------------
    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        num_predict: int | None = None,
        temperature: float | None = None,
        think: bool = False,
    ) -> ChatResponse:
        num_predict = num_predict or config.NUM_PREDICT
        if num_predict < config.MIN_NUM_PREDICT:
            raise ValueError(
                f"num_predict={num_predict} trop bas (min {config.MIN_NUM_PREDICT}) : "
                "la génération serait tronquée en plein raisonnement.")
        payload: dict[str, Any] = {
            "model": model,
            "stream": False,
            "messages": messages,
            "think": think,
            "options": {
                "num_ctx": config.NUM_CTX,
                "temperature": config.TEMPERATURE if temperature is None else temperature,
                "num_predict": num_predict,
            },
        }
        if tools:
            payload["tools"] = tools

        started = time.time()
        body = self._post("/api/chat", payload)
        wall = time.time() - started

        message = body.get("message") or {}
        calls: list[ToolCall] = []
        for raw in message.get("tool_calls") or []:
            call = _normalize_call(raw)
            if call:
                calls.append(call)

        return ChatResponse(
            model=body.get("model", model),
            content=(message.get("content") or "").strip(),
            tool_calls=calls,
            eval_count=int(body.get("eval_count") or 0),
            prompt_eval_count=int(body.get("prompt_eval_count") or 0),
            done_reason=body.get("done_reason") or "",
            wall_s=wall,
        )

    def ps(self) -> list[dict[str, Any]]:
        return self._get("/api/ps").get("models") or []

    def gpu_report(self, model: str) -> dict[str, Any] | None:
        """Retourne l'occupation mémoire d'un modèle chargé, ou None."""
        for entry in self.ps():
            name = entry.get("name") or entry.get("model") or ""
            if name.split(":")[0] != model.split(":")[0]:
                continue
            size = float(entry.get("size") or 0)
            vram = float(entry.get("size_vram") or 0)
            return {
                "model": name,
                "size_gb": round(size / 1e9, 2),
                "vram_gb": round(vram / 1e9, 2),
                "gpu_pct": round(100 * vram / size) if size else 0,
            }
        return None

    def warmup(self, model: str) -> ChatResponse:
        """Charge le modèle et vérifie qu'il répond."""
        return self.chat(model, [{"role": "user", "content": "ping"}],
                         num_predict=config.MIN_NUM_PREDICT)
