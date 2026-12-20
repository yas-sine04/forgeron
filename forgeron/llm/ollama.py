"""Client natif Ollama (/api/chat) avec streaming, outils et raisonnement."""

from __future__ import annotations

import json
from typing import Any

import httpx

from .base import (
    LLMClient,
    LLMError,
    LLMResponse,
    Message,
    ModelInfo,
    TextCallback,
    ThinkingNotSupported,
    ThinkTagFilter,
    ToolCall,
    ToolsNotSupported,
    Usage,
)


def _parse_arguments(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            value = json.loads(raw)
            return value if isinstance(value, dict) else {"value": value}
        except json.JSONDecodeError:
            return {"__raw__": raw}
    return {}


class OllamaClient(LLMClient):
    provider = "ollama"

    def __init__(
        self,
        model: str,
        host: str = "http://localhost:11434",
        temperature: float = 0.2,
        num_ctx: int = 16384,
        keep_alive: str = "30m",
        think: str = "auto",
        max_output_tokens: int = 4096,
        timeout: float = 900.0,
        transport: httpx.BaseTransport | None = None,
    ):
        super().__init__(model, temperature)
        self.host = host.rstrip("/")
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
        self.think = think
        self.max_output_tokens = max_output_tokens
        self._info_cache: dict[str, ModelInfo] = {}
        extra = {"transport": transport} if transport is not None else {}
        self.http = httpx.Client(base_url=self.host, timeout=httpx.Timeout(timeout, connect=10.0), **extra)

    # ------------------------------------------------------------------ utilitaires
    def version(self) -> str:
        r = self.http.get("/api/version", timeout=5)
        r.raise_for_status()
        return r.json().get("version", "?")

    def list_models(self) -> list[ModelInfo]:
        try:
            r = self.http.get("/api/tags", timeout=10)
            r.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama injoignable sur {self.host} : {exc}") from exc
        return [
            ModelInfo(name=m["name"], size_bytes=m.get("size"), details=m.get("details") or {})
            for m in r.json().get("models", [])
        ]

    def model_info(self, model: str | None = None) -> ModelInfo:
        name = model or self.model
        if name in self._info_cache:
            return self._info_cache[name]
        info = ModelInfo(name=name)
        try:
            r = self.http.post("/api/show", json={"model": name}, timeout=20)
            if r.status_code == 200:
                data = r.json()
                caps = data.get("capabilities")
                if isinstance(caps, list):
                    info.supports_tools = "tools" in caps
                    info.supports_thinking = "thinking" in caps
                for key, value in (data.get("model_info") or {}).items():
                    if key.endswith(".context_length") and isinstance(value, int):
                        info.context_length = value
                info.details = data.get("details") or {}
        except httpx.HTTPError:
            pass
        self._info_cache[name] = info
        return info

    # ------------------------------------------------------------------ conversion
    @staticmethod
    def _convert(messages: list[Message]) -> list[dict]:
        out: list[dict] = []
        for m in messages:
            if m.role == "tool":
                out.append({"role": "tool", "content": m.content, "tool_name": m.name or ""})
            elif m.role == "assistant":
                d: dict[str, Any] = {"role": "assistant", "content": m.content}
                if m.tool_calls:
                    d["tool_calls"] = [
                        {"function": {"name": tc.name, "arguments": tc.arguments}} for tc in m.tool_calls
                    ]
                out.append(d)
            else:
                out.append({"role": m.role, "content": m.content})
        return out

    def _think_value(self) -> bool | None:
        if self.think == "on":
            return True
        if self.think == "off":
            info = self.model_info()
            return False if info.supports_thinking else None
        # auto : activer la séparation du raisonnement si le modèle le gère
        info = self.model_info()
        return True if info.supports_thinking else None

    # ------------------------------------------------------------------ chat
    def chat(
        self,
        messages: list[Message],
        tools: list[dict] | None = None,
        on_text: TextCallback | None = None,
        on_thinking: TextCallback | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._convert(messages),
            "stream": True,
            "keep_alive": self.keep_alive,
            "options": {
                "num_ctx": self.num_ctx,
                "temperature": self.temperature,
                "num_predict": self.max_output_tokens,
                "repeat_penalty": 1.05,
            },
        }
        if tools:
            payload["tools"] = tools
        think = self._think_value()
        if think is not None:
            payload["think"] = think

        filt = ThinkTagFilter(on_text, on_thinking)
        thinking_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        usage = Usage()
        finish = "stop"

        try:
            with self.http.stream("POST", "/api/chat", json=payload) as r:
                if r.status_code != 200:
                    body = r.read().decode("utf-8", "replace")
                    try:
                        err = json.loads(body).get("error", body)
                    except json.JSONDecodeError:
                        err = body
                    low = err.lower()
                    if "does not support tools" in low:
                        raise ToolsNotSupported(err)
                    if "does not support thinking" in low:
                        raise ThinkingNotSupported(err)
                    if "not found" in low and "model" in low:
                        raise LLMError(f"Modèle introuvable : {self.model}. Installez-le avec : ollama pull {self.model}")
                    raise LLMError(f"Erreur Ollama ({r.status_code}) : {err}")
                for line in r.iter_lines():
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if data.get("error"):
                        raise LLMError(f"Erreur Ollama : {data['error']}")
                    msg = data.get("message") or {}
                    if msg.get("thinking"):
                        thinking_parts.append(msg["thinking"])
                        if on_thinking:
                            on_thinking(msg["thinking"])
                    if msg.get("content"):
                        filt.feed(msg["content"])
                    for tc in msg.get("tool_calls") or []:
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            call = ToolCall(name=fn["name"], arguments=_parse_arguments(fn.get("arguments")))
                            if tc.get("id"):
                                call.id = tc["id"]
                            tool_calls.append(call)
                    if data.get("done"):
                        usage = Usage(
                            prompt_tokens=int(data.get("prompt_eval_count") or 0),
                            completion_tokens=int(data.get("eval_count") or 0),
                        )
                        finish = data.get("done_reason") or "stop"
        except httpx.ConnectError as exc:
            raise LLMError(
                f"Impossible de joindre Ollama sur {self.host}. Lancez « ollama serve » (ou l'application Ollama)."
            ) from exc
        except httpx.ReadTimeout as exc:
            raise LLMError("Le modèle a mis trop de temps à répondre (timeout).") from exc
        filt.flush()

        message = Message(
            role="assistant",
            content=filt.text,
            tool_calls=tool_calls,
            thinking="".join(thinking_parts) + filt.thinking,
        )
        return LLMResponse(message=message, usage=usage, finish_reason=finish)

    def pull(self, model: str, on_progress: TextCallback | None = None) -> None:
        with self.http.stream("POST", "/api/pull", json={"model": model, "stream": True}, timeout=None) as r:
            for line in r.iter_lines():
                if not line.strip():
                    continue
                data = json.loads(line)
                if data.get("error"):
                    raise LLMError(data["error"])
                if on_progress:
                    total, done = data.get("total"), data.get("completed")
                    status = data.get("status", "")
                    if total and done:
                        status += f" {done * 100 // total}%"
                    on_progress(status)

    def close(self) -> None:
        self.http.close()
