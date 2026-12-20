"""Client pour tout serveur local compatible OpenAI (/v1/chat/completions).

Fonctionne avec llama.cpp (`llama-server --jinja`), LM Studio, vLLM, Jan, LocalAI,
ou l'endpoint /v1 d'Ollama. Aucune clé payante n'est nécessaire.
"""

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
    ThinkTagFilter,
    ToolCall,
    ToolsNotSupported,
    Usage,
)


class OpenAICompatClient(LLMClient):
    provider = "openai"

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:8080/v1",
        api_key: str = "",
        temperature: float = 0.2,
        max_output_tokens: int = 4096,
        timeout: float = 900.0,
        transport: httpx.BaseTransport | None = None,
    ):
        super().__init__(model, temperature)
        self.base_url = base_url.rstrip("/")
        self.max_output_tokens = max_output_tokens
        headers = {"Authorization": f"Bearer {api_key or 'sk-local'}"}
        extra = {"transport": transport} if transport is not None else {}
        self.http = httpx.Client(
            base_url=self.base_url, headers=headers, timeout=httpx.Timeout(timeout, connect=10.0), **extra
        )

    def list_models(self) -> list[ModelInfo]:
        try:
            r = self.http.get("/models", timeout=10)
            r.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(f"Serveur injoignable sur {self.base_url} : {exc}") from exc
        return [ModelInfo(name=m.get("id", "?")) for m in r.json().get("data", [])]

    @staticmethod
    def _convert(messages: list[Message]) -> list[dict]:
        out: list[dict] = []
        for m in messages:
            if m.role == "tool":
                out.append({"role": "tool", "tool_call_id": m.tool_call_id or "", "content": m.content})
            elif m.role == "assistant":
                d: dict[str, Any] = {"role": "assistant", "content": m.content or None}
                if m.tool_calls:
                    d["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": json.dumps(tc.arguments, ensure_ascii=False)},
                        }
                        for tc in m.tool_calls
                    ]
                else:
                    d["content"] = m.content
                out.append(d)
            else:
                out.append({"role": m.role, "content": m.content})
        return out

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
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        filt = ThinkTagFilter(on_text, on_thinking)
        reasoning: list[str] = []
        partial_calls: dict[int, dict] = {}
        usage = Usage()
        finish = "stop"

        try:
            with self.http.stream("POST", "/chat/completions", json=payload) as r:
                if r.status_code != 200:
                    body = r.read().decode("utf-8", "replace")
                    low = body.lower()
                    if tools and ("tool" in low and ("not support" in low or "unsupported" in low or "jinja" in low)):
                        raise ToolsNotSupported(body[:500])
                    raise LLMError(f"Erreur du serveur ({r.status_code}) : {body[:800]}")
                for line in r.iter_lines():
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if data.get("error"):
                        raise LLMError(str(data["error"]))
                    if data.get("usage"):
                        u = data["usage"]
                        usage = Usage(int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0))
                    for choice in data.get("choices") or []:
                        delta = choice.get("delta") or {}
                        rc = delta.get("reasoning_content") or delta.get("reasoning")
                        if rc:
                            reasoning.append(rc)
                            if on_thinking:
                                on_thinking(rc)
                        if delta.get("content"):
                            filt.feed(delta["content"])
                        for tc in delta.get("tool_calls") or []:
                            idx = tc.get("index", len(partial_calls))
                            slot = partial_calls.setdefault(idx, {"id": None, "name": "", "arguments": ""})
                            if tc.get("id"):
                                slot["id"] = tc["id"]
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                slot["name"] += fn["name"]
                            if fn.get("arguments"):
                                args = fn["arguments"]
                                slot["arguments"] += args if isinstance(args, str) else json.dumps(args)
                        if choice.get("finish_reason"):
                            finish = choice["finish_reason"]
        except httpx.ConnectError as exc:
            raise LLMError(f"Impossible de joindre le serveur {self.base_url}.") from exc
        except httpx.ReadTimeout as exc:
            raise LLMError("Le modèle a mis trop de temps à répondre (timeout).") from exc
        filt.flush()

        tool_calls: list[ToolCall] = []
        for idx in sorted(partial_calls):
            slot = partial_calls[idx]
            if not slot["name"]:
                continue
            raw = slot["arguments"].strip()
            try:
                args = json.loads(raw) if raw else {}
                if not isinstance(args, dict):
                    args = {"value": args}
            except json.JSONDecodeError:
                args = {"__raw__": raw}
            call = ToolCall(name=slot["name"], arguments=args)
            if slot["id"]:
                call.id = slot["id"]
            tool_calls.append(call)

        message = Message(
            role="assistant",
            content=filt.text,
            tool_calls=tool_calls,
            thinking="".join(reasoning) + filt.thinking,
        )
        return LLMResponse(message=message, usage=usage, finish_reason=finish)

    def close(self) -> None:
        self.http.close()
