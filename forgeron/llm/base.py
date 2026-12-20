"""Types communs aux clients LLM."""

from __future__ import annotations

import itertools
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable

TextCallback = Callable[[str], None]

_ids = itertools.count(1)


def new_call_id() -> str:
    return f"call_{next(_ids)}"


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    id: str = field(default_factory=new_call_id)

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "arguments": self.arguments}

    @classmethod
    def from_dict(cls, d: dict) -> "ToolCall":
        return cls(name=d["name"], arguments=d.get("arguments") or {}, id=d.get("id") or new_call_id())


@dataclass
class Message:
    role: str  # "system" | "user" | "assistant" | "tool"
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None  # nom de l'outil pour role == "tool"
    thinking: str = ""  # raisonnement du modèle (affiché mais jamais renvoyé)

    def to_dict(self) -> dict:
        d: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            d["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
        if self.tool_call_id:
            d["tool_call_id"] = self.tool_call_id
        if self.name:
            d["name"] = self.name
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Message":
        return cls(
            role=d["role"],
            content=d.get("content") or "",
            tool_calls=[ToolCall.from_dict(t) for t in d.get("tool_calls") or []],
            tool_call_id=d.get("tool_call_id"),
            name=d.get("name"),
        )


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class LLMResponse:
    message: Message
    usage: Usage = field(default_factory=Usage)
    finish_reason: str = "stop"


@dataclass
class ModelInfo:
    name: str
    supports_tools: bool | None = None  # None = inconnu
    supports_thinking: bool | None = None
    context_length: int | None = None
    size_bytes: int | None = None
    details: dict = field(default_factory=dict)


class LLMError(RuntimeError):
    pass


class ToolsNotSupported(LLMError):
    """Le modèle (ou son template) n'accepte pas d'outils natifs."""


class ThinkingNotSupported(LLMError):
    pass


class DegenerateOutput(LLMError):
    """Le modèle s'est mis à répéter la même chose en boucle."""


class RepetitionGuard:
    """Interrompt le streaming quand la sortie devient périodique (boucle de génération).

    Les petits modèles locaux tombent parfois dans une répétition infinie (« \\n\\n\\n… » ou la même
    ligne). Ollama coupe parfois de lui-même, mais pas les serveurs compatibles OpenAI.
    """

    WINDOW = 800
    MAX_PERIOD = 120

    def __init__(self, sink: TextCallback | None):
        self.sink = sink
        self.buf = ""
        self._since_check = 0

    def _periodic(self, tail: str) -> bool:
        if len(set(tail)) <= 2:
            return True
        return any(tail[p:] == tail[:-p] for p in range(1, self.MAX_PERIOD + 1))

    def __call__(self, chunk: str) -> None:
        self.buf += chunk
        self._since_check += len(chunk)
        if len(self.buf) >= self.WINDOW and self._since_check >= 100:
            self._since_check = 0
            if self._periodic(self.buf[-self.WINDOW:]):
                raise DegenerateOutput("le modèle répète la même sortie en boucle")
            self.buf = self.buf[-self.WINDOW * 2:]
        if self.sink:
            self.sink(chunk)


class LLMClient(ABC):
    provider: str = "?"

    def __init__(self, model: str, temperature: float = 0.2):
        self.model = model
        self.temperature = temperature

    @abstractmethod
    def chat(
        self,
        messages: list[Message],
        tools: list[dict] | None = None,
        on_text: TextCallback | None = None,
        on_thinking: TextCallback | None = None,
    ) -> LLMResponse:
        """Envoie la conversation et renvoie la réponse (en streamant via les callbacks)."""

    @abstractmethod
    def list_models(self) -> list[ModelInfo]:
        ...

    def model_info(self, model: str | None = None) -> ModelInfo:
        return ModelInfo(name=model or self.model)

    def close(self) -> None:  # pragma: no cover - surcharge optionnelle
        pass


class ThinkTagFilter:
    """Sépare en streaming le texte entre <think>...</think> du reste.

    Certains modèles (deepseek-r1, qwen3 via des serveurs sans parseur de raisonnement)
    émettent leur raisonnement directement dans le contenu.
    """

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self, on_text: TextCallback | None, on_thinking: TextCallback | None):
        self.on_text = on_text
        self.on_thinking = on_thinking
        self.in_think = False
        self.buffer = ""
        self.text_parts: list[str] = []
        self.think_parts: list[str] = []

    def _emit(self, chunk: str, thinking: bool) -> None:
        if not chunk:
            return
        if thinking:
            self.think_parts.append(chunk)
            if self.on_thinking:
                self.on_thinking(chunk)
        else:
            self.text_parts.append(chunk)
            if self.on_text:
                self.on_text(chunk)

    def feed(self, chunk: str) -> None:
        self.buffer += chunk
        while self.buffer:
            tag = self.CLOSE if self.in_think else self.OPEN
            idx = self.buffer.find(tag)
            if idx >= 0:
                self._emit(self.buffer[:idx], self.in_think)
                self.buffer = self.buffer[idx + len(tag):]
                self.in_think = not self.in_think
                continue
            # Garder en réserve un éventuel début de balise coupé entre deux morceaux.
            keep = 0
            for k in range(1, len(tag)):
                if self.buffer.endswith(tag[:k]):
                    keep = k
            emit_upto = len(self.buffer) - keep
            self._emit(self.buffer[:emit_upto], self.in_think)
            self.buffer = self.buffer[emit_upto:]
            break

    def flush(self) -> None:
        self._emit(self.buffer, self.in_think)
        self.buffer = ""

    @property
    def text(self) -> str:
        return "".join(self.text_parts)

    @property
    def thinking(self) -> str:
        return "".join(self.think_parts)
