"""Fabrique de clients LLM et sélection automatique du modèle."""

from __future__ import annotations

from ..config import Config
from .base import LLMClient, LLMError, LLMResponse, Message, ModelInfo, ToolCall, ToolsNotSupported, Usage
from .ollama import OllamaClient
from .openai_compat import OpenAICompatClient

# Préférences (ordre décroissant) pour le choix automatique d'un modèle Ollama installé.
# Ce sont des modèles à poids ouverts, gratuits, bons en code ET en appel d'outils.
MODEL_PREFERENCES = [
    "qwen3-coder",
    "devstral",
    "gpt-oss",
    "qwen2.5-coder:32b",
    "qwen3:32b",
    "qwen3:30b",
    "qwen2.5-coder:14b",
    "qwen3:14b",
    "mistral-small",
    "qwen3:8b",
    "qwen2.5-coder:7b",
    "llama3.1",
    "qwen3",
    "qwen2.5-coder",
    "granite",
    "llama3.2",
]

RECOMMENDED_PULL = "qwen2.5-coder:7b"


def pick_model(installed: list[str]) -> str | None:
    lowered = [m.lower() for m in installed]
    for pref in MODEL_PREFERENCES:
        for original, low in zip(installed, lowered):
            if low.startswith(pref):
                return original
    # Pas de modèle reconnu : on évite les modèles d'embedding
    for name in installed:
        if "embed" not in name.lower():
            return name
    return None


def create_client(config: Config) -> LLMClient:
    provider = config.get("provider")
    model = config.get("model") or ""
    temperature = float(config.get("temperature", 0.2))
    max_out = int(config.get("max_output_tokens", 4096))
    if provider == "openai":
        client: LLMClient = OpenAICompatClient(
            model=model or "local-model",
            base_url=config.get("openai.base_url"),
            api_key=config.get("openai.api_key", ""),
            temperature=temperature,
            max_output_tokens=max_out,
        )
        if not model:
            try:
                models = client.list_models()
                if models:
                    client.model = models[0].name
            except LLMError:
                pass
        return client

    client = OllamaClient(
        model=model,
        host=config.get("ollama.host"),
        temperature=temperature,
        num_ctx=int(config.get("ollama.num_ctx", 16384)),
        keep_alive=str(config.get("ollama.keep_alive", "30m")),
        think=str(config.get("think", "auto")),
        max_output_tokens=max_out,
    )
    if not model:
        installed = [m.name for m in client.list_models()]
        chosen = pick_model(installed)
        if not chosen:
            raise LLMError(
                "Aucun modèle Ollama installé. Installez-en un, par exemple :\n"
                f"  ollama pull {RECOMMENDED_PULL}"
            )
        client.model = chosen
    return client


__all__ = [
    "LLMClient",
    "LLMError",
    "LLMResponse",
    "Message",
    "ModelInfo",
    "ToolCall",
    "ToolsNotSupported",
    "Usage",
    "OllamaClient",
    "OpenAICompatClient",
    "create_client",
    "pick_model",
]
