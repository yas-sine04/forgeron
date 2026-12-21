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

RECOMMENDED_PULL = "qwen3:8b"  # repli si la mémoire de la machine est inconnue


def system_memory_gb() -> tuple[float | None, float | None]:
    """(RAM totale, VRAM NVIDIA totale) en Go ; None si inconnue."""
    ram = vram = None
    try:
        import os

        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
    except (ValueError, OSError, AttributeError):
        pass
    try:
        import shutil
        import subprocess

        if shutil.which("nvidia-smi"):
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            ).stdout.split()
            if out:
                vram = max(float(x) for x in out) / 1024
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return ram, vram


def recommend_model(ram_gb: float | None, vram_gb: float | None = None) -> tuple[str, str]:
    """Modèle conseillé pour la machine, avec la raison.

    Un modèle MoE comme qwen3-coder:30b (~3 milliards de paramètres actifs par token) reste rapide même
    sur CPU : c'est le meilleur choix dès que ses ~19 Go (Q4) tiennent en mémoire avec le contexte.
    """
    if ram_gb is None:
        return RECOMMENDED_PULL, "mémoire inconnue"
    if (vram_gb or 0) >= 20 or ram_gb >= 28:
        return "qwen3-coder:30b", "MoE : ~19 Go en Q4, rapide même sur CPU (3B paramètres actifs)"
    if ram_gb >= 14 or (vram_gb or 0) >= 8:
        return "qwen3:8b", "dense 8B : ~5 Go + contexte ; qwen3-coder:30b demanderait ~28 Go de RAM"
    return "qwen3:4b", "petite machine : fiable seulement pour des tâches simples"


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
            suggestion, why = recommend_model(*system_memory_gb())
            raise LLMError(
                "Aucun modèle Ollama installé. Modèle conseillé pour cette machine "
                f"({why}) :\n  ollama pull {suggestion}"
            )
        client.model = chosen
    return client


__all__ = [
    "recommend_model",
    "system_memory_gb",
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
