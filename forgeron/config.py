"""Chargement de la configuration.

Ordre de priorité (du plus faible au plus fort) :
valeurs par défaut < ~/.config/forgeron/config.toml < <projet>/.forgeron/config.toml
< variables d'environnement < options de la ligne de commande.
"""

from __future__ import annotations

import copy
import os
import sys
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


APPROVAL_MODES = ("suggest", "auto-edit", "full-auto")
PROVIDERS = ("ollama", "openai")

DEFAULTS: dict[str, Any] = {
    # "ollama" (natif) ou "openai" (tout serveur compatible : llama.cpp, LM Studio, vLLM, Jan…)
    "provider": "ollama",
    # Vide = choix automatique parmi les modèles installés (voir llm.pick_model)
    "model": "",
    "temperature": 0.2,
    # "auto" | "on" | "off" : raisonnement des modèles qui le supportent (qwen3, deepseek-r1, gpt-oss…)
    "think": "auto",
    # "auto" | "native" | "text" : appel d'outils natif ou via un protocole texte (pour les modèles sans tools)
    "tool_mode": "auto",
    "approval_mode": "auto-edit",
    "max_steps": 40,
    # Limite de tokens générés par réponse (évite les boucles de génération sans fin des petits modèles)
    "max_output_tokens": 4096,
    "agent": {
        # Consignes spécialisées selon le type de tâche (ML, algorithmes, web, bug, CLI) : voir profiles.py
        "profiles": True,
        # Avant la réponse finale, si des fichiers ont été modifiés : relecture de la demande point par point
        "self_check": True,
    },
    "ollama": {
        "host": "http://localhost:11434",
        "num_ctx": 16384,
        "keep_alive": "30m",
    },
    "openai": {
        "base_url": "http://localhost:8080/v1",
        "api_key": "",
        "context_window": 16384,
    },
    "web": {
        "enabled": True,
        # Moteurs essayés dans l'ordre. "searxng" n'est utilisé que si searxng_url est défini.
        "engines": ["searxng", "duckduckgo", "duckduckgo_lite"],
        "searxng_url": "",
        "cache_ttl_hours": 24,
        "timeout": 20,
        "user_agent": "Mozilla/5.0 (compatible; Forgeron/0.1)",
        # Clé StackExchange optionnelle (gratuite) : 10 000 requêtes/jour au lieu de 300.
        "stackexchange_key": "",
    },
    "context": {
        "max_tool_output_chars": 12000,
        "compact_threshold": 0.75,
        "keep_recent_messages": 8,
    },
    "ui": {
        "show_thinking": True,
    },
    "tools": {
        # Noms d'outils à désactiver, ex. ["delete_file", "code_search"]
        "disabled": [],
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def config_dir() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "forgeron"


def data_dir() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    path = Path(base) / "forgeron"
    path.mkdir(parents=True, exist_ok=True)
    return path


def cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    path = Path(base) / "forgeron"
    path.mkdir(parents=True, exist_ok=True)
    return path


def user_config_path() -> Path:
    return config_dir() / "config.toml"


class Config:
    """Configuration hiérarchique avec accès par chemin pointé : cfg.get("web.enabled")."""

    def __init__(self, data: dict | None = None, sources: list[str] | None = None):
        self.data = _deep_merge(DEFAULTS, data or {})
        self.sources = sources or []

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def set(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        node = self.data
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value

    # ----- propriétés pratiques -----
    @property
    def context_window(self) -> int:
        if self.get("provider") == "openai":
            return int(self.get("openai.context_window", 16384))
        return int(self.get("ollama.num_ctx", 16384))

    @classmethod
    def load(cls, workspace: Path | None = None, overrides: dict | None = None) -> "Config":
        data: dict = {}
        sources: list[str] = []
        candidates = [user_config_path()]
        if workspace is not None:
            candidates.append(workspace / ".forgeron" / "config.toml")
        for path in candidates:
            if path.is_file():
                try:
                    with open(path, "rb") as fh:
                        data = _deep_merge(data, tomllib.load(fh))
                    sources.append(str(path))
                except (OSError, tomllib.TOMLDecodeError) as exc:
                    print(f"[forgeron] configuration ignorée ({path}) : {exc}", file=sys.stderr)
        data = _deep_merge(data, _env_overrides())
        if overrides:
            data = _deep_merge(data, overrides)
        cfg = cls(data, sources)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.get("approval_mode") not in APPROVAL_MODES:
            raise ValueError(f"approval_mode invalide : {self.get('approval_mode')!r} (attendu : {', '.join(APPROVAL_MODES)})")
        if self.get("provider") not in PROVIDERS:
            raise ValueError(f"provider invalide : {self.get('provider')!r} (attendu : {', '.join(PROVIDERS)})")
        if self.get("tool_mode") not in ("auto", "native", "text"):
            raise ValueError("tool_mode doit valoir auto, native ou text")


def _env_overrides() -> dict:
    env = os.environ
    out: dict = {}
    if env.get("FORGERON_MODEL"):
        out["model"] = env["FORGERON_MODEL"]
    if env.get("FORGERON_PROVIDER"):
        out["provider"] = env["FORGERON_PROVIDER"]
    if env.get("FORGERON_APPROVAL_MODE"):
        out["approval_mode"] = env["FORGERON_APPROVAL_MODE"]
    if env.get("OLLAMA_HOST"):
        host = env["OLLAMA_HOST"]
        if not host.startswith("http"):
            host = "http://" + host
        out.setdefault("ollama", {})["host"] = host
    if env.get("FORGERON_OPENAI_BASE_URL"):
        out.setdefault("openai", {})["base_url"] = env["FORGERON_OPENAI_BASE_URL"]
    if env.get("FORGERON_SEARXNG_URL"):
        out.setdefault("web", {})["searxng_url"] = env["FORGERON_SEARXNG_URL"]
    if env.get("STACKEXCHANGE_KEY"):
        out.setdefault("web", {})["stackexchange_key"] = env["STACKEXCHANGE_KEY"]
    return out


DEFAULT_CONFIG_TOML = """\
# Configuration de Forgeron — https://github.com/ (à adapter)
# Toutes les clés sont optionnelles : les valeurs ci-dessous sont celles par défaut.

provider = "ollama"          # "ollama" ou "openai" (llama.cpp server, LM Studio, vLLM, Jan…)
model = ""                   # vide = choix automatique parmi les modèles installés
temperature = 0.2
think = "auto"               # "auto" | "on" | "off"
tool_mode = "auto"           # "auto" | "native" | "text"
approval_mode = "auto-edit"  # "suggest" | "auto-edit" | "full-auto"
max_steps = 40
max_output_tokens = 4096     # limite par réponse du modèle

[ollama]
host = "http://localhost:11434"
num_ctx = 16384              # fenêtre de contexte demandée au modèle (augmentez-la si votre RAM/VRAM le permet)
keep_alive = "30m"

[openai]
base_url = "http://localhost:8080/v1"
api_key = ""                 # inutile pour un serveur local
context_window = 16384

[web]
enabled = true
engines = ["searxng", "duckduckgo", "duckduckgo_lite"]
searxng_url = ""             # ex. "http://localhost:8888" (docker run -p 8888:8080 searxng/searxng)
cache_ttl_hours = 24
stackexchange_key = ""       # optionnelle et gratuite : https://stackapps.com/apps/oauth/register

[context]
max_tool_output_chars = 12000
compact_threshold = 0.75     # compaction automatique au-delà de 75 % de la fenêtre de contexte

[ui]
show_thinking = true

[tools]
disabled = []                # ex. ["delete_file", "code_search"]
"""


def write_default_config(path: Path | None = None, force: bool = False) -> Path:
    path = path or user_config_path()
    if path.exists() and not force:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(DEFAULT_CONFIG_TOML, encoding="utf-8")
    return path
