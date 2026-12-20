"""Socle des outils : définition, contexte d'exécution, registre et validation des arguments."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from ..checkpoints import CheckpointManager
    from ..config import Config
    from ..web.http import WebClient


@dataclass
class ToolResult:
    content: str
    is_error: bool = False
    summary: str = ""  # résumé court affiché dans l'interface


class ToolError(Exception):
    """Erreur « attendue » renvoyée au modèle sous forme de message."""


@dataclass
class ToolContext:
    workspace: Path
    config: "Config"
    checkpoints: "CheckpointManager"
    web_factory: Any = None  # callable -> WebClient (création paresseuse)
    plan: list[dict] = field(default_factory=list)
    state: dict[str, Any] = field(default_factory=dict)
    _web: Any = None

    @property
    def web(self) -> "WebClient":
        if self._web is None:
            if self.web_factory is None:
                raise ToolError("L'accès web n'est pas configuré.")
            self._web = self.web_factory()
        return self._web

    def resolve(self, path: str) -> Path:
        p = Path(str(path).strip().strip("\"'")).expanduser()
        if not p.is_absolute():
            p = self.workspace / p
        return p.resolve()

    def inside_workspace(self, path: Path) -> bool:
        try:
            path.resolve().relative_to(self.workspace.resolve())
            return True
        except ValueError:
            return False

    def rel(self, path: Path) -> str:
        try:
            return str(path.resolve().relative_to(self.workspace.resolve())) or "."
        except ValueError:
            return str(path)


class Tool:
    name: str = ""
    description: str = ""
    parameters: dict = {"type": "object", "properties": {}, "required": []}
    # read : lecture locale | write : modifie des fichiers | exec : exécute des commandes
    # web : accès internet | meta : outil interne (plan…)
    kind: str = "read"

    def run(self, ctx: ToolContext, **kwargs: Any) -> ToolResult:  # pragma: no cover - abstrait
        raise NotImplementedError

    def preview(self, ctx: ToolContext, args: dict) -> str | None:
        """Aperçu (ex. diff) montré à l'utilisateur avant approbation."""
        return None

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }

    def describe_call(self, args: dict) -> str:
        parts = []
        for key, value in args.items():
            if key in ("content", "new_string", "old_string") and isinstance(value, str):
                parts.append(f"{key}=<{len(value)} car.>")
                continue
            text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else repr(value)
            if len(text) > 80:
                text = text[:77] + "…"
            parts.append(f"{key}={text}")
        return ", ".join(parts)


# Alias fréquemment utilisés par les petits modèles -> nom canonique
ARG_ALIASES = {
    "path": ["file_path", "filepath", "file", "filename", "file_name", "dir", "directory", "folder"],
    "command": ["cmd", "shell_command", "bash", "script"],
    "query": ["q", "search", "search_query", "keywords", "question", "term"],
    "content": ["contents", "text", "file_content", "code", "data"],
    "old_string": ["old", "old_str", "old_text", "search_text", "find", "original"],
    "new_string": ["new", "new_str", "new_text", "replace", "replacement"],
    "url": ["link", "uri", "href"],
    "pattern": ["regex", "glob", "expr", "expression"],
    "name": ["package", "package_name", "library", "lib"],
    "library": ["lib", "doc", "docs", "framework", "language"],
}


def _coerce(value: Any, spec: dict) -> Any:
    typ = spec.get("type")
    if typ == "integer":
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, (int, float)):
            return int(value)
        if isinstance(value, str) and value.strip().lstrip("-").isdigit():
            return int(value.strip())
        raise ValueError("entier attendu")
    if typ == "number":
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return value
        return float(str(value).strip())
    if typ == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        low = str(value).strip().lower()
        if low in ("true", "1", "yes", "oui", "y"):
            return True
        if low in ("false", "0", "no", "non", "n", "none", "null", ""):
            return False
        raise ValueError("booléen attendu")
    if typ == "array":
        if isinstance(value, list):
            return value
        if isinstance(value, str):
            s = value.strip()
            if s.startswith("["):
                try:
                    parsed = json.loads(s)
                    if isinstance(parsed, list):
                        return parsed
                except json.JSONDecodeError:
                    pass
            return [x.strip() for x in s.split(",") if x.strip()]
        return [value]
    if typ == "string":
        if isinstance(value, str):
            return value
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False)
        return "" if value is None else str(value)
    return value


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def tools(self) -> list[Tool]:
        return list(self._tools.values())

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self._tools.values()]

    def without(self, kinds: set[str]) -> "ToolRegistry":
        reg = ToolRegistry()
        for t in self._tools.values():
            if t.kind not in kinds:
                reg.register(t)
        return reg

    @staticmethod
    def validate(tool: Tool, args: dict) -> tuple[dict, list[str]]:
        """Normalise les arguments (alias, types) et renvoie (arguments, erreurs)."""
        errors: list[str] = []
        if "__raw__" in args:
            return {}, [f"arguments JSON invalides : {str(args['__raw__'])[:200]}"]
        props: dict = tool.parameters.get("properties", {})
        required: list = tool.parameters.get("required", [])
        args = dict(args)
        for canonical, aliases in ARG_ALIASES.items():
            if canonical in props and canonical not in args:
                for alias in aliases:
                    if alias in args and alias not in props:
                        args[canonical] = args.pop(alias)
                        break
        clean: dict = {}
        for key, value in args.items():
            if key not in props:
                continue  # argument inconnu : ignoré
            spec = props[key]
            if value is None:
                continue
            try:
                value = _coerce(value, spec)
            except (ValueError, TypeError):
                errors.append(f"« {key} » : type {spec.get('type')} attendu, reçu {value!r}")
                continue
            if "enum" in spec and value not in spec["enum"]:
                match = next((e for e in spec["enum"] if str(e).lower() == str(value).lower()), None)
                if match is None:
                    errors.append(f"« {key} » doit valoir l'une de : {', '.join(map(str, spec['enum']))}")
                    continue
                value = match
            clean[key] = value
        for key in required:
            if key not in clean:
                errors.append(f"argument obligatoire manquant : « {key} »")
        return clean, errors
