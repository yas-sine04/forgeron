"""Politique d'approbation des actions de l'agent.

Modes (inspirés de Codex) :
- suggest   : lecture et web libres ; toute écriture et toute commande demandent confirmation ;
- auto-edit : écritures dans l'espace de travail libres ; commandes demandées (sauf lecture seule sûre) ;
- full-auto : tout est autorisé dans l'espace de travail, sauf les commandes dangereuses.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from enum import Enum

from .tools.base import Tool, ToolContext


class Decision(Enum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


DANGEROUS_PATTERNS = [
    (r"\brm\s+(-[a-zA-Z]*[rf][a-zA-Z]*\s+)+(/|~|\$HOME|\*|\.\.?)(\s|/?$)", "suppression récursive d'un dossier racine/personnel"),
    (r"\brm\s+-[a-zA-Z]*r", "suppression récursive"),
    (r"\b(mkfs|fdisk|parted|wipefs)\b", "formatage de disque"),
    (r"\bdd\s+.*\bof=/dev/", "écriture directe sur un périphérique"),
    (r">\s*/dev/(sd|nvme|hd)", "écriture directe sur un disque"),
    (r"\b(shutdown|reboot|halt|poweroff)\b", "arrêt de la machine"),
    (r":\(\)\s*\{\s*:\|:&\s*\};:", "fork bomb"),
    (r"\b(curl|wget)\b[^|]*\|\s*(sudo\s+)?(ba|z|da)?sh\b", "exécution d'un script téléchargé"),
    (r"\bsudo\b", "élévation de privilèges"),
    (r"\bchmod\s+(-R\s+)?777\s+/", "permissions sur la racine"),
    (r"\bchown\s+-R\b.*\s/(\s|$)", "changement de propriétaire récursif"),
    (r"\bgit\s+push\b.*(--force|-f\b)", "push forcé"),
    (r"\bgit\s+push\b", "publication sur un dépôt distant"),
    (r"\bgit\s+reset\s+--hard\b", "perte des modifications locales"),
    (r"\bgit\s+clean\s+-[a-zA-Z]*f", "suppression des fichiers non suivis"),
    (r"\bgit\s+checkout\s+(--\s+)?\.(\s|$)", "perte des modifications locales"),
    (r"\b(npm|yarn|pnpm)\s+publish\b|\btwine\s+upload\b|\bcargo\s+publish\b", "publication d'un paquet"),
    (r"\bdocker\s+(system|volume|image)\s+prune\b", "suppression de données docker"),
    (r"\bkill(all)?\s+-9\s+(-1|1)\b", "arrêt de tous les processus"),
]
_DANGEROUS = [(re.compile(p), why) for p, why in DANGEROUS_PATTERNS]

SAFE_COMMANDS = {
    "ls", "pwd", "cat", "head", "tail", "wc", "echo", "grep", "rg", "tree", "which", "file", "stat",
    "du", "df", "whoami", "uname", "date", "diff", "realpath", "dirname", "basename", "sort", "uniq",
}
SAFE_PREFIXES = [
    ("git", "status"), ("git", "diff"), ("git", "log"), ("git", "show"), ("git", "branch"),
    ("git", "blame"), ("git", "remote"), ("python", "--version"), ("python3", "--version"),
    ("node", "--version"), ("npm", "--version"), ("cargo", "--version"), ("go", "version"),
    ("pip", "list"), ("pip", "show"), ("pip", "freeze"), ("npm", "ls"), ("npm", "list"),
]
CHAIN_RE = re.compile(r"[;&|`<>]|\$\(|\n")
KEY_TWO_TOKENS = {"npm", "yarn", "pnpm", "npx", "cargo", "go", "git", "uv", "poetry", "pip", "make",
                  "docker", "dotnet", "mvn", "gradle", "bun", "deno", "php", "composer", "bundle"}


def dangerous_reason(command: str) -> str | None:
    for rx, why in _DANGEROUS:
        if rx.search(command):
            return why
    return None


def _tokens(command: str) -> list[str]:
    try:
        return shlex.split(command)
    except ValueError:
        return command.split()


def is_safe_readonly(command: str) -> bool:
    if CHAIN_RE.search(command):
        return False
    toks = _tokens(command)
    if not toks:
        return False
    if toks[0] in SAFE_COMMANDS:
        return True
    if toks[0] == "find" and not any(t in ("-exec", "-execdir", "-delete", "-ok", "-fprint") for t in toks):
        return True
    return any(tuple(toks[: len(p)]) == p for p in SAFE_PREFIXES)


def command_key(command: str) -> str:
    """Clé utilisée pour « toujours autoriser » une famille de commandes (ex. « npm test », « pytest »)."""
    toks = _tokens(command)
    if not toks:
        return ""
    if toks[0] in ("python", "python3") and len(toks) > 2 and toks[1] == "-m":
        return " ".join(toks[:3])
    if toks[0] in KEY_TWO_TOKENS and len(toks) > 1:
        return " ".join(toks[:2])
    return toks[0]


@dataclass
class PermissionPolicy:
    mode: str = "auto-edit"
    always_tools: set[str] = field(default_factory=set)
    always_commands: set[str] = field(default_factory=set)
    web_enabled: bool = True

    def check(self, tool: Tool, args: dict, ctx: ToolContext) -> tuple[Decision, str]:
        kind = tool.kind
        if kind in ("read", "meta"):
            return Decision.ALLOW, ""
        if kind == "web":
            return (Decision.ALLOW, "") if self.web_enabled else (Decision.DENY, "accès web désactivé (/web on)")
        if kind == "write":
            path = args.get("path")
            if path is not None and not ctx.inside_workspace(ctx.resolve(path)):
                return Decision.ASK, "écriture hors de l'espace de travail"
            if self.mode == "suggest" and tool.name not in self.always_tools:
                return Decision.ASK, "mode suggest"
            return Decision.ALLOW, ""
        if kind == "exec":
            command = str(args.get("command", ""))
            danger = dangerous_reason(command)
            if danger:
                return Decision.ASK, f"commande sensible : {danger}"
            if self.mode == "full-auto":
                return Decision.ALLOW, ""
            if is_safe_readonly(command):
                return Decision.ALLOW, ""
            if not CHAIN_RE.search(command) and command_key(command) in self.always_commands:
                return Decision.ALLOW, ""
            return Decision.ASK, "exécution de commande"
        return Decision.ASK, f"type d'outil inconnu : {kind}"

    def remember(self, tool: Tool, args: dict) -> str:
        """Mémorise un « toujours autoriser ». Renvoie une description de la règle."""
        if tool.kind == "exec":
            key = command_key(str(args.get("command", "")))
            if key:
                self.always_commands.add(key)
                return f"commandes « {key} … »"
        self.always_tools.add(tool.name)
        return f"outil {tool.name}"
