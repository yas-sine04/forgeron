"""Accès git en lecture seule (aucune approbation nécessaire)."""

from __future__ import annotations

import subprocess

from ..utils.text import truncate_middle
from .base import Tool, ToolContext, ToolError, ToolResult

ACTIONS = {
    "status": ["status", "--short", "--branch"],
    "diff": ["diff"],
    "diff_staged": ["diff", "--staged"],
    "log": ["log", "--oneline", "--decorate"],
    "show": ["show", "--stat", "--patch"],
    "blame": ["blame", "--date=short"],
    "branch": ["branch", "-a", "-vv"],
}


class Git(Tool):
    name = "git"
    kind = "read"
    description = (
        "Read-only git commands: status, diff, diff_staged, log, show, blame, branch. "
        "Use run_command for anything that modifies the repository."
    )
    parameters = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": list(ACTIONS), "description": "Git sub-command."},
            "path": {"type": "string", "description": "Optional file path (diff, log, blame)."},
            "ref": {"type": "string", "description": "Optional commit/branch (show, diff, log)."},
            "n": {"type": "integer", "description": "Number of commits for log. Default 15."},
        },
        "required": ["action"],
    }

    def run(self, ctx: ToolContext, action: str, path: str = "", ref: str = "", n: int = 15) -> ToolResult:
        args = ["git", "--no-pager"] + ACTIONS[action]
        if action == "log":
            args.append(f"-n{max(1, min(n, 200))}")
        if ref:
            if ref.startswith("-"):
                raise ToolError("ref invalide.")
            args.append(ref)
        if action == "blame" and not path:
            raise ToolError("blame nécessite un chemin.")
        if path:
            args += ["--", path]
        try:
            r = subprocess.run(args, cwd=ctx.workspace, capture_output=True, text=True, timeout=30, errors="replace")
        except (OSError, subprocess.SubprocessError) as exc:
            raise ToolError(f"git indisponible : {exc}") from exc
        if r.returncode != 0:
            raise ToolError(r.stderr.strip()[:1000] or f"git {action} a échoué")
        out = r.stdout.strip() or "(aucune sortie)"
        limit = int(ctx.config.get("context.max_tool_output_chars", 12000))
        return ToolResult(truncate_middle(out, limit), summary=f"git {action}")
