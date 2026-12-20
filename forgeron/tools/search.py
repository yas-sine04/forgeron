"""Recherche locale : glob et grep (ripgrep si disponible, sinon Python)."""

from __future__ import annotations

import re
import shutil
import subprocess

from ..utils.files import is_binary_path, list_project_files, match_glob, read_text
from .base import Tool, ToolContext, ToolError, ToolResult


class GlobFiles(Tool):
    name = "glob_files"
    kind = "read"
    description = "Find files by name pattern, e.g. '*.py', 'src/**/*.ts', '*test*'. Most recently modified first."
    parameters = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Glob pattern."},
            "path": {"type": "string", "description": "Directory to search in. Default: workspace root."},
        },
        "required": ["pattern"],
    }

    def run(self, ctx: ToolContext, pattern: str, path: str = ".") -> ToolResult:
        root = ctx.resolve(path)
        if not root.is_dir():
            raise ToolError(f"Dossier introuvable : {path}")
        files = [f for f in list_project_files(root) if match_glob(f, pattern)]
        files.sort(key=lambda f: (root / f).stat().st_mtime if (root / f).exists() else 0, reverse=True)
        if not files:
            return ToolResult(f"Aucun fichier ne correspond à « {pattern} ».", summary="0 fichier")
        prefix = "" if root == ctx.workspace.resolve() else ctx.rel(root) + "/"
        shown = files[:200]
        out = "\n".join(prefix + f for f in shown)
        if len(files) > len(shown):
            out += f"\n… et {len(files) - len(shown)} autres"
        return ToolResult(out, summary=f"{len(files)} fichiers")


class Grep(Tool):
    name = "grep"
    kind = "read"
    description = (
        "Search file contents with a regular expression (ripgrep syntax). Returns 'path:line:text'. "
        "Use it to find definitions, usages, error messages, TODOs…"
    )
    parameters = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Regular expression to search for."},
            "path": {"type": "string", "description": "File or directory to search. Default: workspace root."},
            "glob": {"type": "string", "description": "Only search files matching this glob, e.g. '*.py'."},
            "ignore_case": {"type": "boolean", "description": "Case-insensitive search."},
            "context": {"type": "integer", "description": "Lines of context around each match (0-5)."},
            "max_results": {"type": "integer", "description": "Maximum matching lines. Default 80."},
        },
        "required": ["pattern"],
    }

    def run(
        self,
        ctx: ToolContext,
        pattern: str,
        path: str = ".",
        glob: str = "",
        ignore_case: bool = False,
        context: int = 0,
        max_results: int = 80,
    ) -> ToolResult:
        target = ctx.resolve(path)
        if not target.exists():
            raise ToolError(f"Chemin introuvable : {path}")
        context = max(0, min(context, 5))
        max_results = max(1, min(max_results, 400))
        if shutil.which("rg"):
            lines = self._rg(ctx, pattern, target, glob, ignore_case, context)
        else:
            lines = self._python(ctx, pattern, target, glob, ignore_case, context)
        if not lines:
            return ToolResult(f"Aucune correspondance pour « {pattern} ».", summary="0 résultat")
        total = len(lines)
        shown = lines[:max_results]
        out = "\n".join(shown)
        if total > max_results:
            out += f"\n… {total - max_results} lignes supplémentaires (affine le motif ou utilise glob/path)"
        matches = sum(1 for l in lines if re.match(r"^[^:]+:\d+:", l))
        return ToolResult(out, summary=f"{matches} correspondances")

    def _rg(self, ctx, pattern, target, glob, ignore_case, context) -> list[str]:
        cmd = ["rg", "--line-number", "--no-heading", "--color", "never", "--max-columns", "300",
               "--max-columns-preview", "--max-count", "50"]
        if ignore_case:
            cmd.append("-i")
        if context:
            cmd += ["-C", str(context)]
        if glob:
            cmd += ["--glob", glob]
        rel = ctx.rel(target)
        cmd += ["-e", pattern, "--", rel if ctx.inside_workspace(target) else str(target)]
        try:
            r = subprocess.run(cmd, cwd=ctx.workspace, capture_output=True, text=True, timeout=60, errors="replace")
        except subprocess.TimeoutExpired as exc:
            raise ToolError("Recherche trop longue (60 s) : restreins path ou glob.") from exc
        if r.returncode == 2 and not r.stdout:
            raise ToolError(f"Erreur ripgrep : {r.stderr.strip()[:500]}")
        out = [l[2:] if l.startswith("./") else l for l in r.stdout.splitlines()]
        return out

    def _python(self, ctx, pattern, target, glob, ignore_case, context) -> list[str]:
        try:
            rx = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
        except re.error as exc:
            raise ToolError(f"Expression régulière invalide : {exc}") from exc
        if target.is_file():
            files = [target]
        else:
            files = [target / f for f in list_project_files(target) if not glob or match_glob(f, glob)]
        out: list[str] = []
        for f in files:
            try:
                if f.stat().st_size > 2_000_000 or is_binary_path(f):
                    continue
                lines = read_text(f).splitlines()
            except OSError:
                continue
            rel = ctx.rel(f)
            hits = [i for i, line in enumerate(lines) if rx.search(line)][:50]
            if not hits:
                continue
            if context:
                shown: set[int] = set()
                for i in hits:
                    shown.update(range(max(0, i - context), min(len(lines), i + context + 1)))
                for i in sorted(shown):
                    sep = ":" if i in hits else "-"
                    out.append(f"{rel}{sep}{i + 1}{sep}{lines[i][:300]}")
            else:
                out.extend(f"{rel}:{i + 1}:{lines[i][:300]}" for i in hits)
            if len(out) > 2000:
                break
        return out
