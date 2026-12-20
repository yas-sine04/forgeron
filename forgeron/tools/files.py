"""Outils fichiers : lecture, écriture, édition tolérante, listing, suppression."""

from __future__ import annotations

import difflib
import re
from pathlib import Path

from ..utils.files import is_binary_path, list_project_files, read_text, tree
from .base import Tool, ToolContext, ToolError, ToolResult
from .validate import check_syntax

MAX_LINE = 1000
LINE_PREFIX_RE = re.compile(r"^\s*\d+\t")


def _numbered(lines: list[str], start: int) -> str:
    width = len(str(start + len(lines)))
    out = []
    for i, line in enumerate(lines, start):
        if len(line) > MAX_LINE:
            line = line[:MAX_LINE] + f"… [ligne tronquée, {len(line)} car.]"
        out.append(f"{i:>{width}}\t{line}")
    return "\n".join(out)


def unified_diff(old: str, new: str, rel: str, context: int = 3) -> str:
    return "".join(
        difflib.unified_diff(
            old.splitlines(keepends=True),
            new.splitlines(keepends=True),
            fromfile=f"a/{rel}",
            tofile=f"b/{rel}",
            n=context,
        )
    )


def _diff_stats(old: str, new: str) -> tuple[int, int]:
    added = removed = 0
    for line in difflib.ndiff(old.splitlines(), new.splitlines()):
        if line.startswith("+ "):
            added += 1
        elif line.startswith("- "):
            removed += 1
    return added, removed


def _syntax_note(path: Path) -> str:
    err = check_syntax(path)
    return f"\n\n⚠ Vérification syntaxique : {err}\nCorrige cette erreur." if err else ""


# --------------------------------------------------------------------------- read_file
class ReadFile(Tool):
    name = "read_file"
    kind = "read"
    description = (
        "Read a text file. Returns lines prefixed with their line number and a tab. "
        "Use offset/limit to read a specific range of a long file."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path, relative to the workspace root."},
            "offset": {"type": "integer", "description": "First line to read (1-based). Default 1."},
            "limit": {"type": "integer", "description": "Maximum number of lines to return. Default 400."},
        },
        "required": ["path"],
    }

    def run(self, ctx: ToolContext, path: str, offset: int = 1, limit: int = 400) -> ToolResult:
        p = ctx.resolve(path)
        if not p.exists():
            hint = _similar_paths(ctx, path)
            raise ToolError(f"Fichier introuvable : {path}" + (f". Vouliez-vous dire : {hint} ?" if hint else ""))
        if p.is_dir():
            raise ToolError(f"{path} est un dossier : utilise list_dir.")
        if is_binary_path(p):
            raise ToolError(f"{path} est un fichier binaire ({p.stat().st_size} octets).")
        lines = read_text(p).splitlines()
        total = len(lines)
        offset = max(1, offset)
        limit = max(1, min(limit, 2000))
        chunk = lines[offset - 1 : offset - 1 + limit]
        if not chunk:
            return ToolResult(f"(fichier vide ou offset au-delà de la fin : {total} lignes)", summary="vide")
        body = _numbered(chunk, offset)
        end = offset + len(chunk) - 1
        footer = ""
        if end < total:
            footer = f"\n\n[lignes {offset}-{end} sur {total} — lis la suite avec offset={end + 1}]"
        return ToolResult(body + footer, summary=f"{len(chunk)} lignes ({offset}-{end}/{total})")


def _similar_paths(ctx: ToolContext, path: str) -> str:
    try:
        files = list_project_files(ctx.workspace, limit=5000)
    except OSError:
        return ""
    name = Path(path).name
    same_name = [f for f in files if f.rsplit("/", 1)[-1] == name][:3]
    if same_name:
        return ", ".join(same_name)
    return ", ".join(difflib.get_close_matches(path, files, n=3, cutoff=0.6))


# --------------------------------------------------------------------------- write_file
class WriteFile(Tool):
    name = "write_file"
    kind = "write"
    description = (
        "Create a new file or completely overwrite an existing one with the given content. "
        "Parent directories are created. Prefer edit_file for modifying part of an existing file."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path, relative to the workspace root."},
            "content": {"type": "string", "description": "The full content of the file."},
        },
        "required": ["path", "content"],
    }

    def preview(self, ctx: ToolContext, args: dict) -> str | None:
        p = ctx.resolve(args["path"])
        old = read_text(p) if p.is_file() else ""
        return unified_diff(old, args["content"], ctx.rel(p)) or "(aucun changement)"

    def run(self, ctx: ToolContext, path: str, content: str) -> ToolResult:
        p = ctx.resolve(path)
        if p.is_dir():
            raise ToolError(f"{path} est un dossier.")
        existed = p.is_file()
        old = read_text(p) if existed else ""
        ctx.checkpoints.record(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        if content and not content.endswith("\n"):
            content += "\n"
        p.write_text(content, encoding="utf-8")
        n = content.count("\n")
        if existed:
            added, removed = _diff_stats(old, content)
            msg = f"Fichier réécrit : {ctx.rel(p)} ({n} lignes, +{added} −{removed})"
        else:
            msg = f"Fichier créé : {ctx.rel(p)} ({n} lignes)"
        return ToolResult(msg + _syntax_note(p), summary=msg)


# --------------------------------------------------------------------------- edit_file
def _strip_line_numbers(text: str) -> str:
    lines = text.split("\n")
    non_empty = [l for l in lines if l.strip()]
    if non_empty and all(LINE_PREFIX_RE.match(l) for l in non_empty):
        return "\n".join(LINE_PREFIX_RE.sub("", l, count=1) for l in lines)
    return text


def _indent_of(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _indent_width(line: str) -> int:
    return len(_indent_of(line).expandtabs(4))


def _reindent(new: str, old_block: list[str], matched_block: list[str]) -> str:
    """Ré-indente `new` ligne par ligne quand old_string ne respectait pas l'indentation du fichier.

    Pour chaque ligne de old_string, on mesure l'écart d'indentation avec la ligne trouvée dans le
    fichier. Chaque ligne de new_string reçoit l'écart de la ligne de old_string correspondante :
    même texte, sinon même position, sinon la ligne précédente. Exemple : le modèle écrit
    « total += v / return total » sans indentation alors que le fichier a 8 puis 4 espaces.
    """
    deltas = [
        (_indent_width(m) - _indent_width(o)) if o.strip() else None
        for o, m in zip(old_block, matched_block)
    ]
    if all(d in (0, None) for d in deltas):
        return new
    by_text: dict[str, int] = {}
    for o, d in zip(old_block, deltas):
        if d is not None:
            by_text.setdefault(o.strip(), d)
    use_tabs = any(_indent_of(m).startswith("\t") for m in matched_block)
    new_lines = new.split("\n")
    same_shape = len(new_lines) == len(old_block)
    last = next((d for d in deltas if d is not None), 0)
    out = []
    for j, line in enumerate(new_lines):
        if not line.strip():
            out.append(line)
            continue
        key = line.strip()
        if key in by_text:
            delta = by_text[key]
        elif same_shape and deltas[j] is not None:
            delta = deltas[j]
        else:
            delta = last
        last = delta
        width = max(0, _indent_width(line) + delta)
        indent = "\t" * (width // 4) + " " * (width % 4) if use_tabs else " " * width
        out.append(indent + line.lstrip())
    return "\n".join(out)


def _line_spans(content: str) -> list[tuple[int, int]]:
    spans, pos = [], 0
    for line in content.split("\n"):
        spans.append((pos, pos + len(line)))
        pos += len(line) + 1
    return spans


def compute_edit(content: str, old: str, new: str, replace_all: bool = False) -> tuple[str, int, str]:
    """Applique le remplacement. Renvoie (nouveau contenu, ligne de début, stratégie utilisée).

    Stratégies successives : exacte -> sans espaces de fin -> indentation libre.
    Lève ToolError avec le passage le plus proche si rien ne correspond.
    """
    if old == new:
        raise ToolError("old_string et new_string sont identiques : rien à faire.")
    count = content.count(old)
    if count == 1 or (count > 1 and replace_all):
        start_line = content[: content.find(old)].count("\n") + 1
        return content.replace(old, new) if replace_all else content.replace(old, new, 1), start_line, "exact"
    if count > 1:
        lines = [content[: m.start()].count("\n") + 1 for m in re.finditer(re.escape(old), content)][:10]
        raise ToolError(
            f"old_string apparaît {count} fois (lignes {', '.join(map(str, lines))}). "
            "Ajoute du contexte pour le rendre unique, ou utilise replace_all=true."
        )

    c_lines = content.split("\n")
    o_lines = old.strip("\n").split("\n")
    n = len(o_lines)
    spans = _line_spans(content)
    for strategy, norm in (("espaces de fin ignorés", str.rstrip), ("indentation ignorée", str.strip)):
        target = [norm(l) for l in o_lines]
        hits = [i for i in range(len(c_lines) - n + 1) if [norm(l) for l in c_lines[i : i + n]] == target]
        if len(hits) == 1:
            i = hits[0]
            matched = c_lines[i : i + n]
            replacement = new.strip("\n") if old.strip("\n") != old else new
            if strategy == "indentation ignorée":
                replacement = _reindent(replacement, o_lines, matched)
            start, end = spans[i][0], spans[i + n - 1][1]
            return content[:start] + replacement + content[end:], i + 1, strategy
        if len(hits) > 1:
            raise ToolError(
                f"old_string correspond à {len(hits)} passages (lignes {', '.join(str(h + 1) for h in hits[:10])}) "
                "en ignorant les espaces. Ajoute du contexte pour le rendre unique."
            )

    # Introuvable : chercher le passage le plus proche pour aider le modèle à se corriger.
    best_ratio, best_i = 0.0, -1
    old_joined = "\n".join(l.strip() for l in o_lines)
    limit = min(len(c_lines), 6000)
    matcher = difflib.SequenceMatcher(autojunk=False)
    matcher.set_seq2(old_joined)
    for i in range(0, max(1, limit - n + 1)):
        window = "\n".join(l.strip() for l in c_lines[i : i + n])
        matcher.set_seq1(window)
        if matcher.real_quick_ratio() < best_ratio or matcher.quick_ratio() < best_ratio:
            continue
        r = matcher.ratio()
        if r > best_ratio:
            best_ratio, best_i = r, i
    msg = "old_string introuvable dans le fichier (même en ignorant les espaces)."
    if best_i >= 0 and best_ratio >= 0.5:
        snippet = _numbered(c_lines[best_i : best_i + n], best_i + 1)
        msg += (
            f"\nPassage le plus proche (similarité {best_ratio:.0%}, lignes {best_i + 1}-{best_i + n}) :\n{snippet}\n"
            "Relis le fichier avec read_file et copie le texte exact (sans les numéros de ligne)."
        )
    else:
        msg += " Relis le fichier avec read_file pour copier le texte exact."
    raise ToolError(msg)


class EditFile(Tool):
    name = "edit_file"
    kind = "write"
    description = (
        "Edit a file by replacing an exact snippet. old_string must match the file content exactly "
        "(copy it from read_file output WITHOUT the line-number prefix) and be unique; include a few "
        "surrounding lines to make it unique. Set replace_all=true to replace every occurrence. "
        "With an empty old_string on a missing file, creates the file."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path, relative to the workspace root."},
            "old_string": {"type": "string", "description": "Exact text to replace."},
            "new_string": {"type": "string", "description": "Replacement text."},
            "replace_all": {"type": "boolean", "description": "Replace all occurrences. Default false."},
        },
        "required": ["path", "old_string", "new_string"],
    }

    def _apply(self, ctx: ToolContext, args: dict) -> tuple[Path, str, str, int, str]:
        p = ctx.resolve(args["path"])
        old_s, new_s = args["old_string"], args["new_string"]
        if not p.exists():
            if not old_s.strip():
                return p, "", new_s, 1, "création"
            raise ToolError(f"Fichier introuvable : {args['path']}")
        if p.is_dir() or is_binary_path(p):
            raise ToolError(f"{args['path']} n'est pas un fichier texte modifiable.")
        raw = read_text(p)
        crlf = "\r\n" in raw
        content = raw.replace("\r\n", "\n") if crlf else raw
        old_s = old_s.replace("\r\n", "\n")
        new_s = new_s.replace("\r\n", "\n")
        # Le modèle a parfois recopié les numéros de ligne de read_file : on les retire.
        if old_s not in content:
            old_clean = _strip_line_numbers(old_s)
            if old_clean != old_s:
                old_s, new_s = old_clean, _strip_line_numbers(new_s)
        if not old_s.strip():
            raise ToolError("old_string est vide : pour réécrire tout le fichier, utilise write_file.")
        new_content, line, strategy = compute_edit(content, old_s, new_s, bool(args.get("replace_all")))
        if crlf:
            new_content = new_content.replace("\n", "\r\n")
            content = raw
        return p, content, new_content, line, strategy

    def preview(self, ctx: ToolContext, args: dict) -> str | None:
        try:
            p, old, new, _, _ = self._apply(ctx, args)
        except ToolError as exc:
            return f"(l'édition échouera : {exc})"
        return unified_diff(old, new, ctx.rel(p))

    def run(self, ctx: ToolContext, **args) -> ToolResult:
        p, old, new, line, strategy = self._apply(ctx, args)
        ctx.checkpoints.record(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(new, encoding="utf-8", newline="")
        added, removed = _diff_stats(old, new)
        new_lines = new.split("\n")
        changed = max(1, args["new_string"].count("\n") + 1)
        lo, hi = max(1, line - 3), min(len(new_lines), line + changed + 2)
        snippet = _numbered(new_lines[lo - 1 : hi], lo)
        note = "" if strategy == "exact" else f" (correspondance approchée : {strategy})"
        msg = f"Fichier modifié : {ctx.rel(p)} (+{added} −{removed}){note}"
        return ToolResult(f"{msg}\nExtrait après modification :\n{snippet}" + _syntax_note(p), summary=msg)


# --------------------------------------------------------------------------- list_dir
class ListDir(Tool):
    name = "list_dir"
    kind = "read"
    description = "List files and folders as a tree (respects .gitignore, skips node_modules, .venv, etc.)."
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Directory, relative to the workspace root. Default '.'"},
            "depth": {"type": "integer", "description": "Maximum depth. Default 2."},
        },
        "required": [],
    }

    def run(self, ctx: ToolContext, path: str = ".", depth: int = 2) -> ToolResult:
        p = ctx.resolve(path)
        if not p.is_dir():
            raise ToolError(f"Dossier introuvable : {path}")
        files = list_project_files(p, limit=10000)
        if not files:
            return ToolResult("(dossier vide)", summary="vide")
        out = tree(p, max_depth=max(0, min(depth, 6)), max_entries=300, files=files)
        return ToolResult(f"{ctx.rel(p)}/\n{out}", summary=f"{len(files)} fichiers")


# --------------------------------------------------------------------------- delete_file
class DeleteFile(Tool):
    name = "delete_file"
    kind = "write"
    description = "Delete a file (can be undone by the user with /undo)."
    parameters = {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "File to delete."}},
        "required": ["path"],
    }

    def preview(self, ctx: ToolContext, args: dict) -> str | None:
        return f"Suppression de {args['path']}"

    def run(self, ctx: ToolContext, path: str) -> ToolResult:
        p = ctx.resolve(path)
        if not p.is_file():
            raise ToolError(f"Fichier introuvable : {path}")
        ctx.checkpoints.record(p)
        p.unlink()
        return ToolResult(f"Fichier supprimé : {ctx.rel(p)}", summary="supprimé")
