"""Compréhension du dépôt : recherche « sémantique » légère (BM25) et plan des symboles d'un fichier."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from ..utils.files import is_binary_path, list_project_files, read_text
from ..utils.text import BM25, tokenize
from .base import Tool, ToolContext, ToolError, ToolResult

WINDOW, STEP = 50, 40
MAX_FILE_BYTES = 400_000
MAX_FILES = 4000


class CodebaseIndex:
    """Index BM25 de morceaux de fichiers, reconstruit seulement si le dépôt a changé."""

    def __init__(self, root: Path):
        self.root = root
        self.signature: tuple = ()
        self.chunks: list[tuple[str, int, int, str]] = []
        self.bm25: BM25 | None = None

    def _scan(self) -> list[tuple[str, float, int]]:
        out = []
        for rel in list_project_files(self.root, limit=MAX_FILES * 2):
            p = self.root / rel
            try:
                st = p.stat()
            except OSError:
                continue
            if st.st_size > MAX_FILE_BYTES or st.st_size == 0:
                continue
            out.append((rel, st.st_mtime, st.st_size))
            if len(out) >= MAX_FILES:
                break
        return out

    def refresh(self) -> None:
        scan = self._scan()
        signature = tuple(scan)
        if signature == self.signature and self.bm25 is not None:
            return
        chunks: list[tuple[str, int, int, str]] = []
        docs: list[list[str]] = []
        for rel, _, _ in scan:
            p = self.root / rel
            if is_binary_path(p):
                continue
            try:
                lines = read_text(p).splitlines()
            except OSError:
                continue
            path_tokens = tokenize(rel.replace("/", " "))
            for start in range(0, max(1, len(lines)), STEP):
                block = lines[start : start + WINDOW]
                if not block:
                    break
                text = "\n".join(block)
                chunks.append((rel, start + 1, start + len(block), text))
                docs.append(tokenize(text) + path_tokens * 2)
                if start + WINDOW >= len(lines):
                    break
        self.chunks = chunks
        self.bm25 = BM25(docs) if docs else None
        self.signature = signature

    def search(self, query: str, k: int = 8) -> list[tuple[str, int, int, float, str]]:
        self.refresh()
        if not self.bm25:
            return []
        results = []
        seen_files: dict[str, int] = {}
        for idx, score in self.bm25.top(tokenize(query), k * 3):
            rel, start, end, text = self.chunks[idx]
            if seen_files.get(rel, 0) >= 2:  # diversité : 2 morceaux max par fichier
                continue
            seen_files[rel] = seen_files.get(rel, 0) + 1
            results.append((rel, start, end, score, text))
            if len(results) >= k:
                break
        return results


def _best_lines(text: str, query: str, start: int, n: int = 12) -> str:
    q = set(tokenize(query))
    lines = text.split("\n")
    scores = [len(q & set(tokenize(l))) for l in lines]
    if not any(scores):
        center = 0
    else:
        center = max(range(len(lines)), key=lambda i: sum(scores[max(0, i - 3) : i + 4]))
    lo = max(0, center - n // 2)
    hi = min(len(lines), lo + n)
    width = len(str(start + hi))
    return "\n".join(f"{start + i:>{width}}\t{lines[i][:200]}" for i in range(lo, hi))


class SearchCodebase(Tool):
    name = "search_codebase"
    kind = "read"
    description = (
        "Find the code most relevant to a natural-language or keyword query in the current project "
        "(BM25 ranking over all files, understands snake_case/camelCase). Use it to locate where a "
        "feature is implemented when you don't know the exact names; use grep for exact patterns."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What you are looking for, e.g. 'user login password hashing'."},
            "max_results": {"type": "integer", "description": "Number of code passages. Default 6."},
        },
        "required": ["query"],
    }

    def run(self, ctx: ToolContext, query: str, max_results: int = 6) -> ToolResult:
        index: CodebaseIndex | None = ctx.state.get("codebase_index")
        if index is None or index.root != ctx.workspace:
            index = CodebaseIndex(ctx.workspace)
            ctx.state["codebase_index"] = index
        results = index.search(query, max(1, min(max_results, 15)))
        if not results:
            return ToolResult(f"Aucun passage pertinent pour « {query} ».", summary="0 résultat")
        out = []
        for rel, start, end, score, text in results:
            out.append(f"## {rel} (lignes {start}-{end}, score {score:.1f})\n{_best_lines(text, query, start)}")
        return ToolResult("\n\n".join(out), summary=f"{len(results)} passages")


# --------------------------------------------------------------------------- outline
GENERIC_PATTERNS: dict[tuple[str, ...], list[str]] = {
    (".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".vue", ".svelte"): [
        r"^\s*(export\s+)?(default\s+)?(async\s+)?function\b",
        r"^\s*(export\s+)?(default\s+)?(abstract\s+)?class\s+\w+",
        r"^\s*(export\s+)?(const|let|var)\s+\w+\s*(:[^=]+)?=\s*(async\s*)?(\([^)]*\)|\w+)\s*(:[^=]+)?=>",
        r"^\s*(export\s+)?(declare\s+)?(interface|type|enum)\s+\w+",
        r"^\s+(public\s+|private\s+|protected\s+|static\s+|async\s+|readonly\s+|get\s+|set\s+)*(?!if\b|for\b|while\b|switch\b|catch\b|return\b)\w+\s*(<[^>]*>)?\([^)]*\)\s*(:\s*[^{]+)?\{\s*$",
    ],
    (".go",): [r"^func\s", r"^type\s+\w+\s+(struct|interface)"],
    (".rs",): [r"^\s*(pub(\([\w:]+\))?\s+)?(async\s+)?(unsafe\s+)?fn\s+\w+", r"^\s*(pub(\([\w:]+\))?\s+)?(struct|enum|trait|mod|union|type)\s+\w+", r"^\s*impl\b"],
    (".java", ".kt", ".kts", ".cs", ".scala", ".swift", ".dart"): [
        r"^\s*(public|private|protected|internal|open|data|sealed|abstract|final|static|override|partial)?\s*(class|interface|enum|record|object|struct|trait|protocol|extension)\s+\w+",
        r"^\s*(public|private|protected|internal|override|static|final|abstract|suspend|async|open|func|fun|def)\b[^=;]*\(",
    ],
    (".c", ".h", ".cpp", ".hpp", ".cc", ".cxx", ".hh"): [
        r"^(?!\s*(if|for|while|switch|return|else)\b)[A-Za-z_][\w\s\*&:<>,]*\s+\**[\w:~]+\s*\([^;]*\)\s*(const)?\s*\{?\s*$",
        r"^\s*(typedef\s+)?(struct|class|enum|union|namespace)\s+\w+",
    ],
    (".rb",): [r"^\s*(def|class|module)\s+"],
    (".php",): [r"^\s*(abstract\s+|final\s+)?(class|interface|trait|enum)\s+\w+", r"^\s*(public|private|protected|static|\s)*function\s+\w+"],
    (".lua",): [r"^\s*(local\s+)?function\s+"],
    (".sh", ".bash", ".zsh"): [r"^\s*(function\s+)?\w+\s*\(\)\s*\{"],
    (".md", ".markdown", ".rst"): [r"^#{1,4}\s+"],
}


def _python_outline(source: str) -> list[str]:
    tree = ast.parse(source)
    out: list[str] = []

    def sig(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
        try:
            args = ast.unparse(node.args)
        except Exception:  # pragma: no cover
            args = "…"
        ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
        prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        return f"{prefix} {node.name}({args}){ret}"

    def visit(body: list[ast.stmt], depth: int) -> None:
        for node in body:
            pad = "  " * depth
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                deco = "".join(f"@{ast.unparse(d)} " for d in node.decorator_list)
                out.append(f"L{node.lineno}: {pad}{deco}{sig(node)}")
            elif isinstance(node, ast.ClassDef):
                bases = ", ".join(ast.unparse(b) for b in node.bases)
                out.append(f"L{node.lineno}: {pad}class {node.name}({bases})" if bases else f"L{node.lineno}: {pad}class {node.name}")
                visit(node.body, depth + 1)
            elif depth == 0 and isinstance(node, ast.Assign):
                names = [t.id for t in node.targets if isinstance(t, ast.Name) and t.id.isupper()]
                if names:
                    out.append(f"L{node.lineno}: {', '.join(names)} = …")

    visit(tree.body, 0)
    return out


def outline_text(path: Path) -> list[str]:
    source = read_text(path)
    ext = path.suffix.lower()
    if ext in (".py", ".pyi"):
        try:
            return _python_outline(source)
        except SyntaxError as exc:
            return [f"(analyse impossible : SyntaxError ligne {exc.lineno})"]
    patterns: list[str] = []
    for exts, pats in GENERIC_PATTERNS.items():
        if ext in exts:
            patterns = pats
            break
    if not patterns:
        return []
    regexes = [re.compile(p) for p in patterns]
    out = []
    for i, line in enumerate(source.splitlines(), 1):
        if any(rx.search(line) for rx in regexes):
            out.append(f"L{i}: {line.rstrip()[:160]}")
    return out


class Outline(Tool):
    name = "outline"
    kind = "read"
    description = (
        "Show the structure of a source file (classes, functions, methods with line numbers) without "
        "reading it entirely. Ideal for large files: then read_file with offset on the part you need."
    )
    parameters = {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "Source file path."}},
        "required": ["path"],
    }

    def run(self, ctx: ToolContext, path: str) -> ToolResult:
        p = ctx.resolve(path)
        if not p.is_file():
            raise ToolError(f"Fichier introuvable : {path}")
        if is_binary_path(p):
            raise ToolError("Fichier binaire.")
        items = outline_text(p)
        n_lines = read_text(p).count("\n") + 1
        if not items:
            return ToolResult(f"Aucun symbole détecté dans {path} ({n_lines} lignes). Utilise read_file.", summary="0 symbole")
        return ToolResult(f"{ctx.rel(p)} ({n_lines} lignes)\n" + "\n".join(items[:400]), summary=f"{len(items)} symboles")
