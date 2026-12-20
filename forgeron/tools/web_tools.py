"""Outils internet : recherche web, lecture de pages, recherche d'exemples de code open source."""

from __future__ import annotations

import json
import re
from urllib.parse import quote, urlparse

from ..utils.text import best_chunks, truncate_middle
from ..web.html2md import html_to_markdown
from ..web.http import WebError
from ..web.search import SearchError, web_search
from .base import Tool, ToolContext, ToolError, ToolResult

GITHUB_BLOB_RE = re.compile(r"^https?://github\.com/([^/]+)/([^/]+)/blob/(.+)$")


def _max_chars(ctx: ToolContext) -> int:
    return int(ctx.config.get("context.max_tool_output_chars", 12000))


class WebSearch(Tool):
    name = "web_search"
    kind = "web"
    description = (
        "Search the web (free engines: SearXNG / DuckDuckGo). Returns titles, URLs and snippets. "
        "Then use fetch_url to read a result. Tip: add a site name to target docs, e.g. "
        "'fastapi dependency injection site:fastapi.tiangolo.com'."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query (English usually gives better results)."},
            "max_results": {"type": "integer", "description": "Number of results (1-15). Default 8."},
        },
        "required": ["query"],
    }

    def run(self, ctx: ToolContext, query: str, max_results: int = 8) -> ToolResult:
        cfg = ctx.config
        try:
            engine, results = web_search(
                ctx.web,
                query,
                engines=list(cfg.get("web.engines", ["duckduckgo"])),
                searxng_url=cfg.get("web.searxng_url", ""),
                max_results=max(1, min(max_results, 15)),
            )
        except SearchError as exc:
            raise ToolError(str(exc)) from exc
        lines = [f"Résultats pour « {query} » (via {engine}) :"]
        for i, r in enumerate(results, 1):
            lines.append(f"\n{i}. {r.title}\n   {r.url}")
            if r.snippet:
                lines.append(f"   {r.snippet[:300]}")
        return ToolResult("\n".join(lines), summary=f"{len(results)} résultats ({engine})")


def normalize_url(url: str) -> str:
    url = url.strip().strip("<>\"'")
    if not re.match(r"^https?://", url):
        url = "https://" + url
    m = GITHUB_BLOB_RE.match(url)
    if m:  # page GitHub -> fichier brut, bien plus lisible
        owner, repo, rest = m.groups()
        url = f"https://raw.githubusercontent.com/{owner}/{repo}/{rest}"
    return url


class FetchUrl(Tool):
    name = "fetch_url"
    kind = "web"
    description = (
        "Download a web page (documentation, GitHub file, issue, blog post, JSON API…) and return it as "
        "clean Markdown. With `query`, returns only the most relevant passages of the page (recommended "
        "for long documentation pages). Without it, use `start` to paginate through long pages."
    )
    parameters = {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "Full URL to fetch."},
            "query": {"type": "string", "description": "Optional: what you are looking for in the page."},
            "start": {"type": "integer", "description": "Character offset for pagination. Default 0."},
        },
        "required": ["url"],
    }

    def run(self, ctx: ToolContext, url: str, query: str = "", start: int = 0) -> ToolResult:
        url = normalize_url(url)
        host = urlparse(url).netloc
        if not host:
            raise ToolError(f"URL invalide : {url}")
        try:
            r = ctx.web.get(url, ttl=6 * 3600)
        except WebError as exc:
            raise ToolError(str(exc)) from exc
        if not r.ok:
            raise ToolError(f"HTTP {r.status} pour {r.url}")
        ctype = r.content_type.lower()
        head = r.text[:500].lower()
        title = ""
        if "pdf" in ctype:
            raise ToolError("Les PDF ne sont pas pris en charge ; cherche une version HTML de ce document.")
        if "html" in ctype or "<html" in head or "<!doctype html" in head:
            title, text = html_to_markdown(r.text, base_url=r.url)
        elif "json" in ctype:
            try:
                text = json.dumps(json.loads(r.text), indent=2, ensure_ascii=False)
            except json.JSONDecodeError:
                text = r.text
        else:
            text = r.text
        if not text.strip():
            raise ToolError("La page est vide ou générée en JavaScript (contenu non lisible sans navigateur).")

        limit = _max_chars(ctx)
        header = (f"# {title}\n" if title else "") + f"URL : {r.url}\n\n"
        if query:
            chunks = best_chunks(text, query, k=5, target=min(1800, max(600, limit // 6)))
            body = "\n\n[…]\n\n".join(c for _, c in chunks)
            body = truncate_middle(body, limit)
            return ToolResult(
                header + f"Passages les plus pertinents pour « {query} » :\n\n" + body,
                summary=f"{len(chunks)} passages de {host}",
            )
        start = max(0, start)
        page = text[start : start + limit]
        footer = ""
        if start + limit < len(text):
            footer = f"\n\n[Page tronquée : {len(text)} caractères au total. Suite : fetch_url avec start={start + limit}, ou utilise query.]"
        return ToolResult(header + page + footer, summary=f"{len(page)} car. de {host}")


class CodeSearch(Tool):
    name = "code_search"
    kind = "web"
    description = (
        "Search real-world source code across public open-source repositories (Sourcegraph public "
        "search, free). Great to see how an API is actually used. Example query: 'asyncio.TaskGroup' "
        "with language 'python'."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Code to search for (identifier, call, snippet)."},
            "language": {"type": "string", "description": "Optional language filter, e.g. python, typescript, go, rust."},
            "repo": {"type": "string", "description": "Optional repository filter, e.g. 'github.com/fastapi/fastapi'."},
            "max_results": {"type": "integer", "description": "Number of files (1-10). Default 5."},
        },
        "required": ["query"],
    }

    def run(self, ctx: ToolContext, query: str, language: str = "", repo: str = "", max_results: int = 5) -> ToolResult:
        max_results = max(1, min(max_results, 10))
        q = query.strip()
        if language:
            q += f" lang:{language}"
        if repo:
            q += f" repo:{re.escape(repo)}"
        q += f" count:{max_results * 3}"
        try:
            r = ctx.web.get(
                "https://sourcegraph.com/.api/search/stream",
                params={"q": q, "display": str(max_results * 3), "cm": "t", "cl": "2"},
                headers={"Accept": "text/event-stream"},
                ttl=24 * 3600,
            )
        except WebError as exc:
            raise ToolError(str(exc)) from exc
        if not r.ok:
            raise ToolError(f"Sourcegraph : HTTP {r.status}")
        matches: list[dict] = []
        for block in r.text.split("\n\n"):
            event, data = "", ""
            for line in block.split("\n"):
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:"):
                    data += line[5:].strip()
            if event == "matches" and data:
                try:
                    matches.extend(m for m in json.loads(data) if m.get("type") == "content")
                except json.JSONDecodeError:
                    continue
        if not matches:
            return ToolResult(f"Aucun exemple de code trouvé pour « {query} ».", summary="0 résultat")
        matches.sort(key=lambda m: m.get("repoStars") or 0, reverse=True)
        out = [f"Exemples de code pour « {query} » (Sourcegraph) :"]
        for m in matches[:max_results]:
            repo_name, path = m.get("repository", "?"), m.get("path", "?")
            stars = m.get("repoStars") or 0
            lang = (m.get("language") or "").lower()
            out.append(f"\n## {repo_name} — {path} (★ {stars})")
            for cm in (m.get("chunkMatches") or [])[:2]:
                line_no = (cm.get("contentStart") or {}).get("line", 0) + 1
                content = cm.get("content", "").rstrip("\n")
                out.append(f"https://{quote(repo_name)}/blob/HEAD/{quote(path)}#L{line_no}")
                out.append(f"```{lang}\n{content}\n```")
            for lm in (m.get("lineMatches") or [])[:3]:
                out.append(f"L{lm.get('lineNumber', 0) + 1}: {lm.get('line', '').strip()}")
            out.append(f"Fichier complet : https://sourcegraph.com/{repo_name}/-/raw/{quote(path)}")
        return ToolResult(truncate_middle("\n".join(out), _max_chars(ctx)), summary=f"{min(len(matches), max_results)} fichiers")
