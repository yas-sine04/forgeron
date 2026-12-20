"""StackOverflow (et tout site StackExchange) via l'API publique gratuite.

Sans clé : 300 requêtes/jour par IP. Une clé (gratuite) passe à 10 000/jour.
Les réponses sont mises en cache 24 h pour économiser le quota.
"""

from __future__ import annotations

import html
from datetime import datetime, timezone

from ..utils.text import truncate_middle
from ..web.html2md import html_fragment_to_markdown
from ..web.http import WebError
from ..web.search import SearchError, web_search
from .base import Tool, ToolContext, ToolError, ToolResult

API = "https://api.stackexchange.com/2.3"
SO_TTL = 24 * 3600


def _year(ts: int | None) -> str:
    if not ts:
        return "?"
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m")


class StackOverflowSearch(Tool):
    name = "stackoverflow_search"
    kind = "web"
    description = (
        "Search StackOverflow for an error message or a how-to question and return the best matching "
        "questions WITH their accepted/top-voted answers (code included). Paste the key part of an error "
        "message as query. Check the answer date: old answers may use outdated APIs."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Error message or question, in English."},
            "tags": {"type": "string", "description": "Optional comma-separated tags, e.g. 'python,pandas'."},
            "max_questions": {"type": "integer", "description": "Questions to return with answers (1-5). Default 3."},
            "site": {"type": "string", "description": "StackExchange site. Default 'stackoverflow' (also: superuser, serverfault, askubuntu, unix…)."},
        },
        "required": ["query"],
    }

    def _params(self, ctx: ToolContext, **extra) -> dict:
        params = {k: v for k, v in extra.items() if v not in (None, "")}
        key = ctx.config.get("web.stackexchange_key", "")
        if key:
            params["key"] = key
        return params

    def _api(self, ctx: ToolContext, path: str, **params) -> dict:
        try:
            data = ctx.web.get_json(API + path, params=self._params(ctx, **params), ttl=SO_TTL)
        except WebError as exc:
            raise ToolError(f"API StackExchange indisponible : {exc}") from exc
        if data.get("error_id"):
            raise ToolError(f"API StackExchange : {data.get('error_message')} ({data.get('error_name')})")
        return data

    def run(self, ctx: ToolContext, query: str, tags: str = "", max_questions: int = 3, site: str = "stackoverflow") -> ToolResult:
        max_questions = max(1, min(max_questions, 5))
        site = site or "stackoverflow"
        tagged = ";".join(t.strip() for t in tags.replace(";", ",").split(",") if t.strip())
        try:
            data = self._api(
                ctx, "/search/advanced",
                q=query, tagged=tagged, site=site, order="desc", sort="relevance",
                answers=1, pagesize=10, filter="withbody",
            )
            items = data.get("items", [])
            if not items and tagged:  # les tags restreignent parfois trop
                data = self._api(ctx, "/search/advanced", q=query, site=site, order="desc",
                                 sort="relevance", answers=1, pagesize=10, filter="withbody")
                items = data.get("items", [])
        except ToolError as exc:
            return self._fallback(ctx, query, site, str(exc))
        if not items:
            return self._fallback(ctx, query, site, "aucun résultat via l'API")

        items = items[:max_questions]
        ids = ";".join(str(q["question_id"]) for q in items)
        answers = self._api(ctx, f"/questions/{ids}/answers", site=site, order="desc", sort="votes",
                            pagesize=50, filter="withbody").get("items", [])
        by_question: dict[int, list[dict]] = {}
        for a in answers:
            by_question.setdefault(a["question_id"], []).append(a)

        limit = int(ctx.config.get("context.max_tool_output_chars", 12000))
        per_answer = max(1200, limit // (max_questions * 2))
        out = [f"StackOverflow — résultats pour « {query} » :"]
        for i, q in enumerate(items, 1):
            title = html.unescape(q.get("title", ""))
            accepted = q.get("accepted_answer_id")
            out.append(
                f"\n## [{i}] {title}\n{q.get('link')}\n"
                f"Score {q.get('score', 0)} · {q.get('answer_count', 0)} réponses · "
                f"tags : {', '.join(q.get('tags', []))} · posée le {_year(q.get('creation_date'))}"
            )
            body = html_fragment_to_markdown(q.get("body", ""))
            if body:
                out.append("### Question (extrait)\n" + truncate_middle(body, 700))
            ans = by_question.get(q["question_id"], [])
            ans.sort(key=lambda a: (a.get("is_accepted", False), a.get("score", 0)), reverse=True)
            chosen = ans[:2] if not accepted else [a for a in ans if a["answer_id"] == accepted][:1] + [
                a for a in ans if a["answer_id"] != accepted and a.get("score", 0) > 0
            ][:1]
            for a in chosen:
                label = "Réponse acceptée" if a.get("is_accepted") else "Réponse"
                out.append(
                    f"### {label} (score {a.get('score', 0)}, {_year(a.get('last_activity_date') or a.get('creation_date'))})\n"
                    + truncate_middle(html_fragment_to_markdown(a.get("body", "")), per_answer)
                )
        quota = data.get("quota_remaining")
        if quota is not None and quota < 50:
            out.append(f"\n(quota API StackExchange restant aujourd'hui : {quota})")
        return ToolResult(truncate_middle("\n".join(out), limit), summary=f"{len(items)} questions")

    def _fallback(self, ctx: ToolContext, query: str, site: str, reason: str) -> ToolResult:
        """Si l'API échoue (quota…), on passe par le moteur de recherche web."""
        known = {"stackoverflow": "stackoverflow.com", "superuser": "superuser.com",
                 "serverfault": "serverfault.com", "askubuntu": "askubuntu.com", "mathoverflow": "mathoverflow.net"}
        domain = known.get(site, f"{site}.stackexchange.com")
        try:
            engine, results = web_search(
                ctx.web, f"{query} site:{domain}",
                engines=list(ctx.config.get("web.engines", ["duckduckgo"])),
                searxng_url=ctx.config.get("web.searxng_url", ""), max_results=6,
            )
        except SearchError as exc:
            raise ToolError(f"StackOverflow indisponible ({reason}) et recherche web impossible : {exc}") from exc
        lines = [f"API StackExchange : {reason}. Résultats via {engine} (lis-les avec fetch_url) :"]
        for i, r in enumerate(results, 1):
            lines.append(f"{i}. {r.title}\n   {r.url}\n   {r.snippet[:200]}")
        return ToolResult("\n".join(lines), summary=f"{len(results)} liens ({engine})")
