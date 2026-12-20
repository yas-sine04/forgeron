"""Moteurs de recherche gratuits, sans clé d'API.

- SearXNG (méta-moteur open source, auto-hébergeable) : le plus fiable si vous en avez une instance ;
- DuckDuckGo (version HTML) et DuckDuckGo Lite : utilisables sans rien installer.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from urllib.parse import parse_qs, unquote, urlparse

from bs4 import BeautifulSoup

from .http import WebClient, WebError

SEARCH_TTL = 12 * 3600
DDG_HEADERS = {
    # DuckDuckGo bloque plus volontiers les faux navigateurs complets que les UA simples.
    "User-Agent": "Mozilla/5.0",
    "Referer": "https://duckduckgo.com/",
    "Content-Type": "application/x-www-form-urlencoded",
}


class SearchError(RuntimeError):
    pass


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str = ""


def _clean_ddg_url(href: str) -> str:
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if parsed.netloc.endswith("duckduckgo.com") and parsed.path.startswith("/l/"):
        target = parse_qs(parsed.query).get("uddg")
        if target:
            return unquote(target[0])
    return href


def _is_ad(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.netloc.endswith("duckduckgo.com") and ("/y.js" in parsed.path or "ad_domain" in parsed.query)


def search_duckduckgo(web: WebClient, query: str, max_results: int = 8) -> list[SearchResult]:
    r = web.post(
        "https://html.duckduckgo.com/html/",
        data={"q": query, "kl": "wt-wt"},
        headers=DDG_HEADERS,
        ttl=SEARCH_TTL,
        min_interval=1.0,
    )
    soup = BeautifulSoup(r.text, "html.parser")
    results: list[SearchResult] = []
    for res in soup.select("div.result"):
        classes = res.get("class") or []
        if "result--ad" in classes:
            continue
        a = res.select_one("a.result__a")
        if not a or not a.get("href"):
            continue
        url = _clean_ddg_url(a["href"])
        if _is_ad(url):
            continue
        snippet_el = res.select_one(".result__snippet")
        results.append(
            SearchResult(
                title=a.get_text(" ", strip=True),
                url=url,
                snippet=snippet_el.get_text(" ", strip=True) if snippet_el else "",
            )
        )
        if len(results) >= max_results:
            break
    if not results:
        if r.status == 202 or "anomaly" in r.text.lower() or "captcha" in r.text.lower():
            raise SearchError("DuckDuckGo a temporairement bloqué la requête (protection anti-robots)")
        if "no-results" in r.text or "No results" in r.text:
            return []
        raise SearchError(f"DuckDuckGo : réponse inattendue (HTTP {r.status})")
    return results


def search_duckduckgo_lite(web: WebClient, query: str, max_results: int = 8) -> list[SearchResult]:
    r = web.post(
        "https://lite.duckduckgo.com/lite/",
        data={"q": query, "kl": "wt-wt"},
        headers=DDG_HEADERS,
        ttl=SEARCH_TTL,
        min_interval=1.0,
    )
    soup = BeautifulSoup(r.text, "html.parser")
    links = soup.select("a.result-link")
    snippets = soup.select("td.result-snippet")
    results: list[SearchResult] = []
    for i, a in enumerate(links):
        url = _clean_ddg_url(a.get("href", ""))
        if not url or _is_ad(url):
            continue
        snippet = snippets[i].get_text(" ", strip=True) if i < len(snippets) else ""
        results.append(SearchResult(a.get_text(" ", strip=True), url, snippet))
        if len(results) >= max_results:
            break
    if not results and (r.status == 202 or "anomaly" in r.text.lower()):
        raise SearchError("DuckDuckGo Lite a temporairement bloqué la requête")
    return results


def search_searxng(web: WebClient, base_url: str, query: str, max_results: int = 8) -> list[SearchResult]:
    if not base_url:
        raise SearchError("searxng_url non configurée")
    r = web.get(
        base_url.rstrip("/") + "/search",
        params={"q": query, "format": "json", "safesearch": 0},
        ttl=SEARCH_TTL,
    )
    if r.status == 403:
        raise SearchError("SearXNG refuse le format JSON : ajoutez 'json' dans search.formats de settings.yml")
    if not r.ok:
        raise SearchError(f"SearXNG : HTTP {r.status}")
    data = r.json()
    return [
        SearchResult(item.get("title", ""), item.get("url", ""), item.get("content", "") or "")
        for item in data.get("results", [])[:max_results]
        if item.get("url")
    ]


def web_search(
    web: WebClient,
    query: str,
    engines: list[str],
    searxng_url: str = "",
    max_results: int = 8,
) -> tuple[str, list[SearchResult]]:
    """Essaie les moteurs dans l'ordre et renvoie (moteur utilisé, résultats)."""
    errors: list[str] = []
    for engine in engines:
        try:
            if engine == "searxng":
                if not searxng_url:
                    continue
                results = search_searxng(web, searxng_url, query, max_results)
            elif engine == "duckduckgo":
                try:
                    results = search_duckduckgo(web, query, max_results)
                except SearchError:
                    time.sleep(2.0)  # blocage anti-robots souvent passager
                    results = search_duckduckgo(web, query, max_results)
            elif engine == "duckduckgo_lite":
                results = search_duckduckgo_lite(web, query, max_results)
            else:
                errors.append(f"{engine}: moteur inconnu")
                continue
        except (SearchError, WebError, ValueError) as exc:
            errors.append(f"{engine}: {exc}")
            continue
        if results:
            return engine, results
        errors.append(f"{engine}: aucun résultat")
    raise SearchError("Recherche web impossible — " + " ; ".join(errors or ["aucun moteur disponible"]))
