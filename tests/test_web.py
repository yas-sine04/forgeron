import json

import httpx
import pytest

from forgeron.config import Config
from forgeron.tools.base import ToolError
from forgeron.tools.docs import DocsLookup, PackageInfo, extract_section, rank_entries, resolve_docset
from forgeron.tools.stackoverflow import StackOverflowSearch
from forgeron.tools.web_tools import CodeSearch, FetchUrl, WebSearch, normalize_url
from forgeron.web.html2md import html_to_markdown
from forgeron.web.search import SearchError, search_duckduckgo, web_search
from forgeron.web.http import WebClient

from .conftest import make_ctx

DDG_HTML = """
<html><body>
<div class="result results_links result--ad"><a class="result__a" href="https://duckduckgo.com/y.js?ad_domain=x">Pub</a></div>
<div class="result results_links web-result">
  <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.python.org%2F3%2Flibrary%2Fasyncio.html&rut=x">asyncio — Python docs</a>
  <a class="result__snippet">Asynchronous I/O library.</a>
</div>
<div class="result results_links web-result">
  <a class="result__a" href="https://realpython.com/async-io-python/">Async IO in Python</a>
  <div class="result__snippet">A walkthrough.</div>
</div>
</body></html>
"""


def ddg_handler(request: httpx.Request) -> httpx.Response:
    assert request.method == "POST"
    return httpx.Response(200, text=DDG_HTML, headers={"content-type": "text/html"})


def test_duckduckgo_parsing_skips_ads_and_decodes_redirects():
    web = WebClient(transport=httpx.MockTransport(ddg_handler), cache_path=None)
    results = search_duckduckgo(web, "asyncio")
    assert [r.url for r in results] == ["https://docs.python.org/3/library/asyncio.html", "https://realpython.com/async-io-python/"]
    assert results[0].snippet == "Asynchronous I/O library."


def test_web_search_falls_back_to_next_engine(monkeypatch):
    monkeypatch.setattr("forgeron.web.search.time.sleep", lambda s: None)

    def handler(request):
        if "searx" in request.url.host:
            return httpx.Response(200, json={"results": [{"title": "T", "url": "https://x.org", "content": "c"}]})
        return httpx.Response(202, text="<html>anomaly</html>")

    web = WebClient(transport=httpx.MockTransport(handler), cache_path=None, max_retries=0)
    engine, results = web_search(web, "q", ["duckduckgo", "searxng"], searxng_url="http://searx.local")
    assert engine == "searxng" and results[0].url == "https://x.org"
    with pytest.raises(SearchError):
        web_search(web, "q", ["duckduckgo"])


def test_web_search_tool_output(workspace):
    ctx = make_ctx(workspace, Config({"web": {"engines": ["duckduckgo"]}}), ddg_handler)
    res = WebSearch().run(ctx, query="asyncio")
    assert "1. asyncio — Python docs" in res.content and "via duckduckgo" in res.content


PAGE = """<html><head><title>Guide</title></head><body>
<nav class="navbar"><a href="/">Accueil</a> menu menu</nav>
<div class="sidebar">liens partout</div>
<main>
<h1>Installation</h1>
<p>Installez avec <code>pip install demo</code>. Voir <a href="/docs/api">l'API</a>.</p>
<pre><code class="language-python">import demo
demo.run()</code></pre>
<h2>Options</h2>
<ul><li>rapide</li><li>simple<ul><li>imbriqué</li></ul></li></ul>
<table><tr><th>nom</th><th>défaut</th></tr><tr><td>debug</td><td>False</td></tr></table>
<script>alert('x')</script>
</main>
<footer>© 2026</footer>
</body></html>"""


def test_html_to_markdown_main_content():
    title, md = html_to_markdown(PAGE, base_url="https://demo.dev/guide/")
    assert title == "Guide"
    assert "# Installation" in md and "## Options" in md
    assert "`pip install demo`" in md
    assert "[l'API](https://demo.dev/docs/api)" in md
    assert "```python\nimport demo\ndemo.run()\n```" in md
    assert "- rapide" in md and "  - imbriqué" in md
    assert "| nom | défaut |" in md and "| debug | False |" in md
    for noise in ("Accueil", "liens partout", "alert", "© 2026"):
        assert noise not in md


def test_fetch_url_pagination_and_query(workspace):
    long_page = "<html><body><main>" + "".join(
        f"<h2>Section {i}</h2><p>{'texte ' * 80}{'websocket reconnexion' if i == 7 else ''}</p>" for i in range(20)
    ) + "</main></body></html>"

    def handler(request):
        return httpx.Response(200, text=long_page, headers={"content-type": "text/html; charset=utf-8"})

    ctx = make_ctx(workspace, Config({"context": {"max_tool_output_chars": 3000}}), handler)
    res = FetchUrl().run(ctx, url="example.com/doc")
    assert "start=3000" in res.content and "URL : https://example.com/doc" in res.content
    res = FetchUrl().run(ctx, url="https://example.com/doc", query="websocket reconnexion")
    assert "Section 7" in res.content and "websocket reconnexion" in res.content


def test_normalize_github_blob():
    assert normalize_url("https://github.com/o/r/blob/main/src/a.py") == "https://raw.githubusercontent.com/o/r/main/src/a.py"


def test_stackoverflow_search(workspace):
    def handler(request):
        path = request.url.path
        if path.endswith("/search/advanced"):
            assert request.url.params["tagged"] == "python"
            return httpx.Response(200, json={"items": [{
                "question_id": 11, "title": "Why &quot;None&quot;?", "link": "https://stackoverflow.com/q/11",
                "score": 42, "answer_count": 2, "accepted_answer_id": 22, "tags": ["python"],
                "creation_date": 1600000000, "body": "<p>Mon code renvoie None</p>"}], "quota_remaining": 250})
        if "/answers" in path:
            return httpx.Response(200, json={"items": [
                {"answer_id": 23, "question_id": 11, "score": 50, "is_accepted": False, "body": "<p>Autre</p>"},
                {"answer_id": 22, "question_id": 11, "score": 10, "is_accepted": True,
                 "body": "<p>Utilise <code>return</code> :</p><pre><code>def f():\n    return 1</code></pre>"}]})
        return httpx.Response(404)

    ctx = make_ctx(workspace, Config(), handler)
    res = StackOverflowSearch().run(ctx, query="returns None", tags="python")
    assert 'Why "None"?' in res.content
    assert "Réponse acceptée (score 10" in res.content
    assert "def f():\n    return 1" in res.content
    assert res.content.index("Réponse acceptée") < res.content.index("Autre")


def test_stackoverflow_falls_back_to_web_search(workspace):
    def handler(request):
        if "stackexchange" in request.url.host:
            return httpx.Response(400, json={"error_id": 502, "error_name": "throttle_violation", "error_message": "too many"})
        return httpx.Response(200, text=DDG_HTML, headers={"content-type": "text/html"})

    ctx = make_ctx(workspace, Config({"web": {"engines": ["duckduckgo"]}}), handler)
    res = StackOverflowSearch().run(ctx, query="x")
    assert "API StackExchange" in res.content and "fetch_url" in res.content


DOCS = [
    {"name": "Python", "slug": "python~3.11", "version": "3.11", "links": {}},
    {"name": "Python", "slug": "python~3.13", "version": "3.13", "links": {"home": "https://docs.python.org/"}},
    {"name": "React", "slug": "react", "version": "", "links": {}},
    {"name": "Node.js", "slug": "node", "version": "", "alias": "node", "links": {}},
]


def test_resolve_docset_prefers_latest_and_exact_slug():
    assert resolve_docset(DOCS, "python")["slug"] == "python~3.13"
    assert resolve_docset(DOCS, "python~3.11")["slug"] == "python~3.11"
    assert resolve_docset(DOCS, "nodejs")["slug"] == "node"
    assert resolve_docset(DOCS, "cobol") is None


def test_rank_entries():
    entries = [{"name": n, "path": n} for n in ["curses.textpad.Textbox.gather()", "asyncio.gather()", "asyncio.Task", "gettext"]]
    assert rank_entries(entries, "asyncio.gather")[0]["name"] == "asyncio.gather()"
    assert rank_entries(entries, "gather")[0]["name"] == "asyncio.gather()"


def test_extract_section_dt_and_heading():
    html = '<h2 id="a">A</h2><p>texte A</p><dl><dt id="f">f(x)</dt><dd>doc f</dd></dl><h2 id="b">B</h2><p>texte B</p>'
    assert "doc f" in extract_section(html, "f") and "texte A" not in extract_section(html, "f")
    sec = extract_section(html, "a")
    assert "texte A" in sec and "texte B" not in sec


def test_docs_lookup_tool(workspace):
    def handler(request):
        url = str(request.url)
        if url == "https://devdocs.io/docs.json":
            return httpx.Response(200, json=DOCS)
        if url.endswith("python~3.13/index.json"):
            return httpx.Response(200, json={"entries": [
                {"name": "asyncio.gather()", "path": "library/asyncio-task#asyncio.gather", "type": "Asyncio"},
                {"name": "asyncio.sleep()", "path": "library/asyncio-task#asyncio.sleep", "type": "Asyncio"}]})
        if url.endswith("python~3.13/library/asyncio-task.html"):
            return httpx.Response(200, text='<dl><dt id="asyncio.gather">asyncio.gather(*aws)</dt><dd><p>Run concurrently.</p></dd></dl>'
                                            '<dl><dt id="asyncio.sleep">asyncio.sleep(d)</dt><dd>Sleep.</dd></dl>')
        return httpx.Response(404)

    ctx = make_ctx(workspace, Config(), handler)
    res = DocsLookup().run(ctx, library="Python", query="gather")
    assert "asyncio.gather(*aws)" in res.content and "Run concurrently." in res.content
    assert "Sleep." not in res.content.split("## Autres")[0]
    with pytest.raises(ToolError, match="pas sur DevDocs"):
        DocsLookup().run(ctx, library="cobol", query="x")


def test_package_info_pypi(workspace):
    def handler(request):
        if request.url.path == "/pypi/demo/json":
            return httpx.Response(200, json={
                "info": {"name": "demo", "version": "2.1.0", "summary": "Démo", "license": "MIT",
                         "requires_python": ">=3.9", "project_urls": {"Docs": "https://demo.dev"},
                         "requires_dist": ["httpx>=0.27", 'rich; extra == "cli"'], "description": "# Demo\nUsage..."},
                "releases": {"2.0.0": [{"upload_time": "2025-01-01T00:00:00"}],
                             "2.1.0": [{"upload_time": "2026-03-01T00:00:00"}], "0.1": []}})
        return httpx.Response(404, text="not found")

    ctx = make_ctx(workspace, Config(), handler)
    res = PackageInfo().run(ctx, name="demo")
    assert "# demo 2.1.0 (PyPI)" in res.content
    assert "Versions récentes : 2.1.0, 2.0.0" in res.content
    assert "Dépendances : httpx>=0.27" in res.content and "Extras : cli" in res.content
    assert "## README" in res.content
    with pytest.raises(ToolError, match="introuvable"):
        PackageInfo().run(ctx, name="absent")
    with pytest.raises(ToolError, match="Écosystème inconnu"):
        PackageInfo().run(ctx, name="x", ecosystem="cobol")


def test_code_search_parses_sse(workspace):
    matches = [{"type": "content", "repository": "github.com/a/b", "path": "x.py", "repoStars": 10, "language": "Python",
                "chunkMatches": [{"content": "async with asyncio.TaskGroup() as tg:\n", "contentStart": {"line": 41}}]}]
    body = "event: progress\ndata: {}\n\nevent: matches\ndata: " + json.dumps(matches) + "\n\nevent: done\ndata: {}\n\n"

    def handler(request):
        assert "lang:python" in request.url.params["q"]
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    ctx = make_ctx(workspace, Config(), handler)
    res = CodeSearch().run(ctx, query="asyncio.TaskGroup", language="python")
    assert "github.com/a/b — x.py" in res.content and "#L42" in res.content and "TaskGroup() as tg" in res.content


def test_web_client_cache_only_stores_200(tmp_path):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(202 if len(calls) == 1 else 200, text=f"r{len(calls)}")

    web = WebClient(transport=httpx.MockTransport(handler), cache_path=tmp_path / "c.sqlite", max_retries=0)
    assert web.get("https://x.org/a").text == "r1"
    assert web.get("https://x.org/a").text == "r2"
    assert web.get("https://x.org/a").text == "r2" and web.get("https://x.org/a").from_cache
    assert len(calls) == 2
