"""Documentation et registres de paquets (APIs publiques et gratuites, sans clé).

- package_info : PyPI, npm, crates.io, RubyGems, Go (proxy.golang.org), Packagist ;
- docs_lookup  : documentation officielle hors-ligne de DevDocs (plus de 800 docsets).
"""

from __future__ import annotations

import difflib
import re
from datetime import datetime
from urllib.parse import quote

from bs4 import BeautifulSoup

from ..utils.text import truncate_middle
from ..web.html2md import html_fragment_to_markdown, html_to_markdown
from ..web.http import WebError
from .base import Tool, ToolContext, ToolError, ToolResult

REGISTRY_TTL = 6 * 3600
DEVDOCS_TTL = 7 * 24 * 3600
ECOSYSTEMS = ["pypi", "npm", "crates", "rubygems", "go", "packagist"]
ECOSYSTEM_ALIASES = {
    "python": "pypi", "pip": "pypi", "py": "pypi",
    "node": "npm", "js": "npm", "javascript": "npm", "typescript": "npm", "ts": "npm", "yarn": "npm", "pnpm": "npm",
    "rust": "crates", "cargo": "crates", "crate": "crates", "crates.io": "crates",
    "ruby": "rubygems", "gem": "rubygems", "gems": "rubygems",
    "golang": "go", "php": "packagist", "composer": "packagist",
}


def _semver_key(v: str) -> tuple:
    return tuple(int(x) if x.isdigit() else 0 for x in re.split(r"[.+]", v)[:3])


def _as_markdown_list(text: str) -> str:
    """Met les lignes « clé : valeur » sous forme de liste (lisible en Markdown comme en texte brut)."""
    out, in_readme = [], False
    for i, line in enumerate(text.split("\n")):
        if line.startswith("## "):
            in_readme = True
        if i == 0 or in_readme or not line.strip() or line.startswith("#"):
            out.append(line)
        else:
            out.append("- " + line)
    return "\n".join(out)


def _date(value: str | None) -> str:
    if not value:
        return "?"
    return value[:10]


def _readme_excerpt(text: str | None, limit: int) -> str:
    if not text:
        return ""
    text = text.strip()
    if text.lstrip().startswith("<"):
        _, text = html_to_markdown(text, main_only=False)
    return truncate_middle(text, limit)


# --------------------------------------------------------------------------- registres
def _pypi(ctx: ToolContext, name: str, readme: bool, limit: int) -> str:
    data = ctx.web.get_json(f"https://pypi.org/pypi/{quote(name)}/json", ttl=REGISTRY_TTL)
    info = data["info"]
    releases = []
    for ver, files in (data.get("releases") or {}).items():
        if files:
            releases.append((files[0].get("upload_time", ""), ver, any(f.get("yanked") for f in files)))
    releases.sort(reverse=True)
    urls = info.get("project_urls") or {}
    if info.get("home_page"):
        urls.setdefault("Homepage", info["home_page"])
    lines = [
        f"# {info['name']} {info['version']} (PyPI)",
        info.get("summary") or "",
        f"Licence : {info.get('license_expression') or (info.get('license') or '?')[:80]}",
        f"Python requis : {info.get('requires_python') or 'non précisé'}",
        f"Dernière publication : {_date(releases[0][0]) if releases else '?'}",
        "Versions récentes : " + ", ".join(v + (" (yanked)" if y else "") for _, v, y in releases[:12]),
        "Installation : pip install " + info["name"],
    ]
    if urls:
        lines.append("Liens : " + " | ".join(f"{k}: {v}" for k, v in list(urls.items())[:8]))
    deps = [d for d in (info.get("requires_dist") or []) if "extra ==" not in d]
    if deps:
        lines.append("Dépendances : " + ", ".join(deps[:25]))
    extras = sorted({m.group(1) for d in info.get("requires_dist") or [] for m in [re.search(r'extra == "([^"]+)"', d)] if m})
    if extras:
        lines.append("Extras : " + ", ".join(extras[:20]))
    if readme:
        lines.append("\n## README\n" + _readme_excerpt(info.get("description"), limit))
    return "\n".join(lines)


def _npm(ctx: ToolContext, name: str, readme: bool, limit: int) -> str:
    enc = name.replace("/", "%2F") if name.startswith("@") else quote(name)
    latest = ctx.web.get_json(f"https://registry.npmjs.org/{enc}/latest", ttl=REGISTRY_TTL)
    version = latest.get("version", "?")
    repo = latest.get("repository")
    repo_url = repo.get("url") if isinstance(repo, dict) else repo
    lines = [
        f"# {latest.get('name', name)} {version} (npm)",
        latest.get("description") or "",
        f"Licence : {latest.get('license', '?')}",
        f"Page : {latest.get('homepage') or 'https://www.npmjs.com/package/' + name}",
        f"Dépôt : {repo_url or '?'}",
        "Installation : npm install " + name,
    ]
    if latest.get("engines"):
        lines.append(f"Engines : {latest['engines']}")
    if latest.get("types") or latest.get("typings"):
        lines.append("Types TypeScript inclus : oui")
    for key, label in (("dependencies", "Dépendances"), ("peerDependencies", "Peer dependencies")):
        deps = latest.get(key) or {}
        if deps:
            lines.append(f"{label} : " + ", ".join(f"{k}@{v}" for k, v in list(deps.items())[:25]))
    try:
        abbreviated = ctx.web.get_json(
            f"https://registry.npmjs.org/{enc}",
            headers={"Accept": "application/vnd.npm.install-v1+json"},
            ttl=REGISTRY_TTL,
            max_bytes=8_000_000,
        )
        tags = abbreviated.get("dist-tags") or {}
        if tags:
            lines.append("Dist-tags : " + ", ".join(f"{k}={v}" for k, v in tags.items()))
        versions = list((abbreviated.get("versions") or {}).keys())
        stable = sorted((v for v in versions if "-" not in v), key=_semver_key, reverse=True)
        if stable:
            lines.append("Versions récentes : " + ", ".join(stable[:12]))
    except (WebError, ValueError):
        pass
    if readme:
        try:
            r = ctx.web.get(f"https://cdn.jsdelivr.net/npm/{name}@{version}/README.md", ttl=REGISTRY_TTL)
            if r.ok:
                lines.append("\n## README\n" + _readme_excerpt(r.text, limit))
        except WebError:
            pass
    return "\n".join(lines)


def _crates(ctx: ToolContext, name: str, readme: bool, limit: int) -> str:
    data = ctx.web.get_json(f"https://crates.io/api/v1/crates/{quote(name)}", ttl=REGISTRY_TTL)
    c = data["crate"]
    version = c.get("max_stable_version") or c.get("newest_version")
    versions = [v["num"] for v in data.get("versions", []) if not v.get("yanked")][:12]
    lines = [
        f"# {c['name']} {version} (crates.io)",
        c.get("description") or "",
        f"Documentation : {c.get('documentation') or f'https://docs.rs/{name}'}",
        f"Dépôt : {c.get('repository') or '?'}",
        f"Téléchargements : {c.get('downloads', '?')}",
        f"Mise à jour : {_date(c.get('updated_at'))}",
        "Versions récentes : " + ", ".join(versions),
        f'Cargo.toml : {c["name"]} = "{version}"',
    ]
    if readme:
        try:
            r = ctx.web.get(f"https://crates.io/api/v1/crates/{quote(name)}/{version}/readme", ttl=REGISTRY_TTL)
            if r.ok:
                lines.append("\n## README\n" + _readme_excerpt(r.text, limit))
        except WebError:
            pass
    return "\n".join(lines)


def _rubygems(ctx: ToolContext, name: str, readme: bool, limit: int) -> str:
    g = ctx.web.get_json(f"https://rubygems.org/api/v1/gems/{quote(name)}.json", ttl=REGISTRY_TTL)
    deps = g.get("dependencies", {}).get("runtime", [])
    return "\n".join([
        f"# {g['name']} {g.get('version')} (RubyGems)",
        g.get("info") or "",
        f"Licences : {', '.join(g.get('licenses') or []) or '?'}",
        f"Documentation : {g.get('documentation_uri') or 'https://www.rubydoc.info/gems/' + name}",
        f"Code source : {g.get('source_code_uri') or g.get('homepage_uri') or '?'}",
        f"Publié le : {_date(g.get('version_created_at'))}",
        "Dépendances : " + (", ".join(f"{d['name']} {d['requirements']}" for d in deps) or "aucune"),
        f"Gemfile : gem '{g['name']}', '~> {g.get('version')}'",
    ])


def _go_escape(module: str) -> str:
    return "".join("!" + ch.lower() if ch.isupper() else ch for ch in module)


def _go(ctx: ToolContext, name: str, readme: bool, limit: int) -> str:
    latest = ctx.web.get_json(f"https://proxy.golang.org/{_go_escape(name)}/@latest", ttl=REGISTRY_TTL)
    lines = [
        f"# {name} {latest.get('Version')} (Go module)",
        f"Publié le : {_date(latest.get('Time'))}",
        f"Documentation : https://pkg.go.dev/{name}",
        f"Installation : go get {name}@{latest.get('Version')}",
    ]
    if readme:
        try:
            r = ctx.web.get(f"https://pkg.go.dev/{name}", ttl=REGISTRY_TTL)
            if r.ok:
                soup = BeautifulSoup(r.text, "html.parser")
                doc = soup.select_one(".Documentation-overview") or soup.select_one(".UnitReadme-content")
                if doc:
                    lines.append("\n## Aperçu\n" + truncate_middle(html_fragment_to_markdown(str(doc), r.url), limit))
        except WebError:
            pass
    return "\n".join(lines)


def _packagist(ctx: ToolContext, name: str, readme: bool, limit: int) -> str:
    if "/" not in name:
        raise ToolError("Les paquets Packagist s'écrivent « vendeur/paquet » (ex. laravel/framework).")
    data = ctx.web.get_json(f"https://repo.packagist.org/p2/{name.lower()}.json", ttl=REGISTRY_TTL)
    versions = data.get("packages", {}).get(name.lower()) or []
    if not versions:
        raise ToolError(f"Paquet introuvable : {name}")
    v = versions[0]
    stable = [x["version"] for x in versions if not re.search(r"(dev|alpha|beta|rc)", x.get("version", ""), re.I)][:12]
    return "\n".join([
        f"# {name} {v.get('version')} (Packagist)",
        v.get("description") or "",
        f"Licence : {', '.join(v.get('license') or []) or '?'}",
        f"Page : {v.get('homepage') or 'https://packagist.org/packages/' + name}",
        "PHP / dépendances : " + ", ".join(f"{k} {val}" for k, val in (v.get("require") or {}).items()),
        "Versions récentes : " + ", ".join(stable),
        f"Installation : composer require {name}",
    ])


HANDLERS = {"pypi": _pypi, "npm": _npm, "crates": _crates, "rubygems": _rubygems, "go": _go, "packagist": _packagist}


class PackageInfo(Tool):
    name = "package_info"
    kind = "web"
    description = (
        "Get up-to-date information about a library from its package registry: latest version, release "
        "dates, dependencies, links to docs/repo and (optionally) the README. Use it before adding a "
        "dependency or when unsure about a library's current API/version. Ecosystems: "
        + ", ".join(ECOSYSTEMS) + "."
    )
    parameters = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Package name, e.g. 'requests', 'react', 'serde', 'github.com/gin-gonic/gin'."},
            "ecosystem": {"type": "string", "enum": ECOSYSTEMS, "description": "Package registry. Default pypi."},
            "readme": {"type": "boolean", "description": "Include the README (usage examples). Default true."},
        },
        "required": ["name"],
    }

    def run(self, ctx: ToolContext, name: str, ecosystem: str = "pypi", readme: bool = True) -> ToolResult:
        eco = ECOSYSTEM_ALIASES.get(ecosystem.lower(), ecosystem.lower())
        if eco not in HANDLERS:
            raise ToolError(f"Écosystème inconnu : {ecosystem}. Choix : {', '.join(ECOSYSTEMS)}")
        limit = int(ctx.config.get("context.max_tool_output_chars", 12000)) // 2
        try:
            text = HANDLERS[eco](ctx, name.strip(), readme, limit)
        except WebError as exc:
            msg = str(exc)
            if "404" in msg:
                raise ToolError(f"Paquet « {name} » introuvable sur {eco}.") from exc
            raise ToolError(msg) from exc
        except (KeyError, TypeError) as exc:
            raise ToolError(f"Réponse inattendue du registre {eco} : {exc}") from exc
        return ToolResult(_as_markdown_list(text), summary=f"{eco}:{name}")


# --------------------------------------------------------------------------- DevDocs
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _version_key(doc: dict) -> tuple:
    nums = re.findall(r"\d+", doc.get("version") or doc.get("release") or "")
    return tuple(int(n) for n in nums) or (0,)


def resolve_docset(docs: list[dict], library: str) -> dict | None:
    lib = library.strip().lower()
    for d in docs:  # slug exact, ex. "python~3.12"
        if d["slug"] == lib:
            return d
    want = _norm(lib.split("~")[0])
    candidates = [
        d for d in docs
        if _norm(d["slug"].split("~")[0]) == want or _norm(d["name"]) == want or _norm(d.get("alias") or "") == want
    ]
    if not candidates:
        candidates = [d for d in docs if _norm(d["name"]).startswith(want) or _norm(d["slug"]).startswith(want)]
    if not candidates:
        return None
    return max(candidates, key=_version_key)


def rank_entries(entries: list[dict], query: str, k: int = 10) -> list[dict]:
    q = query.strip().lower()
    qn = _norm(q)
    q_tokens = [t for t in re.split(r"[\s.:#/()\-_]+", q) if t]

    def score(e: dict) -> float:
        name = e["name"].lower()
        nn = _norm(name)
        s = 0.0
        if nn == qn:
            s += 100
        elif nn.startswith(qn) or nn.endswith(qn):
            s += 60
        elif qn and qn in nn:
            s += 40
        tokens = set(re.split(r"[\s.:#/()\-_]+", name))
        s += 10 * sum(1 for t in q_tokens if t in tokens)
        s += 5 * sum(1 for t in q_tokens if t in name)
        s += 20 * difflib.SequenceMatcher(None, qn, nn).ratio()
        return s - len(name) * 0.05

    return sorted(entries, key=score, reverse=True)[:k]


def extract_section(html: str, anchor: str) -> str:
    """Extrait la section d'une page DevDocs correspondant à une ancre."""
    soup = BeautifulSoup(html, "html.parser")
    el = soup.find(id=anchor) if anchor else None
    if el is None:
        return html
    if el.name == "dt" and el.parent is not None and el.parent.name == "dl":
        return str(el.parent)
    if el.name and re.fullmatch(r"h[1-6]", el.name):
        level = int(el.name[1])
        parts = [str(el)]
        for sib in el.find_next_siblings():
            if sib.name and re.fullmatch(r"h[1-6]", sib.name) and int(sib.name[1]) <= level:
                break
            parts.append(str(sib))
        return "".join(parts)
    if el.name == "section" or el.name == "div":
        return str(el)
    parent = el.find_parent(["section", "dl", "div"])
    return str(parent or el)


class DocsLookup(Tool):
    name = "docs_lookup"
    kind = "web"
    description = (
        "Look up OFFICIAL documentation via DevDocs (800+ docsets: python, javascript, dom, node, react, "
        "vue, angular, django, flask, numpy, pandas, rust, go, typescript, css, html, postgresql, "
        "docker, git, bash, c, cpp, …). Give the library and the symbol/topic, e.g. "
        "library='python' query='asyncio.gather'. Use version slugs like 'python~3.12' if needed. "
        "If the library is not on DevDocs, use web_search + fetch_url instead."
    )
    parameters = {
        "type": "object",
        "properties": {
            "library": {"type": "string", "description": "Docset name or slug, e.g. 'python', 'react', 'node', 'rust'."},
            "query": {"type": "string", "description": "Symbol or topic, e.g. 'useEffect', 'Array.prototype.flatMap'."},
        },
        "required": ["library", "query"],
    }

    def run(self, ctx: ToolContext, library: str, query: str) -> ToolResult:
        try:
            docs = ctx.web.get_json("https://devdocs.io/docs.json", ttl=DEVDOCS_TTL, max_bytes=10_000_000)
        except WebError as exc:
            raise ToolError(f"DevDocs indisponible : {exc}") from exc
        doc = resolve_docset(docs, library)
        if doc is None:
            names = difflib.get_close_matches(library.lower(), sorted({d["slug"].split("~")[0] for d in docs}), n=5)
            raise ToolError(
                f"« {library} » n'est pas sur DevDocs."
                + (f" Proches : {', '.join(names)}." if names else "")
                + " Utilise web_search + fetch_url pour sa documentation."
            )
        slug = doc["slug"]
        try:
            index = ctx.web.get_json(
                f"https://documents.devdocs.io/{slug}/index.json", ttl=DEVDOCS_TTL, max_bytes=20_000_000
            )
        except WebError as exc:
            raise ToolError(f"Index DevDocs introuvable pour {slug} : {exc}") from exc
        entries = index.get("entries", [])
        if not entries:
            raise ToolError(f"Index vide pour {slug}.")
        ranked = rank_entries(entries, query, k=10)
        best = ranked[0]
        path, _, anchor = best["path"].partition("#")
        try:
            page = ctx.web.get(f"https://documents.devdocs.io/{slug}/{path}.html", ttl=DEVDOCS_TTL)
        except WebError as exc:
            raise ToolError(str(exc)) from exc
        if not page.ok:
            raise ToolError(f"Page DevDocs introuvable ({page.status}) : {slug}/{path}")
        section = extract_section(page.text, anchor)
        base = doc.get("links", {}).get("home", "")
        md = html_fragment_to_markdown(section, base)
        limit = int(ctx.config.get("context.max_tool_output_chars", 12000))
        md = truncate_middle(md, limit - 1500)
        version = doc.get("release") or doc.get("version") or ""
        others = "\n".join(f"- {e['name']} ({e.get('type', '')})" for e in ranked[1:8])
        text = (
            f"# {best['name']} — {doc['name']} {version} (DevDocs : {slug})\n"
            f"Source : https://devdocs.io/{slug}/{best['path']}\n\n{md}\n\n"
            f"## Autres entrées proches\n{others}"
        )
        return ToolResult(text, summary=f"{slug}: {best['name']}")
