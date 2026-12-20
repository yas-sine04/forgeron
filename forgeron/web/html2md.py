"""Conversion HTML -> Markdown compact, pensée pour être lue par un LLM.

- extrait le contenu principal (main/article/…) et supprime la navigation, les pubs, etc. ;
- conserve les blocs de code avec leur langage ;
- garde les liens (utiles pour naviguer dans une documentation), en URL absolue.
"""

from __future__ import annotations

import re
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

DROP_TAGS = [
    "script", "style", "noscript", "svg", "iframe", "form", "button", "input", "select",
    "textarea", "canvas", "template", "link", "meta", "object", "embed", "dialog",
]
CHROME_TAGS = ["nav", "footer", "aside"]
NOISE_RE = re.compile(
    r"(^|[\s_-])(nav|navbar|navigation|menu|sidebar|sphinxsidebar|footer|cookie|consent|banner|breadcrumbs?|"
    r"advert|ads|social|share|newsletter|popup|modal|skip-link|headerlink|related-posts|edit-page|"
    r"announcement|feedback|toc-drawer|site-header)($|[\s_-])",
    re.I,
)
MAIN_SELECTORS = [
    "main", "article", "[role=main]", "#content", "#main-content", "#main", ".main-content",
    ".content", ".document", ".markdown-body", ".rst-content", ".post-text", ".s-prose",
    ".devsite-article-body", "#readme", ".body",
]
LANG_RE = re.compile(r"(?:language|lang|highlight-source|highlight)-([\w+#.-]+)")
HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
BLOCKS = {
    "p", "div", "section", "header", "main", "article", "figure", "figcaption", "details",
    "summary", "center", "address", "body", "html", "dl",
}


def _is_hidden(tag: Tag) -> bool:
    if tag.attrs is None:
        return False
    if tag.has_attr("hidden") or tag.get("aria-hidden") == "true":
        return True
    style = (tag.get("style") or "").replace(" ", "").lower()
    return "display:none" in style or "visibility:hidden" in style


def _attr_text(tag: Tag) -> str:
    classes = tag.get("class") or []
    if isinstance(classes, str):
        classes = [classes]
    return " ".join(classes) + " " + str(tag.get("id") or "")


def _select_main(soup: BeautifulSoup) -> Tag:
    body = soup.body or soup
    body_len = len(body.get_text(" ", strip=True)) or 1
    best, best_len = None, 0
    for sel in MAIN_SELECTORS:
        for cand in soup.select(sel):
            n = len(cand.get_text(" ", strip=True))
            if n > best_len:
                best, best_len = cand, n
    if best is not None and best_len >= 0.25 * body_len:
        return best
    return body


class _Converter:
    def __init__(self, base_url: str = "", keep_links: bool = True):
        self.base_url = base_url
        self.keep_links = keep_links

    def convert(self, node) -> str:
        if isinstance(node, Comment):
            return ""
        if isinstance(node, NavigableString):
            return re.sub(r"\s+", " ", str(node))
        if not isinstance(node, Tag):
            return ""
        name = node.name
        if name in HEADINGS:
            text = self.inline(node)
            return f"\n\n{'#' * HEADINGS[name]} {text}\n\n" if text else ""
        if name == "pre":
            return self._pre(node)
        if name == "code":
            text = node.get_text()
            if not text.strip():
                return ""
            fence = "``" if "`" in text else "`"
            return f"{fence}{text}{fence}"
        if name == "br":
            return "\n"
        if name == "hr":
            return "\n\n---\n\n"
        if name == "a":
            return self._link(node)
        if name == "img":
            alt = (node.get("alt") or "").strip()
            return f"[image: {alt}]" if alt else ""
        if name in ("ul", "ol"):
            return self._list(node, ordered=name == "ol")
        if name == "table":
            return self._table(node)
        if name == "blockquote":
            inner = self.children(node).strip()
            return "\n\n" + "\n".join("> " + line for line in inner.splitlines()) + "\n\n"
        if name in ("strong", "b"):
            inner = self.children(node).strip()
            return f"**{inner}**" if inner else ""
        if name in ("em", "i"):
            inner = self.children(node).strip()
            return f"*{inner}*" if inner else ""
        if name == "dt":
            text = self.inline(node)
            if not text:
                return ""
            if len(text) < 200 and "`" not in text:
                return f"\n\n`{text}`\n\n"
            return f"\n\n**{text}**\n\n"
        if name == "dd":
            return "\n\n" + self.children(node).strip() + "\n\n"
        if name in BLOCKS or name == "li":
            return "\n\n" + self.children(node) + "\n\n"
        return self.children(node)

    def children(self, node: Tag) -> str:
        return "".join(self.convert(child) for child in node.children)

    def inline(self, node: Tag) -> str:
        return re.sub(r"\s+", " ", self.children(node)).strip()

    def _pre(self, node: Tag) -> str:
        code = node.get_text()
        lang = ""
        candidates = [node] + node.find_all("code", limit=1) + ([node.parent] if node.parent else [])
        for el in candidates:
            m = LANG_RE.search(_attr_text(el))
            if m:
                lang = m.group(1).lower()
                if lang in ("default", "none", "text", "plaintext"):
                    lang = ""
                break
        code = code.strip("\n")
        if not code.strip():
            return ""
        return f"\n\n```{lang}\n{code}\n```\n\n"

    def _link(self, node: Tag) -> str:
        text = self.inline(node)
        href = (node.get("href") or "").strip()
        if not text:
            return ""
        if not self.keep_links or not href or href.startswith(("#", "javascript:", "mailto:")):
            return text
        url = urljoin(self.base_url, href) if self.base_url else href
        if not url.startswith("http"):
            return text
        return f"[{text}]({url})"

    def _list(self, node: Tag, ordered: bool) -> str:
        items = []
        try:
            idx = int(node.get("start", 1))
        except (TypeError, ValueError):
            idx = 1
        for li in node.find_all("li", recursive=False):
            content = self.children(li).strip()
            content = re.sub(r"\n{3,}", "\n\n", content)
            if not content:
                continue
            marker = f"{idx}. " if ordered else "- "
            lines = content.split("\n")
            rest = ["  " + line if line.strip() else "" for line in lines[1:]]
            items.append("\n".join([marker + lines[0]] + rest))
            idx += 1
        return "\n\n" + "\n".join(items) + "\n\n" if items else ""

    def _table(self, node: Tag) -> str:
        rows: list[list[str]] = []
        for tr in node.find_all("tr"):
            cells = [self.inline(c).replace("|", "\\|") for c in tr.find_all(["th", "td"], recursive=False)]
            if any(cells):
                rows.append(cells)
        if not rows:
            return ""
        width = max(len(r) for r in rows)
        if width == 1:  # tableau de mise en page : on le rend comme du texte
            return "\n\n" + "\n".join(r[0] for r in rows) + "\n\n"
        rows = [r + [""] * (width - len(r)) for r in rows]
        out = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
        out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
        return "\n\n" + "\n".join(out) + "\n\n"


def _cleanup(md: str) -> str:
    out: list[str] = []
    in_fence = False
    for line in md.split("\n"):
        if line.strip().startswith("```"):
            in_fence = not in_fence
            out.append(line.strip() if not line.startswith("  ") else line.rstrip())
            continue
        if in_fence:
            out.append(line.rstrip())
            continue
        line = line.rstrip()
        m = re.match(r"^(\s*)([-*] |\d+\. |> )", line)
        if m:
            indent = m.group(1)
            line = indent + re.sub(r" {2,}", " ", line[len(indent):])
        else:
            line = re.sub(r" {2,}", " ", line.strip())
        out.append(line)
    text = "\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def html_to_markdown(html: str, base_url: str = "", keep_links: bool = True, main_only: bool = True) -> tuple[str, str]:
    """Renvoie (titre, markdown)."""
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    for tag in soup.find_all(DROP_TAGS):
        tag.decompose()
    for tag in soup.find_all(True):
        if getattr(tag, "decomposed", False) or tag.attrs is None:
            continue
        if _is_hidden(tag):
            tag.decompose()
    root: Tag = _select_main(soup) if main_only else (soup.body or soup)
    if main_only:
        for tag in root.find_all(CHROME_TAGS):
            if not getattr(tag, "decomposed", False) and tag.find("pre") is None:
                tag.decompose()
        for tag in root.find_all(True):
            if getattr(tag, "decomposed", False) or tag.attrs is None or tag is root:
                continue
            if NOISE_RE.search(_attr_text(tag)) and tag.find("pre") is None:
                tag.decompose()
    md = _Converter(base_url, keep_links).convert(root)
    return title, _cleanup(md)


def html_fragment_to_markdown(html: str, base_url: str = "") -> str:
    """Convertit un fragment (ex. corps d'une réponse StackOverflow) sans recherche de contenu principal."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all(DROP_TAGS):
        tag.decompose()
    return _cleanup(_Converter(base_url).convert(soup))
