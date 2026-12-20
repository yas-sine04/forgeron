"""Petits utilitaires texte : troncature, tokenisation pour la recherche, estimation de tokens."""

from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\x00-\x7F\W]+", re.UNICODE)
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "and", "or", "is", "it", "for", "on", "with", "as", "by",
    "be", "this", "that", "how", "do", "does", "what", "le", "la", "les", "de", "des", "du", "un",
    "une", "et", "en", "est", "pour", "dans", "sur", "avec", "par", "qui", "que", "self", "return",
}


def estimate_tokens(text: str) -> int:
    """Estimation grossière (≈ 3,5 caractères par token pour du code/anglais)."""
    return math.ceil(len(text) / 3.5)


def truncate_middle(text: str, max_chars: int, marker: str = "\n\n[… {n} caractères omis …]\n\n") -> str:
    if len(text) <= max_chars:
        return text
    keep = max(max_chars - 80, 200)
    head = int(keep * 0.6)
    tail = keep - head
    omitted = len(text) - head - tail
    return text[:head] + marker.format(n=omitted) + text[-tail:]


def tokenize(text: str) -> list[str]:
    """Tokenisation adaptée au code : découpe snake_case et camelCase, garde aussi le mot entier."""
    out: list[str] = []
    for tok in _TOKEN_RE.findall(text):
        low = tok.lower()
        parts = [p.lower() for sub in tok.split("_") for p in _CAMEL_RE.findall(sub)] if tok.isascii() else []
        if len(low) > 1 and low not in STOPWORDS:
            out.append(low)
        if len(parts) > 1:
            out.extend(p for p in parts if len(p) > 1 and p not in STOPWORDS)
    return out


class BM25:
    """Implémentation compacte de BM25 (Okapi) pour classer des morceaux de texte."""

    def __init__(self, docs: list[list[str]], k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(d) for d in docs]
        self.lengths = [len(d) for d in docs]
        self.avgdl = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query: list[str], idx: int) -> float:
        doc, dl = self.docs[idx], self.lengths[idx]
        s = 0.0
        for t in set(query):
            f = doc.get(t)
            if not f:
                continue
            denom = f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
            s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / denom
        return s

    def top(self, query: list[str], k: int = 5) -> list[tuple[int, float]]:
        scored = [(i, self.score(query, i)) for i in range(len(self.docs))]
        scored = [x for x in scored if x[1] > 0]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]


def chunk_text(text: str, target: int = 1500) -> list[str]:
    """Découpe un document Markdown en morceaux d'environ `target` caractères, sans couper les blocs de code."""
    blocks: list[str] = []
    current: list[str] = []
    in_fence = False
    for line in text.split("\n"):
        if line.strip().startswith("```"):
            in_fence = not in_fence
        current.append(line)
        if not in_fence and (line.strip() == "" or line.startswith("#")):
            if sum(len(x) + 1 for x in current) >= target:
                blocks.append("\n".join(current).strip())
                current = []
    if current:
        blocks.append("\n".join(current).strip())
    # Fusionner les morceaux trop petits, et découper ceux trop grands
    merged: list[str] = []
    for b in blocks:
        if not b:
            continue
        if merged and len(merged[-1]) + len(b) < target:
            merged[-1] += "\n\n" + b
        else:
            merged.append(b)
    final: list[str] = []
    for b in merged:
        while len(b) > target * 3:
            final.append(b[: target * 2])
            b = b[target * 2:]
        final.append(b)
    return final


def best_chunks(text: str, query: str, k: int = 4, target: int = 1500) -> list[tuple[int, str]]:
    """Renvoie les k morceaux les plus pertinents (index, texte), dans l'ordre du document."""
    chunks = chunk_text(text, target)
    if not chunks:
        return []
    bm = BM25([tokenize(c) for c in chunks])
    top = bm.top(tokenize(query), k)
    if not top:
        return [(0, chunks[0])]
    return sorted(((i, chunks[i]) for i, _ in top), key=lambda x: x[0])
