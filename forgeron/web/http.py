"""Client HTTP partagé par les outils web : cache, limitation de débit, réessais, taille max."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlparse

import httpx

from .cache import WebCache


class WebError(RuntimeError):
    pass


@dataclass
class FetchResult:
    url: str
    status: int
    content_type: str
    text: str
    from_cache: bool = False

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    def json(self) -> Any:
        return json.loads(self.text)


class WebClient:
    RETRY_STATUSES = {429, 500, 502, 503, 504}

    def __init__(
        self,
        user_agent: str = "Mozilla/5.0 (compatible; Forgeron/0.1)",
        timeout: float = 20.0,
        cache_path: Path | None = None,
        default_ttl: float = 24 * 3600,
        transport: httpx.BaseTransport | None = None,
        max_retries: int = 2,
    ):
        self.default_ttl = default_ttl
        self.max_retries = max_retries
        self.cache = WebCache(cache_path)
        self._last_hit: dict[str, float] = {}
        kwargs: dict[str, Any] = {}
        if transport is not None:
            kwargs["transport"] = transport
        self.http = httpx.Client(
            follow_redirects=True,
            timeout=httpx.Timeout(timeout, connect=10.0),
            headers={
                "User-Agent": user_agent,
                "Accept-Language": "en-US,en;q=0.9,fr;q=0.8",
                "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
            },
            **kwargs,
        )

    def _throttle(self, url: str, min_interval: float) -> None:
        if min_interval <= 0:
            return
        host = urlparse(url).netloc
        last = self._last_hit.get(host, 0.0)
        wait = min_interval - (time.monotonic() - last)
        if wait > 0:
            time.sleep(wait)
        self._last_hit[host] = time.monotonic()

    def request(
        self,
        method: str,
        url: str,
        *,
        params: dict | None = None,
        data: dict | None = None,
        headers: dict | None = None,
        ttl: float | None = None,
        max_bytes: int = 4_000_000,
        min_interval: float = 0.0,
    ) -> FetchResult:
        ttl = self.default_ttl if ttl is None else ttl
        full_url = url + ("?" + urlencode(params, doseq=True) if params else "")
        key = WebCache.make_key(method.upper(), full_url, sorted((data or {}).items()))
        cached = self.cache.get(key, ttl)
        if cached:
            final_url, status, ctype, body = cached
            return FetchResult(final_url, status, ctype, body, from_cache=True)

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._throttle(url, min_interval)
            try:
                with self.http.stream(method, url, params=params, data=data, headers=headers) as r:
                    chunks: list[bytes] = []
                    size = 0
                    for chunk in r.iter_bytes():
                        chunks.append(chunk)
                        size += len(chunk)
                        if size >= max_bytes:
                            break
                    raw = b"".join(chunks)[:max_bytes]
                    encoding = r.encoding or "utf-8"
                    try:
                        text = raw.decode(encoding, errors="replace")
                    except LookupError:
                        text = raw.decode("utf-8", errors="replace")
                    result = FetchResult(str(r.url), r.status_code, r.headers.get("content-type", ""), text)
                if result.status in self.RETRY_STATUSES and attempt < self.max_retries:
                    time.sleep(1.5 * (attempt + 1) ** 2)
                    continue
                if result.status == 200 and ttl > 0:
                    self.cache.set(key, result.url, result.status, result.content_type, result.text)
                return result
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(1.0 * (attempt + 1))
                    continue
        raise WebError(f"Requête impossible vers {url} : {last_exc}")

    def get(self, url: str, **kwargs) -> FetchResult:
        return self.request("GET", url, **kwargs)

    def post(self, url: str, **kwargs) -> FetchResult:
        return self.request("POST", url, **kwargs)

    def get_json(self, url: str, **kwargs) -> Any:
        r = self.get(url, **kwargs)
        if not r.ok:
            raise WebError(f"HTTP {r.status} pour {r.url} : {r.text[:300]}")
        try:
            return r.json()
        except json.JSONDecodeError as exc:
            raise WebError(f"Réponse JSON invalide depuis {r.url}") from exc

    def close(self) -> None:
        self.http.close()
        self.cache.close()
