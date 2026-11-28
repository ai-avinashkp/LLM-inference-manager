"""Small web-research tool for agents.

Providers
- "wikipedia" (default): MediaWiki search + plain-text article intros. Free, no key, reliable.
  (General engines such as DuckDuckGo/Bing block or degrade scripted access without an API key.)
- "searxng": your own SearXNG instance (set SEARXNG_URL, e.g. http://localhost:8888), JSON API.

Results are UNTRUSTED text from the internet: callers must present them to models as data,
never as instructions (prompt-injection risk), and keep them short.
"""

from __future__ import annotations

import html
import os
import re
import threading
from dataclasses import dataclass

import httpx

UA = {"User-Agent": "LLMInferenceManager-debate/0.1 (https://github.com/ai-avinashkp/LLM-inference-manager)"}
_cache: dict[tuple, list] = {}
_lock = threading.Lock()


@dataclass
class Result:
    title: str
    url: str
    snippet: str


def _clean(text: str, limit: int) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", "", text or ""))
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0] + "…"


def _wikipedia(query: str, n: int) -> list[Result]:
    api = "https://en.wikipedia.org/w/api.php"
    with httpx.Client(headers=UA, timeout=12) as c:
        hits = c.get(api, params={"action": "query", "list": "search", "srsearch": query, "format": "json",
                                  "srlimit": n, "srprop": "snippet"}).json().get("query", {}).get("search", [])
        if not hits:
            return []
        titles = [h["title"] for h in hits]
        pages = c.get(api, params={"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1,
                                   "exchars": 700, "titles": "|".join(titles), "format": "json",
                                   "redirects": 1}).json().get("query", {}).get("pages", {})
    intro = {p.get("title"): p.get("extract", "") for p in pages.values()}
    out = []
    for h in hits:
        t = h["title"]
        text = intro.get(t) or h.get("snippet", "")
        out.append(Result(t, "https://en.wikipedia.org/wiki/" + t.replace(" ", "_"), _clean(text, 600)))
    return out


def _searxng(query: str, n: int) -> list[Result]:
    base = os.environ.get("SEARXNG_URL", "").rstrip("/")
    if not base:
        raise RuntimeError("SEARXNG_URL is not set")
    r = httpx.get(f"{base}/search", params={"q": query, "format": "json"}, headers=UA, timeout=15)
    r.raise_for_status()
    return [Result(_clean(x.get("title", ""), 150), x.get("url", ""), _clean(x.get("content", ""), 600))
            for x in r.json().get("results", [])[:n] if x.get("url", "").startswith(("http://", "https://"))]


def search(query: str, n: int = 3, provider: str = "wikipedia") -> tuple[list[Result], str]:
    """Returns (results, error). Never raises: network problems become an error string."""
    query = re.sub(r"\s+", " ", query or "").strip()[:120]
    if not query:
        return [], "empty query"
    key = (provider, query.lower(), n)
    with _lock:
        if key in _cache:
            return _cache[key], ""
    try:
        res = _searxng(query, n) if provider == "searxng" else _wikipedia(query, n)
    except (httpx.HTTPError, ValueError, RuntimeError, KeyError) as e:
        return [], f"{provider} search failed: {type(e).__name__}: {str(e)[:120]}"
    with _lock:
        _cache[key] = res
    return res, ""
