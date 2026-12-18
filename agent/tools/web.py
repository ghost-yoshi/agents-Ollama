"""Recherche web sans clé d'API (DuckDuckGo HTML, stdlib uniquement)."""

from __future__ import annotations

import html
import re
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import Any

from ..safety.path_jail import SecurityError
from .registry import SCHEMA, Tool, ToolContext, int_prop, str_prop

_ENDPOINT = "https://html.duckduckgo.com/html/"
_LITE_ENDPOINT = "https://lite.duckduckgo.com/lite/"
_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (X11; Linux x86_64; rv:120.0) "
                   "Gecko/20100101 Firefox/120.0"),
    "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.8",
}
_TIMEOUT = 15


class _ResultParser(HTMLParser):
    """Extrait les liens `result__a` et les extraits `result__snippet`."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.items: list[dict[str, str]] = []
        self._field = ""
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        classes = (dict(attrs).get("class") or "").split()
        if tag == "a" and "result__a" in classes:
            self._field = "title"
            self._buf = []
            self.items.append({"href": dict(attrs).get("href") or "",
                               "title": "", "snippet": ""})
        elif "result__snippet" in classes and self.items:
            self._field = "snippet"
            self._buf = []

    def handle_data(self, data: str) -> None:
        if self._field:
            self._buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._field and tag == "a":
            text = html.unescape("".join(self._buf)).strip()
            self.items[-1][self._field] = " ".join(text.split())
            self._field = ""
            self._buf = []


def _clean_url(href: str) -> str:
    """Décode les liens de redirection DuckDuckGo (`/l/?uddg=...`)."""
    if href.startswith("//"):
        href = "https:" + href
    if "uddg=" in href:
        query = urllib.parse.urlparse(href).query
        target = urllib.parse.parse_qs(query).get("uddg")
        if target:
            return target[0]
    return href


def _fetch(url: str, query: str) -> str:
    data = urllib.parse.urlencode({"q": query}).encode()
    request = urllib.request.Request(url, data=data, headers=_HEADERS)
    with urllib.request.urlopen(request, timeout=_TIMEOUT) as resp:
        return resp.read().decode("utf-8", "replace")


def _parse_lite(body: str) -> list[dict[str, str]]:
    """Secours : page légère DuckDuckGo (`result-link` / `result-snippet`)."""
    items: list[dict[str, str]] = []
    link = re.compile(
        r'<a[^>]*class="result-link"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.S)
    snippet = re.compile(
        r'<td[^>]*class="result-snippet"[^>]*>(.*?)</td>', re.S)
    snippets = [" ".join(html.unescape(re.sub(r"<[^>]+>", "", s)).split())
                for s in snippet.findall(body)]
    for index, (href, title) in enumerate(link.findall(body)):
        clean = " ".join(html.unescape(re.sub(r"<[^>]+>", "", title)).split())
        items.append({"href": href, "title": clean,
                      "snippet": snippets[index] if index < len(snippets) else ""})
    return items


def search_web(query: str, max_results: int = 5) -> list[dict[str, str]]:
    query = (query or "").strip()
    if not query:
        raise SecurityError("requête vide")
    limit = max(1, min(int(max_results or 5), 10))
    results: list[dict[str, str]] = []
    last_error: Exception | None = None
    for url in (_ENDPOINT, _LITE_ENDPOINT):
        try:
            body = _fetch(url, query)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            continue
        if url == _ENDPOINT:
            parser = _ResultParser()
            parser.feed(body)
            results = [item for item in parser.items if item["title"]]
        else:
            results = _parse_lite(body)
        if results:
            break
    if not results and last_error is not None:
        raise SecurityError(f"recherche web impossible: {last_error}")
    results = results[:limit]
    for item in results:
        item["href"] = _clean_url(item["href"])
    return results


def web_search(ctx: ToolContext, query: str, max_results: int = 5) -> str:
    results = search_web(query, max_results)
    if not results:
        return (f"Aucun résultat web pour: {query} "
                "(moteur indisponible ou bloqué, réessaie plus tard).")
    lines = []
    for index, item in enumerate(results, 1):
        lines.append(f"{index}. {item['title']}\n   {item['href']}")
        if item["snippet"]:
            lines.append(f"   {item['snippet']}")
    return "\n".join(lines)


def register(registry) -> None:
    registry.register(Tool(
        name="web_search",
        description=("Cherche sur internet (DuckDuckGo) et retourne titre, lien et "
                     "extrait. À utiliser pour une actualité, une information récente, "
                     "une dernière version ou toute recherche sur le web. "
                     "Exemple : query=\"dernière version de Python\"."),
        parameters=SCHEMA({
            "query": str_prop("Mots-clés de la recherche"),
            "max_results": int_prop("Nombre de résultats (1 à 10, défaut 5)", 5),
        }, ["query"]),
        func=web_search, category="extra"))
