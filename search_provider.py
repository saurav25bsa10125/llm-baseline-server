"""
SearchProvider Abstraction
Provides strict parity between Python Flask and Cloudflare Worker backends:
1. Default ('wikipedia_api'): 2-stage retrieval via Wikipedia Action Search API
   followed by parallel REST page summary fetches using ThreadPoolExecutor + Session pooling.
2. Optional ('duckduckgo_html'): single-hop DuckDuckGo HTML fetch (note: subject to HTTP 202
   anti-bot rate-limiting in automated benchmarks).
"""

from concurrent.futures import ThreadPoolExecutor
import html as html_lib
import re
import urllib.parse
import requests
from requests.adapters import HTTPAdapter

_SESSION = requests.Session()
_ADAPTER = HTTPAdapter(pool_connections=32, pool_maxsize=32)
_SESSION.mount("https://", _ADAPTER)
_SESSION.mount("http://", _ADAPTER)

_EXECUTOR = ThreadPoolExecutor(max_workers=16)

_WIKI_HEADERS = {
    "User-Agent": "ServerlessLLMResearchRig/1.0 (VIT-Bhopal-Benchmark)",
    "Accept": "application/json",
}

_DDG_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}

_LINK_PATTERN = re.compile(
    r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
    re.IGNORECASE | re.DOTALL,
)
_SNIPPET_PATTERN = re.compile(
    r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>',
    re.IGNORECASE | re.DOTALL,
)


def _fetch_wiki_summary(item, timeout_s: float):
    title = item.get("title", "")
    raw_snippet = html_lib.unescape(re.sub(r"<[^>]+>", "", item.get("snippet", "")).strip())
    encoded_title = urllib.parse.quote(title.replace(" ", "_"), safe="")
    summary_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded_title}"
    page_url = f"https://en.wikipedia.org/wiki/{encoded_title}"
    extract = raw_snippet
    try:
        r = _SESSION.get(summary_url, headers=_WIKI_HEADERS, timeout=timeout_s)
        if r.ok:
            data = r.json()
            if data.get("extract"):
                extract = data["extract"][:500]
            content_urls = data.get("content_urls", {}).get("desktop", {})
            if content_urls.get("page"):
                page_url = content_urls["page"]
    except Exception:
        pass
    return {
        "title": title,
        "url": page_url,
        "domain": "en.wikipedia.org",
        "snippet": extract,
    }


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "between", "by", "compare", "contrast",
    "describe", "discuss", "do", "does", "explain", "for", "from", "how", "in", "into",
    "is", "it", "its", "of", "on", "or", "summarize", "that", "the", "their", "these",
    "this", "to", "versus", "vs", "what", "when", "where", "which", "who", "why", "with",
}


def build_search_query(raw_prompt: str, max_terms: int = 4) -> str:
    """Extract concise keyword query for long prompts (strict parity with Worker)."""
    tokens = re.findall(r"[A-Za-z0-9\-]+", (raw_prompt or "").strip())
    if len(tokens) <= max_terms:
        return " ".join(tokens)
    keywords = [t for t in tokens if t.lower() not in _STOPWORDS]
    selected = (keywords or tokens)[:max_terms]
    return " ".join(selected)


class SearchProvider:
    @staticmethod
    def search(
        query: str,
        max_results: int = 3,
        timeout_s: float = 8.0,
        backend: str = "wikipedia_api",
    ):
        """
        Execute deterministic, parity-aligned search retrieval.
        Returns (results_list, status_str).
        """
        query = build_search_query(query)
        if not query:
            return [], "empty_query"
        if backend == "duckduckgo_html":
            return SearchProvider._search_duckduckgo(query, max_results=max_results, timeout_s=timeout_s)
        return SearchProvider._search_wikipedia(query, max_results=max_results, timeout_s=timeout_s)

    @staticmethod
    def _search_wikipedia(query: str, max_results: int = 3, timeout_s: float = 8.0):
        try:
            resp = _SESSION.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "format": "json",
                    "utf8": "1",
                    "srlimit": max_results,
                },
                headers=_WIKI_HEADERS,
                timeout=timeout_s,
            )
            if not resp.ok:
                return [], f"http_{resp.status_code}"
            hits = resp.json().get("query", {}).get("search", [])[:max_results]
            if not hits:
                return [], "empty_results"

            # Stage 2: Parallel summary fetching (mirrors Worker Promise.all)
            futures = [_EXECUTOR.submit(_fetch_wiki_summary, hit, timeout_s) for hit in hits]
            results = []
            for idx, fut in enumerate(futures, start=1):
                entry = fut.result()
                entry["id"] = idx
                results.append(entry)
            return results, "ok"
        except requests.Timeout:
            return [], "timeout"
        except Exception as exc:
            return [], f"error:{type(exc).__name__}"

    @staticmethod
    def _search_duckduckgo(query: str, max_results: int = 5, timeout_s: float = 8.0):
        url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote(query)
        try:
            resp = _SESSION.get(url, headers=_DDG_HEADERS, timeout=timeout_s)
            if resp.status_code == 202:
                return [], "bot_challenge_202"
            if not resp.ok:
                return [], f"http_{resp.status_code}"
            html_text = resp.text

            links = _LINK_PATTERN.findall(html_text)
            snippets = _SNIPPET_PATTERN.findall(html_text)

            results = []
            for i in range(min(len(links), max_results)):
                raw_href, raw_title = links[i]
                match = re.search(r"uddg=([^&]+)", raw_href)
                target_url = urllib.parse.unquote(match.group(1)) if match else raw_href
                if target_url.startswith("//"):
                    target_url = "https:" + target_url

                title = html_lib.unescape(re.sub(r"<[^>]+>", "", raw_title).strip())
                raw_snip = snippets[i] if i < len(snippets) else ""
                snippet = html_lib.unescape(re.sub(r"<[^>]+>", "", raw_snip).strip())

                try:
                    domain = urllib.parse.urlparse(target_url).netloc.replace("www.", "") or "web"
                except Exception:
                    domain = "web"

                if target_url.startswith("http"):
                    results.append(
                        {
                            "id": len(results) + 1,
                            "title": title,
                            "url": target_url,
                            "domain": domain,
                            "snippet": snippet,
                        }
                    )

            status = "ok" if results else "empty_results"
            return results, status
        except requests.Timeout:
            return [], "timeout"
        except Exception as exc:
            return [], f"error:{type(exc).__name__}"
