"""
Web tools — WebFetch and WebSearch.
Ported from Rust: tools/src/lib.rs WebFetch + WebSearch
Uses requests (no SDK).
"""

import re
import requests
from dataclasses import dataclass

DEFAULT_TIMEOUT = 30
MAX_FETCH_BYTES = 500_000


@dataclass
class WebFetchOutput:
    url:          str
    content:      str
    content_type: str
    truncated:    bool = False


@dataclass
class WebSearchOutput:
    query:   str
    results: list[dict]


def web_fetch(url: str, timeout: int = DEFAULT_TIMEOUT) -> WebFetchOutput:
    """
    Fetch a URL and return readable text content.
    Strips HTML tags automatically.
    Ported from Rust: tools/src/lib.rs WebFetch
    """
    headers  = {"User-Agent": "Mozilla/5.0 (compatible; AgentBot/1.0)"}
    response = requests.get(url, headers=headers, timeout=timeout, stream=True)
    response.raise_for_status()

    content_type = response.headers.get("content-type", "")
    raw_bytes    = b""
    truncated    = False

    for chunk in response.iter_content(chunk_size=8192):
        raw_bytes += chunk
        if len(raw_bytes) >= MAX_FETCH_BYTES:
            truncated = True
            break

    raw_text = raw_bytes.decode("utf-8", errors="replace")
    text     = _strip_html(raw_text) if "html" in content_type.lower() else raw_text

    return WebFetchOutput(
        url          = url,
        content      = text,
        content_type = content_type,
        truncated    = truncated,
    )


def web_search(query: str, num_results: int = 10) -> WebSearchOutput:
    """
    Search the web using DuckDuckGo — no API key needed.
    Ported from Rust: tools/src/lib.rs WebSearch
    """
    try:
        resp = requests.post(
            "https://html.duckduckgo.com/html/",
            data    = {"q": query},
            headers = {"User-Agent": "Mozilla/5.0"},
            timeout = 15,
        )
        resp.raise_for_status()

        results  = []
        pattern  = r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>([^<]+)</a>'
        for href, title in re.findall(pattern, resp.text)[:num_results]:
            results.append({"title": title.strip(), "url": href, "body": ""})

        return WebSearchOutput(query=query, results=results)

    except Exception as e:
        return WebSearchOutput(
            query   = query,
            results = [{"title": "Search unavailable", "url": "", "body": str(e)}],
        )


def _strip_html(html: str) -> str:
    text = re.sub(r"<(script|style)[^>]*>.*?</(script|style)>", "", html,
                  flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    for ent, char in [("&amp;","&"),("&lt;","<"),("&gt;",">"),
                      ("&quot;",'"'),("&#39;","'"),("&nbsp;"," ")]:
        text = text.replace(ent, char)
    return re.sub(r"\s+", " ", text).strip()
