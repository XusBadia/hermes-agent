"""Basic no-key web content extraction provider.

Uses ``httpx`` directly with Hermes' existing URL-safety and website-policy
checks. This is deliberately modest: normal HTML/text pages, no JS rendering,
no crawling. It exists so ``web.extract_backend: basic`` works when search is
local/free and no paid extraction provider is configured.
"""

from __future__ import annotations

import html
import logging
import re
from typing import Any, Dict, List
from urllib.parse import urljoin

import httpx

from agent.web_search_provider import WebSearchProvider
from tools.url_safety import is_safe_url
from tools.website_policy import check_website_access

logger = logging.getLogger(__name__)

_USER_AGENT = "Hermes Agent web_extract basic/1.0 (+https://github.com/NousResearch/hermes-agent)"
_TIMEOUT_SECONDS = 20.0
_MAX_REDIRECTS = 10

_SCRIPT_STYLE_RE = re.compile(r"<\s*(script|style|noscript|svg)\b[^>]*>.*?<\s*/\s*\1\s*>", re.I | re.S)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_TITLE_RE = re.compile(r"<\s*title\b[^>]*>(.*?)<\s*/\s*title\s*>", re.I | re.S)
_BLOCK_BREAK_RE = re.compile(r"<\s*/?\s*(?:p|div|section|article|header|footer|main|aside|nav|br|hr|li|ul|ol|h[1-6]|tr|table|blockquote)\b[^>]*>", re.I)
_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")


def _extract_title(text: str) -> str:
    match = _TITLE_RE.search(text or "")
    if not match:
        return ""
    return _WHITESPACE_RE.sub(" ", html.unescape(match.group(1))).strip()


def _html_to_text(text: str) -> str:
    """Best-effort stdlib HTML cleanup for the basic fallback."""
    cleaned = _SCRIPT_STYLE_RE.sub(" ", text or "")
    cleaned = _COMMENT_RE.sub(" ", cleaned)
    cleaned = _BLOCK_BREAK_RE.sub("\n", cleaned)
    cleaned = _TAG_RE.sub(" ", cleaned)
    cleaned = html.unescape(cleaned)

    lines: List[str] = []
    for line in cleaned.splitlines():
        line = _WHITESPACE_RE.sub(" ", line).strip()
        if line:
            lines.append(line)
    return "\n".join(lines).strip()


def _blocked_result(url: str, blocked: Dict[str, str]) -> Dict[str, Any]:
    return {
        "url": url,
        "title": "",
        "content": "",
        "raw_content": "",
        "error": blocked["message"],
        "blocked_by_policy": {
            "host": blocked["host"],
            "rule": blocked["rule"],
            "source": blocked["source"],
        },
    }


class BasicWebExtractProvider(WebSearchProvider):
    """Extract-only HTTP/HTML fallback that requires no API key."""

    @property
    def name(self) -> str:
        return "basic"

    @property
    def display_name(self) -> str:
        return "Basic HTML extractor"

    def is_available(self) -> bool:
        return True

    def supports_search(self) -> bool:
        return False

    def supports_extract(self) -> bool:
        return True

    def search(self, query: str, limit: int = 5) -> Dict[str, Any]:
        return {"success": False, "error": "basic is extract-only and does not support web search"}

    def extract(self, urls: List[str], **kwargs: Any) -> List[Dict[str, Any]]:
        requested_format = kwargs.get("format")
        results: List[Dict[str, Any]] = []

        try:
            from tools.interrupt import is_interrupted
        except Exception:  # pragma: no cover - defensive for standalone imports
            is_interrupted = lambda: False  # noqa: E731

        headers = {"User-Agent": _USER_AGENT, "Accept": "text/html,text/plain,application/xhtml+xml,*/*;q=0.8"}

        with httpx.Client(timeout=_TIMEOUT_SECONDS, headers=headers) as client:
            for original_url in urls:
                if is_interrupted():
                    results.append({"url": original_url, "title": "", "content": "", "raw_content": "", "error": "Interrupted"})
                    continue

                current_url = original_url
                response: httpx.Response | None = None
                try:
                    for _ in range(_MAX_REDIRECTS + 1):
                        blocked = check_website_access(current_url)
                        if blocked:
                            results.append(_blocked_result(current_url, blocked))
                            response = None
                            break
                        if not is_safe_url(current_url):
                            results.append({
                                "url": current_url,
                                "title": "",
                                "content": "",
                                "raw_content": "",
                                "error": "Blocked: URL targets a private or internal network address",
                            })
                            response = None
                            break

                        response = client.get(current_url, follow_redirects=False)
                        if response.status_code in {301, 302, 303, 307, 308} and response.headers.get("location"):
                            current_url = urljoin(current_url, response.headers["location"])
                            continue
                        break
                    else:
                        results.append({
                            "url": original_url,
                            "title": "",
                            "content": "",
                            "raw_content": "",
                            "error": f"Too many redirects (>{_MAX_REDIRECTS})",
                        })
                        continue

                    if response is None:
                        continue

                    final_url = str(response.url)
                    blocked = check_website_access(final_url)
                    if blocked:
                        results.append(_blocked_result(final_url, blocked))
                        continue
                    if not is_safe_url(final_url):
                        results.append({
                            "url": final_url,
                            "title": "",
                            "content": "",
                            "raw_content": "",
                            "error": "Blocked: URL targets a private or internal network address",
                        })
                        continue

                    if response.status_code >= 400:
                        results.append({
                            "url": final_url,
                            "title": "",
                            "content": "",
                            "raw_content": "",
                            "error": f"HTTP {response.status_code}",
                        })
                        continue

                    raw = response.text or ""
                    title = _extract_title(raw)
                    content_type = response.headers.get("content-type", "")
                    if requested_format == "html":
                        content = raw
                    elif "html" in content_type.lower() or "<html" in raw[:500].lower():
                        content = _html_to_text(raw)
                    else:
                        content = raw.strip()

                    results.append({
                        "url": final_url,
                        "title": title,
                        "content": content,
                        "raw_content": raw,
                        "metadata": {
                            "sourceURL": final_url,
                            "title": title,
                            "contentType": content_type,
                            "backend": "basic",
                        },
                    })
                except httpx.TimeoutException:
                    results.append({"url": current_url, "title": "", "content": "", "raw_content": "", "error": f"Request timed out after {_TIMEOUT_SECONDS:g}s"})
                except httpx.HTTPError as exc:
                    logger.debug("Basic extract HTTP error for %s: %s", current_url, exc)
                    results.append({"url": current_url, "title": "", "content": "", "raw_content": "", "error": str(exc)})
                except Exception as exc:  # noqa: BLE001 - per-URL failure envelope
                    logger.debug("Basic extract failed for %s: %s", current_url, exc)
                    results.append({"url": current_url, "title": "", "content": "", "raw_content": "", "error": str(exc)})

        return results

    def get_setup_schema(self) -> Dict[str, Any]:
        return {
            "name": "Basic HTML extractor",
            "badge": "free · no key · extract only",
            "tag": "Fetches normal HTML/text pages directly; no JS rendering or crawling. Pair with SearXNG/DDGS/Brave search.",
            "env_vars": [],
        }
