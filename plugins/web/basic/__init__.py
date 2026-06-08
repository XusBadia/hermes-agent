"""Basic no-key web extraction plugin — bundled, auto-loaded.

This provider intentionally supports extraction only. It gives users with a
local/free search backend (SearXNG, DDGS, Brave free) a lowest-common-denominator
HTML/text extractor without requiring Firecrawl/Tavily/Exa/Parallel keys.
"""

from __future__ import annotations

from plugins.web.basic.provider import BasicWebExtractProvider


def register(ctx) -> None:
    """Register the basic extract-only provider with the plugin context."""
    ctx.register_web_search_provider(BasicWebExtractProvider())
