"""Tavily fetch tool with tenacity retry (3 attempts, exponential backoff)."""

import json

from agents import RunContextWrapper, function_tool
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import settings
from models.context import VERIDIANContext


@function_tool
async def tavily_fetch_tool(
    ctx: RunContextWrapper[VERIDIANContext],
    query: str,
    search_depth: str = "basic",
) -> str:
    """
    Fetch fresh content from the Tavily web search API.

    Args:
        query: The search query string.
        search_depth: 'basic' (fast) or 'advanced' (more sources).

    Returns JSON string with Tavily results: {results: [{title, url, content, score}, ...]}.
    """
    if not settings.tavily_api_key:
        return json.dumps({"results": [], "error": "Tavily API key not configured — live weather unavailable."})

    from tavily import TavilyClient
    from tenacity import retry, stop_after_attempt, wait_exponential

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10), reraise=True)
    def _fetch():
        client = TavilyClient(api_key=settings.tavily_api_key)
        return client.search(query=query, search_depth=search_depth, max_results=5)

    result = _fetch()
    return json.dumps(result, ensure_ascii=False)
