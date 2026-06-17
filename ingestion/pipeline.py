"""
VERIDIAN ingestion pipeline.

  - Fetches current weather for all 12 OFFICE_LOCATIONS via Tavily
  - Chunks content with RecursiveCharacterTextSplitter (512 tok / 64 overlap)
  - Batch-embeds with OpenAI text-embedding-3-small
  - Upserts into veridian_intel Chroma collection

Run at startup and on manual refresh from the Streamlit sidebar.
"""

import asyncio
import json
import logging
import re
from datetime import datetime, timezone

def _split_text(text: str, chunk_size: int = 1500, overlap: int = 200) -> list[str]:
    """Simple character-based splitter — no external dependencies."""
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        # Try to break at a sentence boundary
        if end < len(text):
            for sep in (". ", ".\n", "\n\n", "\n", " "):
                idx = text.rfind(sep, start, end)
                if idx > start:
                    end = idx + len(sep)
                    break
        chunks.append(text[start:end].strip())
        start = end - overlap
    return [c for c in chunks if c]

from config.settings import settings
from ingestion.location_cache import OFFICE_LOCATIONS, location_to_slug
from tools.chroma_tools import embed_texts, get_intel_collection

log = logging.getLogger("veridian.ingestion")

WEATHER_QUERIES = [f"current weather {loc}" for loc in OFFICE_LOCATIONS]


async def _fetch_tavily(query: str) -> dict:
    """Single Tavily fetch with retry. Returns empty data when key not configured or fetch fails."""
    if not settings.tavily_api_key or settings.tavily_api_key.startswith("mock-"):
        log.warning(f"Tavily API key not set or mocked — returning empty results for: {query}")
        return {"results": []}

    try:
        import tenacity
        from tavily import TavilyClient

        @tenacity.retry(
            stop=tenacity.stop_after_attempt(3),
            wait=tenacity.wait_exponential(multiplier=1, min=2, max=10),
            retry=tenacity.retry_if_exception_type((tenacity.RetryError, Exception)),
        )
        def _sync_fetch():
            client = TavilyClient(api_key=settings.tavily_api_key)
            result = client.search(query=query, search_depth="basic", max_results=3)
            if not result.get('results'):
                log.warning(f"No results for Tavily query: {query}")
            return result

        result = _sync_fetch()
        return result if result else {"results": []}
    except Exception as e:
        log.error(f"Tavily fetch error: {e}")
        return {"results": []}


async def ingest_weather(
    progress_callback=None,
) -> dict:
    """
    Fetch and store weather data for all 12 office locations.

    Args:
        progress_callback: Optional async callable(message: str) for UI progress.

    Returns dict with {locations_processed, chunks_stored, errors}.
    """
    collection = get_intel_collection()
    date_slug = datetime.now(timezone.utc).strftime("%Y%m%d")

    total_chunks = 0
    errors: list[str] = []

    for idx, (location, query) in enumerate(zip(OFFICE_LOCATIONS, WEATHER_QUERIES)):
        loc_slug = location_to_slug(location)

        if progress_callback:
            await progress_callback(f"Fetching weather: {location} ({idx+1}/{len(OFFICE_LOCATIONS)})")

        try:
            result = await _fetch_tavily(query)
        except Exception as e:
            msg = f"Tavily error for {location}: {e}"
            log.warning(msg)
            errors.append(msg)
            continue

        raw_results = result.get("results", [])
        all_texts, all_metas, all_ids = [], [], []

        for res in raw_results:
            content = res.get("content", "") or res.get("raw_content", "")
            url = res.get("url", "")
            if not content.strip():
                continue

            chunks = _split_text(content)

            for chunk_idx, chunk in enumerate(chunks):
                doc_id = f"weather_{loc_slug}_{date_slug}_{len(all_ids)}"
                meta = {
                    "source_type":        "weather",
                    "location":           location,
                    "location_canonical": loc_slug,
                    "fetched_at":         datetime.now(timezone.utc).isoformat(),
                    "tavily_url":         url,
                    "chunk_index":        str(chunk_idx),
                    "chunk_total":        str(len(chunks)),
                }
                all_texts.append(chunk)
                all_metas.append(meta)
                all_ids.append(doc_id)

        if not all_texts:
            continue

        # Batch embed
        embeddings = await embed_texts(all_texts)
        collection.upsert(
            ids=all_ids,
            documents=all_texts,
            embeddings=embeddings,
            metadatas=all_metas,
        )
        total_chunks += len(all_ids)
        log.info(
            "ingested weather",
            extra={"location": location, "chunks": len(all_ids)},
        )

    return {
        "locations_processed": len(OFFICE_LOCATIONS) - len(errors),
        "chunks_stored":       total_chunks,
        "errors":              errors,
        "timestamp":           datetime.now(timezone.utc).isoformat(),
    }


async def run_startup_ingestion(progress_callback=None) -> dict:
    """Called once at Streamlit app startup."""
    log.info("Starting VERIDIAN weather ingestion for %d locations", len(OFFICE_LOCATIONS))
    result = await ingest_weather(progress_callback=progress_callback)
    log.info(
        "Ingestion complete: %d chunks stored, %d errors",
        result["chunks_stored"],
        len(result["errors"]),
    )
    return result
