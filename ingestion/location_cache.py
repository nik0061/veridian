"""
Pre-compute and cache embeddings for all 12 OFFICE_LOCATIONS at startup.
Stored in VERIDIANContext.weather_location_embeddings as {slug: vector}.
"""

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from models.context import VERIDIANContext

OFFICE_LOCATIONS = [
    "San Francisco, CA", "Austin, TX",      "New York, NY",
    "Seattle, WA",       "Chicago, IL",     "Boston, MA",
    "Denver, CO",        "Atlanta, GA",     "Miami, FL",
    "Dallas, TX",        "Los Angeles, CA", "Portland, OR",
]


def location_to_slug(location: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", location.lower()).strip("_")


def build_location_cache() -> dict[str, list[float]]:
    """Return {slug: embedding_vector} for all OFFICE_LOCATIONS."""
    from tools.chroma_tools import _embed_sync
    slugs = [location_to_slug(loc) for loc in OFFICE_LOCATIONS]
    vectors = _embed_sync(OFFICE_LOCATIONS)
    return dict(zip(slugs, vectors))


def populate_context_cache(ctx: "VERIDIANContext") -> None:
    """Populate ctx.weather_location_embeddings in place."""
    ctx.weather_location_embeddings = build_location_cache()
