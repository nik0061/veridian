"""Fusion tool — semantic location matching for cross-domain queries."""

import json
import re

import numpy as np
from agents import RunContextWrapper, function_tool

from models.context import VERIDIANContext

CONFIDENCE_HIGH = 0.85
CONFIDENCE_LOW  = 0.65


def _cosine(a: list[float], b: list[float]) -> float:
    va, vb = np.array(a), np.array(b)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


@function_tool
async def location_semantic_match_tool(
    ctx: RunContextWrapper[VERIDIANContext],
    office_location: str,
) -> str:
    """
    Semantically match an employee's office_location to the best weather location slug.

    Uses cosine similarity against pre-cached location embeddings in VERIDIANContext.
    Thresholds: >= 0.85 high_confidence, 0.65-0.84 low_confidence, < 0.65 no_match.

    Args:
        office_location: The office location string from an EmployeeRecord, e.g. 'Austin, TX'.

    Returns JSON: {location_slug, confidence, label}.
    """
    cache = ctx.context.weather_location_embeddings
    if not cache:
        return json.dumps({
            "location_slug": None,
            "confidence":    0.0,
            "label":         "Location cache is empty — run ingestion first.",
        })

    from tools.chroma_tools import embed_texts
    query_vec = (await embed_texts([office_location]))[0]

    best_slug  = None
    best_score = -1.0
    for slug, vec in cache.items():
        score = _cosine(query_vec, vec)
        if score > best_score:
            best_score, best_slug = score, slug

    best_score = round(best_score, 4)

    if best_score >= CONFIDENCE_HIGH:
        label = "high_confidence"
    elif best_score >= CONFIDENCE_LOW:
        label = "low_confidence"
    else:
        best_slug = None
        label     = "no_match"

    return json.dumps({
        "location_slug": best_slug,
        "confidence":    best_score,
        "label":         label,
    })


def slug_to_display(slug: str) -> str:
    """Convert 'austin_tx' → 'Austin, TX'."""
    parts = slug.split("_")
    if len(parts) >= 2:
        state = parts[-1].upper()
        city  = " ".join(p.capitalize() for p in parts[:-1])
        return f"{city}, {state}"
    return slug.replace("_", " ").title()
