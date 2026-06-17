"""Chroma vector store tools — embed, retrieve, store for VERIDIAN."""

import json
import re
from datetime import datetime, timezone

import chromadb
from agents import RunContextWrapper, function_tool

from config.settings import settings
from models.context import VERIDIANContext

# ── Local TF-IDF embedding (no API key, no native DLLs) ──────────────────────
# Uses scikit-learn TfidfVectorizer + TruncatedSVD to produce 256-dim vectors.
# Fitted lazily on first call with a small seed corpus; updates on every batch.

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import normalize

_EMB_DIM = 32
_embed_pipeline: Pipeline | None = None
_seed_corpus = [
    "weather forecast temperature humidity wind rain",
    "employee name department location office city state",
    "Austin Texas San Francisco California New York Seattle",
    "current conditions sunny cloudy storm precipitation",
    "HR records salary hire date manager subordinate",
    "news headlines breaking update report analysis",
]


def _get_embed_pipeline() -> Pipeline:
    global _embed_pipeline
    if _embed_pipeline is None:
        _embed_pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                max_features=8192,
                sublinear_tf=True,
            )),
            ("svd", TruncatedSVD(n_components=_EMB_DIM, random_state=42)),
        ])
        _embed_pipeline.fit(_seed_corpus)
    return _embed_pipeline


def _embed_sync(texts: list[str]) -> list[list[float]]:
    pipeline = _get_embed_pipeline()
    try:
        vecs = pipeline.transform(texts)
    except Exception:
        # If vocab is too small for transform, refit with new texts
        all_texts = _seed_corpus + texts
        pipeline.fit(all_texts)
        vecs = pipeline.transform(texts)
    normed = normalize(vecs, norm="l2")
    return normed.tolist()


# ── Chroma client (singleton) ─────────────────────────────────────────────────
_chroma_client: chromadb.PersistentClient | None = None


def get_chroma_client() -> chromadb.PersistentClient:
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
    return _chroma_client


def get_intel_collection():
    client = get_chroma_client()
    return client.get_or_create_collection(
        name=settings.intel_collection,
        metadata={"hnsw:space": "cosine"},
    )


def get_memory_collection():
    client = get_chroma_client()
    return client.get_or_create_collection(
        name=settings.memory_collection,
        metadata={"hnsw:space": "cosine"},
    )


# ── Embedding helper (used by tools and ingestion) ────────────────────────────
async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed texts using local TF-IDF+SVD pipeline — no API key required."""
    return _embed_sync(texts)


def _location_slug(location: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", location.lower()).strip("_")


# ── Tools ──────────────────────────────────────────────────────────────────────

@function_tool
async def embed_query_tool(
    ctx: RunContextWrapper[VERIDIANContext],
    query: str,
) -> str:
    """
    Embed a query string and return its vector as a JSON float list.

    Args:
        query: The text to embed.

    Returns a JSON-encoded list of floats representing the embedding vector.
    """
    vectors = await embed_texts([query])
    return json.dumps(vectors[0])


@function_tool
async def chroma_retrieve_tool(
    ctx: RunContextWrapper[VERIDIANContext],
    query_embedding_json: str,
    n_results: int = 5,
) -> str:
    """
    Retrieve top-k most relevant chunks from the veridian_intel Chroma collection.

    Args:
        query_embedding_json: JSON float list from embed_query_tool.
        n_results: Number of chunks to retrieve (default 5).

    Returns JSON: {documents, metadatas, distances}.
    """
    collection = get_intel_collection()
    count = collection.count()
    if count == 0:
        return json.dumps({"documents": [[]], "metadatas": [[]], "distances": [[]]})

    query_embedding = json.loads(query_embedding_json)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(n_results, count),
        include=["documents", "metadatas", "distances"],
    )
    return json.dumps(results, ensure_ascii=False)


@function_tool
async def embed_and_store_tool(
    ctx: RunContextWrapper[VERIDIANContext],
    tavily_results_json: str,
    source_type: str = "news",
    location: str = "",
) -> str:
    """
    Embed Tavily search results and upsert them into the veridian_intel Chroma collection.

    Args:
        tavily_results_json: JSON string returned by tavily_fetch_tool.
        source_type: 'weather' or 'news'.
        location: Human-readable location string (e.g. 'Austin, TX').

    Returns JSON: {chunks_stored: int}.
    """
    def _split(text: str, chunk_size: int = 1500, overlap: int = 200) -> list[str]:
        if len(text) <= chunk_size:
            return [text]
        chunks, start = [], 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            if end < len(text):
                for sep in (". ", ".\n", "\n\n", "\n", " "):
                    idx = text.rfind(sep, start, end)
                    if idx > start:
                        end = idx + len(sep)
                        break
            chunks.append(text[start:end].strip())
            start = end - overlap
        return [c for c in chunks if c]

    data = json.loads(tavily_results_json)
    results = data.get("results", [])
    collection = get_intel_collection()
    loc_slug = _location_slug(location) if location else "unknown"
    date_slug = datetime.now(timezone.utc).strftime("%Y%m%d")

    all_texts, all_metas, all_ids = [], [], []

    for result in results:
        content = result.get("content", "") or result.get("raw_content", "")
        url = result.get("url", "")
        if not content.strip():
            continue

        chunks = _split(content)

        for idx, chunk in enumerate(chunks):
            doc_id = f"{source_type}_{loc_slug}_{date_slug}_{len(all_ids)}"
            meta = {
                "source_type":        source_type,
                "location":           location,
                "location_canonical": loc_slug,
                "fetched_at":         datetime.now(timezone.utc).isoformat(),
                "tavily_url":         url,
                "chunk_index":        str(idx),
                "chunk_total":        str(len(chunks)),
            }
            all_texts.append(chunk)
            all_metas.append(meta)
            all_ids.append(doc_id)

    if not all_texts:
        return json.dumps({"chunks_stored": 0})

    embeddings = await embed_texts(all_texts)
    collection.upsert(
        ids=all_ids,
        documents=all_texts,
        embeddings=embeddings,
        metadatas=all_metas,
    )
    return json.dumps({"chunks_stored": len(all_ids)})
