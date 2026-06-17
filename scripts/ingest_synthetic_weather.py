import json
import sys
import os
from datetime import datetime, timezone

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config.settings import settings
from tools.chroma_tools import embed_texts, get_intel_collection
from ingestion.pipeline import _split_text

def ingest_synthetic_weather(input_file, collection=None):
    """
    Ingest synthetic weather data into ChromaDB.

    Args:
        input_file (str): Path to JSON file with weather data
        collection (chromadb.Collection, optional): Chroma collection to use
    """
    if collection is None:
        import chromadb
        client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        collection = client.get_or_create_collection(
            name=settings.intel_collection,
            metadata={"hnsw:space": "cosine"},
        )

    with open(input_file, 'r') as f:
        weather_data = json.load(f)

    date_slug = datetime.now(timezone.utc).strftime("%Y%m%d")
    loc_slug = "delhi_india"

    all_texts, all_metas, all_ids = [], [], []

    for entry in weather_data:
        # Generate multiple chunks from each weather entry
        full_text = f"""
Weather Report for {entry['location']} on {entry['date']}
Condition: {entry['condition']}
Temperature: {entry['temperature']}°C
Humidity: {entry['humidity']}%
Wind Speed: {entry['wind_speed']} km/h
Precipitation: {entry['precipitation']}
Full Description: {entry['description']}
        """.strip()

        chunks = _split_text(full_text)

        for chunk_idx, chunk in enumerate(chunks):
            doc_id = f"synthetic_weather_{loc_slug}_{entry['date']}_{chunk_idx}"
            meta = {
                "source_type": "weather",
                "location": entry['location'],
                "location_canonical": loc_slug,
                "fetched_at": datetime.now(timezone.utc).isoformat(),
                "date": entry['date'],
                "chunk_index": str(chunk_idx),
                "chunk_total": str(len(chunks)),
                "temperature": str(entry['temperature']),
                "humidity": str(entry['humidity']),
                "source": "synthetic_generation"
            }
            all_texts.append(chunk)
            all_metas.append(meta)
            all_ids.append(doc_id)

    # Batch embed
    import numpy as np
    from tools.chroma_tools import _embed_sync

    # Generate embeddings using the local embedding method
    embeddings = _embed_sync(all_texts)
    collection.upsert(
        ids=all_ids,
        documents=all_texts,
        embeddings=embeddings,
        metadatas=all_metas,
    )

    print(f"Ingested {len(all_texts)} chunks for Delhi weather data")
    print(f"Embedding dimension: {len(embeddings[0]) if embeddings else 'N/A'}")

if __name__ == "__main__":
    input_file = r"C:\Users\vmuser\Documents\Claude-Code\veridian\data\weather\delhi_weather_data.json"
    ingest_synthetic_weather(input_file)