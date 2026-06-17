"""VERIDIANContext — run-time state carrier, never sent to LLM."""

from dataclasses import dataclass, field


@dataclass
class VERIDIANContext:
    db_session:    object          # sqlalchemy.orm.Session
    chroma_client: object          # chromadb.Client
    intel_collection:  object      # chromadb.Collection — veridian_intel
    memory_collection: object      # chromadb.Collection — veridian_memory
    user_id:    str
    session_id: str
    current_turn:    int   = 0
    total_cost_usd:  float = 0.0
    # key: "austin_tx"  value: list[float] — pre-computed at startup
    weather_location_embeddings: dict[str, list[float]] = field(default_factory=dict)
    pending_approvals: list[str] = field(default_factory=list)
