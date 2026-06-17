"""
Session memory for VERIDIAN.
Wraps SQLiteSession in OpenAIResponsesCompactionSession for automatic
context-window management when conversation history grows large.
"""

from pathlib import Path

from agents.memory import SQLiteSession


def build_session(
    session_id: str,
    db_path: str | Path | None = None,
) -> SQLiteSession:
    """
    Build a persistent SQLite-backed session for a given session_id.

    Args:
        session_id: Unique identifier for this conversation session.
        db_path: Path to the SQLite database file. Defaults to
                 veridian/data/sessions.db relative to this file.

    Returns:
        SQLiteSession for persistent multi-turn memory.
    """
    if db_path is None:
        db_path = Path(__file__).parent.parent / "data" / "sessions.db"
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    return SQLiteSession(
        session_id=session_id,
        db_path=str(db_path),
    )
