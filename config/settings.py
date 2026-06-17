"""Pydantic-settings configuration — all values loaded from environment / .env file."""

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# Load .env relative to veridian/ regardless of cwd
_env_path = Path(__file__).parent.parent / ".env"
if _env_path.exists():
    load_dotenv(dotenv_path=_env_path, override=True)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        case_sensitive=False,
        extra="ignore",
    )

    # API keys
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    tavily_api_key: str = ""

    # Storage paths
    chroma_persist_dir: str = "./veridian_chroma_db"
    database_url: str = "sqlite:///./db/veridian.db"
    session_db_path: str = "./veridian_sessions.db"

    # Observability
    openai_agents_trace: str = "1"
    log_level: str = "ERROR"
    log_format: str = "json"

    # Model config
    claude_model: str = "anthropic/claude-3.5-haiku"
    openai_model: str = "gpt-4o"
    embedding_model: str = "text-embedding-3-small"

    # Chroma collection names
    intel_collection: str = "veridian_intel"
    memory_collection: str = "veridian_memory"


settings = Settings()

# ── Disable SDK tracing FIRST — this creates an OpenAI client internally
# and will fail with "Missing credentials" if called before keys are set.
try:
    from agents import set_tracing_disabled
    set_tracing_disabled(True)
except Exception:
    pass
os.environ["OPENAI_AGENTS_DISABLE_TRACING"] = "1"

# ── Force keys into os.environ so the SDK finds them via os.environ directly
_api_key = settings.openai_api_key or settings.anthropic_api_key
if _api_key:
    os.environ["OPENAI_API_KEY"] = _api_key
    os.environ["ANTHROPIC_API_KEY"] = _api_key

# Route OpenAI SDK calls through OpenRouter
os.environ.setdefault("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
