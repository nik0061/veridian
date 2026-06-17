#!/bin/bash
# Run VERIDIAN — sets all required env vars before starting Streamlit
cd "$(dirname "$0")"

export OPENAI_API_KEY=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
export ANTHROPIC_API_KEY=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
export OPENAI_BASE_URL=https://openrouter.ai/api/v1
export OPENAI_AGENTS_DISABLE_TRACING=1

# Clear stale bytecode (prevents "wrong version" errors after code edits)
find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
find . -name "*.pyc" -delete 2>/dev/null || true

uv run streamlit run app.py \
  --server.port=8501 \
  --browser.gatherUsageStats=false \
  --server.headless=true
