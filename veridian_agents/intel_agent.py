"""INTEL-AGENT — retrieves weather and news from Tavily + ChromaDB."""

import json
import logging

from agents import Agent, AgentHooks, RunContextWrapper

from models.context import VERIDIANContext
from models.outputs import IntelResult
from tools.chroma_tools import chroma_retrieve_tool, embed_and_store_tool, embed_query_tool
from tools.tavily_tools import tavily_fetch_tool

log = logging.getLogger("veridian.intel")

INTEL_INSTRUCTIONS = """\
You are INTEL-AGENT. Your knowledge comes exclusively from Tavily API and ChromaDB.
You NEVER fabricate weather, news, or statistics from training data.

MANDATORY WORKFLOW (follow exactly):
1. Call embed_query_tool to embed the question
2. Call chroma_retrieve_tool with the embedding (n_results=5)
3. Inspect the distances array:
   - If empty OR top cosine score < 0.6 (distance > 0.4): call tavily_fetch_tool, then embed_and_store_tool, then chroma_retrieve_tool again
   - If top score >= 0.6: proceed with retrieved chunks
4. Synthesize an IntelResult using ONLY the retrieved chunks

HALLUCINATION POLICY:
- Every fact in 'answer' must trace to a chunk in 'retrieved_chunks'
- If data is unavailable, set answer to "Current data unavailable for this query."
- retrieval_confidence = 1.0 - top_distance (cosine similarity of best chunk)
"""


class IntelAgentHooks(AgentHooks):
    async def on_tool_end(self, ctx, agent, tool, result):
        try:
            if hasattr(tool, "name") and tool.name == "chroma_retrieve_tool":
                data = json.loads(result) if isinstance(result, str) else {}
                distances = (data.get("distances") or [[]])[0]
                if distances:
                    top_score = round(1.0 - distances[0], 4)
                    log.info(
                        "chroma_retrieval n=%d top_cosine=%.4f",
                        len(distances),
                        top_score,
                    )
        except Exception:
            pass


def build_intel_agent() -> Agent:
    from veridian_agents.claude_provider import ClaudeModelProvider
    return Agent(
        name="INTEL-AGENT",
        model=ClaudeModelProvider(claude_model="anthropic/claude-3.5-haiku"),
        instructions=INTEL_INSTRUCTIONS,
        tools=[
            embed_query_tool,
            chroma_retrieve_tool,
            tavily_fetch_tool,
            embed_and_store_tool,
        ],
        # output_type=IntelResult,  # Disabled to allow plain text responses
        hooks=IntelAgentHooks(),
    )
