"""
Structured JSON logging hooks for VERIDIAN.

VERIDIANRunHooks  — run-level events (agent start/end, handoff, tool start/end, LLM end)
IntelAgentHooks  — INTEL-AGENT-specific cosine score logging on chroma_retrieve_tool calls
"""

import json
import logging
import time
from typing import Any

from agents import AgentHooks, ModelResponse, RunContextWrapper, RunHooks, Usage
from agents.run_context import AgentHookContext

from models.context import VERIDIANContext

log = logging.getLogger("veridian")


def _emit(event: str, payload: dict) -> None:
    log.info(json.dumps({"event": event, "ts": time.time(), **payload}))


def _usage_dict(usage: Usage | None) -> dict:
    if usage is None:
        return {}
    return {
        "input_tokens":  usage.input_tokens,
        "output_tokens": usage.output_tokens,
    }


def _cost_usd(usage: Usage | None) -> float:
    """Approximate cost: Opus 4.8 $5/$25 per 1M tokens."""
    if usage is None:
        return 0.0
    return (usage.input_tokens * 5 + usage.output_tokens * 25) / 1_000_000


class VERIDIANRunHooks(RunHooks[VERIDIANContext]):
    """Emits structured JSON for every major run event."""

    async def on_agent_start(
        self,
        context: AgentHookContext[VERIDIANContext],
        agent: Any,
    ) -> None:
        ctx = context.context if hasattr(context, "context") else None
        _emit("agent.start", {
            "agent":      agent.name,
            "session_id": ctx.session_id if ctx else None,
            "turn":       ctx.current_turn if ctx else None,
        })

    async def on_agent_end(
        self,
        context: AgentHookContext[VERIDIANContext],
        agent: Any,
        output: Any,
    ) -> None:
        ctx = context.context if hasattr(context, "context") else None
        _emit("agent.end", {
            "agent":      agent.name,
            "session_id": ctx.session_id if ctx else None,
            "output_type": type(output).__name__,
        })

    async def on_handoff(
        self,
        context: RunContextWrapper[VERIDIANContext],
        from_agent: Any,
        to_agent: Any,
    ) -> None:
        ctx = context.context
        _emit("agent.handoff", {
            "from":       from_agent.name,
            "to":         to_agent.name,
            "session_id": ctx.session_id,
            "turn":       ctx.current_turn,
        })

    async def on_tool_start(
        self,
        context: RunContextWrapper[VERIDIANContext],
        agent: Any,
        tool: Any,
    ) -> None:
        _emit("tool.start", {
            "agent":      agent.name,
            "tool":       getattr(tool, "name", str(tool)),
            "session_id": context.context.session_id,
        })

    async def on_tool_end(
        self,
        context: RunContextWrapper[VERIDIANContext],
        agent: Any,
        tool: Any,
        result: str,
    ) -> None:
        _emit("tool.end", {
            "agent":      agent.name,
            "tool":       getattr(tool, "name", str(tool)),
            "session_id": context.context.session_id,
            "result_len": len(result),
        })

    async def on_llm_end(
        self,
        context: RunContextWrapper[VERIDIANContext],
        agent: Any,
        response: ModelResponse,
    ) -> None:
        ctx = context.context
        usage = getattr(response, "usage", None)
        cost  = _cost_usd(usage)
        ctx.total_cost_usd += cost

        _emit("llm.end", {
            "agent":           agent.name,
            "session_id":      ctx.session_id,
            "turn":            ctx.current_turn,
            "usage":           _usage_dict(usage),
            "turn_cost_usd":   round(cost, 6),
            "total_cost_usd":  round(ctx.total_cost_usd, 6),
        })


class IntelAgentHooks(AgentHooks[VERIDIANContext]):
    """
    Logs cosine retrieval scores when INTEL-AGENT calls chroma_retrieve_tool.
    Parses the JSON result returned by the tool to extract 'distances'.
    """

    async def on_tool_end(
        self,
        context: RunContextWrapper[VERIDIANContext],
        tool: Any,
        result: str,
    ) -> None:
        tool_name = getattr(tool, "name", "")
        if tool_name != "chroma_retrieve_tool":
            return

        scores: list[float] = []
        try:
            data = json.loads(result)
            if isinstance(data, dict):
                scores = data.get("distances", [])
            elif isinstance(data, list):
                scores = [item.get("distance", None) for item in data if isinstance(item, dict)]
        except (json.JSONDecodeError, AttributeError):
            pass

        _emit("intel.retrieval", {
            "session_id":  context.context.session_id,
            "num_chunks":  len(scores),
            "distances":   [round(s, 4) for s in scores if s is not None],
            "min_distance": round(min(scores), 4) if scores else None,
        })
