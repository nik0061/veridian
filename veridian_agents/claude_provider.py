"""
ClaudeModelProvider — wraps Anthropic Claude as a drop-in Model for openai-agents SDK.
Falls back to GPT-4o on Anthropic API errors (connection, rate-limit, status).
stream_response delegates to get_response and emits a single response.completed event.
"""

import logging
import re
import time
from typing import Any, AsyncIterator

import anthropic
import openai
from agents import (
    Handoff,
    Model,
    ModelResponse,
    ModelSettings,
    ModelTracing,
    RunContextWrapper,
    Tool,
    Usage,
)
from agents.models.interface import AgentOutputSchemaBase
from openai.types.responses import Response
from openai.types.responses.response_completed_event import ResponseCompletedEvent

log = logging.getLogger("veridian.model")


def _anthropic_to_openai_messages(
    system: str | None,
    input_items: list,
) -> tuple[list, list]:
    """Convert openai-agents input format to Anthropic messages format."""
    messages = []
    for item in input_items:
        if isinstance(item, dict):
            role = item.get("role", "user")
            content = item.get("content", "")
            if isinstance(content, list):
                # Extract text from content blocks
                text_parts = []
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        text_parts.append(block.get("text", ""))
                    elif isinstance(block, str):
                        text_parts.append(block)
                content = " ".join(text_parts)
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})
    return messages


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# OpenRouter model ID for Claude Opus 4 — falls back to a capable alternative if unavailable
OPENROUTER_CLAUDE_MODEL = "anthropic/claude-3.5-haiku"


class ClaudeModelProvider(Model):
    """
    Adapts Claude (via OpenRouter) for the openai-agents Model interface.
    Primary: Claude Opus via OpenRouter (OpenAI-compatible endpoint).
    Fallback: gpt-4o on API errors.
    """

    def __init__(
        self,
        claude_model: str = OPENROUTER_CLAUDE_MODEL,
        fallback_model: str = "gpt-4o",
        max_tokens: int = 4096,
    ):
        self.claude_model   = claude_model
        self.fallback_model = fallback_model
        self.max_tokens     = max_tokens
        self._openrouter_client: openai.AsyncOpenAI | None = None
        self._openai_client: openai.AsyncOpenAI | None     = None

    def _get_claude(self) -> openai.AsyncOpenAI:
        """Returns an OpenAI-compatible client pointed at OpenRouter."""
        if self._openrouter_client is None:
            from config.settings import settings
            api_key = settings.anthropic_api_key or settings.openai_api_key
            self._openrouter_client = openai.AsyncOpenAI(
                api_key=api_key,
                base_url=OPENROUTER_BASE_URL,
            )
        return self._openrouter_client

    def _get_openai(self) -> openai.AsyncOpenAI:
        if self._openai_client is None:
            from config.settings import settings
            self._openai_client = openai.AsyncOpenAI(api_key=settings.openai_api_key)
        return self._openai_client

    async def get_response(
        self,
        system_instructions: str | None,
        input: str | list,
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        *,
        previous_response_id: str | None = None,
        conversation_id: str | None = None,
        prompt: Any = None,
    ) -> ModelResponse:
        try:
            return await self._call_claude(
                system_instructions, input, tools, output_schema
            )
        except openai.APIError as e:
            log.warning("OpenRouter/Claude error (%s), falling back to %s", e, self.fallback_model)
            return await self._call_openai_fallback(
                system_instructions, input, tools, output_schema
            )

    async def _call_claude(
        self,
        system: str | None,
        input_items: str | list,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
    ) -> ModelResponse:
        # Build messages in OpenAI format (OpenRouter is OpenAI-compatible)
        messages = []
        if system:
            messages.append({"role": "system", "content": system})

        if isinstance(input_items, str):
            messages.append({"role": "user", "content": input_items})
        else:
            for item in _anthropic_to_openai_messages(system, input_items):
                # Avoid duplicate system message
                if item.get("role") != "system":
                    messages.append(item)

        if not any(m["role"] == "user" for m in messages):
            messages.append({"role": "user", "content": ""})

        kwargs: dict = dict(
            model=self.claude_model,
            max_tokens=self.max_tokens,
            messages=messages,
        )

        # Build OpenAI-style tool definitions
        if tools:
            oai_tools = []
            for t in tools:
                if hasattr(t, "name") and hasattr(t, "params_json_schema"):
                    oai_tools.append({
                        "type": "function",
                        "function": {
                            "name":        t.name,
                            "description": getattr(t, "description", t.name),
                            "parameters":  t.params_json_schema,
                        },
                    })
            if oai_tools:
                kwargs["tools"] = oai_tools

        response = await self._get_claude().chat.completions.create(**kwargs)
        msg = response.choices[0].message
        raw = msg.content or ""
        # Strip markdown code fences the model sometimes wraps JSON in
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.DOTALL).strip()
        now = int(time.time())

        # Handle tool calls from the model
        output_items = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                output_items.append({
                    "type": "function_call",
                    "id": tc.id,
                    "call_id": tc.id,
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                })
        else:
            output_items.append({
                "type": "message",
                "id": f"msg-{now}",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            })

        usage = response.usage
        return ModelResponse(
            output=output_items,
            usage=Usage(
                input_tokens=usage.prompt_tokens if usage else 0,
                output_tokens=usage.completion_tokens if usage else 0,
            ),
            response_id=None,
        )

    async def stream_response(
        self,
        system_instructions: str | None,
        input: str | list,
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        *,
        previous_response_id: str | None = None,
        conversation_id: str | None = None,
        prompt: Any = None,
    ) -> AsyncIterator:
        """
        Non-streaming implementation: calls get_response then yields a response.completed event.
        The SDK's Runner accepts this for non-streaming providers.
        """
        return self._stream_via_get_response(
            system_instructions, input, model_settings, tools,
            output_schema, handoffs, tracing,
            previous_response_id=previous_response_id,
            conversation_id=conversation_id,
            prompt=prompt,
        )

    async def _stream_via_get_response(
        self,
        system_instructions: str | None,
        input: str | list,
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        *,
        previous_response_id: str | None = None,
        conversation_id: str | None = None,
        prompt: Any = None,
    ):
        """Async generator that yields a synthetic response.completed event."""
        model_response = await self.get_response(
            system_instructions, input, model_settings, tools,
            output_schema, handoffs, tracing,
            previous_response_id=previous_response_id,
            conversation_id=conversation_id,
            prompt=prompt,
        )

        # Build minimal Response object that wraps the model output
        text = ""
        for item in model_response.output:
            if isinstance(item, dict):
                for block in item.get("content", []):
                    if isinstance(block, dict) and block.get("type") == "output_text":
                        text += block.get("text", "")

        now = int(time.time())
        response = Response(
            id=f"claude-{now}",
            created_at=float(now),
            model=self.claude_model,
            object="response",
            output=[{
                "type": "message",
                "id":   f"msg-{now}",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }],
            parallel_tool_calls=True,
            tool_choice="auto",
            tools=[],
            status="completed",
            error=None,
            incomplete_details=None,
            instructions=system_instructions,
            metadata={},
            temperature=1.0,
            top_p=1.0,
            usage={
                "input_tokens": model_response.usage.input_tokens,
                "output_tokens": model_response.usage.output_tokens,
                "total_tokens": (
                    model_response.usage.input_tokens + model_response.usage.output_tokens
                ),
                "output_tokens_details": {"reasoning_tokens": 0},
                "input_tokens_details": {"cached_tokens": 0},
            },
        )

        yield ResponseCompletedEvent(
            type="response.completed",
            response=response,
            sequence_number=0,
        )

    async def _call_openai_fallback(
        self,
        system: str | None,
        input_items: str | list,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
    ) -> ModelResponse:
        """Minimal OpenAI fallback via chat completions."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})

        if isinstance(input_items, str):
            messages.append({"role": "user", "content": input_items})
        else:
            for item in input_items:
                if isinstance(item, dict) and item.get("role") in ("user", "assistant"):
                    content = item.get("content", "")
                    if isinstance(content, list):
                        content = " ".join(
                            b.get("text", "") for b in content if isinstance(b, dict)
                        )
                    if content:
                        messages.append({"role": item["role"], "content": content})

        completion = await self._get_openai().chat.completions.create(
            model=self.fallback_model,
            messages=messages,
            max_tokens=self.max_tokens,
        )

        text = completion.choices[0].message.content or ""
        usage = completion.usage
        now = int(time.time())

        return ModelResponse(
            output=[{
                "type": "message",
                "id": f"msg-{now}",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }],
            usage=Usage(
                input_tokens=usage.prompt_tokens if usage else 0,
                output_tokens=usage.completion_tokens if usage else 0,
            ),
            response_id=None,
        )
