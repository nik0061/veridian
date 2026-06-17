"""FUSION-AGENT — cross-domain queries requiring both employee data and weather/news."""

from agents import Agent

from models.outputs import FusionResult
from tools.fusion_tools import location_semantic_match_tool


def build_fusion_agent(intel_agent: "Agent", records_agent: "Agent") -> Agent:
    intel_as_tool = intel_agent.as_tool(
        tool_name="get_weather_intel",
        tool_description=(
            "Retrieves current weather or news for a location from Tavily/ChromaDB. "
            "Input: natural language weather or news query including the location name."
        ),
    )
    records_as_tool = records_agent.as_tool(
        tool_name="get_employee_record",
        tool_description=(
            "Looks up employee records from the VERIDIAN employee database. "
            "Input: natural language query — employee name, ID, department, or description."
        ),
    )

    instructions = """\
You are FUSION-AGENT. You are activated for questions requiring BOTH employee data
AND weather/location context (e.g. "What is the weather where Raghav works?").

MANDATORY WORKFLOW — follow every step in order:
1. Call get_employee_record with the employee name/identifier from the query
2. Extract office_location from the returned employee record
3. Call location_semantic_match_tool with the exact office_location string
4. Inspect confidence:
   - >= 0.85: proceed normally
   - 0.65-0.84: proceed, note low_confidence in weather_summary prefix
   - < 0.65: set weather_summary = "Weather data unavailable for this location"
             DO NOT call get_weather_intel — skip to step 6
5. Call get_weather_intel with a query like "current weather {matched location}"
6. Synthesize a FusionResult combining all results

DEMO EXAMPLE:
  Query: "What is the weather where Raghav works?"
  Step 1: get_employee_record("Raghav") → office_location="Austin, TX"
  Step 2: location_semantic_match_tool("Austin, TX") → {slug:"austin_tx", confidence:0.98}
  Step 3: get_weather_intel("current weather Austin TX") → weather chunks
  Step 4: synthesize FusionResult

HALLUCINATION POLICY:
- Never fabricate weather data at any confidence level
- If employee not found: return FusionResult with weather_summary="Employee not found"
- All facts in 'answer' must come from tool call results only
"""

    from veridian_agents.claude_provider import ClaudeModelProvider
    return Agent(
        name="FUSION-AGENT",
        model=ClaudeModelProvider(claude_model="anthropic/claude-3.5-haiku"),
        instructions=instructions,
        tools=[records_as_tool, location_semantic_match_tool, intel_as_tool],
        output_type=FusionResult,
    )
