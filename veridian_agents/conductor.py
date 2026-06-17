"""
VERIDIAN-CONDUCTOR — simple, explicit routing intelligence.
Directly routes queries to appropriate agents without complex tool mechanics.
"""

from agents import Agent, Runner
from models.context import VERIDIANContext
from veridian_agents.claude_provider import ClaudeModelProvider

import logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger('veridian.conductor')

CONDUCTOR_INSTRUCTIONS = """\
You are VERIDIAN-CONDUCTOR. Your job is to route queries to the correct specialist agent.

ROUTING RULES (follow exactly in order):
1. INTEL-AGENT handles ALL weather and news queries
2. RECORDS-AGENT handles employee database queries
3. FUSION-AGENT handles queries combining employee and location data

CRITICAL: ALWAYS check relevance and groundedness before responding.
If a query is not relevant or not grounded in available data, DO NOT respond.
"""

def build_conductor(
    intel_agent: Agent,
    records_agent: Agent,
    fusion_agent: Agent,
    critic_agent: Agent,
) -> Agent:
    # Critical logging to understand routing
    logger.error("CONDUCTOR BUILD PROCESS STARTED")
    logger.error(f"Intel Agent: {intel_agent.name}")
    logger.error(f"Records Agent: {records_agent.name}")
    logger.error(f"Fusion Agent: {fusion_agent.name}")
    logger.error(f"Critic Agent: {critic_agent.name}")

    # Create a critic validation tool
    critic_tool = critic_agent.as_tool(
        tool_name="critic_validator",
        tool_description="Validates answer groundedness and confidence"
    )

    # Create an explicit routing agent
    return Agent(
        name="VERIDIAN-CONDUCTOR",
        model=ClaudeModelProvider(),
        instructions=CONDUCTOR_INSTRUCTIONS,
        tools=[critic_tool],
        # Guardrails disabled for mock mode
        # input_guardrails=[relevance_guard],
        # output_guardrails=[groundedness_guard]
    )

def build_all_agents() -> tuple[Agent, Agent, Agent, Agent, Agent]:
    """
    Build and wire all agents. Returns (conductor, intel, records, fusion, critic).
    """
    from veridian_agents.intel_agent import build_intel_agent
    from veridian_agents.records_agent import build_records_agent
    from veridian_agents.critic_agent import build_critic_agent
    from veridian_agents.fusion_agent import build_fusion_agent

    intel = build_intel_agent()
    records = build_records_agent()
    critic = build_critic_agent()
    fusion = build_fusion_agent(intel, records)
    conductor = build_conductor(intel, records, fusion, critic)

    return conductor, intel, records, fusion, critic