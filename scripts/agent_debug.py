import sys
import traceback
import inspect

sys.path.insert(0, '.')

from agents import Agent, handoff
from veridian_agents.conductor import build_all_agents
from veridian_agents.intel_agent import build_intel_agent
from veridian_agents.records_agent import build_records_agent
from veridian_agents.fusion_agent import build_fusion_agent
from veridian_agents.critic_agent import build_critic_agent

def print_agent_details(agent, name):
    print(f"\n{name.upper()} AGENT DETAILS:")
    print(f"  Name: {agent.name}")
    print(f"  Tools: {[tool.name for tool in agent.tools or []]}")
    print(f"  Tools Type: {type(agent.tools)}")
    print(f"  Tools Length: {len(agent.tools or [])}")

def main():
    try:
        # Create individual agents
        intel = build_intel_agent()
        records = build_records_agent()
        critic = build_critic_agent()
        fusion = build_fusion_agent(intel, records)

        # Print details of each agent
        print_agent_details(intel, "intel")
        print_agent_details(records, "records")
        print_agent_details(critic, "critic")
        print_agent_details(fusion, "fusion")

        # Try building all agents
        print("\nBUILDING ALL AGENTS:")
        result = build_all_agents()
        conductor, *other_agents = result

        print("\nCONDUCTOR DETAILS:")
        print(f"  Name: {conductor.name}")
        print(f"  Tools: {[tool.name for tool in conductor.tools or []]}")
        print(f"  Tools Type: {type(conductor.tools)}")
        print(f"  Tools Length: {len(conductor.tools or [])}")

    except Exception as e:
        print("ERROR OCCURRED:")
        traceback.print_exc()

if __name__ == "__main__":
    main()