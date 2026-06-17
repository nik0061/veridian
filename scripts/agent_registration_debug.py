import sys
import os
import traceback
import logging

# Ensure log directory exists
log_dir = r'C:\Users\vmuser\Documents\Claude-Code\veridian\logs'
os.makedirs(log_dir, exist_ok=True)

# Configure logging to capture all details
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(log_dir, 'agent_debug.log')),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger('agent_debug')

sys.path.insert(0, '.')

from agents import Agent, handoff
import inspect

def print_object_details(obj, name):
    """Print detailed information about an object."""
    logger.debug(f"\n{name.upper()} OBJECT DETAILS:")
    logger.debug(f"  Type: {type(obj)}")
    logger.debug(f"  Dir: {dir(obj)}")

    # Print all attributes
    for attr in dir(obj):
        try:
            value = getattr(obj, attr)
            logger.debug(f"  {attr}: {value}")
        except Exception as e:
            logger.debug(f"  {attr}: Could not retrieve (Error: {e})")

def inspect_agent_creation():
    """Comprehensive agent creation and inspection."""
    try:
        from veridian_agents.intel_agent import build_intel_agent
        from veridian_agents.records_agent import build_records_agent
        from veridian_agents.fusion_agent import build_fusion_agent
        from veridian_agents.critic_agent import build_critic_agent
        from veridian_agents.conductor import build_conductor, build_all_agents

        # Create individual agents
        logger.info("Creating individual agents...")
        intel = build_intel_agent()
        records = build_records_agent()
        critic = build_critic_agent()
        fusion = build_fusion_agent(intel, records)

        # Print details of each agent
        print_object_details(intel, "intel agent")
        print_object_details(records, "records agent")
        print_object_details(critic, "critic agent")
        print_object_details(fusion, "fusion agent")

        # Try creating tools for each agent
        logger.info("Attempting to create tools for each agent...")
        try:
            intel_tool = intel.as_tool(
                tool_name="intel_agent",
                tool_description="Intel agent tool for weather and news queries"
            )
            print_object_details(intel_tool, "intel tool")
        except Exception as e:
            logger.error(f"Failed to create intel tool: {e}")
            traceback.print_exc()

        # Try building conductor
        logger.info("Attempting to build conductor...")
        try:
            conductor = build_conductor(intel, records, fusion, critic)
            print_object_details(conductor, "conductor")
        except Exception as e:
            logger.error(f"Failed to build conductor: {e}")
            traceback.print_exc()

        # Try building all agents
        logger.info("Attempting to build all agents...")
        try:
            full_result = build_all_agents()
            logger.info(f"All agents built successfully. Result: {full_result}")
        except Exception as e:
            logger.error(f"Failed to build all agents: {e}")
            traceback.print_exc()

    except Exception as e:
        logger.error(f"Catastrophic error in agent creation: {e}")
        traceback.print_exc()

if __name__ == "__main__":
    inspect_agent_creation()