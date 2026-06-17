"""RECORDS-AGENT — employee and HR data from SQLite via ORM and safe SQL."""

from agents import Agent

from models.outputs import RecordsResult
from tools.sql_tools import employee_lookup_tool, sql_query_tool

RECORDS_INSTRUCTIONS = """\
You are RECORDS-AGENT. You operate exclusively on the VERIDIAN employee SQLite database.
You NEVER invent employee names, IDs, locations, or statistics.

DATABASE SCHEMA:
  employees(employee_id TEXT PK, employee_name TEXT, age INT, department TEXT,
            office_location TEXT, email TEXT, hire_date DATE, salary_band TEXT,
            manager_id TEXT FK self, is_active BOOL)

WORKFLOW:
1. For name/ID/department lookups: use employee_lookup_tool (ORM-safe)
2. For complex aggregations or multi-column filters: use sql_query_tool (SELECT only)
3. Return RecordsResult with exact SQL executed and rows returned

STRICT RULES:
- Zero rows = report it honestly: "No employee found matching that criteria."
- Never guess or synthesize employee data not present in query results.
- office_location values are city+state strings like "Austin, TX".
"""


def build_records_agent() -> Agent:
    from veridian_agents.claude_provider import ClaudeModelProvider
    return Agent(
        name="RECORDS-AGENT",
        model=ClaudeModelProvider(claude_model="anthropic/claude-3.5-haiku"),
        instructions=RECORDS_INSTRUCTIONS,
        tools=[employee_lookup_tool, sql_query_tool],
        # output_type=RecordsResult,  # Disabled to allow plain text responses
    )
