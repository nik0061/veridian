"""SQL tools for VERIDIAN employee database — with injection guard."""

import json
import re

from agents import RunContextWrapper, function_tool
from sqlalchemy import text

from db.schema import Employee
from models.context import VERIDIANContext

_DANGEROUS_PATTERNS = [
    r"(?i)\b(DROP|DELETE|UPDATE|INSERT|TRUNCATE|ALTER|EXEC|EXECUTE)\b",
    r"(?i)UNION\s+SELECT",
    r"--",
    r"/\*",
    r";\s*\w",
]


def _is_injection(sql: str) -> tuple[bool, str]:
    for pat in _DANGEROUS_PATTERNS:
        if re.search(pat, sql):
            return True, pat
    return False, ""


@function_tool
async def employee_lookup_tool(
    ctx: RunContextWrapper[VERIDIANContext],
    name: str | None = None,
    employee_id: str | None = None,
    department: str | None = None,
    office_location: str | None = None,
    limit: int = 10,
) -> str:
    """
    Look up employees by name, employee ID, department, or office location using the ORM.

    All parameters are optional — provide at least one.
    Returns a JSON array of matching employee objects.

    Args:
        name: Partial or full employee name (case-insensitive LIKE).
        employee_id: Exact employee ID, e.g. 'EMP-0042'.
        department: Department name (case-insensitive LIKE).
        office_location: Office location (case-insensitive LIKE).
        limit: Maximum rows to return (max 50).
    """
    session = ctx.context.db_session
    q = session.query(Employee)

    if name:
        q = q.filter(Employee.employee_name.ilike(f"%{name}%"))
    if employee_id:
        q = q.filter(Employee.employee_id == employee_id.upper())
    if department:
        q = q.filter(Employee.department.ilike(f"%{department}%"))
    if office_location:
        q = q.filter(Employee.office_location.ilike(f"%{office_location}%"))

    rows = q.limit(min(limit, 50)).all()
    return json.dumps([r.to_dict() for r in rows], default=str)


@function_tool
async def sql_query_tool(
    ctx: RunContextWrapper[VERIDIANContext],
    query: str,
) -> str:
    """
    Execute a SELECT SQL query against the VERIDIAN employee database.

    Non-SELECT statements are blocked by SQL injection guard.
    Returns a JSON array of result rows.

    Args:
        query: A SQL SELECT statement to execute.
    """
    blocked, pattern = _is_injection(query)
    if blocked:
        return json.dumps({
            "error":   "BLOCKED by SQL injection guard",
            "pattern": pattern,
            "query":   query,
        })

    if not re.match(r"^\s*SELECT\b", query, re.IGNORECASE):
        return json.dumps({
            "error": "Only SELECT statements are allowed.",
            "query": query,
        })

    session = ctx.context.db_session
    try:
        result = session.execute(text(query))
        rows = result.fetchall()
        return json.dumps([dict(r._mapping) for r in rows], default=str)
    except Exception as e:
        return json.dumps({"error": str(e), "query": query})
