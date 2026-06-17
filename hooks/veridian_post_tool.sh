#!/usr/bin/env bash
# VERIDIAN PostToolUse hook — logs tool results
INPUT=$(cat)
TOOL=$(echo "$INPUT"    | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('tool_name','unknown'))" 2>/dev/null)
SUCCESS=$(echo "$INPUT" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('tool_response',{}).get('success','?'))" 2>/dev/null)

LOG_FILE="$(dirname "$0")/../.claude/hook_post_tool.log"
TS=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
echo "{\"ts\":\"$TS\",\"event\":\"PostToolUse\",\"tool\":\"$TOOL\",\"success\":\"$SUCCESS\"}" >> "$LOG_FILE"
exit 0
