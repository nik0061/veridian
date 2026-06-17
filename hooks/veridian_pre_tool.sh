#!/usr/bin/env bash
# VERIDIAN PreToolUse hook — logs tool calls, blocks dangerous patterns
INPUT=$(cat)
TOOL=$(echo "$INPUT" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('tool_name','unknown'))" 2>/dev/null)
CMD=$(echo "$INPUT"   | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('tool_input',{}).get('command',''))" 2>/dev/null)

LOG_FILE="$(dirname "$0")/../.claude/hook_pre_tool.log"
TS=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
echo "{\"ts\":\"$TS\",\"event\":\"PreToolUse\",\"tool\":\"$TOOL\",\"cmd\":\"${CMD:0:200}\"}" >> "$LOG_FILE"

# Block obviously destructive patterns on Bash calls
if [ "$TOOL" = "Bash" ]; then
  for PATTERN in "rm -rf /" "DROP TABLE" "DROP DATABASE" "git push --force" "git push -f"; do
    if echo "$CMD" | grep -qiF "$PATTERN"; then
      echo "{\"continue\":false,\"stopReason\":\"[VERIDIAN hook] Blocked dangerous command pattern: $PATTERN\"}"
      exit 0
    fi
  done
fi

exit 0
