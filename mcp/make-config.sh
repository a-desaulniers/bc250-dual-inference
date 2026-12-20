#!/usr/bin/env bash
# Write mcp/mcp.json for llama-server's --mcp-servers-config, with this checkout's absolute paths.
# Usage: mcp/make-config.sh [python]   (default: python3 on PATH; give a venv's python instead)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${1:-$(command -v python3)}
cat > "$HERE/mcp.json" <<EOF
{
  "mcpServers": {
    "ee-python": {
      "command": "$PY",
      "args": ["$HERE/ee_mcp.py"],
      "env": {"EE_MCP_TIMEOUT": "30", "EE_MCP_TIMEOUT_MAX": "120", "EE_MCP_MEM_MB": "2048", "EE_MCP_MAX_CHARS": "8000"},
      "timeout_ms": 125000
    },
    "web": {
      "command": "$PY",
      "args": ["$HERE/web_mcp.py"],
      "env": {"WEB_MCP_COMMUNITY_QUERY": "1", "WEB_MCP_BACKENDS": "yahoo,duckduckgo,brave,mojeek,startpage",
              "WEB_MCP_TIMEOUT": "15", "WEB_MCP_MAX_CHARS": "8000"},
      "timeout_ms": 90000
    },
    "writing": {
      "command": "$PY",
      "args": ["$HERE/writing_mcp.py"],
      "timeout_ms": 30000
    },
    "spice": {
      "command": "$PY",
      "args": ["$HERE/spice_mcp.py"],
      "env": {"SPICE_MCP_TIMEOUT": "30", "SPICE_MCP_MEM_MB": "1024"},
      "timeout_ms": 45000
    }
  }
}
EOF
echo "wrote $HERE/mcp.json (python: $PY)"
