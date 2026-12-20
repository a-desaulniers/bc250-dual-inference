#!/usr/bin/env bash
# Start one MCP server over stdio for clients other than llama-server (an editor or agent over SSH):
#   mcp/run.sh ee-python|web|writing|spice
# Reads mcp/mcp.json (create it with mcp/make-config.sh). If MCP_BOX names a distrobox container
# and this shell is outside it, the server runs inside that container.
set -euo pipefail
name="${1:?usage: mcp/run.sh ee-python|web|writing|spice}"
cfg="$(cd "$(dirname "$0")" && pwd)/mcp.json"
run=$(python3 - "$name" "$cfg" <<'PY'
import json, shlex, sys
s = json.load(open(sys.argv[2]))["mcpServers"][sys.argv[1]]
env = " ".join(f"{k}={shlex.quote(v)}" for k, v in s.get("env", {}).items())
print(f"exec env {env} {shlex.quote(s['command'])} " + " ".join(shlex.quote(a) for a in s.get("args", [])))
PY
)
if [ -n "${MCP_BOX:-}" ] && [ ! -f /run/.containerenv ]; then
  exec distrobox enter "$MCP_BOX" -- bash -c "$run"
fi
eval "$run"
