#!/usr/bin/env bash
# Second board: the RPC server for the patched llama.cpp build (docs/llama-cpp-changes.md).
# Run it on the second board, before scripts/start-server.sh on the main one. Both boards need the same patched build.
#
# Optional: LLAMA_BIN, PORT, SPIN_MS (0 = no active waiting: less CPU power, 4-5% slower).
# The RPC server has no authentication. Only use it on a network you trust.
set -euo pipefail
LLAMA_BIN=${LLAMA_BIN:-$HOME/llama.cpp/build/bin}
export GGML_VK_DISABLE_GRAPH_REPLAY=1 GGML_VK_RDNA1_TUNE=1 GGML_VK_MOE_SG=32 GGML_VK_GDN_STATE_CPY=1
export GGML_SPIN_MS=${SPIN_MS:-40}
exec "$LLAMA_BIN/ggml-rpc-server" -H 0.0.0.0 -p "${PORT:-50052}" -c "$@"
